"""Node-level evaluation (D266, D274): how well each internal node of the product did its job,
grounded like the answer evaluation.

Per question (after the answer evaluation, never changing it):

1. the node evaluation CONTRACT is fixed by code before any trace is read (``contract.py``):
   per evaluated node, its own requirements (ids and severities from the node information) and
   one check per item of the question's frozen evaluation contract it answers for (success
   criteria, plan deliverables / filters, Reference Spec items); logged as NODE CONTRACT;
2. the sessions' node traces are fetched (``NodeTraceClient``, in batches, D273);
3. code checks of every run (``checks.py``): allowed values, known facts, consistency rules,
   the answer evaluation's metrics for the node's last run, verdict agreement;
4. ONE Node Judge call per question (``judge_scope: question``, D275; or one per node): every
   requirement of every evaluated node decided for every run of that node (passed / failed /
   not_applicable only when conditional / unresolved), each passed or failed decision citing
   evidence ids that code verifies exist and that are not from a later run (``evidence.py``:
   exact lookups); blind to the answer evaluation. A node whose decisions are invalid gets its
   own repair call (bounded retry with feedback; one call per run if that stays invalid);
5. code computes every run's score from the decisions: a failed blocking requirement or a failed
   hard code check scores 0, a failed minor requirement 0.5, else 1; a failed answer metric caps
   it; nothing decided = inconclusive. A failure is inherited when the same question item already
   failed at an earlier run, or when the judge names an earlier run that code confirms failed;
6. attribution against the answer outcome (``attribution.py``): root cause, minor defects, review
   flags.

A missing trace or a failed Node Judge call is recorded per question, never raised; a question
without a trace is excluded from every node figure.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from synthetic_user.adapters.node_trace import NodeTraceClient, NodeTraceError
from synthetic_user.core.config import AppConfig, JudgeScope
from synthetic_user.core.exceptions import LLMOutputValidationError, LLMProviderError
from synthetic_user.core.trace import record_node_trace, trace_subject
from synthetic_user.llm.base import LLMClient
from synthetic_user.llm.structured import generate_structured
from synthetic_user.models.base import NonEmptyStr, StrictModel
from synthetic_user.models.evaluation import EvaluationResult
from synthetic_user.models.execution import ExecutionRecord
from synthetic_user.models.node_eval import (
    CheckOutcome,
    CheckSource,
    GroundingSource,
    NodeCatalog,
    NodeCheck,
    NodeCoverage,
    NodeEvaluationReport,
    NodeKpi,
    NodeRun,
    NodeRunResult,
    NodeRunStatus,
    NodeSpec,
    NodeTrace,
    QuestionNodeEvaluation,
    RequirementStat,
    Severity,
    TraceStatus,
)
from synthetic_user.models.question import QuestionCase
from synthetic_user.models.reference import ReferencePack
from synthetic_user.models.scenario import CapabilityClassification, Scenario
from synthetic_user.nodes.node_eval.attribution import (
    RunFacts,
    answer_failed,
    attribute,
    own_failure,
)
from synthetic_user.nodes.node_eval.checks import CheckContext, absent_paths, code_checks, failed
from synthetic_user.nodes.node_eval.contract import (
    AssignedCheck,
    GroundItem,
    contract_lines,
    grounding_items,
    node_contract,
    question_pack,
)
from synthetic_user.nodes.node_eval.dates import date_facts
from synthetic_user.nodes.node_eval.evidence import EvidenceRegistry
from synthetic_user.nodes.node_eval.judge_prompt import (
    PROMPT_HASH,
    PROMPTS,
    JudgeContext,
    JudgedRun,
    NodeBlock,
    build_judge_prompt,
    fit_tables,
)

Logger = logging.Logger | logging.LoggerAdapter[logging.Logger]
# The trace contract versions this evaluator reads (evaluation contract v1.0).
SUPPORTED_TRACE_CONTRACTS = frozenset({"1.0"})
NOT_DECIDED = "not decided: the Node Judge reply was invalid or failed (see run.log)"


@dataclass(frozen=True)
class NodeCase:
    question: QuestionCase
    scenario: Scenario
    pack: ReferencePack | None
    execution: ExecutionRecord
    evaluation: EvaluationResult | None


class DecisionDraft(StrictModel):
    requirement: NonEmptyStr
    status: Literal["passed", "failed", "not_applicable", "unresolved"]
    evidence: list[NonEmptyStr] = Field(default_factory=list)
    reason: NonEmptyStr
    inherited_from: NonEmptyStr | None = None


class RunDecisionsDraft(StrictModel):
    run_id: NonEmptyStr
    decisions: list[DecisionDraft] = Field(default_factory=list)
    observations: list[NonEmptyStr] = Field(default_factory=list)


class NodeJudgeDraft(StrictModel):
    runs: list[RunDecisionsDraft] = Field(min_length=1)


@dataclass(frozen=True)
class QuestionContract:
    """What every evaluated node of one question is judged on, fixed before its trace is read."""

    items: dict[GroundingSource, list[GroundItem]]
    checks: dict[str, list[AssignedCheck]]  # node id -> assigned checks


def judge_problems(
    replied: Sequence[RunDecisionsDraft],
    runs: Sequence[JudgedRun],
    checks: Sequence[AssignedCheck],
    registry: EvidenceRegistry,
) -> list[str]:
    """The reply's shape and references: every listed run judged once, every assigned
    requirement decided once, not_applicable only when conditional, passed / failed decisions
    citing evidence ids that exist (exact lookup), inherited_from an earlier run. Whether a
    decision is right is the judge's call, not compared in code."""
    by_id = {item.run_id: item for item in runs}
    assigned = {c.id: c for c in checks}
    seen_runs: set[str] = set()
    problems: list[str] = []
    for judged in replied:
        run_id = judged.run_id
        item = by_id.get(run_id)
        if item is None:
            problems.append(PROMPTS.text("unknown_run", run_id=run_id, listed=", ".join(by_id)))
            continue
        if run_id in seen_runs:
            problems.append(PROMPTS.text("duplicate_run", run_id=run_id))
        seen_runs.add(run_id)
        decided: set[str] = set()
        for decision in judged.decisions:
            problems.extend(_decision_problems(decision, item, assigned, decided, registry))
        for check in checks:
            if check.id not in decided:
                problems.append(
                    PROMPTS.text("missing_decision", run_id=run_id, requirement=check.id)
                )
    for run_id in by_id:
        if run_id not in seen_runs:
            problems.append(PROMPTS.text("missing_run", run_id=run_id))
    return problems


def _decision_problems(
    decision: DecisionDraft,
    item: JudgedRun,
    assigned: Mapping[str, AssignedCheck],
    decided: set[str],
    registry: EvidenceRegistry,
) -> list[str]:
    run_id, requirement = item.run_id, decision.requirement
    check = assigned.get(requirement)
    if check is None:
        return [PROMPTS.text("unknown_requirement", run_id=run_id, requirement=requirement)]
    problems: list[str] = []
    if requirement in decided:
        problems.append(PROMPTS.text("duplicate_decision", run_id=run_id, requirement=requirement))
    decided.add(requirement)
    if decision.status == "not_applicable" and not check.conditional:
        problems.append(PROMPTS.text("not_conditional", run_id=run_id, requirement=requirement))
    if decision.status in ("passed", "failed") and not decision.evidence:
        problems.append(
            PROMPTS.text(
                "missing_evidence", run_id=run_id, requirement=requirement, status=decision.status
            )
        )
    for evidence_id in decision.evidence:
        if not registry.exists(evidence_id):
            problems.append(
                PROMPTS.text(
                    "unknown_evidence",
                    run_id=run_id,
                    requirement=requirement,
                    evidence_id=evidence_id,
                )
            )
            continue
        owner = registry.run_of(evidence_id)
        if owner is not None and registry.runs[owner].seq > item.run.seq:
            problems.append(
                PROMPTS.text(
                    "later_evidence",
                    run_id=run_id,
                    requirement=requirement,
                    evidence_id=evidence_id,
                )
            )
    upstream = decision.inherited_from
    if upstream is not None and (
        decision.status != "failed"
        or upstream not in registry.runs
        or registry.runs[upstream].seq >= item.run.seq
    ):
        problems.append(
            PROMPTS.text(
                "bad_inherited", run_id=run_id, requirement=requirement, inherited_from=upstream
            )
        )
    return problems


class NodeEvaluator:
    def __init__(
        self,
        llm: LLMClient,
        settings: AppConfig,
        logger: Logger,
        *,
        catalog: NodeCatalog,
        client: NodeTraceClient,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._log = logger
        self._catalog = catalog
        self._client = client
        self._now = now or (lambda: datetime.now(UTC))
        node_settings = settings.evaluation.node_evaluation
        self._api = asyncio.Semaphore(node_settings.max_concurrency)
        self._calls = asyncio.Semaphore(settings.llm.max_concurrency)
        self._max_chars = node_settings.max_node_chars
        self._scope = node_settings.judge_scope
        self._warnings: list[str] = []
        # node id -> configured paths seen with a value in at least one run; runs per node
        self._seen_paths: dict[str, set[str]] = {}
        self._ran: Counter[str] = Counter()
        self._date_paths: set[str] = set()  # current_date_paths found in some run (D278)
        self._unreadable_dates: dict[str, None] = {}

    async def evaluate(
        self,
        cases: Sequence[NodeCase],
        *,
        done: Mapping[str, QuestionNodeEvaluation] | None = None,
        on_result: Callable[[QuestionNodeEvaluation], None] | None = None,
    ) -> NodeEvaluationReport:
        """``done``: results of an interrupted earlier attempt with the same node information,
        reused as they are; ``on_result``: called after each newly judged question (to save
        progress)."""
        digest = node_information_hash(self._catalog)
        self._log.info(
            "Node information %s: product %s, %d node(s): %s; Node Judge prompt %s",
            digest,
            self._catalog.product,
            len(self._catalog.nodes),
            ", ".join(n.id for n in self._catalog.nodes),
            PROMPT_HASH,
        )
        reused = dict(done or {})
        todo = [c for c in cases if c.question.question_id not in reused]
        if reused:
            self._log.info("Node evaluation resumed: %d question(s) already judged", len(reused))
        # 1. contracts first: fixed from the question alone, before any trace is read
        contracts = {case.question.question_id: self._contract(case) for case in todo}
        # 2. traces
        traces = await self._traces(todo)
        # 3-6. judge and score, question by question (concurrently)
        judged = await asyncio.gather(
            *(
                self._question(case, traces, contracts[case.question.question_id], on_result)
                for case in todo
            )
        )
        fresh = iter(judged)  # in the order of ``todo``
        questions = [
            reused[c.question.question_id] if c.question.question_id in reused else next(fresh)
            for c in cases
        ]
        return NodeEvaluationReport(
            created_at=self._now(),
            product=self._catalog.product,
            nodes=self._kpis(questions),
            questions=questions,
            verdict_agreement=self._agreement(questions),
            unmatched_nodes=dict(
                sorted(Counter(name for q in questions for name in q.other_nodes).items())
            ),
            node_information_hash=digest,
            traces_unavailable=sum(1 for q in questions if q.trace_status is not TraceStatus.OK),
            config_warnings=self._config_warnings(),
            judge_model=self._llm.model_name,
            judge_prompt_hash=PROMPT_HASH,
            judge_scope=self._scope.value,
        )

    # --- contract ---------------------------------------------------------------------------

    def _contract(self, case: NodeCase) -> QuestionContract:
        items = grounding_items(case.question, case.pack)
        checks = {spec.id: node_contract(spec, items) for spec in self._catalog.nodes}
        record_node_trace(
            "NODE CONTRACT",
            case.question.question_id,
            "fixed from the question before its node trace is read",
            [
                (
                    "QUESTION ITEMS",
                    {
                        source.value: [f"{i.id}: {i.text}" for i in found]
                        for source, found in items.items()
                        if found
                    }
                    or None,
                ),
                *(
                    (f"{spec.id} ({spec.name})", contract_lines(checks[spec.id]) or None)
                    for spec in self._catalog.nodes
                ),
            ],
        )
        return QuestionContract(items, checks)

    # --- traces -----------------------------------------------------------------------------

    async def _traces(self, cases: Sequence[NodeCase]) -> dict[str, NodeTrace | str]:
        """session id -> trace or why it is unavailable, fetched in batches."""
        ids = list(dict.fromkeys(c.execution.session_id for c in cases if c.execution.session_id))
        if not ids:
            return {}
        size = self._client.batch_size
        chunks = [ids[i : i + size] for i in range(0, len(ids), size)]
        self._log.info(
            "Node traces: %d session(s) in %d call(s) of up to %d", len(ids), len(chunks), size
        )
        out: dict[str, NodeTrace | str] = {}
        for found in await asyncio.gather(*(self._fetch(chunk) for chunk in chunks)):
            out.update(found)
        versions = Counter(
            t.contract_version
            for t in out.values()
            if isinstance(t, NodeTrace) and t.contract_version not in SUPPORTED_TRACE_CONTRACTS
        )
        for version, count in versions.items():
            self._warnings.append(
                f"{count} trace(s) declare contract_version {version!r}; this evaluator reads "
                f"{', '.join(sorted(SUPPORTED_TRACE_CONTRACTS))}: check the trace fields"
            )
        return out

    async def _fetch(self, session_ids: list[str]) -> dict[str, NodeTrace | str]:
        async with self._api:
            with trace_subject(f"node traces {session_ids[0]}.. ({len(session_ids)})"):
                try:
                    return await self._client.node_traces(session_ids)
                except NodeTraceError as exc:
                    return {session_id: str(exc) for session_id in session_ids}

    # --- one question -----------------------------------------------------------------------

    async def _question(
        self,
        case: NodeCase,
        traces: Mapping[str, NodeTrace | str],
        contract: QuestionContract,
        on_result: Callable[[QuestionNodeEvaluation], None] | None,
    ) -> QuestionNodeEvaluation:
        with trace_subject(case.question.question_id):
            result = await self._question_inner(case, traces, contract)
        _record(result)
        if on_result is not None:
            on_result(result)
        return result

    async def _question_inner(
        self,
        case: NodeCase,
        traces: Mapping[str, NodeTrace | str],
        contract: QuestionContract,
    ) -> QuestionNodeEvaluation:
        execution = case.execution
        base: dict[str, Any] = {
            "question_id": case.question.question_id,
            "execution_id": execution.execution_id,
            "session_id": execution.session_id,
        }
        if not execution.session_id:
            return QuestionNodeEvaluation(
                **base, trace_status=TraceStatus.UNAVAILABLE, trace_note="no session id recorded"
            )
        trace = traces.get(execution.session_id, "node trace not fetched")
        if isinstance(trace, str):
            self._log.warning("%s: node trace unavailable: %s", case.question.question_id, trace)
            return QuestionNodeEvaluation(
                **base, trace_status=TraceStatus.UNAVAILABLE, trace_note=trace
            )
        ctx = CheckContext(
            trace=trace, supported=_supported(case.scenario), evaluation=case.evaluation
        )
        schema = _schema_summary(trace)
        registry = EvidenceRegistry.build(trace, schema)
        run_id_of = {run.seq: run_id for run_id, run in registry.runs.items()}
        ordered = sorted(trace.node_runs, key=lambda r: r.seq)
        matched = [(run, self._catalog.node(run.node)) for run in ordered]
        last = {spec.id: run.seq for run, spec in matched if spec is not None}
        per_node: dict[str, list[JudgedRun]] = {}
        others: list[NodeRun] = []
        for run, spec in matched:
            if spec is None:
                others.append(run)
                continue
            self._note_paths(spec, run)
            checks = code_checks(spec, run, ctx, last=last[spec.id] == run.seq)
            per_node.setdefault(spec.id, []).append(
                JudgedRun(run_id_of[run.seq], spec, run, checks)
            )
        blocks = [
            NodeBlock(runs[0].spec, contract.checks[node_id], runs)
            for node_id, runs in per_node.items()
            if contract.checks[node_id]
        ]
        dates = date_facts(
            trace.current_date,
            [run for run, spec in matched if spec is not None],
            self._catalog.current_date_paths,
            execution.started_at,
        )
        self._date_paths |= dates.present
        self._unreadable_dates.update(dict.fromkeys(dates.unreadable))
        job = _JudgeJob(
            case.question.question_id,
            self._context(case, trace, contract, schema),
            ordered,
            run_id_of,
            registry,
            {
                run_id_of[seq]: (given.given.isoformat(), given.path)
                for seq, given in dates.given.items()
            },
        )
        decisions: dict[str, RunDecisionsDraft] = {}
        notes: list[str] = []
        if blocks and self._scope is JudgeScope.QUESTION:
            decisions, notes = await self._judge_question(job, blocks)
        elif blocks:
            decisions, notes = await self._judge_each(job, blocks)
        results = _score_runs(per_node, contract, decisions, registry)
        present = set(per_node)
        first = next((r.node for r in results if own_failure(r)), None)
        other_nodes = sorted({run.node for run in others})
        outcome = answer_failed(execution, case.evaluation, case.scenario)
        nodes = self._catalog.nodes
        facts = RunFacts(
            names={n.id: n.name for n in nodes},
            judging=frozenset(n.id for n in nodes if n.verdict_agreement is not None),
            answering=frozenset(n.id for n in nodes if n.final_answer_metrics),
            last_seq=last,
            dates=dates,
        )
        attribution = attribute(results, outcome, other_nodes, facts)
        return QuestionNodeEvaluation(
            **base,
            trace_status=TraceStatus.OK,
            runs=results,
            not_run=[n.id for n in self._catalog.nodes if n.id not in present],
            other_nodes=other_nodes,
            first_failing_node=first,
            judge_note="; ".join(notes) or None,
            answer_failed=outcome,
            root_cause_node=attribution.root_cause_node,
            attribution_note=attribution.note,
            minor_defects=attribution.minor_defects,
            review_flags=attribution.review_flags,
            review_findings=attribution.review_findings,
        )

    def _note_paths(self, spec: NodeSpec, run: NodeRun) -> None:
        absent = set(absent_paths(spec, run))
        self._seen_paths.setdefault(spec.id, set()).update(set(spec.paths()) - absent)
        self._ran[spec.id] += 1

    def _config_warnings(self) -> list[str]:
        out = list(self._warnings)
        for spec in self._catalog.nodes:
            if not self._ran[spec.id]:
                continue
            missing = [p for p in spec.paths() if p not in self._seen_paths.get(spec.id, set())]
            if missing:
                out.append(
                    f"{spec.id}: {', '.join(missing)} had no value in any of its "
                    f"{self._ran[spec.id]} run(s): those code checks never applied (check the "
                    "field names against the node trace, or the field is always empty)"
                )
        paths = self._catalog.current_date_paths
        if paths and any(self._ran.values()) and not self._date_paths:
            out.append(
                f"current_date_paths {', '.join(paths)}: in no node run, so the date each node "
                "was given is not compared with the trace's current date (set the path where "
                "the trace keeps it)"
            )
        out += [
            f"{value} is not an ISO date (YYYY-MM-DD): dates not compared"
            for value in self._unreadable_dates
        ]
        return out

    # --- Node Judge -------------------------------------------------------------------------

    async def _judge_question(
        self, job: _JudgeJob, blocks: Sequence[NodeBlock]
    ) -> tuple[dict[str, RunDecisionsDraft], list[str]]:
        """ONE call for every evaluated node of the question (D275), the whole session shown.
        Each node's decisions are checked on their own: a node whose decisions are invalid gets
        a repair call of its own (with retry feedback); the valid ones are kept, so one bad
        decision never makes the whole judgement be generated again."""
        session = [(job.run_id_of[run.seq], run) for run in job.ordered]
        system, user = build_judge_prompt(job.context, blocks, session, self._max_chars, job.given)
        try:
            async with self._calls:
                with trace_subject(f"{job.question_id} node judge"):
                    draft = await generate_structured(
                        self._llm,
                        system,
                        user,
                        NodeJudgeDraft,
                        max_retries=self._settings.llm.max_validation_retries,
                    )
        except LLMOutputValidationError as exc:
            self._log.warning(
                "%s: Node Judge reply unreadable; judging node by node: %s", job.question_id, exc
            )
            return await self._judge_each(job, blocks)
        except LLMProviderError as exc:
            self._log.warning("%s: Node Judge failed: %s", job.question_id, exc)
            return {}, [f"Node Judge failed: {exc}"]
        decisions: dict[str, RunDecisionsDraft] = {}
        repair: list[NodeBlock] = []
        for block in blocks:
            ids = {item.run_id for item in block.runs}
            replied = [r for r in draft.runs if r.run_id in ids]
            problems = judge_problems(replied, block.runs, block.checks, job.registry)
            if problems:
                repair.append(block)
                self._log.info(
                    "%s: Node Judge decisions for %s invalid (%d problem(s), e.g. %s); "
                    "repair call for that node",
                    job.question_id,
                    block.spec.id,
                    len(problems),
                    problems[0],
                )
            else:
                decisions.update({r.run_id: r for r in replied})
        notes: list[str] = []
        if repair:
            found, notes = await self._judge_each(job, repair)
            decisions.update(found)
        return decisions, notes

    async def _judge_each(
        self, job: _JudgeJob, blocks: Sequence[NodeBlock]
    ) -> tuple[dict[str, RunDecisionsDraft], list[str]]:
        """One call per node (judge_scope: node, or the repair of a question call)."""
        verdicts = await asyncio.gather(*(self._judge_node(job, block) for block in blocks))
        decisions: dict[str, RunDecisionsDraft] = {}
        notes: list[str] = []
        for found, note in verdicts:
            decisions.update(found)
            if note:
                notes.append(note)
        return decisions, notes

    async def _judge_node(
        self, job: _JudgeJob, block: NodeBlock
    ) -> tuple[dict[str, RunDecisionsDraft], str | None]:
        """ONE call for all runs of the node; when its reply stays invalid, one call per run."""
        qid, spec = job.question_id, block.spec
        try:
            return await self._judge_call(job, block, block.runs, f"{qid} {spec.id}"), None
        except LLMOutputValidationError as exc:
            if len(block.runs) == 1:
                self._log.warning("%s: Node Judge reply invalid for %s: %s", qid, spec.id, exc)
                return {}, f"{spec.id}: {exc}"
            self._log.warning("%s: Node Judge reply invalid for %s; run by run", qid, spec.id)
        except LLMProviderError as exc:
            self._log.warning("%s: Node Judge failed for %s: %s", qid, spec.id, exc)
            return {}, f"{spec.id}: Node Judge failed: {exc}"
        results = await asyncio.gather(
            *(
                self._judge_call(job, block, [item], f"{qid} {spec.id} {item.run_id}")
                for item in block.runs
            ),
            return_exceptions=True,
        )
        drafts: dict[str, RunDecisionsDraft] = {}
        notes: list[str] = []
        for item, result in zip(block.runs, results, strict=True):
            if isinstance(result, LLMOutputValidationError | LLMProviderError):
                notes.append(f"{item.run_id} ({item.run.key}): {result}")
            elif isinstance(result, BaseException):
                raise result
            else:
                drafts.update(result)
        return drafts, ("; ".join(notes) or None)

    async def _judge_call(
        self, job: _JudgeJob, block: NodeBlock, runs: Sequence[JudgedRun], subject: str
    ) -> dict[str, RunDecisionsDraft]:
        """One node (some of its runs): those runs and every earlier run are shown."""
        judged = {item.run.seq for item in runs}
        until = max(judged)
        session = [
            (job.run_id_of[run.seq], run)
            for run in job.ordered
            if run.seq < until or run.seq in judged
        ]
        part = NodeBlock(block.spec, block.checks, runs)
        system, user = build_judge_prompt(job.context, [part], session, self._max_chars, job.given)
        async with self._calls:
            with trace_subject(f"{subject} node judge"):
                draft = await generate_structured(
                    self._llm,
                    system,
                    user,
                    NodeJudgeDraft,
                    max_retries=self._settings.llm.max_validation_retries,
                    post_validate=lambda d: judge_problems(
                        d.runs, runs, block.checks, job.registry
                    ),
                    cumulative_feedback=True,
                )
        return {r.run_id: r for r in draft.runs}

    def _context(
        self,
        case: NodeCase,
        trace: NodeTrace,
        contract: QuestionContract,
        schema: list[dict[str, Any]],
    ) -> JudgeContext:
        """Blind to the answer evaluation (no verdict, no findings: D271)."""
        pack = question_pack(case.question, case.pack)
        cheat_sheet = "-"
        if pack is not None and pack.tables:
            cheat_sheet = fit_tables(
                [
                    {
                        "name": t.name,
                        "rules": t.rules,
                        "why": t.why,
                        "columns": [c.name for c in t.columns],
                    }
                    for t in pack.tables
                ],
                self._max_chars,
            )
        if pack is not None and pack.joins:
            cheat_sheet += " joins: " + "; ".join(
                f"{j.from_} -> {j.to} ({'verified' if j.verified else 'not verified'})"
                for j in pack.joins
            )
        if pack is not None and pack.rules:
            cheat_sheet += " rules: " + "; ".join(f"{r.id}: {r.rule}" for r in pack.rules)
        items = contract.items
        criteria = items[GroundingSource.SUCCESS_CRITERIA]
        plan = items[GroundingSource.PLAN_DELIVERABLES] + items[GroundingSource.PLAN_FILTERS]
        return JudgeContext(
            current_date=trace.current_date or "not given in the trace",
            question=case.question.utterance,
            turns="; ".join(f"TURN[{t.turn}] {t.kind}: {t.text}" for t in trace.turns) or "-",
            scenario=case.scenario.title,
            capability=case.scenario.capability.value,
            ambiguity=case.question.question_characteristics.ambiguity_level.value,
            criteria="; ".join(f"{c.id}: {c.text}" for c in criteria)
            or "; ".join(case.scenario.success_criteria),
            plan="; ".join(f"{i.id}: {i.text}" for i in plan) or "-",
            tables=cheat_sheet,
            schema=fit_tables(schema, self._max_chars * 3) if schema else "",
        )

    # --- figures ----------------------------------------------------------------------------

    def _kpis(self, questions: Sequence[QuestionNodeEvaluation]) -> list[NodeKpi]:
        traced = [q for q in questions if q.trace_status is TraceStatus.OK]
        first = Counter(q.first_failing_node for q in traced if q.first_failing_node)
        roots = Counter(q.root_cause_node for q in traced if q.root_cause_node)
        out = []
        for spec in self._catalog.nodes:
            runs = [r for q in traced for r in q.runs if r.node == spec.id]
            scored = [r for r in runs if r.status is NodeRunStatus.SCORED and r.score is not None]
            passed = sum(1 for r in scored if r.score == 1)
            out.append(
                NodeKpi(
                    node=spec.id,
                    name=spec.name,
                    runs_scored=len(scored),
                    passed=passed,
                    failed_own=sum(1 for r in scored if own_failure(r)),
                    inherited=sum(1 for r in scored if r.inherited),
                    inconclusive=sum(1 for r in runs if r.status is NodeRunStatus.INCONCLUSIVE),
                    questions_not_run=sum(1 for q in traced if spec.id in q.not_run),
                    first_failure=first.get(spec.id, 0),
                    root_causes=roots.get(spec.id, 0),
                    pass_rate=round(passed / len(scored), 4) if scored else None,
                    mean_score=(
                        round(sum(r.score or 0.0 for r in scored) / len(scored), 4)
                        if scored
                        else None
                    ),
                    requirements=_requirement_stats(spec, runs),
                )
            )
        return out

    @staticmethod
    def _agreement(questions: Sequence[QuestionNodeEvaluation]) -> dict[str, dict[str, int]]:
        out: dict[str, Counter[str]] = {}
        for question in questions:
            for run in question.runs:
                for check in run.checks:
                    if check.check == "verdict_agreement" and check.source is CheckSource.CODE:
                        label = check.detail.split(":", 1)[0]
                        out.setdefault(run.node, Counter())[label] += 1
        return {node: dict(counts) for node, counts in out.items()}


@dataclass(frozen=True)
class _JudgeJob:
    """What every Node Judge call of one question shares."""

    question_id: str
    context: JudgeContext
    ordered: Sequence[NodeRun]
    run_id_of: Mapping[int, str]
    registry: EvidenceRegistry
    # run id -> (the date it was given as today, where) when it differs from the trace's (D278)
    given: Mapping[str, tuple[str, str]]


# --- scoring (code) ---------------------------------------------------------------------------


def _score_runs(
    per_node: Mapping[str, Sequence[JudgedRun]],
    contract: QuestionContract,
    decisions: Mapping[str, RunDecisionsDraft],
    registry: EvidenceRegistry,
) -> list[NodeRunResult]:
    """Every evaluated run's checks and score in execution order, so an inherited failure can be
    confirmed against the earlier runs' results."""
    items = sorted((item for runs in per_node.values() for item in runs), key=lambda i: i.run.seq)
    evaluated = {item.run_id for item in items}
    failed_runs: set[str] = set()  # evaluated run ids with at least one failed check
    failed_items: dict[str, str] = {}  # grounded item id -> earliest run id where it failed
    results: list[NodeRunResult] = []
    for item in items:
        draft = decisions.get(item.run_id)
        checks = [
            _inheritance(c, evaluated, failed_runs, failed_items, registry)
            for c in _requirement_checks(item, contract.checks[item.spec.id], draft, registry)
        ]
        results.append(_score(item, checks, draft))
        if failed([*item.code_checks, *checks]):
            failed_runs.add(item.run_id)
        for check in checks:
            if check.outcome is CheckOutcome.FAILED and check.grounded_on:
                failed_items.setdefault(check.grounded_on, item.run_id)
    return results


def _requirement_checks(
    item: JudgedRun,
    assigned: Sequence[AssignedCheck],
    draft: RunDecisionsDraft | None,
    registry: EvidenceRegistry,
) -> list[NodeCheck]:
    """One check per assigned requirement, decided or (judge failed) unresolved: none is
    silently dropped."""
    by_id = {d.requirement: d for d in draft.decisions} if draft is not None else {}
    out: list[NodeCheck] = []
    for check in assigned:
        decision = by_id.get(check.id)
        common: dict[str, Any] = {
            "check": check.id,
            "source": CheckSource.LLM,
            "requirement": check.check,
            "severity": check.severity,
            "grounded_on": check.grounded_on,
        }
        if decision is None:
            out.append(NodeCheck(**common, outcome=CheckOutcome.UNRESOLVED, detail=NOT_DECIDED))
            continue
        out.append(
            NodeCheck(
                **common,
                outcome=CheckOutcome(decision.status),
                detail=decision.reason,
                evidence="\n".join(registry.show(e) for e in decision.evidence) or None,
                evidence_ids=list(decision.evidence),
                inherited_from=decision.inherited_from,
            )
        )
    return out


def _inheritance(
    check: NodeCheck,
    evaluated: set[str],
    failed_runs: set[str],
    failed_items: Mapping[str, str],
    registry: EvidenceRegistry,
) -> NodeCheck:
    """A failed check is inherited when (a) the same question item (e.g. FILTER-1) already failed
    at an earlier run, or (b) the judge names an earlier run that code confirms failed, or that
    is not evaluated (cannot be confirmed: said). An unconfirmed claim is dropped and said."""
    if check.outcome is not CheckOutcome.FAILED:
        return check.model_copy(update={"inherited_from": None})
    if check.grounded_on and check.grounded_on in failed_items:
        upstream = failed_items[check.grounded_on]
        return check.model_copy(
            update={
                "inherited_from": upstream,
                "detail": f"{check.detail} [inherited: {check.grounded_on} already failed at "
                f"{upstream}]",
            }
        )
    claimed = check.inherited_from
    if claimed is None:
        return check
    upstream_run = registry.runs.get(claimed)
    if upstream_run is None:
        return check.model_copy(update={"inherited_from": None})
    if claimed in failed_runs:
        note = f"inherited from {claimed} ({upstream_run.key})"
    elif claimed in evaluated:
        return check.model_copy(
            update={
                "inherited_from": None,
                "detail": f"{check.detail} [inherited claim not accepted: {claimed} "
                f"({upstream_run.key}) has no failed check]",
            }
        )
    else:
        note = f"inherited from {claimed} ({upstream_run.key}), a node that is not evaluated"
    return check.model_copy(update={"detail": f"{check.detail} [{note}]"})


def _score(
    item: JudgedRun, checks: Sequence[NodeCheck], draft: RunDecisionsDraft | None
) -> NodeRunResult:
    """Code's score from the checks (D274): a failed hard code check or blocking requirement
    scores 0, a failed minor requirement 0.5, else 1; a failed answer metric caps it; with
    nothing decided at all the run is inconclusive. Inherited = every failed requirement is
    inherited and no code check failed."""
    code = list(item.code_checks)
    code_failed = failed(code)
    hard = [c for c in code_failed if c.score_cap is None]
    caps = [c for c in code_failed if c.score_cap is not None]
    outcomes = Counter(c.outcome for c in checks)
    blocking = [
        c for c in checks if c.outcome is CheckOutcome.FAILED and c.severity is Severity.BLOCKING
    ]
    minor = [c for c in checks if c.outcome is CheckOutcome.FAILED and c.severity is Severity.MINOR]
    coverage = NodeCoverage(
        assigned=len(checks),
        passed=outcomes[CheckOutcome.PASSED],
        failed=outcomes[CheckOutcome.FAILED],
        not_applicable=outcomes[CheckOutcome.NOT_APPLICABLE],
        unresolved=outcomes[CheckOutcome.UNRESOLVED],
    )
    base: dict[str, Any] = {
        "node": item.spec.id,
        "run": item.run.run,
        "seq": item.run.seq,
        "turn": item.run.turn,
        "run_id": item.run_id,
        "checks": [*code, *checks],
        "coverage": coverage,
        "observations": list(draft.observations) if draft is not None else [],
    }
    decided_code = [c for c in code if c.outcome in (CheckOutcome.PASSED, CheckOutcome.FAILED)]
    if not decided_code and not (coverage.passed or coverage.failed):
        why = "no check could be decided: " + NOT_DECIDED if checks else "no check applied"
        return NodeRunResult(**base, status=NodeRunStatus.INCONCLUSIVE, reason=why)
    score = 0.0 if hard or blocking else 0.5 if minor else 1.0
    if caps:
        score = min(score, *(c.score_cap or 0.0 for c in caps))
    reasons = [f"code check {c.check} failed: {c.detail}" for c in hard]
    reasons += [f"{c.check} failed (blocking): {c.detail}" for c in blocking]
    reasons += [f"{c.check} failed (minor): {c.detail}" for c in minor]
    reasons += [f"capped by {c.check}: {c.detail}" for c in caps]
    summary = f"{coverage.passed}/{coverage.assigned} requirements passed"
    if coverage.unresolved:
        summary += f", {coverage.unresolved} unresolved"
    if coverage.not_applicable:
        summary += f", {coverage.not_applicable} not applicable"
    if decided_code:
        passed_code = len(decided_code) - len(code_failed)
        summary += f"; {passed_code}/{len(decided_code)} code checks passed"
    judged_failures = [*blocking, *minor]
    inherited = (
        score < 1
        and not hard
        and not caps
        and bool(judged_failures)
        and all(c.inherited_from for c in judged_failures)
    )
    return NodeRunResult(
        **base,
        status=NodeRunStatus.SCORED,
        score=score,
        inherited=inherited,
        reason=f"Score {score:g}: " + "; ".join([*reasons, summary]),
    )


def _requirement_stats(spec: NodeSpec, runs: Sequence[NodeRunResult]) -> list[RequirementStat]:
    texts = {r.id: (r.check, r.severity) for r in spec.requirements}
    texts.update({g.id: (g.check, g.severity) for g in spec.grounded})
    counts: dict[str, Counter[CheckOutcome]] = {key: Counter() for key in texts}
    for run in runs:
        for check in run.checks:
            if check.source is not CheckSource.LLM:
                continue
            key = check.check.split(":", 1)[0]
            if key in counts:
                counts[key][check.outcome] += 1
    return [
        RequirementStat(
            requirement=key,
            check=texts[key][0],
            severity=texts[key][1],
            passed=c[CheckOutcome.PASSED],
            failed=c[CheckOutcome.FAILED],
            not_applicable=c[CheckOutcome.NOT_APPLICABLE],
            unresolved=c[CheckOutcome.UNRESOLVED],
        )
        for key, c in counts.items()
        if sum(c.values())
    ]


def node_information_hash(catalog: NodeCatalog) -> str:
    """Identifies the node information a run was judged with (shown on the report and in
    run.log), so an edited file that was not saved to the run is noticed (D271)."""
    return hashlib.sha256(catalog.model_dump_json().encode("utf-8")).hexdigest()[:12]


def _record(result: QuestionNodeEvaluation) -> None:
    """One NODE EVALUATION TRACE block per question in run.log: per run its id, score and code's
    reason, coverage, and every check with its evidence; then the attribution. A question
    without a trace shows only why: nothing was judged."""
    session = f"session {result.session_id or '-'}"
    if result.trace_status is not TraceStatus.OK:
        record_node_trace(
            "NODE EVALUATION TRACE",
            result.question_id,
            f"NO NODE TRACE - not judged, excluded from node figures · {session}",
            [("REASON", result.trace_note or "unknown")],
        )
        return
    outcome = {True: "failed", False: "passed", None: "not decided"}[result.answer_failed]
    if result.root_cause_node:
        detail = f"root cause: {result.root_cause_node}"
    else:
        detail = result.attribution_note or "no root cause"
    record_node_trace(
        "NODE EVALUATION TRACE",
        result.question_id,
        f"answer {outcome} · {detail} · {session}",
        [
            (
                "NODE RUNS",
                [
                    {
                        "run": f"{r.run_id} = {r.node}#{r.run}",
                        "step": r.seq,
                        "turn": r.turn,
                        "score": r.score if r.score is not None else r.status.value,
                        "inherited": r.inherited,
                        "reason": r.reason,
                        "coverage": r.coverage.model_dump() if r.coverage else None,
                        "checks": [_check_line(c) for c in r.checks],
                        "observations": r.observations or None,
                    }
                    for r in result.runs
                ],
            ),
            ("MINOR DEFECTS", result.minor_defects or None),
            ("REVIEW FLAGS", result.review_flags or None),
            ("NOT RUN (evaluated nodes absent from the trace)", result.not_run or None),
            ("OTHER TRACE NODES (context, not scored)", result.other_nodes or None),
            ("NODE JUDGE", result.judge_note or "ok"),
        ],
    )


def _check_line(check: NodeCheck) -> str:
    severity = f" ({check.severity.value})" if check.severity else ""
    line = f"[{check.source.value}] {check.check}{severity}: {check.outcome.value} - {check.detail}"
    if check.evidence:
        line += " | evidence: " + check.evidence.replace("\n", " ; ")
    if check.score_cap is not None:
        line += f" (score cap {check.score_cap:g})"
    return line


def _schema_summary(trace: NodeTrace) -> list[dict[str, Any]]:
    """The retrieved schemas without column descriptions (names, rules, formulas); a table
    retrieved again in a later attempt is listed once (latest attempt, every attempt named).
    The order is fixed: SCHEMA[i] evidence ids index this list."""
    out: dict[str, dict[str, Any]] = {}
    for schema in trace.retrieved_schemas:
        for table in schema.get("tables", []) or []:
            if not isinstance(table, dict):
                continue
            name = str(table.get("name"))
            attempts = out.get(name, {}).get("attempts", [])
            out[name] = {
                "name": name,
                "attempts": [
                    *(attempts if isinstance(attempts, list) else []),
                    schema.get("schema_attempt"),
                ],
                "rules": table.get("rules", []),
                "calculated_fields": table.get("calculated_fields", []),
                "columns": [
                    c.get("name") if isinstance(c, dict) else c
                    for c in table.get("columns", []) or []
                ],
            }
    return list(out.values())


def _supported(scenario: Scenario) -> bool | None:
    if scenario.capability is CapabilityClassification.UNKNOWN:
        return None
    return scenario.capability is CapabilityClassification.SUPPORTED
