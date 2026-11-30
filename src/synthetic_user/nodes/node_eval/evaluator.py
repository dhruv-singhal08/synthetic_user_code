"""Node-level evaluation (D266): how well each internal node of the product did its job.

Per question (after the answer evaluation, never changing it):

1. fetch the sessions' node traces from the product's API (``NodeTraceClient``), in batches
   of the contract's ``batch.max_sessions`` (D273), at most ``max_concurrency`` calls at once;
2. code checks of every node run of an evaluated node (``checks.py``): allowed values, known
   facts, catalog existence, cheat-sheet coverage, the answer evaluation's metrics for the run
   that produced the final artifact, verdict agreement of an LLM-as-judge node;
3. ONE Node Judge call for the node runs that have a rubric, blind to the answer evaluation: it
   compares names, rules and values itself (no text matching in code, D272) and quotes its
   evidence; it answers per run id (R1, R2, ...: exact lookup); bounded retry only for a
   malformed reply; a node wrong only because of its input is inherited;
4. per run: a failed code check scores 0 (or caps the score), else the Node Judge's score; no
   rubric and no failed code check scores 1;
5. attribution against the answer outcome, in code (``attribution.py``, D271): root cause node,
   minor defects, review flags.

A missing trace or a failed Node Judge call is recorded per question, never raised; a question
without a trace is excluded from every node figure.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from synthetic_user.adapters.node_trace import NodeTraceClient, NodeTraceError
from synthetic_user.core.config import AppConfig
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
    NodeCatalog,
    NodeCheck,
    NodeEvaluationReport,
    NodeKpi,
    NodeRun,
    NodeRunResult,
    NodeRunStatus,
    NodeTrace,
    QuestionNodeEvaluation,
    TraceStatus,
)
from synthetic_user.models.question import QuestionCase
from synthetic_user.models.reference import ReferencePack
from synthetic_user.models.scenario import CapabilityClassification, Scenario
from synthetic_user.nodes.node_eval.attribution import answer_failed, attribute, own_failure
from synthetic_user.nodes.node_eval.checks import CheckContext, code_checks, failed
from synthetic_user.nodes.node_eval.judge_prompt import (
    PROMPTS,
    JudgeContext,
    JudgedRun,
    bounded_json,
    build_node_judge_prompt,
    fit_tables,
)

Logger = logging.Logger | logging.LoggerAdapter[logging.Logger]
_SCORES = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class NodeCase:
    question: QuestionCase
    scenario: Scenario
    pack: ReferencePack | None
    execution: ExecutionRecord
    evaluation: EvaluationResult | None


class CheckDraft(StrictModel):
    check: NonEmptyStr
    outcome: Literal["passed", "failed"]
    why: str | None = None
    evidence: str | None = None


class RunDraft(StrictModel):
    run_id: NonEmptyStr
    score: float
    inherited: bool = False
    reason: NonEmptyStr
    checks: list[CheckDraft] = Field(default_factory=list)


class NodeJudgeDraft(StrictModel):
    node_runs: list[RunDraft] = Field(min_length=1)


def judge_problems(draft: NodeJudgeDraft, runs: Sequence[JudgedRun]) -> list[str]:
    """Shape of the reply only: every listed run_id judged once, valid scores, failed checks with
    a quote. Whether a quote or a name is right is the judge's call, not compared in code."""
    by_id = {item.run_id: item for item in runs}
    listed = ", ".join(by_id)
    seen: set[str] = set()
    problems: list[str] = []
    for judged in draft.node_runs:
        run_id = judged.run_id
        if run_id not in by_id:
            problems.append(PROMPTS.text("unknown_run", run_id=run_id, listed=listed))
            continue
        if run_id in seen:
            problems.append(PROMPTS.text("duplicate_run", run_id=run_id))
        seen.add(run_id)
        if judged.score not in _SCORES:
            problems.append(PROMPTS.text("bad_score", run_id=run_id))
        fails = [c for c in judged.checks if c.outcome == "failed"]
        if judged.score < 1 and not fails:
            problems.append(PROMPTS.text("score_without_failure", run_id=run_id))
        if judged.score >= 1 and fails:
            problems.append(PROMPTS.text("failure_with_full_score", run_id=run_id))
        for check in fails:
            if not check.evidence or not check.evidence.strip():
                problems.append(PROMPTS.text("missing_evidence", run_id=run_id, check=check.check))
    for item in runs:
        if item.run_id not in seen:
            problems.append(PROMPTS.text("missing_run", run_id=item.run_id))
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

    async def evaluate(self, cases: Sequence[NodeCase]) -> NodeEvaluationReport:
        digest = node_information_hash(self._catalog)
        self._log.info(
            "Node information %s: product %s, %d node(s): %s",
            digest,
            self._catalog.product,
            len(self._catalog.nodes),
            ", ".join(n.id for n in self._catalog.nodes),
        )
        traces = await self._traces(cases)
        questions = list(await asyncio.gather(*(self._question(case, traces) for case in cases)))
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
        )

    async def _traces(self, cases: Sequence[NodeCase]) -> dict[str, NodeTrace | str]:
        """session id -> trace or why it is unavailable, fetched in batches."""
        ids = list(dict.fromkeys(c.execution.session_id for c in cases if c.execution.session_id))
        size = self._client.batch_size
        chunks = [ids[i : i + size] for i in range(0, len(ids), size)]
        self._log.info(
            "Node traces: %d session(s) in %d call(s) of up to %d", len(ids), len(chunks), size
        )
        out: dict[str, NodeTrace | str] = {}
        for found in await asyncio.gather(*(self._fetch(chunk) for chunk in chunks)):
            out.update(found)
        return out

    async def _fetch(self, session_ids: list[str]) -> dict[str, NodeTrace | str]:
        async with self._api:
            with trace_subject(f"node traces {session_ids[0]}.. ({len(session_ids)})"):
                try:
                    return await self._client.node_traces(session_ids)
                except NodeTraceError as exc:
                    return {session_id: str(exc) for session_id in session_ids}

    async def _question(
        self, case: NodeCase, traces: dict[str, NodeTrace | str]
    ) -> QuestionNodeEvaluation:
        with trace_subject(case.question.question_id):
            result = await self._question_inner(case, traces)
        _record(result)
        return result

    async def _question_inner(
        self, case: NodeCase, traces: dict[str, NodeTrace | str]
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
        ordered = sorted(trace.node_runs, key=lambda r: r.seq)
        matched = [(run, self._catalog.node(run.node)) for run in ordered]
        last = {spec.id: run.seq for run, spec in matched if spec is not None}
        judged: list[JudgedRun] = []
        others: list[NodeRun] = []
        for run, spec in matched:
            if spec is None:
                others.append(run)
                continue
            checks = code_checks(spec, run, ctx, last=last[spec.id] == run.seq)
            judged.append(JudgedRun(f"R{len(judged) + 1}", spec, run, checks))
        drafts, judge_note = await self._judge(case, trace, judged, others)
        runs = [self._result(item, drafts.get(item.run.key), judge_note) for item in judged]
        present = {item.spec.id for item in judged}
        first = next((r.node for r in runs if own_failure(r)), None)
        other_nodes = sorted({run.node for run in others})
        outcome = answer_failed(execution, case.evaluation, case.scenario)
        attribution = attribute(runs, outcome, other_nodes)
        return QuestionNodeEvaluation(
            **base,
            trace_status=TraceStatus.OK,
            runs=runs,
            not_run=[n.id for n in self._catalog.nodes if n.id not in present],
            other_nodes=other_nodes,
            first_failing_node=first,
            judge_note=judge_note,
            answer_failed=outcome,
            root_cause_node=attribution.root_cause_node,
            attribution_note=attribution.note,
            minor_defects=attribution.minor_defects,
            review_flags=attribution.review_flags,
        )

    async def _judge(
        self,
        case: NodeCase,
        trace: NodeTrace,
        judged: Sequence[JudgedRun],
        others: Sequence[NodeRun],
    ) -> tuple[dict[str, RunDraft], str | None]:
        """ONE call for all rubric runs; when its reply stays invalid, one call per run (a bad
        judgement of one node no longer leaves every node of the question undecided)."""
        to_judge = [item for item in judged if item.spec.rubric]
        if not to_judge:
            return {}, None
        context = self._context(case, trace)
        qid = case.question.question_id
        try:
            return await self._judge_call(context, to_judge, others, f"{qid} node judge"), None
        except LLMOutputValidationError as exc:
            self._log.warning("%s: Node Judge reply invalid; judging node by node: %s", qid, exc)
        except LLMProviderError as exc:
            self._log.warning("%s: Node Judge failed: %s", qid, exc)
            return {}, f"Node Judge failed: {exc}"
        drafts: dict[str, RunDraft] = {}
        notes: list[str] = []
        results = await asyncio.gather(
            *(
                self._judge_call(context, [item], others, f"{qid} node judge {item.run.key}")
                for item in to_judge
            ),
            return_exceptions=True,
        )
        for item, result in zip(to_judge, results, strict=True):
            if isinstance(result, LLMOutputValidationError | LLMProviderError):
                notes.append(f"{item.run.key}: {result}")
            elif isinstance(result, BaseException):
                raise result
            else:
                drafts.update(result)
        return drafts, ("Node Judge could not decide " + "; ".join(notes)) if notes else None

    async def _judge_call(
        self,
        context: JudgeContext,
        runs: Sequence[JudgedRun],
        others: Sequence[NodeRun],
        subject: str,
    ) -> dict[str, RunDraft]:
        system, user = build_node_judge_prompt(context, runs, others, self._max_chars)
        async with self._calls:
            with trace_subject(subject):
                draft = await generate_structured(
                    self._llm,
                    system,
                    user,
                    NodeJudgeDraft,
                    max_retries=self._settings.llm.max_validation_retries,
                    post_validate=lambda d: judge_problems(d, runs),
                    cumulative_feedback=True,
                )
        by_id = {item.run_id: item for item in runs}
        return {by_id[d.run_id].run.key: d for d in draft.node_runs if d.run_id in by_id}

    def _context(self, case: NodeCase, trace: NodeTrace) -> JudgeContext:
        """Blind to the answer evaluation (no verdict, no findings: D271). Cheat sheet and schema
        are fitted without cutting a rule."""
        tables: object = (
            [
                {
                    "name": t.name,
                    "rules": t.rules,
                    "why": t.why,
                    "columns": [c.name for c in t.columns],
                }
                for t in case.pack.tables
            ]
            if case.pack is not None
            else []
        )
        cheat_sheet = (
            fit_tables(tables, self._max_chars) if isinstance(tables, list) and tables else "-"
        )
        if case.pack is not None and (case.pack.joins or case.pack.rules):
            cheat_sheet += " joins: " + bounded_json(
                [j.model_dump(mode="json") for j in case.pack.joins], self._max_chars // 2
            )
            cheat_sheet += " rules: " + "; ".join(f"{r.id}: {r.rule}" for r in case.pack.rules)
        return JudgeContext(
            question=case.question.utterance,
            turns="; ".join(f"{t.turn} {t.kind}: {t.text}" for t in trace.turns) or "-",
            scenario=case.scenario.title,
            capability=case.scenario.capability.value,
            ambiguity=case.question.question_characteristics.ambiguity_level.value,
            criteria="; ".join(case.scenario.success_criteria),
            tables=cheat_sheet,
            schema=fit_tables(_schema_summary(trace), self._max_chars * 3),
            response_type=trace.final.response_type or "unknown",
            final=bounded_json(trace.final.response, self._max_chars),
        )

    @staticmethod
    def _result(item: JudgedRun, draft: RunDraft | None, judge_note: str | None) -> NodeRunResult:
        """A failed code check scores 0; a failed capping check (the answer evaluation's metric
        for the final SQL) limits the score; otherwise the Node Judge's score, or 1 when the node
        has no rubric and every code check passed."""
        checks = list(item.code_checks)
        if draft is not None:
            checks.extend(
                NodeCheck(
                    check=c.check,
                    source=CheckSource.LLM,
                    outcome=CheckOutcome(c.outcome),
                    detail=c.why or draft.reason,
                    evidence=c.evidence,
                )
                for c in draft.checks
            )
        failures = failed(item.code_checks)
        hard = [c for c in failures if c.score_cap is None]
        caps = [c.score_cap for c in failures if c.score_cap is not None]
        base: dict[str, Any] = {
            "node": item.spec.id,
            "run": item.run.run,
            "seq": item.run.seq,
            "turn": item.run.turn,
            "checks": checks,
        }
        inherited = draft.inherited if draft is not None else False
        if hard:
            reason = "; ".join(c.detail for c in hard)
            if draft is not None and draft.score < 1:
                reason = f"{reason}; {draft.reason}"
            return NodeRunResult(
                **base, status=NodeRunStatus.SCORED, score=0.0, inherited=inherited, reason=reason
            )
        if draft is None and item.spec.rubric and not caps:
            return NodeRunResult(
                **base,
                status=NodeRunStatus.INCONCLUSIVE,
                reason="not decided: the Node Judge reply was invalid or failed (see run.log)"
                if judge_note
                else "not judged",
            )
        score = draft.score if draft is not None else 1.0
        reasons = [draft.reason] if draft is not None and draft.score < 1 else []
        if caps and min(caps) < score:
            score = min(caps)
            reasons = [c.detail for c in failures if c.score_cap is not None] + reasons
        if not reasons:
            reasons = (
                [draft.reason]
                if draft is not None
                else ["every code check passed" if checks else "no check applied"]
            )
        return NodeRunResult(
            **base,
            status=NodeRunStatus.SCORED,
            score=score,
            inherited=inherited and score < 1,
            reason="; ".join(reasons),
        )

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


def node_information_hash(catalog: NodeCatalog) -> str:
    """Identifies the node information a run was judged with (shown on the report and in
    run.log), so an edited file that was not saved to the run is noticed (D271)."""
    return hashlib.sha256(catalog.model_dump_json().encode("utf-8")).hexdigest()[:12]


def _record(result: QuestionNodeEvaluation) -> None:
    """One NODE EVALUATION TRACE block per question in run.log (scores, reasons, checks with their
    own evidence, attribution). A question without a trace shows only why: nothing was judged."""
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
                        "node": f"{r.node}#{r.run}",
                        "step": r.seq,
                        "turn": r.turn,
                        "score": r.score if r.score is not None else r.status.value,
                        "inherited": r.inherited,
                        "reason": r.reason,
                        "checks": [
                            f"[{c.source.value}] {c.check}: {c.outcome.value} - {c.detail}"
                            + (f" | evidence: {c.evidence}" if c.evidence else "")
                            + (f" (score cap {c.score_cap:g})" if c.score_cap is not None else "")
                            for c in r.checks
                        ],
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


def _schema_summary(trace: NodeTrace) -> list[dict[str, object]]:
    """The retrieved schemas without column descriptions (names, rules, formulas); a table
    retrieved again in a later attempt is listed once (latest attempt, every attempt named)."""
    out: dict[str, dict[str, object]] = {}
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
                "columns": [c.get("name") for c in table.get("columns", []) if isinstance(c, dict)],
            }
    return list(out.values())


def _supported(scenario: Scenario) -> bool | None:
    if scenario.capability is CapabilityClassification.UNKNOWN:
        return None
    return scenario.capability is CapabilityClassification.SUPPORTED
