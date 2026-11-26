"""Node-level evaluation (D266): how well each internal node of the product did its job.

Per question (after the answer evaluation, never changing it):

1. fetch the session's node trace from the product's API (``NodeTraceClient``);
2. code checks of every node run of an evaluated node (``checks.py``): allowed values, known
   facts, catalog existence, cheat-sheet coverage, the answer evaluation's metrics for the run
   that produced the final artifact, verdict agreement of an LLM-as-judge node;
3. ONE Node Judge call for the node runs that have a rubric (bounded retry; evidence must be an
   exact quote; a node wrong only because of its input is marked inherited);
4. per run: a failed code check scores 0, else the Node Judge's score; no rubric and no failed
   code check scores 1. The first failing node is the earliest run that failed on its own.

A missing trace or a failed Node Judge call is recorded per question, never raised.
"""

from __future__ import annotations

import asyncio
import json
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
from synthetic_user.core.trace import trace_subject
from synthetic_user.guidance.structurer import compact
from synthetic_user.llm.base import LLMClient
from synthetic_user.llm.structured import generate_structured
from synthetic_user.models.base import NonEmptyStr, StrictModel
from synthetic_user.models.evaluation import EvaluationResult
from synthetic_user.models.execution import AnsweredResponse, ExecutionRecord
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
from synthetic_user.models.reference import Reference, ReferencePack
from synthetic_user.models.scenario import CapabilityClassification, Scenario
from synthetic_user.nodes.node_eval.checks import CheckContext, code_checks, failed
from synthetic_user.nodes.node_eval.judge_prompt import (
    PROMPTS,
    JudgeContext,
    JudgedRun,
    bounded_json,
    build_node_judge_prompt,
)
from synthetic_user.references.catalog_index import CatalogIndex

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
    evidence: str | None = None


class RunDraft(StrictModel):
    node: NonEmptyStr
    run: int
    score: float
    inherited: bool = False
    reason: NonEmptyStr
    checks: list[CheckDraft] = Field(default_factory=list)


class NodeJudgeDraft(StrictModel):
    node_runs: list[RunDraft] = Field(min_length=1)


def final_artifact(execution: ExecutionRecord, trace: NodeTrace | None) -> str | None:
    """The final SQL / artifact the product returned (our record first, then the trace)."""
    response = execution.response
    if isinstance(response, AnsweredResponse):
        for artifact in response.artifacts:
            content = artifact.content
            if artifact.kind.casefold() == "sql" and isinstance(content, str) and content.strip():
                return content
    final = trace.final.response if trace is not None else None
    if trace is not None and trace.final.response_type == "sql" and isinstance(final, str):
        return final if final.strip() else None
    return None


def judge_problems(draft: NodeJudgeDraft, runs: Sequence[JudgedRun], question: str) -> list[str]:
    wanted = {item.run.key: item.run for item in runs}
    seen: set[str] = set()
    problems: list[str] = []
    for judged in draft.node_runs:
        key = f"{judged.node}#{judged.run}"
        if key not in wanted:
            problems.append(PROMPTS.text("unknown_run", run_key=key))
            continue
        if key in seen:
            problems.append(PROMPTS.text("duplicate_run", run_key=key))
        seen.add(key)
        if judged.score not in _SCORES:
            problems.append(PROMPTS.text("bad_score", run_key=key))
        fails = [c for c in judged.checks if c.outcome == "failed"]
        if judged.score < 1 and not fails:
            problems.append(PROMPTS.text("score_without_failure", run_key=key))
        if judged.score >= 1 and fails:
            problems.append(PROMPTS.text("failure_with_full_score", run_key=key))
        run = wanted[key]
        source = compact(
            json.dumps(run.input, ensure_ascii=False, default=str)
            + json.dumps(run.output, ensure_ascii=False, default=str)
            + question
        )
        for check in fails:
            if not check.evidence or not check.evidence.strip():
                problems.append(PROMPTS.text("missing_evidence", run_key=key, check=check.check))
            elif compact(check.evidence) not in source:
                problems.append(PROMPTS.text("evidence_not_found", run_key=key, check=check.check))
    for key in wanted:
        if key not in seen:
            problems.append(PROMPTS.text("missing_run", run_key=key))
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
        reference: Reference | None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._log = logger
        self._catalog = catalog
        self._client = client
        self._index = CatalogIndex.for_reference(
            reference, namespaces=settings.evaluation.catalog_namespaces
        )
        self._now = now or (lambda: datetime.now(UTC))
        node_settings = settings.evaluation.node_evaluation
        self._api = asyncio.Semaphore(node_settings.max_concurrency)
        self._calls = asyncio.Semaphore(settings.llm.max_concurrency)
        self._max_chars = node_settings.max_node_chars

    async def evaluate(self, cases: Sequence[NodeCase]) -> NodeEvaluationReport:
        questions = list(await asyncio.gather(*(self._question(case) for case in cases)))
        return NodeEvaluationReport(
            created_at=self._now(),
            product=self._catalog.product,
            nodes=self._kpis(questions),
            questions=questions,
            verdict_agreement=self._agreement(questions),
        )

    async def fetch_trace(self, session_id: str) -> NodeTrace:
        async with self._api:
            return await self._client.node_trace(session_id)

    async def _question(self, case: NodeCase) -> QuestionNodeEvaluation:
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
        try:
            trace = await self.fetch_trace(execution.session_id)
        except NodeTraceError as exc:
            self._log.warning("%s: node trace unavailable: %s", case.question.question_id, exc)
            return QuestionNodeEvaluation(
                **base, trace_status=TraceStatus.UNAVAILABLE, trace_note=str(exc)
            )
        ctx = CheckContext(
            trace=trace,
            supported=_supported(case.scenario),
            catalog=self._index,
            pack=case.pack,
            evaluation=case.evaluation,
            final_artifact=final_artifact(execution, trace),
        )
        judged: list[JudgedRun] = []
        others: list[NodeRun] = []
        for run in sorted(trace.node_runs, key=lambda r: r.seq):
            spec = self._catalog.node(run.node)
            if spec is None:
                others.append(run)
                continue
            judged.append(JudgedRun(spec, run, code_checks(spec, run, ctx)))
        drafts, judge_note = await self._judge(case, trace, ctx, judged, others)
        runs = [self._result(item, drafts.get(item.run.key), judge_note) for item in judged]
        present = {run.node for run in trace.node_runs}
        first = next((r.node for r in runs if _own_failure(r)), None)
        return QuestionNodeEvaluation(
            **base,
            trace_status=TraceStatus.OK,
            runs=runs,
            not_run=[n.id for n in self._catalog.nodes if n.id not in present],
            first_failing_node=first,
            judge_note=judge_note,
        )

    async def _judge(
        self,
        case: NodeCase,
        trace: NodeTrace,
        ctx: CheckContext,
        judged: Sequence[JudgedRun],
        others: Sequence[NodeRun],
    ) -> tuple[dict[str, RunDraft], str | None]:
        to_judge = [item for item in judged if item.spec.rubric]
        if not to_judge:
            return {}, None
        context = self._context(case, trace, ctx)
        system, user = build_node_judge_prompt(context, to_judge, others, self._max_chars)
        try:
            async with self._calls:
                with trace_subject(f"{case.question.question_id} node judge"):
                    draft = await generate_structured(
                        self._llm,
                        system,
                        user,
                        NodeJudgeDraft,
                        max_retries=self._settings.llm.max_validation_retries,
                        post_validate=lambda d: judge_problems(d, to_judge, context.question),
                        cumulative_feedback=True,
                    )
        except (LLMOutputValidationError, LLMProviderError) as exc:
            self._log.warning("%s: Node Judge failed: %s", case.question.question_id, exc)
            return {}, f"Node Judge failed: {exc}"
        return {f"{d.node}#{d.run}": d for d in draft.node_runs}, None

    def _context(self, case: NodeCase, trace: NodeTrace, ctx: CheckContext) -> JudgeContext:
        evaluation = case.evaluation
        verdict = (
            f"{evaluation.verdict.value}: {evaluation.verdict_reason or ''}".strip()
            if evaluation is not None and evaluation.verdict is not None
            else "not judged"
        )
        return JudgeContext(
            question=case.question.utterance,
            turns="; ".join(f"{t.turn} {t.kind}: {t.text}" for t in trace.turns) or "-",
            scenario=case.scenario.title,
            capability=case.scenario.capability.value,
            ambiguity=case.question.question_characteristics.ambiguity_level.value,
            criteria="; ".join(case.scenario.success_criteria),
            tables=", ".join(t.name for t in case.pack.tables) if case.pack else "-",
            schema=bounded_json(_schema_summary(trace), self._max_chars * 2),
            response_type=trace.final.response_type or "unknown",
            final=bounded_json(ctx.final_artifact or trace.final.response, self._max_chars),
            verdict=verdict,
        )

    @staticmethod
    def _result(item: JudgedRun, draft: RunDraft | None, judge_note: str | None) -> NodeRunResult:
        checks = list(item.code_checks)
        if draft is not None:
            checks.extend(
                NodeCheck(
                    check=c.check,
                    source=CheckSource.LLM,
                    outcome=CheckOutcome(c.outcome),
                    detail=draft.reason,
                    evidence=c.evidence,
                )
                for c in draft.checks
            )
        code_failures = failed(item.code_checks)
        base: dict[str, Any] = {
            "node": item.spec.id,
            "run": item.run.run,
            "seq": item.run.seq,
            "turn": item.run.turn,
        }
        if code_failures:
            reason = "; ".join(c.detail for c in code_failures)
            if draft is not None and draft.score < 1:
                reason = f"{reason}; {draft.reason}"
            return NodeRunResult(
                **base,
                status=NodeRunStatus.SCORED,
                score=0.0,
                inherited=draft.inherited if draft is not None else False,
                reason=reason,
                checks=checks,
            )
        if draft is not None:
            return NodeRunResult(
                **base,
                status=NodeRunStatus.SCORED,
                score=draft.score,
                inherited=draft.inherited and draft.score < 1,
                reason=draft.reason,
                checks=checks,
            )
        if item.spec.rubric:
            return NodeRunResult(
                **base,
                status=NodeRunStatus.INCONCLUSIVE,
                reason=judge_note or "not judged",
                checks=checks,
            )
        return NodeRunResult(
            **base,
            status=NodeRunStatus.SCORED,
            score=1.0,
            reason="every code check passed" if checks else "no check applied",
            checks=checks,
        )

    def _kpis(self, questions: Sequence[QuestionNodeEvaluation]) -> list[NodeKpi]:
        traced = [q for q in questions if q.trace_status is TraceStatus.OK]
        first = Counter(q.first_failing_node for q in traced if q.first_failing_node)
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
                    failed_own=sum(1 for r in scored if _own_failure(r)),
                    inherited=sum(1 for r in scored if r.inherited),
                    inconclusive=sum(1 for r in runs if r.status is NodeRunStatus.INCONCLUSIVE),
                    questions_not_run=sum(1 for q in traced if spec.id in q.not_run),
                    first_failure=first.get(spec.id, 0),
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


def _schema_summary(trace: NodeTrace) -> list[dict[str, object]]:
    """The retrieved schemas without column descriptions (names, types, rules, formulas)."""
    out: list[dict[str, object]] = []
    for schema in trace.retrieved_schemas:
        for table in schema.get("tables", []) or []:
            if not isinstance(table, dict):
                continue
            out.append(
                {
                    "attempt": schema.get("schema_attempt"),
                    "name": table.get("name"),
                    "columns": [
                        c.get("name") for c in table.get("columns", []) if isinstance(c, dict)
                    ],
                    "rules": table.get("rules", []),
                    "calculated_fields": table.get("calculated_fields", []),
                }
            )
    return out


def _own_failure(run: NodeRunResult) -> bool:
    return (
        run.status is NodeRunStatus.SCORED
        and run.score is not None
        and run.score < 1
        and not run.inherited
    )


def _supported(scenario: Scenario) -> bool | None:
    if scenario.capability is CapabilityClassification.UNKNOWN:
        return None
    return scenario.capability is CapabilityClassification.SUPPORTED
