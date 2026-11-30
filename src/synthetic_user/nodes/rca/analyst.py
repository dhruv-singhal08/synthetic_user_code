"""Root-cause analysis of failed questions (D266), run on demand after evaluation.

A question is analysed when its answer evaluation FAILED, the product errored or timed out, or
a supported request was declined / not answered. Per question: fetch the session's raw log
(``trace_api.raw_url``), condense it (``condense.py``), and make ONE call that returns the
causal chain from the node where the failure began, the owner (product / test question /
evaluator / infrastructure) and the fix. Code checks the chain: known node names, root = first
step, every evidence an exact quote from the log (bounded retry). A failure is recorded per
question, never raised; nothing in the evaluation changes.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from synthetic_user.adapters.node_trace import NodeTraceClient, NodeTraceError
from synthetic_user.core.config import AppConfig
from synthetic_user.core.exceptions import LLMOutputValidationError, LLMProviderError
from synthetic_user.core.trace import record_node_trace, trace_subject
from synthetic_user.guidance.structurer import compact
from synthetic_user.llm.base import LLMClient
from synthetic_user.llm.structured import generate_structured
from synthetic_user.models.base import NonEmptyStr, StrictModel
from synthetic_user.models.evaluation import EvaluationResult, Verdict
from synthetic_user.models.execution import ExecutionRecord, ProductOutcome, ResponseClassification
from synthetic_user.models.node_eval import (
    NodeCatalog,
    QuestionNodeEvaluation,
    RcaFailureType,
    RcaOwner,
    RcaReport,
    RcaResult,
    RcaStep,
)
from synthetic_user.models.question import QuestionCase
from synthetic_user.models.scenario import CapabilityClassification, Scenario
from synthetic_user.nodes.node_eval.judge_prompt import bounded_json
from synthetic_user.nodes.rca.condense import CondensedLog, condense
from synthetic_user.nodes.rca.prompt import PROMPTS, RcaContext, build_rca_prompt

Logger = logging.Logger | logging.LoggerAdapter[logging.Logger]
# Steps that are not product nodes but may hold the cause.
SPECIAL_NODES = ("answer_evaluation", "test_question", "infrastructure")
# Characters of the final response and of each finding quoted in the RCA context.
MAX_CONTEXT_CHARS = 3_000
MAX_FINDINGS = 8


@dataclass(frozen=True)
class RcaCase:
    question: QuestionCase
    scenario: Scenario
    execution: ExecutionRecord
    evaluation: EvaluationResult | None


class StepDraft(StrictModel):
    node: NonEmptyStr
    run: int | None = None
    what_happened: NonEmptyStr
    evidence: NonEmptyStr


class RcaDraft(StrictModel):
    failure_type: RcaFailureType
    root_cause_node: NonEmptyStr
    causal_chain: list[StepDraft] = Field(default_factory=list)
    root_cause: NonEmptyStr
    owner: RcaOwner
    recommended_fix: NonEmptyStr
    confidence: Literal["high", "medium", "low"]


def needs_rca(case: RcaCase) -> bool:
    """Failed, errored / timed out, or a supported request not answered."""
    outcome = case.execution.outcome
    if outcome in (ProductOutcome.ERROR, ProductOutcome.TIMEOUT):
        return True
    evaluation = case.evaluation
    if evaluation is not None and evaluation.verdict is Verdict.FAIL:
        return True
    supported = case.scenario.capability is CapabilityClassification.SUPPORTED
    unanswered = outcome is ProductOutcome.DENIED or (
        evaluation is not None
        and evaluation.response_classification is ResponseClassification.UNABLE_TO_ANSWER
    )
    return supported and unanswered


def rca_problems(draft: RcaDraft, nodes: Sequence[str], source: str) -> list[str]:
    problems: list[str] = []
    if not draft.causal_chain:
        return [PROMPTS.text("empty_chain")]
    known = {n.casefold() for n in (*nodes, *SPECIAL_NODES)}
    for index, step in enumerate(draft.causal_chain, start=1):
        if step.node.casefold() not in known:
            problems.append(PROMPTS.text("unknown_node", index=index, node=step.node))
        if compact(step.evidence) not in source:
            problems.append(PROMPTS.text("evidence_not_found", index=index))
    if draft.root_cause_node.casefold() != draft.causal_chain[0].node.casefold():
        problems.append(PROMPTS.text("root_not_first"))
    return problems


class RootCauseAnalyst:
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
        self._max_log = node_settings.max_raw_log_chars

    async def analyse(
        self,
        cases: Sequence[RcaCase],
        node_results: Mapping[str, QuestionNodeEvaluation] | None = None,
    ) -> RcaReport:
        node_results = node_results or {}
        selected = [case for case in cases if needs_rca(case)]
        results = await asyncio.gather(
            *(self._one(case, node_results.get(case.question.question_id)) for case in selected)
        )
        return RcaReport(created_at=self._now(), product=self._catalog.product, results=results)

    async def _one(self, case: RcaCase, nodes_eval: QuestionNodeEvaluation | None) -> RcaResult:
        with trace_subject(case.question.question_id):
            result = await self._one_inner(case, nodes_eval)
        detail = (
            f"root cause: {result.root_cause_node} ({result.owner.value if result.owner else '-'})"
            if result.status == "analysed"
            else f"not analysed: {result.note}"
        )
        record_node_trace(
            "RCA TRACE",
            result.question_id,
            f"{detail} · session {result.session_id or '-'}",
            [("RESULT", result.model_dump(mode="json", exclude_none=True))],
        )
        return result

    async def _one_inner(
        self, case: RcaCase, nodes_eval: QuestionNodeEvaluation | None
    ) -> RcaResult:
        execution = case.execution
        base: dict[str, Any] = {
            "question_id": case.question.question_id,
            "execution_id": execution.execution_id,
            "session_id": execution.session_id,
        }
        if not execution.session_id:
            return RcaResult(**base, status="failed", note="no session id recorded")
        try:
            async with self._api:
                raw = await self._client.raw_log(execution.session_id)
        except NodeTraceError as exc:
            return RcaResult(**base, status="failed", note=f"raw log unavailable: {exc}")
        log = condense(raw, self._max_log)
        nodes = await self._node_names(execution.session_id)
        context = self._context(case, nodes_eval)
        source = compact(log.text)
        system, user = build_rca_prompt(context, log, nodes)
        try:
            async with self._calls:
                with trace_subject(f"{case.question.question_id} rca"):
                    draft = await generate_structured(
                        self._llm,
                        system,
                        user,
                        RcaDraft,
                        max_retries=self._settings.llm.max_validation_retries,
                        post_validate=lambda d: rca_problems(d, nodes, source),
                        cumulative_feedback=True,
                    )
        except (LLMOutputValidationError, LLMProviderError) as exc:
            self._log.warning("%s: RCA failed: %s", case.question.question_id, exc)
            return RcaResult(
                **base, status="failed", note=f"RCA call failed: {exc}", log_cut=log.cut
            )
        return RcaResult(
            **base,
            status="analysed",
            note=_cut_note(log),
            failure_type=draft.failure_type,
            root_cause_node=draft.root_cause_node,
            causal_chain=[RcaStep(**step.model_dump()) for step in draft.causal_chain],
            root_cause=draft.root_cause,
            owner=draft.owner,
            recommended_fix=draft.recommended_fix,
            confidence=draft.confidence,
            log_cut=log.cut,
        )

    async def _node_names(self, session_id: str) -> list[str]:
        """Every node of the session's node trace (scored or not) plus the catalog's nodes."""
        names = [n.id for n in self._catalog.nodes]
        try:
            async with self._api:
                trace = await self._client.node_trace(session_id)
        except NodeTraceError:
            return names
        return list(dict.fromkeys([*names, *(run.node for run in trace.node_runs)]))

    @staticmethod
    def _context(case: RcaCase, nodes_eval: QuestionNodeEvaluation | None) -> RcaContext:
        execution = case.execution
        evaluation = case.evaluation
        if evaluation is None:
            evaluation_text = "not evaluated"
        else:
            findings = [
                f"- [{f.severity.value}] {f.category}: {f.description} (expected: "
                f"{f.expected_behavior}; observed: {f.observed_behavior})"
                for f in evaluation.findings
                if f.exempted_by is None
            ][:MAX_FINDINGS]
            evaluation_text = "\n".join(
                [
                    f"Verdict: {evaluation.verdict.value if evaluation.verdict else 'none'}"
                    f" - {evaluation.verdict_reason or ''}",
                    *findings,
                ]
            )
        node_text = None
        if nodes_eval is not None and nodes_eval.runs:
            node_text = "\n".join(
                f"- {r.node}#{r.run}: "
                + (f"score {r.score:g}" if r.score is not None else r.status.value)
                + (" (inherited)" if r.inherited else "")
                + f" - {r.reason}"
                for r in nodes_eval.runs
            )
            if nodes_eval.first_failing_node:
                node_text += f"\nFirst failing node: {nodes_eval.first_failing_node}"
        return RcaContext(
            question=case.question.utterance,
            turns="; ".join(f"{t.role.value} {t.kind.value}: {t.message}" for t in execution.turns)
            or "-",
            scenario=case.scenario.title,
            capability=case.scenario.capability.value,
            ambiguity=case.question.question_characteristics.ambiguity_level.value,
            criteria="; ".join(case.scenario.success_criteria),
            outcome=execution.outcome.value,
            response=bounded_json(execution.response.model_dump(mode="json"), MAX_CONTEXT_CHARS),
            evaluation=evaluation_text,
            node_results=node_text,
        )


def _cut_note(log: CondensedLog) -> str | None:
    if not log.cut:
        return None
    return f"the session log was cut to fit ({len(log.text):,} of {log.original_chars:,} chars)"
