"""Attribution (D271): which node caused a failed answer, run AFTER the nodes were judged blind.

The Node Judge never sees the answer verdict or findings (they used to leak into its evidence).
Here, in code, the judged runs meet the answer outcome:

- ``answer_failed``: FAIL, error / timeout, or a supported request declined / not answered
  (the same selection as RCA); None when the answer was not decided.
- failed answer: the root cause is the earliest own (not inherited) run that scored 0; with
  none, "unattributed" and the trace nodes that were not evaluated are the candidates.
- every other own failure is a minor defect (non-blocking, or not tied to a failed answer).
- conflicts are flagged for a human, never resolved here: a passed answer with a node that
  scored 0 (outcome-changing) on its own, naming the checks that failed (D277), so the reviewer
  sees at once whether the node judgement or the answer evaluation missed something.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from synthetic_user.models.evaluation import EvaluationResult, Verdict
from synthetic_user.models.execution import ExecutionRecord, ProductOutcome, ResponseClassification
from synthetic_user.models.node_eval import (
    CheckOutcome,
    CheckSource,
    NodeRunResult,
    NodeRunStatus,
    Severity,
)
from synthetic_user.models.scenario import CapabilityClassification, Scenario


def answer_failed(
    execution: ExecutionRecord, evaluation: EvaluationResult | None, scenario: Scenario
) -> bool | None:
    if execution.outcome in (ProductOutcome.ERROR, ProductOutcome.TIMEOUT):
        return True
    if evaluation is not None and evaluation.verdict is Verdict.FAIL:
        return True
    supported = scenario.capability is CapabilityClassification.SUPPORTED
    unanswered = execution.outcome is ProductOutcome.DENIED or (
        evaluation is not None
        and evaluation.response_classification is ResponseClassification.UNABLE_TO_ANSWER
    )
    if supported and unanswered:
        return True
    if evaluation is not None and evaluation.verdict is Verdict.PASS:
        return False
    return None


@dataclass
class Attribution:
    root_cause_node: str | None = None
    note: str | None = None
    minor_defects: list[str] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)


def own_failure(run: NodeRunResult) -> bool:
    return (
        run.status is NodeRunStatus.SCORED
        and run.score is not None
        and run.score < 1
        and not run.inherited
    )


def _label(run: NodeRunResult) -> str:
    return f"{run.node}#{run.run} ({run.score:g})"


def _zero_checks(run: NodeRunResult) -> str:
    """The failed checks that score a run 0: code checks and blocking requirements."""
    ids = [
        c.check
        for c in run.checks
        if c.outcome is CheckOutcome.FAILED
        and (c.source is CheckSource.CODE or c.severity is Severity.BLOCKING)
    ]
    return f" ({', '.join(ids)} failed)" if ids else ""


def attribute(
    runs: Sequence[NodeRunResult], failed: bool | None, other_nodes: Sequence[str]
) -> Attribution:
    """``runs`` in execution order; ``other_nodes``: trace nodes that are not evaluated."""
    own = [r for r in runs if own_failure(r)]
    out = Attribution()
    root = next((r for r in own if r.score == 0), None) if failed else None
    if root is not None:
        out.root_cause_node = root.node
    elif failed:
        candidates = ", ".join(other_nodes) or "none"
        weaker = " (evaluated nodes only had non-blocking defects)" if own else ""
        out.note = f"unattributed{weaker} - candidates (nodes not evaluated): {candidates}"
    out.minor_defects = [_label(r) for r in own if r is not root]
    if failed is False:
        out.review_flags = [
            f"the answer passed but {r.node}#{r.run} scored 0 on its own{_zero_checks(r)}: "
            "review the node judgement, the answer evaluation or the question's ambiguity label"
            for r in own
            if r.score == 0
        ]
    return out
