"""Attribution (D271): which node caused a failed answer, run AFTER the nodes were judged blind.

The Node Judge never sees the answer verdict or findings (they used to leak into its evidence).
Here, in code, the judged runs meet the answer outcome:

- ``answer_failed``: FAIL, error / timeout, or a supported request declined / not answered
  (the same selection as RCA); None when the answer was not decided.
- failed answer: the root cause is the earliest own (not inherited) run that scored 0; with
  none, "unattributed" and the trace nodes that were not evaluated are the candidates.
- every other own failure is a minor defect (non-blocking, or not tied to a failed answer).
- conflicts are review findings for a human, never resolved here (D278): a passed answer with a
  run that scored 0 on its own is classified from exact facts, in this order -
  1. the run was given another "today" than the trace's: ``trace_current_date_mismatch``;
  2. a checking node (verdict_agreement): ``internal_node_defect_answer_ok`` (a false FAIL);
  3. the node whose last run is the answer (final_answer_metrics): its last run
     ``answer_eval_missed_issue``, an earlier run a later one replaced
     ``internal_node_defect_answer_ok``;
  4. only exact code checks failed: ``product_contract_mismatch``;
  5. otherwise ``node_eval_possible_false_positive`` (recovered later, or a judge error).
  A run capped by an answer metric below 1 is no conflict: the answer evaluation saw an issue
  too. Date-source mismatches and a stale trace date are reported whatever the outcome.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from synthetic_user.models.evaluation import EvaluationResult, Verdict
from synthetic_user.models.execution import ExecutionRecord, ProductOutcome, ResponseClassification
from synthetic_user.models.node_eval import (
    CheckOutcome,
    CheckSource,
    NodeCheck,
    NodeRunResult,
    NodeRunStatus,
    ReviewBasis,
    ReviewCategory,
    ReviewFinding,
    Severity,
)
from synthetic_user.models.scenario import CapabilityClassification, Scenario
from synthetic_user.nodes.node_eval.dates import DateFacts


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
    review_findings: list[ReviewFinding] = field(default_factory=list)

    @property
    def review_flags(self) -> list[str]:
        return [f"{f.category.value}: {f.explanation}" for f in self.review_findings]


@dataclass(frozen=True)
class RunFacts:
    """What code knows about the runs besides their scores (node information and trace)."""

    names: Mapping[str, str] = field(default_factory=dict)  # node id -> name
    judging: frozenset[str] = frozenset()  # verdict_agreement: they check earlier work
    answering: frozenset[str] = frozenset()  # final_answer_metrics: their last run is the answer
    last_seq: Mapping[str, int] = field(default_factory=dict)  # node id -> its last run's seq
    dates: DateFacts | None = None


def own_failure(run: NodeRunResult) -> bool:
    return (
        run.status is NodeRunStatus.SCORED
        and run.score is not None
        and run.score < 1
        and not run.inherited
    )


def _label(run: NodeRunResult) -> str:
    return f"{run.node}#{run.run} ({run.score:g})"


def _zero_checks(run: NodeRunResult) -> list[NodeCheck]:
    """The failed checks that score a run 0: hard code checks and blocking requirements."""
    return [
        c
        for c in run.checks
        if c.outcome is CheckOutcome.FAILED
        and c.score_cap is None
        and (c.source is CheckSource.CODE or c.severity is Severity.BLOCKING)
    ]


def attribute(
    runs: Sequence[NodeRunResult],
    failed: bool | None,
    other_nodes: Sequence[str],
    facts: RunFacts | None = None,
) -> Attribution:
    """``runs`` in execution order; ``other_nodes``: trace nodes that are not evaluated."""
    facts = facts or RunFacts()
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
    dates = facts.dates
    if dates is not None and dates.stale:
        out.review_findings.append(
            ReviewFinding(
                category=ReviewCategory.TRACE_CURRENT_DATE_MISMATCH,
                node="trace",
                basis=ReviewBasis.CODE,
                explanation=dates.stale,
            )
        )
    conflicts = {
        r.seq: r
        for r in own
        if failed is False
        and r.score == 0
        and not any(c.score_cap is not None for c in r.checks if c.outcome is CheckOutcome.FAILED)
    }
    for run in runs:
        given = dates.given.get(run.seq) if dates is not None else None
        if given is not None and dates is not None and dates.trace_date is not None:
            out.review_findings.append(
                _date_finding(
                    run,
                    given.given.isoformat(),
                    given.path,
                    dates.trace_date.isoformat(),
                    conflicts.get(run.seq),
                )
            )
        elif run.seq in conflicts:
            out.review_findings.append(_conflict(run, facts))
    return out


def _date_finding(
    run: NodeRunResult, given: str, path: str, trace_date: str, conflict: NodeRunResult | None
) -> ReviewFinding:
    ids = [c.check for c in _zero_checks(conflict)] if conflict is not None else []
    text = (
        f"{run.node}#{run.run} ({run.run_id}) was given {given} as today ({path}) while the "
        f"trace's current date is {trace_date}: its date windows follow {given}. A product "
        "date-source mismatch, not a node error by itself"
    )
    if ids:
        text += f"; the answer passed and its failed checks ({', '.join(ids)}) may come from it"
    return ReviewFinding(
        category=ReviewCategory.TRACE_CURRENT_DATE_MISMATCH,
        node=f"{run.node}#{run.run}",
        basis=ReviewBasis.CODE,
        explanation=text + ".",
        checks=ids,
    )


def _conflict(run: NodeRunResult, facts: RunFacts) -> ReviewFinding:
    """A passed answer with a run that scored 0 on its own (no date mismatch)."""
    zero = _zero_checks(run)
    ids = [c.check for c in zero]
    listed = ", ".join(ids) or "its checks"
    name = facts.names.get(run.node, run.node)
    node = f"{run.node}#{run.run}"

    def finding(category: ReviewCategory, basis: ReviewBasis, text: str) -> ReviewFinding:
        return ReviewFinding(
            category=category, node=node, basis=basis, explanation=text, checks=ids
        )

    if run.node in facts.judging:
        verdict = next((c for c in zero if c.check == "verdict_agreement"), None)
        if verdict is not None:
            return finding(
                ReviewCategory.INTERNAL_NODE_DEFECT_ANSWER_OK,
                ReviewBasis.CODE,
                f"Final answer passed, but the internal {name} raised a false blocking issue "
                f"(verdict {verdict.evidence}; {listed} failed): a node quality problem, not a "
                "final-answer failure.",
            )
        return finding(
            ReviewCategory.INTERNAL_NODE_DEFECT_ANSWER_OK,
            ReviewBasis.NODE_JUDGE,
            f"Final answer passed, but the internal {name} failed {listed}: a node quality "
            "problem, not a final-answer failure.",
        )
    if run.node in facts.answering:
        if facts.last_seq.get(run.node) == run.seq:
            return finding(
                ReviewCategory.ANSWER_EVAL_MISSED_ISSUE,
                ReviewBasis.NODE_JUDGE,
                f"Final answer passed, but {name}, whose last run produced the answer, failed "
                f"{listed}: the answer evaluation may have missed a real issue; compare its "
                "findings with these checks.",
            )
        return finding(
            ReviewCategory.INTERNAL_NODE_DEFECT_ANSWER_OK,
            ReviewBasis.CODE,
            f"{name} run {run.run} failed {listed}, but a later run of the node replaced its "
            "output and the final answer passed: an internal defect the product recovered from.",
        )
    if zero and all(c.source is CheckSource.CODE for c in zero):
        return finding(
            ReviewCategory.PRODUCT_CONTRACT_MISMATCH,
            ReviewBasis.CODE,
            f"Final answer passed, but {name}'s output breaks exact values of the node "
            f"instructions ({listed}): the product or the node file changed; update one of them.",
        )
    return finding(
        ReviewCategory.NODE_EVAL_POSSIBLE_FALSE_POSITIVE,
        ReviewBasis.NODE_JUDGE,
        f"Final answer passed, but {name} failed {listed}: either a real internal defect later "
        "steps recovered from, or a Node Judge error; check these decisions and their evidence.",
    )
