"""Per-question node columns (D267): the same values in the results table's "Node details"
view and in results.csv downloaded with node details; absent otherwise (the CSV is unchanged).

Per question: ``node_trace`` (ok / unavailable + why), ``first_failing_node`` and, per
evaluated node in the node information's order, ``node_<id>_score`` and ``node_<id>_reason``.
A node that ran several times (e.g. entity validation before and after a clarification) shows
its worst run; the reason is given only when that run scored below 1 or was not decided.
"""

from __future__ import annotations

from collections.abc import Sequence

from synthetic_user.models.node_eval import (
    NodeEvaluationReport,
    NodeRunResult,
    NodeRunStatus,
    QuestionNodeEvaluation,
    TraceStatus,
)

NOT_RUN = "not run"
INHERITED_NOTE = " [inherited: its input was already wrong]"


def node_columns(report: NodeEvaluationReport) -> list[tuple[str, str]]:
    """(key, label) of every node column, in display order."""
    columns = [("node_trace", "Node trace"), ("first_failing_node", "First failing node")]
    for node in report.nodes:
        columns.append((f"node_{node.node}_score", f"{node.name} score"))
        columns.append((f"node_{node.node}_reason", f"{node.name} reason"))
    return columns


def node_rows(report: NodeEvaluationReport) -> dict[str, dict[str, str]]:
    """question_id -> node column values (strings, CSV-ready)."""
    return {q.question_id: _row(q, [n.node for n in report.nodes]) for q in report.questions}


def _row(question: QuestionNodeEvaluation, nodes: Sequence[str]) -> dict[str, str]:
    row: dict[str, str] = {}
    if question.trace_status is not TraceStatus.OK:
        row["node_trace"] = f"unavailable: {question.trace_note or 'no trace'}"
        return row
    row["node_trace"] = "ok"
    row["first_failing_node"] = question.first_failing_node or ""
    for node in nodes:
        runs = [r for r in question.runs if r.node == node]
        if not runs:
            row[f"node_{node}_score"] = NOT_RUN if node in question.not_run else ""
            continue
        worst = min(runs, key=_rank)
        score = "inconclusive" if worst.score is None else f"{worst.score:g}"
        row[f"node_{node}_score"] = score + (f" ({len(runs)} runs)" if len(runs) > 1 else "")
        if worst.status is NodeRunStatus.INCONCLUSIVE or (worst.score or 0) < 1:
            row[f"node_{node}_reason"] = worst.reason + (INHERITED_NOTE if worst.inherited else "")
    return row


def _rank(run: NodeRunResult) -> tuple[float, int]:
    """Lowest score first; an undecided run ranks below 1 but above a scored failure."""
    score = 0.75 if run.score is None else run.score
    return score, -run.run
