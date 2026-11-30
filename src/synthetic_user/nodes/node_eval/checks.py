"""Code checks of one node run (D266, D272): exact facts only, no LLM and no text matching.

Paths address the node run as a JSON object: ``input.x``, ``output.y``, ``output.list[*].z``
(``[*]`` = every item of a list). A path that is absent yields no value, so a check about it is
not applicable. Everything that needs names or text compared (tables, columns, rules, quotes) is
the Node Judge's job, with the node's data, the retrieved schema and the cheat sheet shown.

- node_error: the run reported an error;
- allowed_values / expectations: a field's value equals one of the YAML's values exactly;
- consistency: exact if / then rules over the node's own output (e.g. PASS => failure_type none);
- final_answer_metrics: the node's LAST run (whose output the product returned) is capped by the
  answer evaluation's score of these metrics;
- verdict_agreement: a judging node's LAST verdict vs this tool's verdict.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from synthetic_user.models.evaluation import EvaluationResult, MetricStatus, Verdict
from synthetic_user.models.node_eval import (
    CheckOutcome,
    CheckSource,
    KnownFact,
    NodeCheck,
    NodeRun,
    NodeSpec,
    NodeTrace,
)

_PART = re.compile(r"^([^\[\]]+)(\[\*\])?$")


def values_at(document: Any, path: str) -> list[Any]:
    """The values at ``path`` (``[*]`` flattens a list); [] when any step is absent."""
    current: list[Any] = [document]
    for part in path.split("."):
        match = _PART.match(part)
        if match is None:
            return []
        name, every = match.group(1), match.group(2)
        found: list[Any] = []
        for value in current:
            if isinstance(value, dict) and name in value and value[name] is not None:
                item = value[name]
                if every:
                    found.extend(item if isinstance(item, list) else [])
                else:
                    found.append(item)
        current = found
    return current


def run_document(run: NodeRun) -> dict[str, Any]:
    return {"input": run.input, "output": run.output, "status": run.status, "error": run.error}


@dataclass(frozen=True)
class CheckContext:
    """What the code checks may use about the question (never the LLM)."""

    trace: NodeTrace
    supported: bool | None  # scenario capability; None = unknown
    evaluation: EvaluationResult | None


def _check(
    check: str, outcome: CheckOutcome, detail: str, evidence: str | None = None
) -> NodeCheck:
    return NodeCheck(
        check=check, source=CheckSource.CODE, outcome=outcome, detail=detail, evidence=evidence
    )


def fact_holds(fact: KnownFact, run: NodeRun, ctx: CheckContext) -> bool | None:
    """True / False, or None when the fact is unknown for this question."""
    if fact is KnownFact.ALWAYS:
        return True
    if fact is KnownFact.FIRST_TURN:
        return run.turn == 1
    if fact is KnownFact.CLARIFICATION_REPLY_TURN:
        kinds = {t.turn: t.kind for t in ctx.trace.turns}
        return kinds.get(run.turn) == "clarification_reply"  # trace contract v1.0 turn kind
    if ctx.supported is None:
        return None
    return ctx.supported if fact is KnownFact.SCENARIO_SUPPORTED else not ctx.supported


def code_checks(spec: NodeSpec, run: NodeRun, ctx: CheckContext, *, last: bool) -> list[NodeCheck]:
    """``last``: this is the node's last run in the session."""
    doc = run_document(run)
    checks: list[NodeCheck] = []
    if run.status == "error" or run.error:
        checks.append(
            _check("node_error", CheckOutcome.FAILED, f"the node failed: {run.error or run.status}")
        )
    for path, allowed in spec.allowed_values.items():
        for value in values_at(doc, path):
            ok = value in allowed
            checks.append(
                _check(
                    f"allowed_values:{path}",
                    CheckOutcome.PASSED if ok else CheckOutcome.FAILED,
                    f"{path} = {value!r}" + ("" if ok else f" is not one of {allowed}"),
                    str(value),
                )
            )
    for expectation in spec.expectations:
        holds = fact_holds(expectation.when, run, ctx)
        values = values_at(doc, expectation.field)
        if not holds or not values:
            continue
        value = values[0]
        ok = value == expectation.equals
        checks.append(
            _check(
                f"expected:{expectation.field}",
                CheckOutcome.PASSED if ok else CheckOutcome.FAILED,
                f"{expectation.field} = {value!r}; expected {expectation.equals!r} "
                f"({expectation.when.value})",
                str(value),
            )
        )
    checks.extend(_consistency_checks(spec, doc))
    if last:
        checks.extend(_final_answer_checks(spec, doc, ctx))
    return checks


def _consistency_checks(spec: NodeSpec, doc: dict[str, Any]) -> list[NodeCheck]:
    checks: list[NodeCheck] = []
    for index, rule in enumerate(spec.consistency, start=1):
        if not all(
            (values := values_at(doc, path)) and all(v in allowed for v in values)
            for path, allowed in rule.if_.items()
        ):
            continue  # the rule does not apply to this run (or a path is absent)
        condition = " and ".join(f"{path} in {allowed}" for path, allowed in rule.if_.items())
        broken = [
            f"{path} = {bad!r} (allowed {allowed})"
            for path, allowed in rule.then.items()
            for bad in values_at(doc, path)
            if bad not in allowed
        ]
        broken += [
            f"no value of {path} in {allowed} (found {values_at(doc, path)!r})"
            for path, allowed in rule.then_any.items()
            if not any(v in allowed for v in values_at(doc, path))
        ]
        checks.append(
            _check(
                f"consistency:{index}",
                CheckOutcome.FAILED if broken else CheckOutcome.PASSED,
                f"when {condition}: " + ("; ".join(broken) if broken else "consistent"),
                "; ".join(broken) or None,
            )
        )
    return checks


def absent_paths(spec: NodeSpec, run: NodeRun) -> list[str]:
    """Configured field paths absent from this run (a misnamed path never applies: the evaluator
    warns when a path is absent from every run of the node). A ``[*]`` path over a list that is
    present but empty (e.g. no issues) is not absent."""
    doc = run_document(run)
    return [path for path in spec.paths() if not _present(doc, path)]


def _present(doc: dict[str, Any], path: str) -> bool:
    if values_at(doc, path):
        return True
    head = path.split("[*]", 1)[0]
    return head != path and any(isinstance(v, list) for v in values_at(doc, head))


def _final_answer_checks(spec: NodeSpec, doc: dict[str, Any], ctx: CheckContext) -> list[NodeCheck]:
    checks: list[NodeCheck] = []
    evaluation = ctx.evaluation
    if evaluation is None:
        return checks
    for metric_id in spec.final_answer_metrics:
        result = evaluation.metrics.get(metric_id)
        if result is None or result.status is not MetricStatus.SCORED:
            continue
        score = result.score if result.score is not None else 0.0
        check = _check(
            f"final_answer_metric:{metric_id}",
            CheckOutcome.PASSED if score >= 1 else CheckOutcome.FAILED,
            f"answer evaluation {metric_id} = {score:g}: {result.rationale}",
        )
        checks.append(check.model_copy(update={"score_cap": score}) if score < 1 else check)
    agreement = spec.verdict_agreement
    verdicts = values_at(doc, agreement.verdict_field) if agreement is not None else []
    if agreement is not None and verdicts and evaluation.verdict in (Verdict.PASS, Verdict.FAIL):
        node_pass = verdicts[0] in agreement.pass_values
        ours_pass = evaluation.verdict is Verdict.PASS
        label = verdict_label(node_pass, ours_pass)
        note = ""
        scoped = set(agreement.in_scope_metrics)
        if label == "false_pass" and scoped and not failing_metrics(evaluation) & scoped:
            label = "out_of_scope_fail"
            note = " (the answer failed only on metrics this node cannot see)"
        disagree = label in ("false_pass", "false_fail")
        checks.append(
            _check(
                "verdict_agreement",
                CheckOutcome.FAILED if disagree else CheckOutcome.PASSED,
                f"{label}: node verdict {verdicts[0]!r}, answer evaluation "
                f"{evaluation.verdict.value}{note}",
                str(verdicts[0]),
            )
        )
    return checks


def failing_metrics(evaluation: EvaluationResult) -> set[str]:
    """Metrics the answer failed on: scored below 1, or with a proven finding (not exempted,
    not unresolved)."""
    scored = {
        metric_id
        for metric_id, result in evaluation.metrics.items()
        if result.status is MetricStatus.SCORED and (result.score or 0.0) < 1
    }
    found = {f.category for f in evaluation.findings if f.exempted_by is None and not f.unresolved}
    return scored | found


def verdict_label(node_pass: bool, ours_pass: bool) -> str:
    if node_pass == ours_pass:
        return "agree_pass" if ours_pass else "agree_fail"
    return "false_pass" if node_pass else "false_fail"


def failed(checks: Sequence[NodeCheck]) -> list[NodeCheck]:
    return [c for c in checks if c.outcome is CheckOutcome.FAILED]
