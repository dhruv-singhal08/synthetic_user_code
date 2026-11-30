"""Code checks of one node run (D266): objective, no LLM. Each returns NodeCheck results.

Paths address the node run as a JSON object: ``input.x``, ``output.y``, ``output.list[*].z``
(``[*]`` = every item of a list). A path that is absent yields no value, so a check about it is
not applicable (a node that did not produce a field is judged by the Node Judge, not here).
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
from synthetic_user.models.reference import ReferencePack
from synthetic_user.references.catalog_index import CatalogIndex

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
    catalog: CatalogIndex | None
    pack: ReferencePack | None
    evaluation: EvaluationResult | None
    final_artifact: str | None  # the final SQL / artifact the product returned


def _check(
    check: str, outcome: CheckOutcome, detail: str, evidence: str | None = None
) -> NodeCheck:
    return NodeCheck(
        check=check, source=CheckSource.CODE, outcome=outcome, detail=detail, evidence=evidence
    )


def normal_artifact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip(";").strip().casefold()


def fact_holds(fact: KnownFact, run: NodeRun, ctx: CheckContext) -> bool | None:
    """True / False, or None when the fact is unknown for this question."""
    if fact is KnownFact.ALWAYS:
        return True
    if fact is KnownFact.FIRST_TURN:
        return run.turn == 1
    if fact is KnownFact.CLARIFICATION_REPLY_TURN:
        kinds = {t.turn: t.kind for t in ctx.trace.turns}
        return kinds.get(run.turn, "").startswith("clarification")
    if ctx.supported is None:
        return None
    return ctx.supported if fact is KnownFact.SCENARIO_SUPPORTED else not ctx.supported


def code_checks(spec: NodeSpec, run: NodeRun, ctx: CheckContext) -> list[NodeCheck]:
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
        ok = _same(value, expectation.equals)
        checks.append(
            _check(
                f"expected:{expectation.field}",
                CheckOutcome.PASSED if ok else CheckOutcome.FAILED,
                f"{expectation.field} = {value!r}; expected {expectation.equals!r} "
                f"({expectation.when.value})",
                str(value),
            )
        )
    checks.extend(_catalog_checks(spec, doc, ctx))
    checks.extend(_final_answer_checks(spec, run, doc, ctx))
    return checks


def _same(value: Any, expected: Any) -> bool:
    if isinstance(value, str) and isinstance(expected, str):
        return value.strip().casefold() == expected.strip().casefold()
    return bool(value == expected)


def _catalog_checks(spec: NodeSpec, doc: dict[str, Any], ctx: CheckContext) -> list[NodeCheck]:
    if ctx.catalog is None:
        return []
    checks: list[NodeCheck] = []
    for path in spec.catalog_tables:
        names = [str(v) for v in values_at(doc, path) if str(v).strip().upper() != "NA"]
        unknown = [n for n in names if ctx.catalog.resolve_table(n)[0] is None]
        if names:
            checks.append(
                _check(
                    f"catalog_tables:{path}",
                    CheckOutcome.FAILED if unknown else CheckOutcome.PASSED,
                    f"not in the catalog: {', '.join(unknown)}"
                    if unknown
                    else f"{len(names)} table(s) exist in the catalog",
                    ", ".join(unknown) or None,
                )
            )
    for refs in spec.catalog_columns:
        pairs = [
            (str(item.get(refs.table, "")), str(item.get(refs.column, "")))
            for item in values_at(doc, refs.items)
            if isinstance(item, dict) and item.get(refs.column)
        ]
        unknown = []
        for table_name, column_name in pairs:
            table = ctx.catalog.resolve_table(table_name)[0]
            if table is None or ctx.catalog.column(table, column_name) is None:
                unknown.append(f"{table_name}.{column_name}")
        if pairs:
            checks.append(
                _check(
                    f"catalog_columns:{refs.items}",
                    CheckOutcome.FAILED if unknown else CheckOutcome.PASSED,
                    f"not in the catalog: {', '.join(unknown)}"
                    if unknown
                    else f"{len(pairs)} column reference(s) exist in the catalog",
                    ", ".join(unknown) or None,
                )
            )
    if spec.covers_cheat_sheet_tables and ctx.pack is not None and ctx.pack.tables:
        selected = {
            table.name.casefold()
            for value in values_at(doc, spec.covers_cheat_sheet_tables)
            if (table := ctx.catalog.resolve_table(str(value))[0]) is not None
        }
        expected = [t.name for t in ctx.pack.tables]
        missing = [
            name
            for name in expected
            if (table := ctx.catalog.resolve_table(name)[0]) is None
            or table.name.casefold() not in selected
        ]
        checks.append(
            _check(
                f"covers_cheat_sheet_tables:{spec.covers_cheat_sheet_tables}",
                CheckOutcome.FAILED if missing else CheckOutcome.PASSED,
                f"cheat-sheet table(s) not selected: {', '.join(missing)}"
                if missing
                else f"all {len(expected)} cheat-sheet table(s) selected",
                ", ".join(missing) or None,
            )
        )
    return checks


def judged_artifact(run: NodeRun, field: str, trace: NodeTrace) -> list[str]:
    """What a judge node judged: its own input field, else the latest earlier output of the same
    field name (e.g. the sql_query of the SQL generation run just before the validator)."""
    own = [str(v) for v in values_at(run_document(run), field)]
    if own:
        return own
    name = field.rsplit(".", 1)[-1]
    earlier = [
        r for r in trace.node_runs if r.seq < run.seq and r.output.get(name) not in (None, "")
    ]
    return [str(max(earlier, key=lambda r: r.seq).output[name])] if earlier else []


def _final_answer_checks(
    spec: NodeSpec, run: NodeRun, doc: dict[str, Any], ctx: CheckContext
) -> list[NodeCheck]:
    checks: list[NodeCheck] = []
    final = normal_artifact(ctx.final_artifact) if ctx.final_artifact else None
    evaluation = ctx.evaluation
    if spec.final_answer_metrics and final and evaluation is not None:
        produced = [str(v) for v in values_at(doc, spec.final_artifact_field)]
        if any(normal_artifact(p) == final for p in produced):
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
    if (
        agreement is not None
        and final
        and evaluation is not None
        and evaluation.verdict
        in (
            Verdict.PASS,
            Verdict.FAIL,
        )
    ):
        judged = judged_artifact(run, agreement.artifact_field, ctx.trace)
        verdicts = values_at(doc, agreement.verdict_field)
        if verdicts and any(normal_artifact(j) == final for j in judged):
            node_pass = str(verdicts[0]).strip().casefold() in {
                v.casefold() for v in agreement.pass_values
            }
            ours_pass = evaluation.verdict is Verdict.PASS
            label = verdict_label(node_pass, ours_pass)
            checks.append(
                _check(
                    "verdict_agreement",
                    CheckOutcome.PASSED if node_pass == ours_pass else CheckOutcome.FAILED,
                    f"{label}: node verdict {verdicts[0]!r}, answer evaluation "
                    f"{evaluation.verdict.value}",
                    str(verdicts[0]),
                )
            )
    return checks


def verdict_label(node_pass: bool, ours_pass: bool) -> str:
    if node_pass == ours_pass:
        return "agree_pass" if ours_pass else "agree_fail"
    return "false_pass" if node_pass else "false_fail"


def failed(checks: Sequence[NodeCheck]) -> list[NodeCheck]:
    return [c for c in checks if c.outcome is CheckOutcome.FAILED]
