"""Check a saved node-trace response against the node information before a run (D279).

``synthetic-user check-node-trace --trace <file> --nodes <node file>`` reads one trace API
response (a single trace or a batch response with a ``results`` list; anything before the first
"{", e.g. a pasted curl command, is skipped) and reports, per session, what node evaluation will
get: the trace parses and is complete, its node names match the node file, each node's code-check
fields and the node file's ``trace_fields`` / ``current_date_paths`` are present, the retrieved
schema carries descriptions / rules / calculated fields and the Node Judge's schema section shows
them within ``max_schema_chars``, each judged run fits ``max_node_chars`` with its compact fields
whole, and evidence ids into the nested fields and the schema resolve. Nothing is sent anywhere
and no LLM is called. Everything checked comes from the node file: no product names in code.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from synthetic_user.models.node_eval import NodeCatalog, NodeRun, NodeSpec, NodeTrace
from synthetic_user.nodes.node_eval.checks import absent_paths, run_document, values_at
from synthetic_user.nodes.node_eval.evidence import (
    EvidenceRegistry,
    mark_repeats,
    schema_summary,
    shrink_json,
)
from synthetic_user.nodes.node_eval.judge_prompt import fit_tables


class Level(StrEnum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class TraceCheck:
    session: str
    level: Level
    name: str
    detail: str

    def line(self) -> str:
        return f"{self.level.value:4} [{self.session}] {self.name}: {self.detail}"


def read_documents(text: str, results_field: str = "results") -> list[Any]:
    """The trace documents in a saved response: one trace, or a batch response's list. Text
    before the response (e.g. a pasted curl command, whose own body may hold JSON) is skipped:
    the response is the first JSON object that runs to the end of the file."""
    decoder = json.JSONDecoder()
    position = text.find("{")
    while position >= 0:
        try:
            document, end = decoder.raw_decode(text, position)
        except ValueError:
            document, end = None, -1
        if isinstance(document, dict) and not text[end:].strip():
            if isinstance(document.get(results_field), list):
                return list(document[results_field])
            return [document]
        position = text.find("{", position + 1)
    raise ValueError("no JSON object that runs to the end of the file")


def check_documents(
    documents: Sequence[Any],
    catalog: NodeCatalog,
    *,
    max_node_chars: int,
    max_schema_chars: int,
) -> list[TraceCheck]:
    out: list[TraceCheck] = []
    for index, document in enumerate(documents, start=1):
        session = str(document.get("session_id")) if isinstance(document, dict) else f"#{index}"
        out += _check_one(session, document, catalog, max_node_chars, max_schema_chars)
    return out


def _check_one(
    session: str,
    document: Any,
    catalog: NodeCatalog,
    max_node_chars: int,
    max_schema_chars: int,
) -> list[TraceCheck]:
    def check(level: Level, name: str, detail: str) -> TraceCheck:
        return TraceCheck(session, level, name, detail)

    try:
        trace = NodeTrace.model_validate(document)
    except ValueError as exc:
        return [check(Level.FAIL, "parses as a node trace", str(exc)[:300])]
    out = [check(Level.OK, "parses as a node trace", f"contract {trace.contract_version}")]
    if trace.status != "complete":
        out.append(check(Level.FAIL, "status", f"{trace.status!r}: node evaluation skips it"))
        return out
    out.append(check(Level.OK, "status", "complete"))
    if not trace.node_runs:
        out.append(check(Level.FAIL, "node runs", "none"))
        return out
    ordered = sorted(trace.node_runs, key=lambda r: r.seq)
    judged: list[tuple[NodeRun, NodeSpec]] = [
        (run, spec) for run in ordered if (spec := catalog.node(run.node)) is not None
    ]
    others = sorted({run.node for run in ordered if catalog.node(run.node) is None})
    missing = [n.id for n in catalog.nodes if all(spec is not n for _, spec in judged)]
    out.append(
        check(
            Level.WARN if missing else Level.OK,
            "node runs",
            f"{len(trace.node_runs)} run(s); evaluated: {len(judged)}; not in the node file "
            f"(context only): {', '.join(others) or 'none'}"
            + (f"; node file nodes not run: {', '.join(missing)}" if missing else ""),
        )
    )
    for run, spec in judged:
        absent = absent_paths(spec, run)
        if absent:
            out.append(
                check(Level.WARN, f"code-check fields of {run.key}", f"absent: {', '.join(absent)}")
            )
    for label, paths in (
        ("trace_fields", list(catalog.trace_fields)),
        ("current_date_paths", list(catalog.current_date_paths)),
    ):
        for path in paths:
            holders = [run.key for run, _ in judged if values_at(run_document(run), path)]
            out.append(
                check(
                    Level.OK if holders else Level.WARN,
                    f"{label} {path}",
                    f"in {len(holders)} of {len(judged)} evaluated run(s)"
                    + ("" if holders else ": check the field name against the trace"),
                )
            )
    schema = schema_summary(trace)
    out += _schema_checks(check, schema, max_schema_chars)
    registry = EvidenceRegistry.build(trace, schema)
    out += _run_checks(check, registry, judged, max_node_chars, catalog)
    out += _schema_ids(check, registry, schema)
    return out


def _schema_ids(
    check: Any, registry: EvidenceRegistry, schema: list[dict[str, Any]]
) -> list[TraceCheck]:
    """Sample SCHEMA[i] evidence ids of the first table: they must resolve."""
    if not schema:
        return []
    table = schema[0]
    ids = [f"SCHEMA[0].{key}" for key in ("description", "alias") if key in table]
    columns = table.get("columns") or []
    if columns and isinstance(columns[0], dict):
        ids += [
            f"SCHEMA[0].columns[0].{key}" for key in ("description", "type") if key in columns[0]
        ]
    for key in ("rules", "calculated_fields"):
        if table.get(key):
            ids.append(f"SCHEMA[0].{key}[{len(table[key]) - 1}]")
    return [
        check(
            Level.OK if registry.exists(i) else Level.FAIL,
            f"evidence id {i}",
            "resolves" if registry.exists(i) else "does not resolve",
        )
        for i in ids
    ]


def _schema_checks(check: Any, schema: list[dict[str, Any]], max_chars: int) -> list[TraceCheck]:
    if not schema:
        return [check(Level.WARN, "retrieved schema", "no tables: nothing to cite as SCHEMA[i]")]
    columns = [c for t in schema for c in t.get("columns", []) if isinstance(c, dict)]
    described = sum(1 for c in columns if c.get("description"))
    counts = (
        f"{len(schema)} table(s); with a description: "
        f"{sum(1 for t in schema if t.get('description'))}; columns: {len(columns)} "
        f"({described} described); rules: {sum(len(t.get('rules') or []) for t in schema)}; "
        f"calculated fields: {sum(len(t.get('calculated_fields') or []) for t in schema)}"
    )
    out = [check(Level.OK if described else Level.WARN, "retrieved schema", counts)]
    shown = fit_tables(schema, max_chars)
    lost = [
        part
        for part, present in (
            ("table descriptions", all(_shown(t.get("description"), shown) for t in schema)),
            (
                "column descriptions",
                all(_shown(c.get("description"), shown) for c in columns[:5]),
            ),
            ("rules", all(_shown(r, shown) for t in schema for r in t.get("rules") or [])),
        )
        if not present
    ]
    out.append(
        check(
            Level.WARN if lost else Level.OK,
            "schema shown to the Node Judge",
            f"{len(shown):,} of max_schema_chars {max_chars:,} characters"
            + (f"; shortened or left out: {', '.join(lost)}" if lost else "; nothing left out"),
        )
    )
    return out


def _shown(value: Any, text: str) -> bool:
    return not isinstance(value, str) or not value or json.dumps(value)[1:-1][:60] in text


def _run_checks(
    check: Any,
    registry: EvidenceRegistry,
    judged: Sequence[tuple[NodeRun, NodeSpec]],
    max_chars: int,
    catalog: NodeCatalog,
) -> list[TraceCheck]:
    """Each judged run as the Node Judge will see it (repeats referenced, budget shared): its
    size and whether its short fields stay whole; the trace_fields evidence ids resolve."""
    out: list[TraceCheck] = []
    run_id_of = {run.seq: run_id for run_id, run in registry.runs.items()}
    seen: dict[str, str] = {}
    for run, _ in judged:
        run_id = run_id_of[run.seq]
        for side, value in (("input", run.input), ("output", run.output)):
            marked = mark_repeats(value, f"{run_id}.{side}", seen)
            text = shrink_json(marked, max_chars)
            cut = [
                key
                for key, item in value.items()
                if len(json.dumps(item, ensure_ascii=False, default=str)) < 200
                and json.loads(text).get(key) != item
            ]
            out.append(
                check(
                    Level.WARN if cut else Level.OK,
                    f"{run_id} {run.key} {side} for the Node Judge",
                    f"{len(json.dumps(value, default=str)):,} -> {len(text):,} characters"
                    + (f"; short fields not kept whole: {', '.join(cut)}" if cut else ""),
                )
            )
        for path in catalog.trace_fields:
            if values_at(run_document(run), path):
                evidence = f"{run_id}.{path}"
                ok = registry.exists(evidence)
                out.append(
                    check(
                        Level.OK if ok else Level.FAIL,
                        f"evidence id {evidence}",
                        "resolves" if ok else "does not resolve",
                    )
                )
    return out
