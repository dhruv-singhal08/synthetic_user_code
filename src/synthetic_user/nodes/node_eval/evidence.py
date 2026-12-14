"""Evidence ids for node evaluation (D274), like the answer evaluation's evidence registry.

Every piece of a session's node data the Node Judge may cite gets an id assigned by code; the
judge cites ids in its decisions and code verifies that each one exists (an exact path lookup in
the data, never a text comparison), then shows the value it points to next to the decision.

- ``R<k>.input...`` / ``R<k>.output...``: the k-th node run of the session in execution order
  (every node, evaluated or not), then a JSON path: ``.field`` and ``[index]`` steps, e.g.
  ``R3.output.selected_tables[0]`` or ``R5.input.query``;
- ``SCHEMA[i]...``: the i-th table of the schema the product retrieved, as listed to the judge
  (``SCHEMA[0].rules[2]``, ``SCHEMA[1].columns[4]``);
- ``TURN[n]``: conversation turn n (its text).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from synthetic_user.models.node_eval import NodeRun, NodeTrace

_ROOT = re.compile(r"^(R(\d+)\.(input|output)|SCHEMA\[(\d+)\]|TURN\[(\d+)\])")
_STEP = re.compile(r"\.([^.\[\]]+)|\[(\d+)\]")
_MISSING = object()
# Characters of an evidence value shown next to a decision (report, run.log).
EVIDENCE_VALUE_CHARS = 300
# Shrinking (D279): characters always kept of a cut string, and of each list item kept.
MIN_KEPT_CHARS = 40
MIN_ITEM_CHARS = 80
# A value at least this long (as JSON) shown again in the same prompt is replaced by a reference
# to where it was first shown, e.g. a schema DDL a product passes in several state fields.
REPEAT_MIN_CHARS = 300


def run_ids(runs: Sequence[NodeRun]) -> dict[str, NodeRun]:
    """R1, R2, ... over every node run of the session, in execution order."""
    ordered = sorted(runs, key=lambda r: r.seq)
    return {f"R{index}": run for index, run in enumerate(ordered, start=1)}


@dataclass(frozen=True)
class EvidenceRegistry:
    runs: dict[str, NodeRun]
    schema: list[dict[str, Any]]
    turns: dict[int, str]

    @classmethod
    def build(cls, trace: NodeTrace, schema: list[dict[str, Any]]) -> EvidenceRegistry:
        return cls(
            runs=run_ids(trace.node_runs),
            schema=schema,
            turns={t.turn: t.text for t in trace.turns},
        )

    def resolve(self, evidence_id: str) -> Any:
        """The value an evidence id points to, or ``_MISSING``."""
        text = evidence_id.strip()
        root = _ROOT.match(text)
        if root is None:
            return _MISSING
        value: Any
        if root.group(2) is not None:
            run = self.runs.get(f"R{root.group(2)}")
            if run is None:
                return _MISSING
            value = run.input if root.group(3) == "input" else run.output
        elif root.group(4) is not None:
            index = int(root.group(4))
            if index >= len(self.schema):
                return _MISSING
            value = self.schema[index]
        else:
            value = self.turns.get(int(root.group(5)), _MISSING)
        rest = text[root.end() :]
        position = 0
        while position < len(rest):
            step = _STEP.match(rest, position)
            if step is None or value is _MISSING:
                return _MISSING
            if step.group(1) is not None:
                value = value.get(step.group(1), _MISSING) if isinstance(value, dict) else _MISSING
            else:
                index = int(step.group(2))
                value = value[index] if isinstance(value, list) and index < len(value) else _MISSING
            position = step.end()
        return value

    def exists(self, evidence_id: str) -> bool:
        return self.resolve(evidence_id) is not _MISSING

    def run_of(self, evidence_id: str) -> str | None:
        """The run id (R<k>) an evidence id belongs to, if any."""
        root = _ROOT.match(evidence_id.strip())
        return f"R{root.group(2)}" if root is not None and root.group(2) is not None else None

    def show(self, evidence_id: str) -> str:
        """ "<id> = <value>" for reports (value shortened)."""
        value = self.resolve(evidence_id)
        if value is _MISSING:
            return f"{evidence_id} = (not found)"
        text = value if isinstance(value, str) else _dump(value)
        if len(text) > EVIDENCE_VALUE_CHARS:
            text = text[:EVIDENCE_VALUE_CHARS] + " …"
        return f"{evidence_id} = {text}"


def schema_summary(trace: NodeTrace) -> list[dict[str, Any]]:
    """The retrieved schemas with every table field the trace gives (D279): name, alias,
    description, columns with their type / description / categorical marker, rules, calculated
    fields, few-shot queries, raw DDL, ... - what the product gave its nodes. A table retrieved
    again in a later attempt is listed once (latest attempt, every attempt named); a column given
    as a bare name becomes {"name": ...}. The order is fixed: SCHEMA[i] evidence ids index this
    list; ``fit_tables`` decides how much of it a prompt shows."""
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
                **{k: v for k, v in table.items() if k not in ("name", "attempts", "columns")},
                "columns": [
                    c if isinstance(c, dict) else {"name": c}
                    for c in table.get("columns", []) or []
                ],
            }
    return list(out.values())


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _shrink(value: Any, max_str: int, max_items: int) -> Any:
    if isinstance(value, str):
        if len(value) <= max_str:
            return value
        return f"{value[:max_str]} …[{len(value) - max_str} more characters not shown]"
    if isinstance(value, list):
        kept = [_shrink(item, max_str, max_items) for item in value[:max_items]]
        if len(value) > max_items:
            kept.append(f"…[{len(value) - max_items} more items not shown]")
        return kept
    if isinstance(value, dict):
        return {key: _shrink(item, max_str, max_items) for key, item in value.items()}
    return value


def shrink_json(value: Any, max_chars: int) -> str:
    """JSON of ``value`` within ``max_chars`` where possible (D279). The budget is shared max-min
    fair, recursively: parts that fit their share stay whole, only the largest parts are cut, so
    a large nested state or context field never shortens the node's compact fields. Every key is
    kept and every cut is marked, so the judge knows exactly what it was not shown and every
    shown path is a valid evidence id."""
    text = _dump(value)
    if len(text) <= max_chars:
        return text
    return _dump(_fit(value, max_chars))


def _fit(value: Any, budget: int) -> Any:
    if len(_dump(value)) <= budget:
        return value
    if isinstance(value, str):
        keep = max(budget - MIN_KEPT_CHARS, MIN_KEPT_CHARS)
        return f"{value[:keep]} …[{len(value) - keep} more characters not shown]"
    if isinstance(value, dict):
        overhead = 2 + sum(len(_dump(key)) + 4 for key in value)
        shares = _fair_shares([len(_dump(v)) for v in value.values()], budget - overhead)
        return {
            key: _fit(item, share) for (key, item), share in zip(value.items(), shares, strict=True)
        }
    if isinstance(value, list):
        room = max(budget - MIN_KEPT_CHARS, MIN_ITEM_CHARS)
        count = max(1, min(len(value), room // MIN_ITEM_CHARS))
        kept = value[:count]
        shares = _fair_shares([len(_dump(v)) for v in kept], room - 2 * count)
        out = [_fit(item, share) for item, share in zip(kept, shares, strict=True)]
        if len(value) > count:
            out.append(f"…[{len(value) - count} more items not shown]")
        return out
    return value


def _fair_shares(sizes: Sequence[int], budget: int) -> list[int]:
    """Max-min fair split of ``budget``: a part that needs less than an equal share gets what it
    needs, the rest is split equally among the larger parts."""
    shares = [0] * len(sizes)
    remaining = max(budget, 0)
    left = len(sizes)
    for index in sorted(range(len(sizes)), key=lambda i: sizes[i]):
        share = remaining // left if left else 0
        shares[index] = min(sizes[index], share)
        remaining -= shares[index]
        left -= 1
    return shares


def mark_repeats(value: Any, path: str, seen: dict[str, str]) -> Any:
    """``value`` with every long part (at least REPEAT_MIN_CHARS as JSON) that ``seen`` already
    holds replaced by "…[same as <path>]"; new long parts are added to ``seen`` under their path
    (an evidence id). Code compares exact values only; the full data stays citable."""
    text = value if isinstance(value, str) else _dump(value)
    if isinstance(value, str | dict | list) and len(text) >= REPEAT_MIN_CHARS:
        key = hashlib.sha256(f"{type(value).__name__}:{text}".encode()).hexdigest()
        if key in seen:
            return f"…[same as {seen[key]}]"
        seen[key] = path
    if isinstance(value, dict):
        return {k: mark_repeats(v, f"{path}.{k}", seen) for k, v in value.items()}
    if isinstance(value, list):
        return [mark_repeats(v, f"{path}[{i}]", seen) for i, v in enumerate(value)]
    return value
