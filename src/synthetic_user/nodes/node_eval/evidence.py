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
# Field-wise shrinking steps (longest string, most list items kept) tried in order until the
# rendered JSON fits; every key is always kept, so cited paths stay valid.
_SHRINK_STEPS = ((2_000, 60), (800, 30), (300, 15), (120, 8), (60, 4))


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
    """JSON of ``value`` within ``max_chars`` where possible, shortening long strings and long
    lists field by field (each cut marked) instead of cutting the text: every key stays, so the
    judge knows exactly what it was not shown and every shown path is a valid evidence id."""
    text = _dump(value)
    if len(text) <= max_chars:
        return text
    for max_str, max_items in _SHRINK_STEPS:
        text = _dump(_shrink(value, max_str, max_items))
        if len(text) <= max_chars:
            break
    return text
