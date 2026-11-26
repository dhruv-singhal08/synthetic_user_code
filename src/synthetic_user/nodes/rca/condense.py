"""Shrink a raw session log before RCA (D266), without changing what it says.

A raw log repeats the same long text (schema DDL, rules, few-shots) in every checkpoint. When
the log is JSON, every long string seen before is replaced by a short reference to its first
occurrence; the result is compact JSON. Then the text is bounded to ``max_chars`` (head and
tail kept, the cut marked). Non-JSON logs are only bounded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# Strings at least this long are de-duplicated.
DEDUPE_MIN_CHARS = 200
HEAD_SHARE = 0.7


@dataclass(frozen=True)
class CondensedLog:
    text: str
    original_chars: int
    cut: bool


def condense(raw: str, max_chars: int) -> CondensedLog:
    try:
        parsed = json.loads(raw)
    except ValueError:
        text = raw
    else:
        seen: dict[str, int] = {}
        text = json.dumps(_dedupe(parsed, seen), ensure_ascii=False, separators=(",", ":"))
    if len(text) <= max_chars:
        return CondensedLog(text, len(raw), cut=False)
    head = int(max_chars * HEAD_SHARE)
    tail = max_chars - head
    marker = f" …[{len(text) - head - tail:,} chars cut]… "
    return CondensedLog(text[:head] + marker + text[-tail:], len(raw), cut=True)


def _dedupe(value: Any, seen: dict[str, int]) -> Any:
    if isinstance(value, str):
        if len(value) < DEDUPE_MIN_CHARS:
            return value
        if value in seen:
            return f"<<same text as long text #{seen[value]} ({len(value):,} chars)>>"
        seen[value] = len(seen) + 1
        return f"<<long text #{seen[value]}>> {value}"
    if isinstance(value, list):
        return [_dedupe(item, seen) for item in value]
    if isinstance(value, dict):
        return {key: _dedupe(item, seen) for key, item in value.items()}
    return value
