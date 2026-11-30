"""Assemble the Node Judge prompt; the text itself is in ``judge_prompt.yaml``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from synthetic_user.models.node_eval import CheckOutcome, NodeCheck, NodeRun, NodeSpec
from synthetic_user.prompts.contracts import choices, render_contract
from synthetic_user.prompts.templates import prompts_beside

PROMPTS = prompts_beside(__file__, "judge_prompt.yaml")
SYSTEM = PROMPTS.text("system")
CUT_MARK = " …[cut]"


@dataclass(frozen=True)
class JudgedRun:
    run_id: str  # R1, R2, ... in execution order: the judge answers with it (no name parsing)
    spec: NodeSpec
    run: NodeRun
    code_checks: Sequence[NodeCheck]


@dataclass(frozen=True)
class JudgeContext:
    question: str
    turns: str
    scenario: str
    capability: str
    ambiguity: str
    criteria: str
    tables: str
    schema: str
    response_type: str
    final: str


def bounded_json(value: Any, max_chars: int) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else text[: max_chars - len(CUT_MARK)] + CUT_MARK


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def fit_tables(tables: Sequence[dict[str, Any]], max_chars: int) -> str:
    """Tables (cheat sheet / retrieved schema) as JSON within ``max_chars`` WITHOUT cutting any
    rule (D271: a cut used to land exactly in the rules). Each level starts from the full tables:
    1. long calculated fields shortened and "why" dropped; 2. also at most COLUMNS_KEPT column
    names per table; 3. column names dropped (their number kept). Rules are always whole, even
    when that leaves the text over the budget."""
    text = _dump(list(tables))
    if len(text) <= max_chars:
        return text
    for keep in (None, COLUMNS_KEPT, 0):
        text = _dump([_shrunk(t, keep) for t in tables])
        if len(text) <= max_chars:
            break
    return text


# Characters kept per calculated field, and column names kept per table, when tables must shrink.
CALC_CHARS = 300
COLUMNS_KEPT = 25


def _shrunk(table: dict[str, Any], keep: int | None) -> dict[str, Any]:
    out = {k: v for k, v in table.items() if k != "why"}
    fields = table.get("calculated_fields")
    if isinstance(fields, list):
        out["calculated_fields"] = [_short(f, CALC_CHARS) for f in fields]
    columns = table.get("columns")
    if keep is not None and isinstance(columns, list) and len(columns) > keep:
        if keep:
            out["columns"] = [*columns[:keep], f"... {len(columns) - keep} more column(s)"]
        else:
            out["columns"] = f"{len(columns)} column(s), names left out to fit"
    return out


def _short(value: Any, limit: int) -> Any:
    text = value if isinstance(value, str) else _dump(value)
    return text if len(text) <= limit else text[:limit] + CUT_MARK


def _code_checks(checks: Sequence[NodeCheck]) -> str:
    shown = [c for c in checks if c.outcome is not CheckOutcome.NOT_APPLICABLE]
    if not shown:
        return PROMPTS.text("no_code_checks")
    return "; ".join(f"{c.check} {c.outcome.value} ({c.detail})" for c in shown)


def build_node_judge_prompt(
    context: JudgeContext,
    runs: Sequence[JudgedRun],
    others: Sequence[NodeRun],
    max_chars: int,
) -> tuple[str, str]:
    blocks = [
        PROMPTS.text(
            "run_header",
            run_id=item.run_id,
            run_key=item.run.key,
            seq=item.run.seq,
            turn=item.run.turn,
            name=item.spec.name,
        )
        + "\n"
        + PROMPTS.text(
            "run_body",
            purpose=item.spec.purpose,
            rubric=item.spec.rubric or "",
            code_checks=_code_checks(item.code_checks),
            input=bounded_json(item.run.input, max_chars),
            output=bounded_json(item.run.output, max_chars),
        )
        for item in runs
    ]
    other_lines = [
        f"- {run.key} (step {run.seq}, turn {run.turn}): {bounded_json(run.output, max_chars // 4)}"
        for run in others
    ]
    user = PROMPTS.text(
        "user",
        context=PROMPTS.text(
            "context",
            question=context.question,
            turns=context.turns,
            scenario=context.scenario,
            capability=context.capability,
            ambiguity=context.ambiguity,
            criteria=context.criteria,
            tables=context.tables,
            schema=context.schema,
            response_type=context.response_type,
            final=context.final,
        ),
        runs="\n\n".join(blocks),
        others="\n".join(other_lines) or PROMPTS.text("no_others"),
        contract=render_contract(
            PROMPTS.data("example", outcomes=choices([CheckOutcome.PASSED, CheckOutcome.FAILED]))
        ),
    )
    return SYSTEM, user
