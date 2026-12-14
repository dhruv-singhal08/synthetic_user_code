"""Assemble the Node Judge prompt (one node, one question); the text is in judge_prompt.yaml."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from synthetic_user.models.node_eval import CheckOutcome, NodeCheck, NodeRun, NodeSpec
from synthetic_user.nodes.node_eval.contract import AssignedCheck, contract_lines
from synthetic_user.nodes.node_eval.evidence import mark_repeats, shrink_json
from synthetic_user.prompts.contracts import choices, render_contract
from synthetic_user.prompts.templates import prompts_beside

PROMPT_FILE = Path(__file__).with_name("judge_prompt.yaml")
PROMPTS = prompts_beside(__file__, "judge_prompt.yaml")
SYSTEM = PROMPTS.text("system")
# Identifies the Node Judge prompt version a report was judged with (D274).
PROMPT_HASH = hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest()[:12]
DECISION_STATUSES = (
    CheckOutcome.PASSED,
    CheckOutcome.FAILED,
    CheckOutcome.NOT_APPLICABLE,
    CheckOutcome.UNRESOLVED,
)


@dataclass(frozen=True)
class JudgedRun:
    run_id: str  # R<k>: the run's evidence prefix in the session
    spec: NodeSpec
    run: NodeRun
    code_checks: Sequence[NodeCheck]


@dataclass(frozen=True)
class JudgeContext:
    current_date: str
    question: str
    turns: str
    scenario: str
    capability: str
    ambiguity: str
    criteria: str
    plan: str
    tables: str
    schema: str
    # What this product's node-run fields hold (node information ``trace_fields``, D279).
    trace_fields: tuple[tuple[str, str], ...] = ()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def fit_tables(tables: Sequence[dict[str, Any]], max_chars: int) -> str:
    """Tables (cheat sheet / retrieved schema) as a JSON list within ``max_chars`` WITHOUT cutting
    any rule (D271). Each level starts from the full tables and gives up the least useful detail
    first (D279): 1. "why" dropped; long descriptions, calculated fields and few-shot queries
    shortened; a raw DDL left out when the table lists its columns (the same schema, already
    structured); 2. column descriptions shortened, few-shot queries left out; 3. columns as
    name, type and categorical marker only; 4. at most COLUMNS_KEPT columns; 5. column names left
    out (their number kept). Rules are always whole, even when that exceeds the budget. The list
    order is kept, so SCHEMA[i] stays the i-th table."""
    text = _dump(list(tables))
    if len(text) <= max_chars:
        return text
    for level in range(1, SHRINK_LEVELS + 1):
        text = _dump([_shrunk(t, level) for t in tables])
        if len(text) <= max_chars:
            break
    return text


SHRINK_LEVELS = 5
# Characters kept per calculated field / few-shot query, table description and column
# description, few-shot queries kept, and columns kept per table when tables must shrink.
CALC_CHARS = 300
DESCRIPTION_CHARS = 600
COLUMN_DESCRIPTION_CHARS = 120
FEWSHOT_KEPT = 3
COLUMNS_KEPT = 25
# Column fields kept from level 3 on.
_COLUMN_CORE = ("name", "type", "categorical")


def _shrunk(table: dict[str, Any], level: int) -> dict[str, Any]:
    out = {k: v for k, v in table.items() if k != "why"}
    fields = table.get("calculated_fields")
    if isinstance(fields, list):
        out["calculated_fields"] = [_short(f, CALC_CHARS) for f in fields]
    if isinstance(table.get("description"), str):
        out["description"] = _short(table["description"], DESCRIPTION_CHARS)
    columns = table.get("columns")
    if isinstance(table.get("raw_ddl"), str) and isinstance(columns, list) and columns:
        out["raw_ddl"] = (
            f"{len(table['raw_ddl'])} characters, left out: the columns list holds this "
            "table's schema"
        )
    shots = table.get("fewshot_queries")
    if isinstance(shots, list) and shots:
        out["fewshot_queries"] = (
            [_short(q, CALC_CHARS) for q in shots[:FEWSHOT_KEPT]]
            if level == 1
            else f"{len(shots)} query(ies), left out to fit"
        )
    if isinstance(columns, list):
        if level >= 3:
            columns = [
                {k: c[k] for k in _COLUMN_CORE if k in c} if isinstance(c, dict) else c
                for c in columns
            ]
        elif level == 2:
            columns = [
                {**c, "description": _short(c["description"], COLUMN_DESCRIPTION_CHARS)}
                if isinstance(c, dict) and isinstance(c.get("description"), str)
                else c
                for c in columns
            ]
        if level == 4 and len(columns) > COLUMNS_KEPT:
            columns = [*columns[:COLUMNS_KEPT], f"... {len(columns) - COLUMNS_KEPT} more column(s)"]
        out["columns"] = (
            f"{len(columns)} column(s), names left out to fit" if level >= 5 else columns
        )
    return out


def _short(value: Any, limit: int) -> Any:
    text = value if isinstance(value, str) else _dump(value)
    return text if len(text) <= limit else text[:limit] + " …[cut]"


@dataclass(frozen=True)
class NodeBlock:
    """One node to judge in a prompt: its requirements (contract) and its runs."""

    spec: NodeSpec
    checks: Sequence[AssignedCheck]
    runs: Sequence[JudgedRun]


def build_judge_prompt(
    context: JudgeContext,
    nodes: Sequence[NodeBlock],
    session: Sequence[tuple[str, NodeRun]],
    max_chars: int,
    given: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """``nodes``: the nodes to judge (every evaluated node of the question, or one); ``session``:
    (run id, run) of every node run shown, in execution order: the runs to judge are shown with
    input and output, every other run with its output as context. ``given``: run id -> (the
    date it was given as today, where) for runs given another date than the trace's (D278)."""
    given = given or {}
    judged = {item.run_id: block.spec.id for block in nodes for item in block.runs}
    node_blocks = [
        PROMPTS.text(
            "node_block",
            node_id=block.spec.id,
            node_name=block.spec.name,
            purpose=block.spec.purpose,
            run_ids=", ".join(item.run_id for item in block.runs),
            requirements="\n".join(f"- {line}" for line in contract_lines(block.checks)),
            code_checks="\n".join(
                PROMPTS.text(
                    "code_check_line",
                    run_id=item.run_id,
                    check=c.check,
                    outcome=c.outcome.value,
                    detail=c.detail,
                )
                for item in block.runs
                for c in item.code_checks
                if c.outcome is not CheckOutcome.NOT_APPLICABLE
            )
            or PROMPTS.text("no_code_checks"),
        )
        for block in nodes
    ]
    # A long value shown again (e.g. a schema DDL in several state fields of every run) becomes
    # a reference to where it was first shown (D279); evidence ids still resolve the full data.
    seen: dict[str, str] = {}
    run_blocks = []
    for run_id, run in session:
        if run_id not in judged:
            run_blocks.append(
                PROMPTS.text(
                    "context_run",
                    run_id=run_id,
                    run_key=run.key,
                    seq=run.seq,
                    turn=run.turn,
                    output=shrink_json(run.output, max_chars // 4),
                )
            )
            continue
        shown_input = mark_repeats(run.input, f"{run_id}.input", seen)
        shown_output = mark_repeats(run.output, f"{run_id}.output", seen)
        run_blocks.append(
            PROMPTS.text(
                "judged_run",
                run_id=run_id,
                run_key=run.key,
                seq=run.seq,
                turn=run.turn,
                node_id=judged[run_id],
                today=(
                    PROMPTS.text(
                        "given_today",
                        given=given[run_id][0],
                        path=given[run_id][1],
                        current=context.current_date,
                    )
                    if run_id in given
                    else ""
                ),
                input=shrink_json(shown_input, max_chars),
                output=shrink_json(shown_output, max_chars),
            )
        )
    user = PROMPTS.text(
        "user",
        context=PROMPTS.text(
            "context",
            current_date=context.current_date,
            question=context.question,
            turns=context.turns,
            scenario=context.scenario,
            capability=context.capability,
            ambiguity=context.ambiguity,
            criteria=context.criteria,
            plan=context.plan,
            tables=context.tables,
        ),
        trace_fields=(
            PROMPTS.text(
                "trace_fields",
                fields="\n".join(
                    PROMPTS.text("trace_field_line", path=path, meaning=meaning)
                    for path, meaning in context.trace_fields
                ),
            )
            if context.trace_fields
            else ""
        ),
        nodes="\n".join(node_blocks),
        runs="\n".join(run_blocks),
        schema=context.schema or PROMPTS.text("no_schema"),
        contract=render_contract(PROMPTS.data("example", statuses=choices(DECISION_STATUSES))),
    )
    return SYSTEM, user
