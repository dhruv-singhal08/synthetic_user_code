"""Assemble the RCA prompt; the text itself is in ``prompt.yaml``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from synthetic_user.models.node_eval import RcaFailureType, RcaOwner
from synthetic_user.nodes.rca.condense import CondensedLog
from synthetic_user.prompts.contracts import choices, render_contract
from synthetic_user.prompts.templates import prompts_beside

PROMPTS = prompts_beside(__file__, "prompt.yaml")
SYSTEM = PROMPTS.text("system")


@dataclass(frozen=True)
class RcaContext:
    question: str
    turns: str
    scenario: str
    capability: str
    ambiguity: str
    criteria: str
    outcome: str
    response: str
    evaluation: str
    node_results: str | None


def build_rca_prompt(
    context: RcaContext, log: CondensedLog, nodes: Sequence[str]
) -> tuple[str, str]:
    failure_types = choices(RcaFailureType)
    note = (
        PROMPTS.text("log_cut_note", shown=f"{len(log.text):,}", original=f"{log.original_chars:,}")
        if log.cut
        else PROMPTS.text("log_full_note")
    )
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
            outcome=context.outcome,
            response=context.response,
        ),
        evaluation=context.evaluation,
        node_results=context.node_results or PROMPTS.text("no_node_results"),
        nodes=", ".join(nodes) or "-",
        log_note=note,
        log=log.text,
        failure_types=failure_types,
        contract=render_contract(
            PROMPTS.data("example", failure_types=failure_types, owners=choices(RcaOwner))
        ),
    )
    return SYSTEM, user
