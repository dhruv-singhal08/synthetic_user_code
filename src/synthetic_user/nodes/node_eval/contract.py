"""The node evaluation contract of a question (D274): what each node must do, fixed BEFORE any
node trace is read, like the answer evaluation's Evaluation Context.

Per question and evaluated node, code assigns:

- the node's own requirements (``NodeSpec.requirements``: id, check, severity), written once from
  the node's prompt in the node information;
- one check per item of each grounding source the node answers for (``NodeSpec.grounded``),
  taken from the question's frozen evaluation contract: success criteria (C1..), the question
  plan's deliverables and filters (DELIVERABLE-1, FILTER-1) and the Reference Spec items
  (TABLE-01, COLUMN-01.02, JOIN-01, TABLE-RULE-01.02, RULE-<id>, DOCUMENT-01, the same ids the
  answer evaluation uses). The check id is ``<requirement id>:<item id>``.

Nothing here reads the product's output or calls an LLM; the same question always gets the same
contract, so every node score can be traced back to requirements that existed beforehand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from synthetic_user.models.node_eval import GroundingSource, NodeSpec, Severity
from synthetic_user.models.question import (
    QuestionCase,
    ReferenceRequirementKind,
    reference_requirements,
)
from synthetic_user.models.reference import ReferencePack

_REFERENCE_KINDS: dict[GroundingSource, frozenset[ReferenceRequirementKind]] = {
    GroundingSource.REFERENCE_TABLES: frozenset({ReferenceRequirementKind.TABLE}),
    GroundingSource.REFERENCE_COLUMNS: frozenset({ReferenceRequirementKind.COLUMN}),
    GroundingSource.REFERENCE_JOINS: frozenset({ReferenceRequirementKind.JOIN}),
    GroundingSource.REFERENCE_RULES: frozenset(
        {ReferenceRequirementKind.TABLE_RULE, ReferenceRequirementKind.RULE}
    ),
    GroundingSource.REFERENCE_DOCUMENTS: frozenset({ReferenceRequirementKind.DOCUMENT}),
}


@dataclass(frozen=True)
class GroundItem:
    id: str  # C1, DELIVERABLE-1, FILTER-2, TABLE-01, ...
    text: str


@dataclass(frozen=True)
class AssignedCheck:
    """One requirement a node's runs are judged on for this question."""

    id: str  # SG-3, or SG-F:FILTER-1
    requirement: str  # the requirement id (SG-3 / SG-F): its KPI row
    check: str  # as shown to the judge
    severity: Severity
    conditional: bool
    grounded_on: str | None = None


def question_pack(question: QuestionCase, pack: ReferencePack | None) -> ReferencePack | None:
    """The question's frozen Reference Spec pack (its own copy first)."""
    context = question.evaluation_context
    if context is not None and context.reference_spec is not None:
        return context.reference_spec.pack
    return pack


def grounding_items(
    question: QuestionCase, pack: ReferencePack | None
) -> dict[GroundingSource, list[GroundItem]]:
    """Every grounding source's items for this question (empty when the question has none,
    e.g. an ungrounded run has no Reference Spec)."""
    out: dict[GroundingSource, list[GroundItem]] = {source: [] for source in GroundingSource}
    context = question.evaluation_context
    if context is not None:
        out[GroundingSource.SUCCESS_CRITERIA] = [
            GroundItem(c.id, c.requirement) for c in context.success_criteria
        ]
    plan = question.plan
    if plan is not None:
        for index, deliverable in enumerate(plan.deliverables, start=1):
            text = f"{deliverable.action.value} {deliverable.subject}"
            if deliverable.limit is not None:
                text += f" (limit {deliverable.limit})"
            if deliverable.sources:
                text += f" from {', '.join(deliverable.sources)}"
            out[GroundingSource.PLAN_DELIVERABLES].append(GroundItem(f"DELIVERABLE-{index}", text))
        out[GroundingSource.PLAN_FILTERS] = [
            GroundItem(f"FILTER-{index}", f"{f.name} = {f.value}")
            for index, f in enumerate(plan.filters, start=1)
        ]
    frozen = question_pack(question, pack)
    if frozen is not None:
        items = reference_requirements(frozen)
        for source, kinds in _REFERENCE_KINDS.items():
            out[source] = [GroundItem(r.id, r.text) for r in items if r.kind in kinds]
    return out


def node_contract(
    spec: NodeSpec, items: dict[GroundingSource, list[GroundItem]]
) -> list[AssignedCheck]:
    """The checks every run of ``spec`` is judged on for this question, in a fixed order."""
    checks = [
        AssignedCheck(r.id, r.id, r.check, r.severity, r.conditional) for r in spec.requirements
    ]
    for grounded in spec.grounded:
        for item in items[grounded.source]:
            checks.append(
                AssignedCheck(
                    id=f"{grounded.id}:{item.id}",
                    requirement=grounded.id,
                    check=f"{item.id} ({item.text}): {grounded.check}",
                    severity=grounded.severity,
                    conditional=grounded.conditional,
                    grounded_on=item.id,
                )
            )
    return checks


def contract_lines(checks: Sequence[AssignedCheck]) -> list[str]:
    """run.log / prompt lines: "<id> [<severity>, may be not applicable]: <check>"."""
    return [
        f"{c.id} [{c.severity.value}{', may be not applicable' if c.conditional else ''}]: "
        f"{c.check}"
        for c in checks
    ]
