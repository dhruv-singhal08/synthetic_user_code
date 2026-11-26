"""Assemble the issue-categoriser prompt; the text itself is in ``issue_prompt.yaml``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from synthetic_user.models.evaluation import BugCandidate
from synthetic_user.models.product import ProductDescription
from synthetic_user.prompts.contracts import render_contract
from synthetic_user.prompts.templates import prompts_beside

PROMPTS = prompts_beside(__file__, "issue_prompt.yaml")
SYSTEM = PROMPTS.text("system")
# Words in a category name (shown as a card heading).
MAX_NAME_WORDS = 6
# Characters of each bug text field sent to the categoriser.
MAX_BUG_FIELD_CHARS = 400


@dataclass(frozen=True)
class KnownCategory:
    name: str
    description: str
    bugs: int


def _clip(text: str | None) -> str | None:
    if text is None:
        return None
    return text if len(text) <= MAX_BUG_FIELD_CHARS else text[: MAX_BUG_FIELD_CHARS - 1] + "…"


def bug_line(bug: BugCandidate) -> str:
    questions = {o.question_id for o in bug.occurrences} or {bug.question_id}
    item = {
        "bug_id": bug.bug_id,
        "title": _clip(bug.title),
        "expected": _clip(bug.expected_behavior),
        "actual": _clip(bug.actual_behavior),
        "likely_cause": _clip(bug.root_cause.hypothesis) if bug.root_cause else None,
        "severity": bug.severity.value if bug.severity else None,
        "questions_affected": len(questions),
        "metrics": bug.metric_ids,
    }
    return json.dumps({k: v for k, v in item.items() if v is not None}, ensure_ascii=False)


def build_issue_prompt(
    product: ProductDescription,
    bugs: Sequence[BugCandidate],
    known: Sequence[KnownCategory],
    remaining: int,
) -> tuple[str, str]:
    existing = (
        "\n".join(
            json.dumps(
                {"name": c.name, "description": c.description, "bugs_so_far": c.bugs},
                ensure_ascii=False,
            )
            for c in known
        )
        if known
        else PROMPTS.text("no_categories")
    )
    user = PROMPTS.text(
        "user",
        product_name=product.name,
        product_description=product.description,
        existing=existing,
        bugs="\n".join(bug_line(bug) for bug in bugs),
        max_name_words=MAX_NAME_WORDS,
        remaining=remaining,
        cap_note=PROMPTS.text("cap_reached") if remaining == 0 else "",
        contract=render_contract(PROMPTS.data("example")),
    )
    return SYSTEM, user
