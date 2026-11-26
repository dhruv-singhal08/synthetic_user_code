"""The run's bugs -> categories for product managers (issue_summary.json, D265).

No category is predefined: the LLM forms them from the run's own bugs. Bugs are sorted (most
severe, then most questions affected) and sent in sequential batches of ``batch_size``; each
later batch is given the categories so far (name + description) and reuses one by its exact
name, or creates a new one when none fits. Code checks every batch (bounded retry feedback):

- every bug of the batch is assigned exactly once, and no other bug id;
- every category is an existing one or new in this reply; a new one must not repeat an
  existing name (case and spacing ignored), must be used by a bug and keeps the total within
  ``max_categories``; existing categories are never renamed.

Code computes each category's severity (its most severe bug) and affected questions. A failed
first batch leaves every bug uncategorised (status unavailable); a failed later batch keeps the
earlier batches and leaves its own and the remaining bugs uncategorised (status partial). The
failure is recorded, never raised: the evaluation itself is already complete.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from pydantic import Field

from synthetic_user.core.config import IssueSummarySettings
from synthetic_user.core.exceptions import LLMOutputValidationError, LLMProviderError
from synthetic_user.core.trace import trace_subject
from synthetic_user.llm.base import LLMClient
from synthetic_user.llm.structured import generate_structured
from synthetic_user.models.base import NonEmptyStr, StrictModel
from synthetic_user.models.evaluation import BugCandidate, Severity
from synthetic_user.models.issues import IssueCategory, IssueSummary, IssueSummaryStatus
from synthetic_user.models.product import ProductDescription
from synthetic_user.nodes.evaluator.issue_prompt import (
    PROMPTS,
    KnownCategory,
    build_issue_prompt,
)
from synthetic_user.nodes.evaluator.verdict import SEVERITY_RANK

Logger = logging.Logger | logging.LoggerAdapter[logging.Logger]

BATCH_FAILED = (
    "issue categorisation batch {batch} failed; its bugs and later ones are uncategorised"
)


class CategoryDraft(StrictModel):
    name: NonEmptyStr
    description: NonEmptyStr


class AssignmentDraft(StrictModel):
    bug_id: NonEmptyStr
    category: NonEmptyStr


class IssueBatchDraft(StrictModel):
    new_categories: list[CategoryDraft] = Field(default_factory=list)
    assignments: list[AssignmentDraft] = Field(min_length=1)


def name_key(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().casefold()


def _questions(bug: BugCandidate) -> list[str]:
    return list(dict.fromkeys(o.question_id for o in bug.occurrences)) or [bug.question_id]


def _severity(bug: BugCandidate) -> Severity:
    return bug.severity or Severity.LOW


def ordered_bugs(bugs: Sequence[BugCandidate]) -> list[BugCandidate]:
    """Most severe first, then most questions affected: the first batch, which forms the first
    categories, sees the most important bugs."""
    return sorted(
        bugs,
        key=lambda b: (-SEVERITY_RANK[_severity(b)], -len(_questions(b)), b.bug_id),
    )


def batch_problems(
    draft: IssueBatchDraft,
    batch_ids: Sequence[str],
    known: Sequence[KnownCategory],
    remaining: int,
) -> list[str]:
    problems: list[str] = []
    existing = {name_key(c.name) for c in known}
    new_keys: list[str] = []
    for category in draft.new_categories:
        key = name_key(category.name)
        if key in existing:
            problems.append(PROMPTS.text("category_exists", name=category.name))
        elif key in new_keys:
            problems.append(PROMPTS.text("duplicate_category", name=category.name))
        else:
            new_keys.append(key)
    if len(new_keys) > remaining:
        problems.append(
            PROMPTS.text("too_many_categories", count=len(new_keys), remaining=remaining)
        )
    wanted = set(batch_ids)
    seen: set[str] = set()
    used: set[str] = set()
    for assignment in draft.assignments:
        if assignment.bug_id not in wanted:
            problems.append(PROMPTS.text("unknown_bug", bug_id=assignment.bug_id))
        elif assignment.bug_id in seen:
            problems.append(PROMPTS.text("duplicate_bug", bug_id=assignment.bug_id))
        seen.add(assignment.bug_id)
        key = name_key(assignment.category)
        if key not in existing and key not in new_keys:
            problems.append(
                PROMPTS.text(
                    "unknown_category", bug_id=assignment.bug_id, category=assignment.category
                )
            )
        used.add(key)
    if missing := [i for i in batch_ids if i not in seen]:
        problems.append(PROMPTS.text("missing_bugs", bug_ids=", ".join(missing)))
    for category in draft.new_categories:
        key = name_key(category.name)
        if key in new_keys and key not in used:
            problems.append(PROMPTS.text("unused_category", name=category.name))
    return problems


def _checker(
    batch_ids: Sequence[str], known: Sequence[KnownCategory], remaining: int
) -> Callable[[IssueBatchDraft], list[str]]:
    def check(draft: IssueBatchDraft) -> list[str]:
        return batch_problems(draft, batch_ids, known, remaining)

    return check


class IssueCategoriser:
    def __init__(
        self,
        llm: LLMClient,
        settings: IssueSummarySettings,
        logger: Logger,
        *,
        max_retries: int,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._log = logger
        self._max_retries = max_retries
        self._now = now or (lambda: datetime.now(UTC))

    async def categorise(
        self, bugs: Sequence[BugCandidate], product: ProductDescription
    ) -> IssueSummary:
        ordered = ordered_bugs(bugs)
        size = self._settings.batch_size
        batches = [ordered[start : start + size] for start in range(0, len(ordered), size)]
        known: list[KnownCategory] = []
        members: dict[str, list[str]] = {}  # name key -> bug ids
        uncategorised: list[str] = []
        notes: list[str] = []
        attempted = 0
        for number, batch in enumerate(batches, start=1):
            attempted = number
            batch_ids = [b.bug_id for b in batch]
            remaining = self._settings.max_categories - len(known)
            system, user = build_issue_prompt(product, batch, known, remaining)
            check = _checker(batch_ids, tuple(known), remaining)
            try:
                with trace_subject(f"issue categories batch {number}/{len(batches)}"):
                    draft = await generate_structured(
                        self._llm,
                        system,
                        user,
                        IssueBatchDraft,
                        max_retries=self._max_retries,
                        post_validate=check,
                    )
            except (LLMOutputValidationError, LLMProviderError) as exc:
                self._log.warning(
                    "Issue categorisation batch %d/%d failed; %d bug(s) left uncategorised: %s",
                    number,
                    len(batches),
                    len(ordered) - sum(len(v) for v in members.values()),
                    exc,
                )
                notes.append(f"{BATCH_FAILED.format(batch=number)}: {exc}")
                uncategorised = [
                    b.bug_id for batch_rest in batches[number - 1 :] for b in batch_rest
                ]
                break
            for category in draft.new_categories:
                known.append(KnownCategory(category.name.strip(), category.description.strip(), 0))
            for assignment in draft.assignments:
                members.setdefault(name_key(assignment.category), []).append(assignment.bug_id)
            known = [
                KnownCategory(c.name, c.description, len(members.get(name_key(c.name), [])))
                for c in known
            ]
        summary = self._summary(ordered, known, members, uncategorised, notes, attempted)
        self._log.info(
            "Issue summary: %d bug(s) in %d categor%s (%s), %d uncategorised",
            len(ordered),
            len(summary.categories),
            "y" if len(summary.categories) == 1 else "ies",
            summary.status.value,
            len(summary.uncategorised_bug_ids),
        )
        return summary

    def _summary(
        self,
        ordered: Sequence[BugCandidate],
        known: Sequence[KnownCategory],
        members: dict[str, list[str]],
        uncategorised: Sequence[str],
        notes: Sequence[str],
        attempted: int,
    ) -> IssueSummary:
        by_id = {b.bug_id: b for b in ordered}
        rank = {b.bug_id: index for index, b in enumerate(ordered)}
        drafts = []
        for category in known:
            ids = sorted(members.get(name_key(category.name), []), key=rank.__getitem__)
            if not ids:
                continue
            group = [by_id[i] for i in ids]
            drafts.append(
                (
                    category,
                    ids,
                    max((_severity(b) for b in group), key=SEVERITY_RANK.__getitem__),
                    list(dict.fromkeys(q for b in group for q in _questions(b))),
                )
            )
        drafts.sort(key=lambda d: (-SEVERITY_RANK[d[2]], -len(d[3]), d[0].name))
        categories = [
            IssueCategory(
                category_id=f"CAT_{index:03d}",
                name=category.name,
                description=category.description,
                bug_ids=ids,
                severity=severity,
                question_ids=questions,
            )
            for index, (category, ids, severity, questions) in enumerate(drafts, start=1)
        ]
        if not uncategorised:
            status = IssueSummaryStatus.COMPLETE
        elif categories:
            status = IssueSummaryStatus.PARTIAL
        else:
            status = IssueSummaryStatus.UNAVAILABLE
        return IssueSummary(
            created_at=self._now(),
            status=status,
            bugs=len(ordered),
            batches=attempted,
            categories=categories,
            uncategorised_bug_ids=list(uncategorised),
            notes=list(notes),
        )
