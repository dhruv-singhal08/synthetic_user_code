"""The run's bugs grouped into categories for product managers (issue_summary.json, D265).

Categories are not predefined: the LLM forms them from the run's own bugs, in batches. Code
checks every assignment and computes the severity and affected questions of each category.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field

from synthetic_user.models.base import NonEmptyStr, StrictModel
from synthetic_user.models.evaluation import Severity


class IssueSummaryStatus(StrEnum):
    COMPLETE = "complete"  # every bug is in a category
    PARTIAL = "partial"  # a later batch failed: its bugs (and the rest) are uncategorised
    UNAVAILABLE = "unavailable"  # the first batch failed: no categories


class IssueCategory(StrictModel):
    category_id: NonEmptyStr = Field(pattern=r"^CAT_\d{3,}$")
    name: NonEmptyStr
    description: NonEmptyStr
    bug_ids: list[NonEmptyStr] = Field(min_length=1)
    severity: Severity  # the most severe of its bugs (code)
    question_ids: list[NonEmptyStr] = Field(default_factory=list)  # every affected question


class IssueSummary(StrictModel):
    created_at: datetime
    status: IssueSummaryStatus
    bugs: int = Field(ge=0)
    batches: int = Field(ge=0)  # LLM batches attempted
    categories: list[IssueCategory] = Field(default_factory=list)
    uncategorised_bug_ids: list[NonEmptyStr] = Field(default_factory=list)
    # Why bugs are uncategorised (the failed batch and its error); empty when complete.
    notes: list[NonEmptyStr] = Field(default_factory=list)
