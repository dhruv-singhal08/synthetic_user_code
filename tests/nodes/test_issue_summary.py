"""The issue categoriser (D265): bugs -> PM categories in batches, checked by code."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from synthetic_user.core.config import IssueSummarySettings
from synthetic_user.core.exceptions import LLMProviderError
from synthetic_user.llm.fake import FakeLLMClient
from synthetic_user.models.evaluation import BugCandidate, BugOccurrence, Severity
from synthetic_user.models.issues import IssueSummaryStatus
from synthetic_user.models.product import ProductDescription
from synthetic_user.nodes.evaluator.issue_summary import IssueCategoriser

NOW = datetime(2026, 11, 25, tzinfo=UTC)
PRODUCT = ProductDescription(
    product_id="p", product_version="1", name="Spend assistant", description="Answers spend asks."
)


def _bug(n: int, severity: str, questions: int = 1) -> BugCandidate:
    occurrences = [
        BugOccurrence(
            question_id=f"Q_{n}{q}",
            scenario_id="SCN_001",
            execution_id=f"EXE_{n}{q}",
            reproduction_question="ask",
            finding_ids=[f"F_{n:03d}"],
        )
        for q in range(questions)
    ]
    return BugCandidate(
        bug_id=f"BUG_{n:03d}",
        title=f"bug {n}",
        description="d",
        reproduction_question="ask",
        product_id="p",
        question_id=occurrences[0].question_id,
        scenario_id="SCN_001",
        execution_id=occurrences[0].execution_id,
        finding_ids=[f"F_{n:03d}"],
        severity=Severity(severity),
        expected_behavior="the requested period",
        actual_behavior="another period",
        occurrences=occurrences,
    )


def _categoriser(llm: FakeLLMClient, batch_size: int = 25, max_categories: int = 8) -> Any:
    return IssueCategoriser(
        llm,
        IssueSummarySettings(batch_size=batch_size, max_categories=max_categories),
        logging.getLogger("test"),
        max_retries=1,
        now=lambda: NOW,
    )


def _reply(new: list[str], assignments: dict[str, str]) -> dict[str, Any]:
    return {
        "new_categories": [{"name": n, "description": f"{n} happens."} for n in new],
        "assignments": [{"bug_id": b, "category": c} for b, c in assignments.items()],
    }


async def test_batches_reuse_earlier_categories_and_code_computes_the_rest() -> None:
    bugs = [_bug(1, "low"), _bug(2, "high", questions=2), _bug(3, "medium")]
    llm = FakeLLMClient(
        [
            # sorted: BUG_002 (high), BUG_003 (medium) first
            _reply(
                ["Wrong period", "Missing parts"],
                {"BUG_002": "Wrong period", "BUG_003": "Missing parts"},
            ),
            _reply([], {"BUG_001": "wrong  PERIOD"}),  # reuse: case and spacing ignored
        ]
    )
    summary = await _categoriser(llm, batch_size=2).categorise(bugs, PRODUCT)

    assert summary.status is IssueSummaryStatus.COMPLETE and summary.batches == 2
    first, second = summary.categories
    assert (first.category_id, first.name, first.severity) == ("CAT_001", "Wrong period", "high")
    assert first.bug_ids == ["BUG_002", "BUG_001"]
    assert first.question_ids == ["Q_20", "Q_21", "Q_10"]
    assert (second.name, second.bug_ids, second.severity) == (
        "Missing parts",
        ["BUG_003"],
        "medium",
    )
    first_prompt, second_prompt = (c.user for c in llm.calls)
    assert '"bug_id": "BUG_002"' in first_prompt and "BUG_001" not in first_prompt
    assert "none yet" in first_prompt
    # the later batch sees the categories so far, with their descriptions
    assert '"name": "Wrong period", "description": "Wrong period happens."' in second_prompt
    assert '"bug_id": "BUG_001"' in second_prompt and "BUG_002" not in second_prompt


async def test_invalid_assignments_are_retried_with_feedback() -> None:
    bugs = [_bug(1, "high"), _bug(2, "high")]
    llm = FakeLLMClient(
        [
            _reply(["A", "Unused"], {"BUG_001": "A", "BUG_009": "A", "BUG_002": "Nope"}),
            _reply(["A"], {"BUG_001": "A", "BUG_002": "A"}),
        ]
    )
    summary = await _categoriser(llm).categorise(bugs, PRODUCT)

    assert [c.bug_ids for c in summary.categories] == [["BUG_001", "BUG_002"]]
    retry = llm.calls[1].user
    assert "BUG_009 is not a bug of this batch" in retry
    assert 'uses category "Nope"' in retry
    assert 'new category "Unused" has no bug' in retry


async def test_category_cap_and_existing_names_are_enforced() -> None:
    bugs = [_bug(1, "high"), _bug(2, "medium")]
    llm = FakeLLMClient(
        [
            _reply(["A"], {"BUG_001": "A"}),
            _reply(["a", "B"], {"BUG_002": "B"}),  # repeats "A" and exceeds the cap of 1
            _reply([], {"BUG_002": "A"}),
        ]
    )
    summary = await _categoriser(llm, batch_size=1, max_categories=1).categorise(bugs, PRODUCT)

    assert [(c.name, c.bug_ids) for c in summary.categories] == [("A", ["BUG_001", "BUG_002"])]
    second = llm.calls[1].user
    assert "the limit is reached" in second
    retry = llm.calls[2].user
    assert 'new category "a" already exists' in retry and "at most 0 may be" in retry


async def test_a_failed_first_batch_leaves_every_bug_uncategorised() -> None:
    bugs = [_bug(1, "high"), _bug(2, "low")]
    llm = FakeLLMClient([LLMProviderError("provider down")])
    summary = await _categoriser(llm, batch_size=1).categorise(bugs, PRODUCT)

    assert summary.status is IssueSummaryStatus.UNAVAILABLE and summary.categories == []
    assert summary.uncategorised_bug_ids == ["BUG_001", "BUG_002"]
    assert "batch 1 failed" in summary.notes[0] and "provider down" in summary.notes[0]
    assert len(llm.calls) == 1  # no later batch is attempted


async def test_a_failed_later_batch_keeps_the_earlier_categories() -> None:
    bugs = [_bug(1, "high"), _bug(2, "medium"), _bug(3, "low")]
    llm = FakeLLMClient([_reply(["A"], {"BUG_001": "A"}), {"assignments": []}, {"x": 1}])
    summary = await _categoriser(llm, batch_size=1).categorise(bugs, PRODUCT)

    assert summary.status is IssueSummaryStatus.PARTIAL and summary.batches == 2
    assert [c.bug_ids for c in summary.categories] == [["BUG_001"]]
    assert summary.uncategorised_bug_ids == ["BUG_002", "BUG_003"]
    assert len(llm.calls) == 3  # batch 2 and its one retry; batch 3 is not attempted


async def test_no_bugs_means_no_call() -> None:
    llm = FakeLLMClient([])
    summary = await _categoriser(llm).categorise([], PRODUCT)

    assert summary.status is IssueSummaryStatus.COMPLETE and summary.bugs == 0
    assert summary.categories == [] and llm.calls == []
