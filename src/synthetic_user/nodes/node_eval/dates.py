"""The "today" a node run was given vs the trace's current date (D278): exact facts only.

The trace's ``current_date`` is the product's declared today; the Node Judge judges date windows
(last month, last N complete months, year to date) against it. A run may have been given another
date - ``current_date_paths`` in the node information say where a run holds it, e.g.
``input.current_date``. Such a run's date windows follow ITS date: the judge is told so in the
prompt and the difference is reported as a ``trace_current_date_mismatch``, never as the node's
error. A trace date more than one day from the moment the question was asked (more than any
time-zone difference) is reported as stale. Dates are compared only when both are ISO dates
(``YYYY-MM-DD``, optionally with a time); anything else is listed as not comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from synthetic_user.models.node_eval import NodeRun
from synthetic_user.nodes.node_eval.checks import run_document, values_at

# Days between the trace's date and the UTC date the question was asked beyond which the
# trace's date is stale: local dates lie within one day of the UTC date (UTC-12 .. UTC+14).
TIME_ZONE_SPREAD_DAYS = 1


@dataclass(frozen=True)
class GivenDate:
    path: str
    given: date


@dataclass
class DateFacts:
    trace_date: date | None
    # run seq -> the date it was given, for runs given another date than the trace's
    given: dict[int, GivenDate] = field(default_factory=dict)
    stale: str | None = None  # why the trace's date is stale
    present: set[str] = field(default_factory=set)  # configured paths found in some run
    unreadable: list[str] = field(default_factory=list)  # "path = value": not an ISO date


def iso_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip()).date()
    except ValueError:
        return None


def date_facts(
    trace_current_date: str | None,
    runs: Sequence[NodeRun],
    paths: Sequence[str],
    asked_at: datetime | None,
) -> DateFacts:
    facts = DateFacts(trace_date=iso_date(trace_current_date))
    if trace_current_date and facts.trace_date is None:
        facts.unreadable.append(f"current_date = {trace_current_date!r}")
    if facts.trace_date is not None and asked_at is not None:
        asked = asked_at.astimezone(UTC)
        apart = abs((facts.trace_date - asked.date()).days)
        if apart > TIME_ZONE_SPREAD_DAYS:
            facts.stale = (
                f"the trace's current date {facts.trace_date.isoformat()} is {apart} days from "
                f"when the question was asked ({asked:%Y-%m-%d %H:%M} UTC), more than any "
                "time-zone difference: the product's today looks stale, so date windows judged "
                "against it may not be the user's"
            )
    for run in runs:
        document = run_document(run)
        for path in paths:
            values = values_at(document, path)
            if not values:
                continue
            facts.present.add(path)
            given = iso_date(values[0])
            if given is None:
                facts.unreadable.append(f"{path} = {values[0]!r}")
            elif facts.trace_date is not None and given != facts.trace_date:
                facts.given[run.seq] = GivenDate(path, given)
            break
    return facts
