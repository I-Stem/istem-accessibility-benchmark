"""Date arithmetic for tasks: business days, closures and cut-off times.

Every deadline in a task is computed here from the task's facts, never typed in by hand.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


class Calendar:
    """Which days an organisation works: its working weekdays minus its closure days."""

    def __init__(self, business_days: list[str], closed: list[date] | None = None):
        self.weekdays = {WEEKDAYS[d] for d in business_days}
        self.closed = set(closed or [])

    def is_business_day(self, day: date) -> bool:
        return day.weekday() in self.weekdays and day not in self.closed

    def next_business_day(self, day: date) -> date:
        """The first business day strictly after `day`."""
        day += timedelta(days=1)
        while not self.is_business_day(day):
            day += timedelta(days=1)
        return day

    def previous_business_day(self, day: date) -> date:
        """The last business day strictly before `day`."""
        day -= timedelta(days=1)
        while not self.is_business_day(day):
            day -= timedelta(days=1)
        return day

    def add_business_days(self, day: date, count: int) -> date:
        """The business day that is `count` business days after `day`."""
        for _ in range(count):
            day = self.next_business_day(day)
        return day

    def business_days_between(self, first: date, last: date) -> int:
        """How many full business days lie strictly between two days."""
        count, day = 0, first + timedelta(days=1)
        while day < last:
            count += self.is_business_day(day)
            day += timedelta(days=1)
        return count


def received_on(calendar: Calendar, when: datetime, cutoff: time | None) -> date:
    """The day a request made at `when` counts as received.

    It counts the same day if that is a business day and the time is at or before the cut-off.
    Otherwise it counts on the next business day.
    """
    if calendar.is_business_day(when.date()) and (cutoff is None or when.time() <= cutoff):
        return when.date()
    return calendar.next_business_day(when.date())


def latest_receipt_before(calendar: Calendar, event: date, full_business_days: int) -> date:
    """The last business day on which a request can be received so that at least
    `full_business_days` full business days lie between that day and the event day."""
    day = calendar.previous_business_day(event)
    while calendar.business_days_between(day, event) < full_business_days:
        day = calendar.previous_business_day(day)
    return day


def parse_date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def parse_time(value) -> time:
    if isinstance(value, time):
        return value
    if isinstance(value, int):   # YAML reads 15:00 without quotes as the number 900
        return time(value // 60, value % 60)
    hours, minutes = str(value).split(":")[:2]
    return time(int(hours), int(minutes))
