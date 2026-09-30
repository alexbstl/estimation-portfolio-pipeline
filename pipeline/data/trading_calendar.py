"""When a week's bar is finished: the NYSE full-day holidays that fall on a weekday.

The weekly panel labels each week by its Friday and takes the week's last
close (``universe.compute_returns``). A panel that ends on a Thursday therefore
has a final row labelled with the coming Friday that holds only four days —
unless that Friday is a market holiday, in which case Thursday *is* the week's
last trading day and the bar is complete (audit A10). Telling the two apart
needs the exchange calendar, and this module is the one statement of it.

The rules are the NYSE's regular full-day closures: New Year's Day (Sunday
moves to Monday; a Saturday New Year's Day is not observed on the Friday
before), Martin Luther King Jr. Day, Presidents' Day, Good Friday, Memorial
Day, Juneteenth (from 2022), Independence Day, Labor Day, Thanksgiving and
Christmas (weekend dates move to the nearest weekday). One-off closures
(national days of mourning, Hurricane Sandy) are not listed: missing one can
only make a complete final week look incomplete, which drops a week rather
than admitting a partial one.
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday,
)


class NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01",
                observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


WEEK_ANCHOR = "W-FRI"


def week_label(date) -> pd.Timestamp:
    """The Friday that labels the week ``date`` falls in (the weekly panel's index)."""
    date = pd.Timestamp(date).normalize()
    return date + pd.offsets.Week(weekday=4) if date.weekday() != 4 else date


def is_trading_day(date) -> bool:
    """A weekday that is not an NYSE full-day holiday."""
    date = pd.Timestamp(date).normalize()
    if date.weekday() >= 5:
        return False
    return len(NYSEHolidayCalendar().holidays(date, date)) == 0


def incomplete_week(daily_index: pd.DatetimeIndex) -> pd.Timestamp | None:
    """The label of the panel's last week if its bar is unfinished, else None.

    The last week is complete when no trading day remains in it after the
    panel's last date: the panel ends on the Friday, or on the day before a
    holiday that closes out the week (Thursday before Good Friday).
    """
    if len(daily_index) == 0:
        return None
    last = pd.Timestamp(daily_index[-1]).normalize()
    label = week_label(last)
    remaining = pd.bdate_range(last + pd.Timedelta(days=1), label)
    return label if any(is_trading_day(day) for day in remaining) else None
