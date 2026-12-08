"""Clock control for the docci check (final report), not a mitigation we propose.

CLOCK=frozen: every test runs inside freezegun.freeze_time at a fixed instant, so two saves of one workbook see the same
time. CLOCK=tick: every read of the clock advances it by 2 seconds (freeze_time auto_tick_seconds=2), so two saves always
straddle a 2 second ZIP timestamp boundary. If the docci flips come from the save time, frozen removes them and tick
makes them fail every run. The mode is read from clock_mode.txt next to this file.
"""
import os

import pytest
from freezegun import freeze_time

_MODE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "clock_mode.txt")).read().strip()


@pytest.fixture(autouse=True)
def _clock():
    kw = {"auto_tick_seconds": 2} if _MODE == "tick" else {}
    with freeze_time("2026-01-01 12:00:00", **kw):
        yield
