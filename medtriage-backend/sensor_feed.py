"""
Simulated sensor feed. There is NO real device: the feed re-sends each synthetic bed's stored reading on a
fixed interval, so the screens can show how old a reading is and what happens when a signal is lost.

A bed whose scenario has "no_signal_for_min" (synthetic_scenarios.py) lost its signal that many minutes before
the backend started; from then on its last known reading simply gets older.
"""

from __future__ import annotations

import time
import zlib
from datetime import datetime, timezone
from typing import Optional

from synthetic_scenarios import FEED

SOURCE = "simulated sensor feed"
INTERVAL_S = 30
_STARTED = time.time()


def state(raw: dict, now: Optional[float] = None) -> dict:
    """{"status": "live" | "no_signal", "lastReadingAt": ISO time, "source": ...} for one bed."""
    now = time.time() if now is None else now
    lost = FEED.get(raw.get("scenario_id") or "", {}).get("no_signal_for_min")
    if lost is not None:
        last, status = _STARTED - 60 * lost, "no_signal"
    else:
        offset = zlib.crc32(str(raw["id"]).encode()) % INTERVAL_S  # beds do not all report at the same second
        last, status = now - (now + offset) % INTERVAL_S, "live"
    return {"status": status, "lastReadingAt": datetime.fromtimestamp(last, timezone.utc).isoformat(timespec="seconds"),
            "intervalS": INTERVAL_S, "source": SOURCE}
