"""Bar events must carry open, high, low and close on one price scale.

Why: stops and trailing stops compare a bar's high and low with its close
(backtesting/order_manager.py). Real prices are stored unadjusted and split
factors are applied when read, so if the event mixed raw open/high/low with
the adjusted close, a 2-for-1 split would put the close outside its own
high-low range and fire or miss stops on a price that never traded.
"""

from datetime import datetime, timezone

from quantsim.core.database import db_conn
from quantsim.core.database_v2 import init_full_db
from quantsim.core.event_queue import EventQueue
from quantsim.data.data_handler import HistoricalDataHandler
from tests.synthetic_bars import trading_days

RAW = {"open": 200.0, "high": 210.0, "low": 190.0, "close": 205.0}
SPLIT = 0.5  # cumulative split factor in force for this bar (one 2-for-1 split after it)


def _events(db_path):
    init_full_db(db_path)
    day = trading_days(1)[0]
    ts = int(day.timestamp())
    with db_conn(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO raw_bars (asset_id, timestamp, open, high, low, close, volume, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("SPY", ts, RAW["open"], RAW["high"], RAW["low"], RAW["close"], 1_000_000, "test"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO adjustment_factors "
            "(asset_id, effective_date, cumulative_split_factor, cumulative_div_adjustment) "
            "VALUES (?, ?, ?, 0.0)",
            ("SPY", ts, SPLIT),
        )
    q = EventQueue()
    start = datetime.fromtimestamp(ts, tz=timezone.utc)
    handler = HistoricalDataHandler(["SPY"], start, start, q, warmup_bars=0, db_path=db_path)
    handler.update_bars()
    events = []
    while not q.empty():
        events.append(q.get())
    return events


def test_bar_event_prices_share_the_adjusted_scale(tmp_path):
    (event,) = _events(str(tmp_path / "bars.db"))
    assert event.open == RAW["open"] * SPLIT
    assert event.high == RAW["high"] * SPLIT
    assert event.low == RAW["low"] * SPLIT
    assert event.close == RAW["close"] * SPLIT


def test_close_stays_inside_its_own_high_low_range_after_a_split(tmp_path):
    (event,) = _events(str(tmp_path / "bars.db"))
    assert event.low <= event.open <= event.high
    assert event.low <= event.close <= event.high
