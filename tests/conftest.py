"""测试公共工具：合成K线构造。"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.models import BarData, Frequency  # noqa: E402

_TZ = timezone(timedelta(hours=8))


def make_bars(ohlc: list[tuple[float, float, float, float]],
              symbol: str = "510300",
              same_day: bool = False,
              start: datetime = datetime(2026, 1, 5, 9, 30)) -> BarData:
    """由 (开,高,低,收) 序列构造合成K线。默认每日一根；same_day=True 时每分钟一根同一交易日。"""
    n = len(ohlc)
    ts, days = [], []
    for k in range(n):
        dt = start + (timedelta(minutes=k) if same_day else timedelta(days=k))
        dt = dt.replace(tzinfo=_TZ)
        ts.append(int(dt.timestamp()))
        days.append(int(dt.strftime("%Y%m%d")))
    arr = np.array(ohlc, dtype=np.float64)
    return BarData(
        symbol=symbol, frequency=Frequency.DAILY, adjust="qfq",
        timestamps=np.array(ts, dtype=np.int64),
        day_ids=np.array(days, dtype=np.int32),
        open=arr[:, 0].copy(), high=arr[:, 1].copy(),
        low=arr[:, 2].copy(), close=arr[:, 3].copy(),
    )
