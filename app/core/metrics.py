"""回测绩效指标计算。

口径：
- 资金曲线每根K线收盘记录 equity = cash + position*close，计算回撤时包含期初资金点。
- 年化按实际起止日历天数（365）。
- 夏普用日末权益计算日收益，sqrt(252) 年化；零波动返回 None。
- 卡玛 = 年化/最大回撤；最大回撤为0返回 None。
- 基准 = 同期买入持有价格收益 close[-1]/open[0]-1（不含费用）。
"""
from __future__ import annotations

import numpy as np

from .models import Metrics, Side, Trade


def max_drawdown_of(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0, peak, 1.0)
    return float(dd.max())


def sharpe_of(daily_equity: np.ndarray, risk_free_rate: float = 0.0) -> float | None:
    """daily_equity 含期初资金点的日末权益序列。"""
    if len(daily_equity) < 3:
        return None
    rets = np.diff(daily_equity) / daily_equity[:-1]
    if len(rets) < 2:
        return None
    std = float(np.std(rets, ddof=1))
    if std <= 0:
        return None
    rf_daily = risk_free_rate / 252.0
    return float((np.mean(rets) - rf_daily) / std * np.sqrt(252.0))


def compute_metrics(
    equity_ts: np.ndarray,
    equity: np.ndarray,
    day_ids: np.ndarray,
    initial_cash: float,
    open_first: float,
    close_last: float,
    trades: list[Trade],
    position_values: np.ndarray,
    completed_cycles: int,
    blocked_orders: int,
    risk_free_rate: float = 0.0,
) -> Metrics:
    m = Metrics()
    final_equity = float(equity[-1])
    m.final_equity = final_equity
    m.final_cash = float(trades[-1].cash_after) if trades else initial_cash
    m.final_position = int(trades[-1].position_after) if trades else 0
    m.total_return = final_equity / initial_cash - 1.0

    days = max((equity_ts[-1] - equity_ts[0]) / 86400.0, 0.0)
    if days >= 1.0 and 1.0 + m.total_return > 0:
        m.annualized_return = (1.0 + m.total_return) ** (365.0 / days) - 1.0
    elif days >= 1.0:
        m.annualized_return = -1.0

    equity_with_init = np.concatenate(([initial_cash], equity))
    m.max_drawdown = max_drawdown_of(equity_with_init)
    m.calmar = (m.annualized_return / m.max_drawdown) \
        if m.annualized_return is not None and m.max_drawdown > 0 else None

    # 日末权益（含期初点）
    _, last_idx = np.unique(day_ids[::-1], return_index=True)
    day_last = np.sort(len(day_ids) - 1 - last_idx)
    daily_equity = np.concatenate(([initial_cash], equity[day_last]))
    m.sharpe = sharpe_of(daily_equity, risk_free_rate)

    m.benchmark_return = float(close_last / open_first - 1.0)
    m.excess_return = m.total_return - m.benchmark_return

    m.buy_count = sum(1 for t in trades if t.side == Side.BUY)
    m.sell_count = sum(1 for t in trades if t.side == Side.SELL)
    m.completed_grid_cycles = completed_cycles
    m.blocked_order_count = blocked_orders
    m.total_commission = float(sum(t.commission for t in trades))
    m.total_stamp_tax = float(sum(t.stamp_tax for t in trades))
    m.turnover = float(sum(t.turnover for t in trades))
    with np.errstate(divide="ignore", invalid="ignore"):
        exposure = np.where(equity > 0, position_values / equity, 0.0)
    m.position_exposure = float(np.mean(exposure))
    return m
