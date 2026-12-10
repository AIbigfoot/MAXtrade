"""网格回测引擎（独立格仓位模型）。

核心规则：
- 格 i 在 buy_prices[i]=prices[i] 买入、sell_prices[i]=prices[i+1] 卖出，各格独立状态。
- 底仓：首根K线开盘价 P0，sell_price > P0 的格持有，一次汇总买入并计佣金；
  底仓不足资金时抛 ValueError（上层应已用 max_capital_required 预过滤）。
- K线路径：阳线 O-L-H-C，阴线 O-H-L-C（PathPolicy.REVERSED 取反，用于敏感性测试）。
- 成交假设：CROSS 穿越成交（默认）/ TOUCH 触及成交。
  向下段(a→b)：买单 b < buy <= a（TOUCH 为 b <= buy <= a），按买价降序成交；
  向上段(a→b)：卖单 a <= sell < b（TOUCH 为 a <= sell <= b），按卖价升序成交。
- 开盘缺口：先卖后买。卖 open > sell（TOUCH >=），买 open < buy（TOUCH <=），按开盘价成交。
- 防未来函数：同一根K线内发生买入（含底仓初始化）后，本K线不再执行卖出（默认）。
- T+1：当日买入（含底仓）不可卖，新交易日解冻；可卖不足的卖单保留并记 blocked，
  后续开盘缺口规则天然重试。T+0 品种全仓可卖，但仍受同K线买后禁卖约束。
- 费用：佣金万2.5最低5元逐单收取，印花税卖出仅股票，滑点不利方向，金额分位舍入。
- 现金不足：跳过该单记 blocked，不隐式借款；持仓、现金永不为负。
"""
from __future__ import annotations

import numpy as np

from .grid import build_prices, commission_of, initial_holding_mask, round2
from .metrics import compute_metrics
from .models import (
    BacktestConfig, BacktestResult, BarData, FillPolicy, GridParams,
    InstrumentInfo, PathPolicy, Settlement, Side, Trade, TradeReason,
)


def run_backtest(
    bars: BarData, params: GridParams, config: BacktestConfig, inst: InstrumentInfo,
) -> BacktestResult:
    prices = build_prices(params)
    buy_prices = prices[:-1].copy()
    sell_prices = prices[1:].copy()
    n = params.cells
    qty = params.qty_per_grid
    if qty <= 0 or qty % inst.lot_size != 0:
        raise ValueError(f"每格数量必须为{inst.lot_size}的整数倍: {qty}")

    o, h, l, c = bars.open, bars.high, bars.low, bars.close
    ts, day_ids = bars.timestamps, bars.day_ids
    slip = config.slippage_bps / 10000.0
    cross = config.fill_policy == FillPolicy.CROSS
    t1 = inst.settlement == Settlement.T1
    allow_same_bar_sell = config.allow_sell_after_buy_in_same_bar

    holding = np.zeros(n, dtype=bool)
    cycle_armed = np.zeros(n, dtype=bool)  # 盘中/缺口买入标记，卖出时计一次完整往返
    order_buy_desc = np.argsort(-buy_prices)   # 买单按价格降序
    order_sell_asc = np.argsort(sell_prices)   # 卖单按价格升序

    cash = float(config.initial_cash)
    frozen = 0  # T+1 当日买入冻结数量
    blocked = 0
    cycles = 0
    blocked_cells: set[int] = set()
    trades: list[Trade] = []
    warnings: list[str] = []

    equity = np.empty(len(bars), dtype=np.float64)
    position_values = np.empty(len(bars), dtype=np.float64)

    def position() -> int:
        return int(holding.sum()) * qty

    def sellable() -> int:
        return position() - frozen if t1 else position()

    def do_buy(i: int, k: int, trigger: float, exec_base: float, reason: TradeReason) -> bool:
        nonlocal cash, frozen, blocked
        was_retry = i in blocked_cells
        exec_price = exec_base * (1 + slip)
        turnover = exec_price * qty
        comm = commission_of(turnover, inst)
        cost = turnover + comm
        if cash + 1e-9 < cost:
            blocked += 1
            blocked_cells.add(i)
            return False
        cash -= cost
        holding[i] = True
        cycle_armed[i] = True
        if t1:
            frozen += qty
        blocked_cells.discard(i)
        trades.append(Trade(
            timestamp=int(ts[k]), day_id=int(day_ids[k]), cell_index=i, side=Side.BUY,
            trigger_price=trigger, execution_price=exec_price, quantity=qty,
            turnover=turnover, commission=comm, stamp_tax=0.0,
            cash_after=cash, position_after=position(), sellable_after=sellable(),
            reason=TradeReason.RETRY if was_retry else reason,
        ))
        return True

    def do_sell(i: int, k: int, trigger: float, exec_base: float, reason: TradeReason) -> bool:
        nonlocal cash, blocked, cycles
        if t1 and sellable() < qty:
            blocked += 1
            blocked_cells.add(i)
            return False
        was_retry = i in blocked_cells
        exec_price = exec_base * (1 - slip)
        turnover = exec_price * qty
        comm = commission_of(turnover, inst)
        tax = round2(turnover * inst.sell_stamp_tax_rate)
        cash += turnover - comm - tax
        holding[i] = False
        if cycle_armed[i]:
            cycles += 1
            cycle_armed[i] = False
        blocked_cells.discard(i)
        trades.append(Trade(
            timestamp=int(ts[k]), day_id=int(day_ids[k]), cell_index=i, side=Side.SELL,
            trigger_price=trigger, execution_price=exec_price, quantity=qty,
            turnover=turnover, commission=comm, stamp_tax=tax,
            cash_after=cash, position_after=position(), sellable_after=sellable(),
            reason=TradeReason.RETRY if was_retry else reason,
        ))
        return True

    prev_day = -1
    for k in range(len(bars)):
        # 新交易日：T+1 冻结解冻
        if day_ids[k] != prev_day:
            frozen = 0
            prev_day = day_ids[k]
        bar_bought = False
        open_k = float(o[k])

        # 首根K线：底仓初始化（一次汇总订单）
        if k == 0:
            holding[:] = initial_holding_mask(prices, open_k)
            n_held = int(holding.sum())
            if n_held > 0:
                init_qty = n_held * qty
                exec_price = open_k * (1 + slip)
                turnover = exec_price * init_qty
                comm = commission_of(turnover, inst)
                cost = turnover + comm
                if cash + 1e-9 < cost:
                    raise ValueError(
                        f"资金不足以建立底仓: 需要{cost:.2f}, 可用{cash:.2f}")
                cash -= cost
                if t1:
                    frozen = init_qty
                bar_bought = True
                trades.append(Trade(
                    timestamp=int(ts[0]), day_id=int(day_ids[0]), cell_index=-1,
                    side=Side.INIT_BUY, trigger_price=open_k, execution_price=exec_price,
                    quantity=init_qty, turnover=turnover, commission=comm, stamp_tax=0.0,
                    cash_after=cash, position_after=position(), sellable_after=sellable(),
                    reason=TradeReason.INITIALIZE,
                ))

        # 开盘缺口：先卖后买
        for i in order_sell_asc:
            if not holding[i]:
                continue
            sp = sell_prices[i]
            if (open_k > sp) if cross else (open_k >= sp):
                do_sell(i, k, sp, open_k, TradeReason.GAP)
        for i in order_buy_desc:
            if holding[i]:
                continue
            bp = buy_prices[i]
            if (open_k < bp) if cross else (open_k <= bp):
                if do_buy(i, k, bp, open_k, TradeReason.GAP):
                    bar_bought = True

        # 盘中路径
        if config.path_policy == PathPolicy.CANDLE:
            up_candle = c[k] >= o[k]
        else:
            up_candle = c[k] < o[k]
        path = (open_k, float(l[k]), float(h[k]), float(c[k])) if up_candle \
            else (open_k, float(h[k]), float(l[k]), float(c[k]))
        for a, b in zip(path[:-1], path[1:]):
            if b < a:  # 向下段：只处理买单
                for i in order_buy_desc:
                    if holding[i]:
                        continue
                    bp = buy_prices[i]
                    in_range = (b < bp <= a) if cross else (b <= bp <= a)
                    if in_range:
                        if do_buy(i, k, bp, bp, TradeReason.CROSS):
                            bar_bought = True
            elif b > a:  # 向上段：只处理卖单
                if bar_bought and not allow_same_bar_sell:
                    continue
                for i in order_sell_asc:
                    if not holding[i]:
                        continue
                    sp = sell_prices[i]
                    in_range = (a <= sp < b) if cross else (a <= sp <= b)
                    if in_range:
                        do_sell(i, k, sp, sp, TradeReason.CROSS)

        pos_val = position() * float(c[k])
        position_values[k] = pos_val
        equity[k] = cash + pos_val

    if blocked > 0:
        warnings.append(f"共{blocked}次订单因T+1可卖不足或资金不足被阻止（保留至后续重试）")

    metrics = compute_metrics(
        equity_ts=ts, equity=equity, day_ids=day_ids,
        initial_cash=config.initial_cash, open_first=float(o[0]), close_last=float(c[-1]),
        trades=trades, position_values=position_values,
        completed_cycles=cycles, blocked_orders=blocked,
        risk_free_rate=config.risk_free_rate,
    )
    return BacktestResult(
        params=params, config=config, instrument=inst, data_hash=bars.data_hash,
        metrics=metrics, equity_timestamps=ts.copy(), equity_values=equity,
        trades=trades, warnings=warnings,
    )
