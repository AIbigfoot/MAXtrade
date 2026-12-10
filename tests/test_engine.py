"""回测引擎测试：成交规则、T+0/T+1、缺口、费用与端到端已知答案样例。"""
import numpy as np
import pytest

from app.core.engine import run_backtest
from app.core.instruments import identify_instrument
from app.core.models import (
    BacktestConfig, FillPolicy, GridParams, GridType, Side, TradeReason,
)
from conftest import make_bars

ETF = identify_instrument("510300", "沪深300ETF")
STOCK = identify_instrument("600519", "贵州茅台")
T0_ETF = identify_instrument("513100", "纳指ETF")


def params(qty=100):
    return GridParams(lower=90.0, upper=110.0, cells=2,
                      grid_type=GridType.ARITHMETIC, qty_per_grid=qty)


def config(cash=20000.0, **kw):
    return BacktestConfig(initial_cash=cash, **kw)


# ---------------------------------------------------------------- 端到端样例
# 计划文档10.9节：初始2万、网格90/100/110两格、每格100股、ETF T+1、无滑点。
E2E_BARS = [
    (100, 100, 100, 100),  # 日1: 底仓100股@100, 佣金5
    (100, 101, 89, 100),   # 日2: 90买100股; 同K线卖出被禁
    (100, 101, 100, 100),  # 日3: 100卖100股
    (111, 111, 110, 110),  # 日4: 向上缺口, 111卖出底仓100股
]


def test_end_to_end_known_answer():
    result = run_backtest(make_bars(E2E_BARS), params(), config(), ETF)
    trades = result.trades
    assert len(trades) == 4

    t = trades[0]
    assert t.side == Side.INIT_BUY and t.quantity == 100
    assert t.commission == 5.0 and t.cash_after == pytest.approx(9995.0)

    t = trades[1]
    assert t.side == Side.BUY and t.execution_price == pytest.approx(90.0)
    assert t.reason == TradeReason.CROSS
    assert t.cash_after == pytest.approx(990.0) and t.position_after == 200

    t = trades[2]
    assert t.side == Side.SELL and t.execution_price == pytest.approx(100.0)
    assert t.cash_after == pytest.approx(10985.0) and t.position_after == 100

    t = trades[3]
    assert t.side == Side.SELL and t.reason == TradeReason.GAP
    assert t.execution_price == pytest.approx(111.0)  # 缺口按开盘价成交
    assert t.cash_after == pytest.approx(22080.0) and t.position_after == 0

    m = result.metrics
    assert m.total_return == pytest.approx(0.104)          # 10.4%
    assert m.benchmark_return == pytest.approx(0.10)       # 买入持有 110/100-1
    assert m.excess_return == pytest.approx(0.004)
    assert m.total_commission == pytest.approx(20.0)
    assert m.total_stamp_tax == 0.0
    assert m.buy_count == 1 and m.sell_count == 2
    assert m.completed_grid_cycles == 1                    # 底仓卖出不计往返
    assert m.final_equity == pytest.approx(22080.0)
    assert m.max_drawdown == pytest.approx(5 / 20000)      # 期初20000 -> 日1末19995
    # 逐日权益: [19995, 20990, 20985, 22080]
    assert np.allclose(result.equity_values, [19995, 20990, 20985, 22080])


# ---------------------------------------------------------------- 成交假设
def test_cross_vs_touch():
    bars = make_bars([(100, 100, 100, 100), (100, 100, 90, 100)])  # 日2低点恰好触及90
    r_cross = run_backtest(bars, params(), config(fill_policy=FillPolicy.CROSS), ETF)
    r_touch = run_backtest(bars, params(), config(fill_policy=FillPolicy.TOUCH), ETF)
    assert r_cross.metrics.buy_count == 0   # 触及未穿越，不成交
    assert r_touch.metrics.buy_count == 1   # 触及即成交
    assert r_touch.trades[1].execution_price == pytest.approx(90.0)


def test_gap_buy_at_open():
    bars = make_bars([(100, 100, 100, 100), (85, 86, 84, 85)])
    r = run_backtest(bars, params(), config(), ETF)
    buy = r.trades[1]
    assert buy.side == Side.BUY and buy.reason == TradeReason.GAP
    assert buy.execution_price == pytest.approx(85.0)  # 开盘价优于限价90
    assert buy.cash_after == pytest.approx(9995 - 8500 - 5)


def test_same_bar_buy_then_sell_forbidden():
    # 日2: 下穿越90买入后, 盘中反弹至101, 默认禁止同K线卖出
    bars = make_bars([(100, 100, 100, 100), (100, 101, 89, 100)])
    r = run_backtest(bars, params(), config(), ETF)
    assert r.metrics.sell_count == 0
    assert r.trades[-1].position_after == 200


def test_allow_same_bar_sell_uses_old_position_only():
    # 开启同K线卖出后, T+1下也只能卖旧持仓(底仓100股已在日2解冻)
    bars = make_bars([(100, 100, 100, 100), (100, 101, 89, 100)])
    r = run_backtest(bars, params(), config(allow_sell_after_buy_in_same_bar=True), ETF)
    assert r.metrics.sell_count == 1
    assert r.trades[-1].side == Side.SELL
    assert r.trades[-1].position_after == 100  # 卖的是旧底仓, 新买100股仍冻结


# ---------------------------------------------------------------- T+1 阻止与重试
T1_RETRY_BARS = [
    (100, 111, 100, 110),  # 日1: 底仓100股(当日冻结), 盘中触发110卖出
    (112, 112, 111, 111),  # 日2: 开盘112缺口重试卖出
]


def test_t1_blocked_and_retry_next_day():
    bars = make_bars(T1_RETRY_BARS)
    r = run_backtest(bars, params(), config(allow_sell_after_buy_in_same_bar=True), ETF)
    assert r.metrics.blocked_order_count == 1  # 日1底仓冻结, 卖出被阻止
    sell = r.trades[-1]
    assert sell.side == Side.SELL and sell.reason == TradeReason.RETRY
    assert sell.execution_price == pytest.approx(112.0)


def test_t1_default_conservative_no_sell_day1():
    bars = make_bars(T1_RETRY_BARS)
    r = run_backtest(bars, params(), config(), ETF)  # 默认同K线买后禁卖
    assert r.metrics.blocked_order_count == 0  # 同K线禁卖直接跳过, 不记blocked
    assert r.metrics.sell_count == 1           # 日2开盘缺口卖出
    assert r.trades[-1].reason == TradeReason.GAP


def test_t0_intraday_roundtrip_across_bars():
    # T+0 ETF 同一交易日分钟K线: 09:31买入90, 09:32即可卖出100
    bars = make_bars([
        (100, 100, 100, 100),  # 09:30 底仓
        (100, 101, 89, 100),   # 09:31 买@90, 同K线禁卖
        (100, 101, 100, 100),  # 09:32 卖@100
    ], symbol="513100", same_day=True)
    r = run_backtest(bars, params(), config(), T0_ETF)
    assert r.metrics.buy_count == 1 and r.metrics.sell_count == 1
    assert r.metrics.completed_grid_cycles == 1
    assert r.metrics.final_cash == pytest.approx(10985.0)


def test_stock_stamp_tax_on_sell():
    r = run_backtest(make_bars(E2E_BARS), params(), config(), STOCK)
    sells = [t for t in r.trades if t.side == Side.SELL]
    assert sells[0].stamp_tax == 5.0                       # 10000*0.0005
    assert sells[1].stamp_tax == round(11100 * 0.0005, 2)  # 5.55
    buys = [t for t in r.trades if t.side != Side.SELL]
    assert all(t.stamp_tax == 0.0 for t in buys)           # 买入不收印花税


def test_insufficient_cash_blocked_never_negative():
    bars = make_bars([(100, 100, 100, 100), (100, 101, 89, 100)])
    r = run_backtest(bars, params(), config(cash=15000.0), ETF)
    assert r.metrics.blocked_order_count == 1  # 买90需9005, 底仓后仅剩4995
    assert r.metrics.buy_count == 0
    assert r.metrics.final_cash == pytest.approx(4995.0)
    assert all(t.cash_after >= 0 for t in r.trades)


def test_breakout_above_upper_no_short():
    # 价格持续在上限之上: 底仓逐步清空后不做空、不追买
    bars = make_bars([(100, 100, 100, 100), (115, 116, 114, 115), (116, 117, 115, 116)])
    r = run_backtest(bars, params(), config(), ETF)
    assert r.metrics.final_position == 0
    assert r.metrics.buy_count == 0
    assert all(t.quantity >= 0 for t in r.trades)


def test_breakdown_below_lower_full_position_no_margin():
    # 价格持续低于下限: 买满网格后不再加仓
    bars = make_bars([(100, 100, 100, 100), (88, 89, 87, 88), (85, 86, 84, 85)])
    r = run_backtest(bars, params(), config(cash=100000.0), ETF)
    assert r.metrics.final_position == 200  # 两格各100股
    assert r.metrics.buy_count == 1         # 仅格0买入一次, 底仓已有格1


def test_random_bars_invariants():
    rng = np.random.default_rng(42)
    ohlc = []
    price = 100.0
    for _ in range(60):
        o = price
        c = o * (1 + rng.normal(0, 0.02))
        h = max(o, c) * (1 + abs(rng.normal(0, 0.01)))
        l = min(o, c) * (1 - abs(rng.normal(0, 0.01)))
        ohlc.append((o, h, l, c))
        price = c
    r = run_backtest(make_bars(ohlc), params(), config(cash=50000.0), ETF)
    assert all(t.cash_after >= 0 for t in r.trades)
    assert all(t.position_after >= 0 for t in r.trades)
    assert r.metrics.final_equity > 0
    assert len(r.equity_values) == 60
