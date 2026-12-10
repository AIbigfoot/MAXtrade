"""网格价格序列生成、间距换算与资金可行性。

网格定义：格数 N，价格点 N+1 个 prices[0..N]。
格 i 在 prices[i] 买入、prices[i+1] 卖出，每格固定 qty_per_grid 股。
底仓：首根K线开盘价 P0，卖出价 prices[i+1] > P0 的格持有底仓。
"""
from __future__ import annotations

import math

import numpy as np

from .models import BacktestConfig, GridParams, GridType, InstrumentInfo


def build_prices(params: GridParams, tick_size: float | None = None) -> np.ndarray:
    """生成 N+1 个严格递增的价格点。非法参数抛 ValueError。"""
    if not (0 < params.lower < params.upper):
        raise ValueError(f"上下限非法: lower={params.lower}, upper={params.upper}")
    if params.cells < 1:
        raise ValueError(f"格数必须>=1: {params.cells}")
    n = params.cells
    if params.grid_type == GridType.ARITHMETIC:
        prices = params.lower + (params.upper - params.lower) * np.arange(n + 1) / n
    else:
        ratio = (params.upper / params.lower) ** (1.0 / n)
        prices = params.lower * ratio ** np.arange(n + 1)
    # 消除浮点误差，强制端点精确
    prices[0] = params.lower
    prices[-1] = params.upper
    if tick_size:
        prices = np.round(prices / tick_size) * tick_size
        prices[0] = params.lower
        prices[-1] = params.upper
        if len(np.unique(prices)) != n + 1:
            raise ValueError("按最小报价单位取整后价格点重复，请减少格数或扩大区间")
    if np.any(np.diff(prices) <= 0):
        raise ValueError("价格点必须严格递增")
    return prices


def cells_from_step(lower: float, upper: float, grid_type: GridType, step: float) -> int:
    """由目标间距（等差为元，等比为每格比例如0.01）反推格数，保证上限精确命中。"""
    if step <= 0:
        raise ValueError("间距必须为正")
    if grid_type == GridType.ARITHMETIC:
        n = int(round((upper - lower) / step))
    else:
        if not (0 < step < 1):
            raise ValueError("等比网格间距应为(0,1)的每格比例")
        n = int(round(math.log(upper / lower) / math.log1p(step)))
    return max(1, n)


def initial_holding_mask(prices: np.ndarray, p0: float) -> np.ndarray:
    """底仓掩码：卖出价 prices[i+1] > P0 的格持有。长度 N。"""
    return prices[1:] > p0


def commission_of(turnover: float, inst: InstrumentInfo) -> float:
    """佣金：比例与最低佣金取大，分位四舍五入（非银行家舍入）。"""
    return round2(max(turnover * inst.commission_rate, inst.min_commission))


def round2(x: float) -> float:
    return math.floor(x * 100 + 0.5) / 100.0


def buy_cost(price: float, qty: int, inst: InstrumentInfo, slippage_bps: float = 0.0) -> float:
    """买入总成本（成交额+佣金），含不利方向滑点。"""
    exec_price = price * (1 + slippage_bps / 10000.0)
    turnover = exec_price * qty
    return turnover + commission_of(turnover, inst)


def sell_proceeds(price: float, qty: int, inst: InstrumentInfo, slippage_bps: float = 0.0) -> float:
    """卖出净收入（成交额-佣金-印花税）。"""
    exec_price = price * (1 - slippage_bps / 10000.0)
    turnover = exec_price * qty
    return turnover - commission_of(turnover, inst) - round2(turnover * inst.sell_stamp_tax_rate)


def max_capital_required(
    prices: np.ndarray, p0: float, qty: int,
    inst: InstrumentInfo, slippage_bps: float = 0.0,
) -> float:
    """资金可行性：底仓买入 + 所有空仓格在各自买入价买入的总成本（含费用滑点）。

    底仓格以 P0 成交，空仓格以各自 prices[i] 成交。
    """
    holding = initial_holding_mask(prices, p0)
    total = 0.0
    n_held = int(holding.sum())
    if n_held > 0:
        total += buy_cost(p0, qty * n_held, inst, slippage_bps)  # 底仓为一次汇总订单
    for i in range(len(prices) - 1):
        if not holding[i]:
            total += buy_cost(prices[i], qty, inst, slippage_bps)
    return total


def auto_qty_per_grid(
    prices: np.ndarray, p0: float, initial_cash: float,
    inst: InstrumentInfo, slippage_bps: float = 0.0,
) -> int:
    """资金自适应每格股数：取满足资金可行性的最大 lot_size 整数倍。不足返回0。"""
    lot = inst.lot_size
    qty = lot
    # 先按价格总和线性估算上限，再向下精修（最低佣金使成本非纯线性）
    sum_price = float(prices[:-1].sum())
    approx = int(initial_cash / max(sum_price * (1 + inst.commission_rate), 1e-9))
    qty = max(lot, (approx // lot) * lot)
    while qty > lot and max_capital_required(prices, p0, qty, inst, slippage_bps) > initial_cash:
        qty -= lot
    if max_capital_required(prices, p0, qty, inst, slippage_bps) > initial_cash:
        return 0
    return qty


def fee_viability(
    prices: np.ndarray, qty: int, inst: InstrumentInfo, slippage_bps: float = 0.0,
) -> tuple[bool, str]:
    """检查每一格的低买高卖毛利能否覆盖双边费用与滑点。返回(是否全部可行, 原因)。"""
    for i in range(len(prices) - 1):
        cost = buy_cost(prices[i], qty, inst, slippage_bps)
        proceeds = sell_proceeds(prices[i + 1], qty, inst, slippage_bps)
        if proceeds <= cost:
            return False, f"格{i}(买{prices[i]:.3f}/卖{prices[i+1]:.3f})毛利不足以覆盖费用"
    return True, ""


def grid_params_with_qty(params: GridParams, qty: int) -> GridParams:
    return GridParams(
        lower=params.lower, upper=params.upper, cells=params.cells,
        grid_type=params.grid_type, qty_per_grid=qty,
        anchor_price=params.anchor_price,
        lower_offset_pct=params.lower_offset_pct,
        upper_offset_pct=params.upper_offset_pct,
    )
