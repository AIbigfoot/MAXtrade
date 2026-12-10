"""网格生成、间距换算、底仓与资金可行性测试。"""
import numpy as np
import pytest

from app.core.grid import (
    auto_qty_per_grid, build_prices, cells_from_step, commission_of,
    fee_viability, initial_holding_mask, max_capital_required, round2,
)
from app.core.instruments import identify_instrument
from app.core.models import GridParams, GridType

ETF = identify_instrument("510300", "沪深300ETF")


def make_params(lower=90.0, upper=110.0, cells=2, gt=GridType.ARITHMETIC, qty=100):
    return GridParams(lower=lower, upper=upper, cells=cells, grid_type=gt, qty_per_grid=qty)


def test_arithmetic_prices():
    p = build_prices(make_params())
    assert np.allclose(p, [90.0, 100.0, 110.0])


def test_geometric_prices():
    p = build_prices(make_params(lower=100.0, upper=121.0, cells=2, gt=GridType.GEOMETRIC))
    assert np.allclose(p, [100.0, 110.0, 121.0])
    assert p[0] == 100.0 and p[-1] == 121.0


@pytest.mark.parametrize("kwargs", [
    dict(lower=110.0, upper=90.0),   # 上限低于下限
    dict(lower=90.0, upper=90.0),    # 上下限相等
    dict(lower=0.0, upper=110.0),    # 下限为0
    dict(lower=-1.0, upper=110.0),   # 下限为负
])
def test_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        build_prices(make_params(**kwargs))


def test_invalid_cells():
    with pytest.raises(ValueError):
        build_prices(make_params(cells=0))


def test_tick_rounding_duplicate_rejected():
    with pytest.raises(ValueError):
        build_prices(make_params(lower=1.0, upper=1.01, cells=10), tick_size=0.01)


def test_cells_from_step():
    assert cells_from_step(90.0, 110.0, GridType.ARITHMETIC, 5.0) == 4
    assert cells_from_step(100.0, 121.0, GridType.GEOMETRIC, 0.1) == 2


def test_initial_holding_mask():
    prices = np.array([90.0, 100.0, 110.0])
    assert initial_holding_mask(prices, 100.0).tolist() == [False, True]
    assert initial_holding_mask(prices, 85.0).tolist() == [True, True]   # 低于下限满格
    assert initial_holding_mask(prices, 90.0).tolist() == [True, True]
    assert initial_holding_mask(prices, 115.0).tolist() == [False, False]  # 高于上限无底仓
    assert initial_holding_mask(prices, 110.0).tolist() == [False, False]
    assert initial_holding_mask(prices, 95.0).tolist() == [True, True]  # 95在格0内, 两格均持有


def test_commission_min_and_rate():
    assert commission_of(9000.0, ETF) == 5.0          # 比例2.25 < 最低5
    assert commission_of(100000.0, ETF) == 25.0       # 比例25 > 最低5


def test_round2_half_up():
    assert round2(2.345) == 2.35
    assert round2(2.344) == 2.34


def test_max_capital_required():
    prices = build_prices(make_params())
    # 底仓100股@100(佣金5) + 格0空仓@90买100股(佣金5)
    need = max_capital_required(prices, 100.0, 100, ETF)
    assert need == pytest.approx(10000 + 5 + 9000 + 5)


def test_auto_qty_per_grid():
    prices = build_prices(make_params())
    assert auto_qty_per_grid(prices, 100.0, 20000.0, ETF) == 100
    assert auto_qty_per_grid(prices, 100.0, 40000.0, ETF) == 200
    assert auto_qty_per_grid(prices, 100.0, 5000.0, ETF) == 0  # 连底仓都不够


def test_fee_viability():
    dense = np.array([100.0, 100.1])
    ok, reason = fee_viability(dense, 100, ETF)
    assert not ok
    assert "费用" in reason
    ok, _ = fee_viability(np.array([90.0, 100.0, 110.0]), 100, ETF)
    assert ok
