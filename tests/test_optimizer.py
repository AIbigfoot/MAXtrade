"""参数搜索测试：串并行一致性、训练验证纪律、两阶段衔接、取消与过滤。"""
import numpy as np
import pytest

from app.core.instruments import identify_instrument
from app.core.models import BacktestConfig, GridType, RowStatus, SearchStage
from app.core.optimizer import (
    OptimizeConfig, SearchSpace, enumerate_params, run_optimization,
    split_train_validation,
)
from conftest import make_bars

ETF = identify_instrument("510300", "沪深300ETF")


def wave_bars(n=180, seed=7):
    """正弦波动 + 随机噪声的合成日K，网格策略有交易机会。"""
    rng = np.random.default_rng(seed)
    ohlc = []
    for k in range(n):
        base = 100 + 8 * np.sin(k / 9.0) + rng.normal(0, 0.5)
        o = base
        c = base + rng.normal(0, 0.8)
        h = max(o, c) + abs(rng.normal(0, 0.6))
        l = min(o, c) - abs(rng.normal(0, 0.6))
        ohlc.append((o, h, l, c))
    return make_bars(ohlc)


def small_space():
    return SearchSpace(
        lower_offsets=[0.05, 0.10], upper_offsets=[0.05, 0.10],
        cells_list=[5, 10], grid_types=[GridType.ARITHMETIC, GridType.GEOMETRIC],
    )


def config(cash=100000.0):
    return BacktestConfig(initial_cash=cash)


def test_enumerate_params_count_and_anchor():
    params = enumerate_params(100.0, small_space())
    assert len(params) == 2 * 2 * 2 * 2
    assert all(p.anchor_price == 100.0 for p in params)
    lowers = {p.lower for p in params}
    assert lowers == {95.0, 90.0}


def test_split_no_overlap():
    bars = wave_bars(180)
    train, valid, idx = split_train_validation(bars, 2 / 3)
    assert idx == 120 and len(train) == 120 and len(valid) == 60
    assert train.timestamps[-1] < valid.timestamps[0]


def test_serial_optimization_output():
    out = run_optimization(wave_bars(), ETF, config(), small_space(),
                           OptimizeConfig(parallel=False))
    assert out.best is not None
    assert out.anchor == 100.0 or out.anchor > 0
    assert out.best_train_result is not None
    assert out.best_validation_result is not None
    # 验证沿用训练参数（含每格数量）且现金重置
    assert out.best_validation_result.params.key() == out.best_train_result.params.key()
    assert out.best_validation_result.config.initial_cash == config().initial_cash
    assert out.best.validation_metrics is not None
    assert out.best_train_result.data_hash != out.best_validation_result.data_hash
    # 最优 = 训练总收益最高
    ok = [r for r in out.rows if r.status == RowStatus.OK]
    best_train = max(r.train_metrics.total_return for r in ok)
    assert out.best.train_metrics.total_return == pytest.approx(best_train)


def test_parallel_matches_serial():
    bars = wave_bars()
    serial = run_optimization(bars, ETF, config(), small_space(),
                              OptimizeConfig(parallel=False))
    parallel = run_optimization(bars, ETF, config(), small_space(),
                                OptimizeConfig(parallel=True, workers=2))
    s_map = {r.params.key(): r for r in serial.rows}
    p_map = {r.params.key(): r for r in parallel.rows}
    assert s_map.keys() == p_map.keys()
    for key, sr in s_map.items():
        pr = p_map[key]
        assert sr.status == pr.status
        if sr.status == RowStatus.OK:
            assert sr.train_metrics.total_return == pytest.approx(
                pr.train_metrics.total_return, abs=1e-12)
    assert serial.best.params.key() == parallel.best.params.key()


def test_two_stage_minute_refine():
    daily = wave_bars(180, seed=7)
    minute_like = wave_bars(180, seed=8)  # 同时间轴、不同价格序列模拟分钟数据
    out = run_optimization(daily, ETF, config(), small_space(),
                           OptimizeConfig(parallel=False), minute_bars=minute_like)
    assert out.best is not None
    assert out.best.stage == SearchStage.MINUTE_REFINE
    assert any(r.stage == SearchStage.MINUTE_REFINE for r in out.rows)
    assert out.best_validation_result is not None
    assert not any("日线验证" in w for w in out.warnings)  # 分钟验证段可用
    # 排行行数不丢失，精测行与粗筛行参数键一致（每格数量沿用粗筛）
    assert len(out.rows) == len(enumerate_params(out.anchor, small_space()))
    refined = [r for r in out.rows if r.stage == SearchStage.MINUTE_REFINE]
    coarse_keys = {r.params.key() for r in out.rows if r.stage == SearchStage.DAILY_SCREEN}
    for r in refined:
        assert r.params.qty_per_grid > 0
        assert r.params.key() not in coarse_keys  # 已替换而非重复
    # 最优完整训练结果与精测口径一致（分钟训练段重跑，收益一致）
    assert out.best_train_result.metrics.total_return == pytest.approx(
        out.best.train_metrics.total_return)


def test_two_stage_minute_cannot_cover_raises():
    daily = wave_bars(180)
    short_minute = wave_bars(180).slice(170, 180)  # 分钟数据仅在训练边界之后
    with pytest.raises(ValueError, match="分钟线"):
        run_optimization(daily, ETF, config(), small_space(),
                         OptimizeConfig(parallel=False), minute_bars=short_minute)


def test_cancel():
    with pytest.raises(InterruptedError):
        run_optimization(wave_bars(), ETF, config(), small_space(),
                         OptimizeConfig(parallel=False), cancel_flag=lambda: True)


def test_all_filtered_when_capital_too_small():
    out = run_optimization(wave_bars(), ETF, config(cash=1000.0), small_space(),
                           OptimizeConfig(parallel=False))
    assert out.best is None
    assert all(r.status == RowStatus.FILTERED for r in out.rows)
    assert out.warnings
