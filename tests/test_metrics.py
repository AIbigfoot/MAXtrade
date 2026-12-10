"""指标模块测试：人工资金曲线验证。"""
import numpy as np
import pytest

from app.core.metrics import max_drawdown_of, sharpe_of


def test_max_drawdown_known():
    equity = np.array([100.0, 120.0, 90.0, 110.0])
    assert max_drawdown_of(equity) == pytest.approx(0.25)


def test_max_drawdown_monotonic_up():
    assert max_drawdown_of(np.array([100.0, 101.0, 102.0])) == 0.0


def test_sharpe_zero_volatility_returns_none():
    assert sharpe_of(np.array([100.0, 100.0, 100.0])) is None


def test_sharpe_too_short_returns_none():
    assert sharpe_of(np.array([100.0, 101.0])) is None


def test_sharpe_matches_manual_computation():
    daily = np.array([100.0, 101.0, 99.0, 102.0, 103.0])
    rets = np.diff(daily) / daily[:-1]
    expected = np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(252)
    assert sharpe_of(daily) == pytest.approx(expected)


def test_sharpe_negative_returns_negative():
    daily = np.array([100.0, 99.0, 98.5, 97.0, 96.5])
    assert sharpe_of(daily) < 0
