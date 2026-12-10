"""A股网格交易参数优化系统 - 核心数据模型。

引擎层仅依赖本模块与 numpy，不依赖 Qt/pandas/akshare。
金额单位为人民币元，价格单位为元/股，时间戳为 Unix 秒（Asia/Shanghai 交易日历由 day_ids 表达）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional

import numpy as np

ENGINE_VERSION = "1.0.0"
RULE_VERSION = "2026.12"


class AssetType(str, Enum):
    STOCK = "STOCK"
    ETF = "ETF"


class Settlement(str, Enum):
    T0 = "T0"  # 当日买入可卖出（跨境/债券/商品/货币ETF）
    T1 = "T1"  # 当日买入次日可卖（个股及普通ETF）


class RuleSource(str, Enum):
    AUTO_RULE = "AUTO_RULE"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"
    UNKNOWN_DEFAULT = "UNKNOWN_DEFAULT"  # 无法可靠分类时保守默认 T+1


class GridType(str, Enum):
    ARITHMETIC = "ARITHMETIC"  # 等差网格
    GEOMETRIC = "GEOMETRIC"    # 等比网格


class Frequency(str, Enum):
    DAILY = "DAILY"
    MIN_1 = "MIN_1"
    MIN_5 = "MIN_5"
    MIN_15 = "MIN_15"
    MIN_30 = "MIN_30"
    MIN_60 = "MIN_60"


class FillPolicy(str, Enum):
    CROSS = "CROSS"  # 价格穿越格线才成交（默认，保守）
    TOUCH = "TOUCH"  # 价格触及即成交（对照用）


class PathPolicy(str, Enum):
    CANDLE = "CANDLE"      # 阳线 O-L-H-C，阴线 O-H-L-C
    REVERSED = "REVERSED"  # 相反路径（敏感性测试用）


class Side(str, Enum):
    INIT_BUY = "INIT_BUY"  # 期初底仓买入
    BUY = "BUY"
    SELL = "SELL"


class TradeReason(str, Enum):
    INITIALIZE = "INITIALIZE"
    CROSS = "CROSS"   # 盘中穿越格线成交
    GAP = "GAP"       # 开盘缺口成交
    RETRY = "RETRY"   # 此前被阻止订单的开盘重试成交


@dataclass(frozen=True)
class InstrumentInfo:
    symbol: str
    name: str = ""
    asset_type: AssetType = AssetType.ETF
    settlement: Settlement = Settlement.T1
    lot_size: int = 100
    tick_size: float = 0.001  # ETF 最小报价0.001，个股0.01
    commission_rate: float = 0.00025
    min_commission: float = 5.0
    sell_stamp_tax_rate: float = 0.0  # 个股 0.0005，ETF 0
    rule_source: RuleSource = RuleSource.UNKNOWN_DEFAULT
    rule_version: str = RULE_VERSION


@dataclass(frozen=True)
class GridParams:
    lower: float
    upper: float
    cells: int  # 格数 N，价格点 N+1 个
    grid_type: GridType = GridType.ARITHMETIC
    qty_per_grid: int = 100
    anchor_price: Optional[float] = None
    lower_offset_pct: Optional[float] = None
    upper_offset_pct: Optional[float] = None

    def key(self) -> tuple:
        return (round(self.lower, 6), round(self.upper, 6), self.cells,
                self.grid_type.value, self.qty_per_grid)


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    frequency: Frequency = Frequency.DAILY
    slippage_bps: float = 0.0
    fill_policy: FillPolicy = FillPolicy.CROSS
    path_policy: PathPolicy = PathPolicy.CANDLE
    allow_sell_after_buy_in_same_bar: bool = False  # 默认保守：同K线买入后禁卖
    risk_free_rate: float = 0.0
    engine_version: str = ENGINE_VERSION


@dataclass
class BarData:
    """统一K线数据。引擎只接受本结构，不感知数据来源差异。"""
    symbol: str
    frequency: Frequency
    adjust: str
    timestamps: np.ndarray  # int64 Unix秒，严格递增
    day_ids: np.ndarray     # int32 yyyymmdd，交易日标识
    open: np.ndarray        # float64
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: Optional[np.ndarray] = None
    source_metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.close)
        for arr in (self.timestamps, self.day_ids, self.open, self.high, self.low):
            assert len(arr) == n, "K线各字段长度不一致"
        assert n >= 1, "K线数据为空"

    def __len__(self):
        return len(self.close)

    def slice(self, start: int, end: int) -> "BarData":
        """按行号切片 [start, end)。"""
        return BarData(
            symbol=self.symbol, frequency=self.frequency, adjust=self.adjust,
            timestamps=self.timestamps[start:end], day_ids=self.day_ids[start:end],
            open=self.open[start:end], high=self.high[start:end],
            low=self.low[start:end], close=self.close[start:end],
            volume=self.volume[start:end] if self.volume is not None else None,
            source_metadata=dict(self.source_metadata),
        )

    @property
    def data_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.symbol.encode())
        h.update(self.frequency.value.encode())
        h.update(self.adjust.encode())
        for arr in (self.timestamps, self.open, self.high, self.low, self.close):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()[:16]


@dataclass
class Trade:
    timestamp: int
    day_id: int
    cell_index: int  # 底仓为 -1
    side: Side
    trigger_price: float
    execution_price: float
    quantity: int
    turnover: float
    commission: float
    stamp_tax: float
    cash_after: float
    position_after: int
    sellable_after: int
    reason: TradeReason


@dataclass
class Metrics:
    total_return: float = 0.0
    annualized_return: Optional[float] = None  # 区间不足1天时不计算复利年化
    max_drawdown: float = 0.0
    sharpe: Optional[float] = None
    calmar: Optional[float] = None
    benchmark_return: float = 0.0   # 同期买入持有收益
    excess_return: float = 0.0
    buy_count: int = 0
    sell_count: int = 0
    completed_grid_cycles: int = 0  # 完整网格往返（低买高卖配对）次数
    blocked_order_count: int = 0    # 因T+1/资金被阻止的订单次数
    total_commission: float = 0.0
    total_stamp_tax: float = 0.0
    turnover: float = 0.0
    final_cash: float = 0.0
    final_position: int = 0
    final_equity: float = 0.0
    position_exposure: float = 0.0  # 平均持仓市值占权益比例


@dataclass
class BacktestResult:
    params: GridParams
    config: BacktestConfig
    instrument: InstrumentInfo
    data_hash: str
    metrics: Metrics
    equity_timestamps: np.ndarray
    equity_values: np.ndarray
    trades: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def summary_dict(self) -> dict:
        d = {
            "lower": self.params.lower, "upper": self.params.upper,
            "cells": self.params.cells, "grid_type": self.params.grid_type.value,
            "qty_per_grid": self.params.qty_per_grid,
            "engine_version": self.config.engine_version,
            "data_hash": self.data_hash,
        }
        d.update(asdict(self.metrics))
        return d


class RowStatus(str, Enum):
    OK = "OK"
    FILTERED = "FILTERED"  # 预过滤（非法/资金不可行/费用不覆盖）
    ERROR = "ERROR"


class SearchStage(str, Enum):
    DAILY_SCREEN = "DAILY_SCREEN"
    MINUTE_REFINE = "MINUTE_REFINE"
    VALIDATION = "VALIDATION"
    SINGLE = "SINGLE"  # 单阶段（仅日线或仅分钟线）


@dataclass
class OptimizationRow:
    params: GridParams
    train_metrics: Optional[Metrics] = None
    validation_metrics: Optional[Metrics] = None
    train_rank: int = 0
    stage: SearchStage = SearchStage.SINGLE
    status: RowStatus = RowStatus.OK
    message: str = ""
    elapsed_seconds: float = 0.0
    result: Optional[BacktestResult] = None  # 仅最优组合保留完整结果
