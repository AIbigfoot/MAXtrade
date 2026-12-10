"""参数搜索：组合枚举、训练/样本外验证、多进程并行、两阶段（日线粗筛→分钟精测）。

选优纪律：
- 仅按训练区间总收益排序（并列时依次比较最大回撤、格数、上下限，保证确定性）。
- 验证段不参与选优；验证时现金重置、按验证首根开盘价重新初始化底仓，
  沿用训练确定的参数与每格数量，不重新居中网格。
- 多进程与串行结果一致：worker 仅做训练回测，最优组合的完整回测在主进程重跑。
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

from .engine import run_backtest
from .grid import (
    auto_qty_per_grid, build_prices, fee_viability, grid_params_with_qty,
    max_capital_required,
)
from .models import (
    BacktestConfig, BacktestResult, BarData, GridParams, GridType,
    InstrumentInfo, Metrics, OptimizationRow, RowStatus, SearchStage,
)


@dataclass
class SearchSpace:
    lower_offsets: list = field(default_factory=lambda: [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25])
    upper_offsets: list = field(default_factory=lambda: [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25])
    cells_list: list = field(default_factory=lambda: [5, 8, 10, 15, 20, 30, 40, 60])
    grid_types: list = field(default_factory=lambda: [GridType.ARITHMETIC, GridType.GEOMETRIC])
    auto_qty: bool = True        # 每格数量按初始资金自适应（训练期确定，验证沿用）
    qty_per_grid: int = 100      # auto_qty=False 时的固定每格股数


@dataclass
class OptimizeConfig:
    train_ratio: float = 2.0 / 3.0
    top_k: int = 100             # 两阶段时日线粗筛保留数量
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    parallel: bool = True
    validate_top_n: int = 100   # 对前N名补充样本外验证（0=关闭，-1=全部OK行；不参与选优）


@dataclass
class OptimizeOutput:
    rows: list = field(default_factory=list)
    best: OptimizationRow | None = None
    best_train_result: BacktestResult | None = None
    best_validation_result: BacktestResult | None = None
    anchor: float = 0.0
    split_index: int = 0
    warnings: list = field(default_factory=list)


def enumerate_params(anchor: float, space: SearchSpace) -> list[GridParams]:
    """以锚价百分比偏移枚举上下限×格数×网格类型组合。"""
    out = []
    for lo in space.lower_offsets:
        for up in space.upper_offsets:
            lower = round(anchor * (1 - lo), 4)
            upper = round(anchor * (1 + up), 4)
            for cells in space.cells_list:
                for gt in space.grid_types:
                    out.append(GridParams(
                        lower=lower, upper=upper, cells=cells, grid_type=gt,
                        qty_per_grid=space.qty_per_grid, anchor_price=anchor,
                        lower_offset_pct=lo, upper_offset_pct=up,
                    ))
    return out


def prepare_params(
    p: GridParams, p0: float, inst: InstrumentInfo,
    config: BacktestConfig, space: SearchSpace,
) -> tuple[GridParams | None, str]:
    """确定每格数量并做预过滤。返回(可用参数, 过滤原因)。"""
    try:
        prices = build_prices(p)
    except ValueError as exc:
        return None, str(exc)
    if space.auto_qty:
        qty = auto_qty_per_grid(prices, p0, config.initial_cash, inst, config.slippage_bps)
        if qty <= 0:
            return None, "资金不可行：初始资金不足以覆盖底仓与网格买入"
        p = grid_params_with_qty(p, qty)
    need = max_capital_required(prices, p0, p.qty_per_grid, inst, config.slippage_bps)
    if need > config.initial_cash:
        return None, f"资金不可行：最大需求{need:.0f}元超过初始资金{config.initial_cash:.0f}元"
    ok, reason = fee_viability(prices, p.qty_per_grid, inst, config.slippage_bps)
    if not ok:
        return None, reason
    return p, ""


def _eval_train(p: GridParams, bars: BarData, inst: InstrumentInfo,
                config: BacktestConfig, space: SearchSpace,
                stage: SearchStage) -> OptimizationRow:
    start = time.perf_counter()
    prepared, reason = prepare_params(p, float(bars.open[0]), inst, config, space)
    if prepared is None:
        return OptimizationRow(params=p, stage=stage, status=RowStatus.FILTERED,
                               message=reason, elapsed_seconds=time.perf_counter() - start)
    try:
        result = run_backtest(bars, prepared, config, inst)
    except ValueError as exc:
        return OptimizationRow(params=prepared, stage=stage, status=RowStatus.FILTERED,
                               message=str(exc), elapsed_seconds=time.perf_counter() - start)
    return OptimizationRow(params=prepared, train_metrics=result.metrics, stage=stage,
                           elapsed_seconds=time.perf_counter() - start)


# ---------------------------------------------------------------- 多进程 worker
_G: dict = {}


def _init_worker(train_bars, minute_train_bars, inst, config, space):
    # 每个子进程仅加载一次数据，全局只读；限制数值库线程防止超额订阅
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _G.update(train=train_bars, minute_train=minute_train_bars,
              inst=inst, config=config, space=space)


def _task(payload):
    stage_name, p = payload
    if stage_name == SearchStage.MINUTE_REFINE.value:
        bars = _G["minute_train"]
        stage = SearchStage.MINUTE_REFINE
        space = replace(_G["space"], auto_qty=False)  # 精测沿用粗筛每格数量
    else:
        bars = _G["train"]
        stage = SearchStage.DAILY_SCREEN if _G["minute_train"] is not None else SearchStage.SINGLE
        space = _G["space"]
    return _eval_train(p, bars, _G["inst"], _G["config"], space, stage)


def _sort_rows(rows: list[OptimizationRow]) -> list[OptimizationRow]:
    ok = [r for r in rows if r.status == RowStatus.OK]
    ok.sort(key=lambda r: (
        -r.train_metrics.total_return, r.train_metrics.max_drawdown,
        r.params.cells, r.params.lower, r.params.upper, r.params.grid_type.value,
    ))
    for i, r in enumerate(ok):
        r.train_rank = i + 1
    return ok


def _select_topk(sorted_rows: list[OptimizationRow], k: int) -> list[OptimizationRow]:
    """TopK + 网格类型多样性：等差/等比各保留一半名额，不足时按排名补齐。"""
    if len(sorted_rows) <= k:
        return list(sorted_rows)
    half = k // 2
    arith = [r for r in sorted_rows if r.params.grid_type == GridType.ARITHMETIC]
    geo = [r for r in sorted_rows if r.params.grid_type == GridType.GEOMETRIC]
    selected = arith[:half] + geo[:half]
    keys = {id(r) for r in selected}
    for r in sorted_rows:
        if len(selected) >= k:
            break
        if id(r) not in keys:
            selected.append(r)
            keys.add(id(r))
    return selected


def split_train_validation(bars: BarData, train_ratio: float) -> tuple[BarData, BarData, int]:
    """按时间顺序行号切分，训练/验证不重叠。"""
    n = len(bars)
    idx = int(n * train_ratio)
    if idx < 5 or n - idx < 2:
        raise ValueError(f"数据量不足切分训练/验证（共{n}根K线），请扩大时间窗口")
    return bars.slice(0, idx), bars.slice(idx, n), idx


def run_optimization(
    bars: BarData,
    inst: InstrumentInfo,
    config: BacktestConfig,
    space: SearchSpace | None = None,
    opt: OptimizeConfig | None = None,
    minute_bars: BarData | None = None,
    progress=None,       # progress(stage: str, done: int, total: int)
    cancel_flag=None,    # cancel_flag() -> bool
) -> OptimizeOutput:
    space = space or SearchSpace()
    opt = opt or OptimizeConfig()
    out = OptimizeOutput()
    train, valid, idx = split_train_validation(bars, opt.train_ratio)
    out.split_index = idx
    out.anchor = float(train.open[0])  # 锚价：训练首根开盘价（不使用任何验证期信息）

    minute_train = None
    if minute_bars is not None:
        split_ts = train.timestamps[-1]
        n_minute_train = int((minute_bars.timestamps <= split_ts).sum())
        if n_minute_train < 10:
            raise ValueError(
                "分钟线无法覆盖训练区间（分钟线仅保留近期数据）。"
                "请缩短回测窗口使分钟线覆盖训练期，或改用日线单阶段搜索")
        minute_train = minute_bars.slice(0, n_minute_train)
        if len(minute_train) >= len(minute_bars):
            out.warnings.append("分钟线无样本外验证段，最优组合将使用日线验证段")

    candidates = enumerate_params(out.anchor, space)
    total = len(candidates)

    # ---------------- 阶段1：训练回测（日线或单阶段分钟线）
    stage1 = SearchStage.DAILY_SCREEN if minute_train is not None else SearchStage.SINGLE
    rows: list[OptimizationRow] = []
    if opt.parallel and opt.workers > 1 and total >= 8:
        with ProcessPoolExecutor(
            max_workers=opt.workers, initializer=_init_worker,
            initargs=(train, minute_train, inst, config, space),
        ) as pool:
            payloads = [(stage1.value, p) for p in candidates]
            futures = [pool.submit(_task, pl) for pl in payloads]
            for i, fut in enumerate(futures):
                if cancel_flag and cancel_flag():
                    for f in futures[i:]:
                        f.cancel()
                    raise InterruptedError("用户取消搜索")
                rows.append(fut.result())
                if progress:
                    progress(stage1.value, i + 1, total)
    else:
        for i, p in enumerate(candidates):
            if cancel_flag and cancel_flag():
                raise InterruptedError("用户取消搜索")
            rows.append(_eval_train(p, train, inst, config, space, stage1))
            if progress:
                progress(stage1.value, i + 1, total)

    sorted_rows = _sort_rows(rows)
    if not sorted_rows:
        out.rows = rows
        out.warnings.append("全部参数组合均被过滤，请检查资金、费率与搜索范围")
        return out

    # ---------------- 阶段2：分钟线精测（可选）
    best_row = sorted_rows[0]
    if minute_train is not None:
        topk = _select_topk(sorted_rows, opt.top_k)
        refined: list[OptimizationRow] = []
        # 精测沿用粗筛已确定的每格数量，保证同一参数组合、排行可替换、验证可沿用
        space_refine = replace(space, auto_qty=False)
        for i, row in enumerate(topk):
            if cancel_flag and cancel_flag():
                raise InterruptedError("用户取消搜索")
            refined.append(_eval_train(row.params, minute_train, inst, config, space_refine,
                                       SearchStage.MINUTE_REFINE))
            if progress:
                progress(SearchStage.MINUTE_REFINE.value, i + 1, len(topk))
        sorted_refined = _sort_rows(refined)
        if sorted_refined:
            best_row = sorted_refined[0]
        # 排行展示：精测结果替换粗测对应行（保留全部日线组合 + 精测标记）
        refine_map = {r.params.key(): r for r in refined}
        merged = []
        for r in rows:
            rr = refine_map.get(r.params.key())
            merged.append(rr if rr is not None else r)
        out.rows = merged
    else:
        out.rows = rows

    # ---------------- 最优组合完整回测 + 样本外验证
    # 两阶段时最优完整结果与精测口径一致（分钟训练段），单阶段用主数据集训练段
    best_bars = minute_train if (best_row.stage == SearchStage.MINUTE_REFINE
                                 and minute_train is not None) else train
    best_row.result = run_backtest(best_bars, best_row.params, config, inst)
    out.best = best_row
    out.best_train_result = best_row.result
    best_row.validation_metrics = None

    # 样本外验证：优先分钟验证段（两阶段且有剩余分钟数据），否则日线验证段
    valid_bars = valid
    if minute_bars is not None and minute_train is not None:
        mv = minute_bars.slice(len(minute_train), len(minute_bars))
        if len(mv) >= 2:
            valid_bars = mv
        else:
            out.warnings.append("样本外验证使用日线数据（分钟线无验证段）")
    # 样本外验证：0=关闭，-1=全部OK行，正整数=前N名（始终包含best_row）
    ranked = _sort_rows([r for r in out.rows if r.status == RowStatus.OK])
    if opt.validate_top_n <= 0:
        top_for_validation = [best_row] if opt.validate_top_n != 0 else []
    elif opt.validate_top_n >= len(ranked):
        top_for_validation = ranked
    else:
        top_for_validation = ranked[:opt.validate_top_n]
        if best_row not in top_for_validation:
            top_for_validation.append(best_row)
    for r in top_for_validation:
        try:
            vr = run_backtest(valid_bars, r.params, config, inst)
            r.validation_metrics = vr.metrics
            if r is best_row:
                out.best_validation_result = vr
        except ValueError as exc:
            r.message = f"验证失败: {exc}"
    return out


def metrics_brief(m: Metrics | None) -> dict:
    """UI/导出用的指标字典（None安全）。"""
    if m is None:
        return {}
    return {
        "total_return": m.total_return, "annualized_return": m.annualized_return,
        "max_drawdown": m.max_drawdown, "sharpe": m.sharpe, "calmar": m.calmar,
        "benchmark_return": m.benchmark_return, "excess_return": m.excess_return,
        "buy_count": m.buy_count, "sell_count": m.sell_count,
        "completed_grid_cycles": m.completed_grid_cycles,
        "blocked_order_count": m.blocked_order_count,
        "total_commission": m.total_commission, "total_stamp_tax": m.total_stamp_tax,
        "final_equity": m.final_equity, "position_exposure": m.position_exposure,
    }
