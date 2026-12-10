"""搜索结果导出：Excel 多 sheet + CSV + 摘要JSON。

导出内容可完整复现一次搜索：输入配置、数据元信息、全部参数组合、
最优组合成交明细与资金曲线、引擎版本。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..core.models import BacktestResult, OptimizationRow
from ..core.optimizer import OptimizeOutput


def _pct(x):
    return round(x * 100, 4) if x is not None else None


def _num(x, nd=4):
    return round(x, nd) if x is not None else None


def row_to_dict(r: OptimizationRow) -> dict:
    tm, vm = r.train_metrics, r.validation_metrics
    return {
        "训练排名": r.train_rank or None, "阶段": r.stage.value,
        "下限": r.params.lower, "上限": r.params.upper, "格数": r.params.cells,
        "网格类型": "等差" if r.params.grid_type.value == "ARITHMETIC" else "等比",
        "每格股数": r.params.qty_per_grid,
        "训练总收益%": _pct(tm.total_return) if tm else None,
        "训练年化%": _pct(tm.annualized_return) if tm else None,
        "训练最大回撤%": _pct(tm.max_drawdown) if tm else None,
        "训练夏普": _num(tm.sharpe, 3) if tm else None,
        "训练卡玛": _num(tm.calmar, 3) if tm else None,
        "买入持有%": _pct(tm.benchmark_return) if tm else None,
        "超额收益%": _pct(tm.excess_return) if tm else None,
        "网格往返次数": tm.completed_grid_cycles if tm else None,
        "买入次数": tm.buy_count if tm else None,
        "卖出次数": tm.sell_count if tm else None,
        "佣金合计": _num(tm.total_commission, 2) if tm else None,
        "印花税合计": _num(tm.total_stamp_tax, 2) if tm else None,
        "持仓暴露%": _pct(tm.position_exposure) if tm else None,
        "被阻止订单": tm.blocked_order_count if tm else None,
        "验证总收益%": _pct(vm.total_return) if vm else None,
        "验证年化%": _pct(vm.annualized_return) if vm else None,
        "验证最大回撤%": _pct(vm.max_drawdown) if vm else None,
        "验证夏普": _num(vm.sharpe, 3) if vm else None,
        "验证买入持有%": _pct(vm.benchmark_return) if vm else None,
        "状态": r.status.value, "说明": r.message,
        "耗时秒": round(r.elapsed_seconds, 3),
    }


def trades_to_df(result: BacktestResult, segment: str) -> pd.DataFrame:
    rows = []
    for t in result.trades:
        rows.append({
            "区间": segment,
            "时间": datetime.fromtimestamp(t.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "交易日": t.day_id, "格号": t.cell_index,
            "方向": {"INIT_BUY": "底仓买入", "BUY": "买入", "SELL": "卖出"}[t.side.value],
            "触发价": round(t.trigger_price, 4), "成交价": round(t.execution_price, 4),
            "数量": t.quantity, "成交额": round(t.turnover, 2),
            "佣金": t.commission, "印花税": t.stamp_tax,
            "成交后现金": round(t.cash_after, 2), "成交后持仓": t.position_after,
            "可卖持仓": t.sellable_after, "成交原因": t.reason.value,
        })
    return pd.DataFrame(rows)


def equity_to_df(result: BacktestResult, segment: str) -> pd.DataFrame:
    return pd.DataFrame({
        "区间": segment,
        "时间": [datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M:%S")
                 for ts in result.equity_timestamps],
        "权益": result.equity_values.round(2),
    })


def export_optimization(
    out: OptimizeOutput, out_dir: str | Path,
    inst_desc: str = "", data_meta: dict | None = None,
) -> list[Path]:
    """导出 Excel(排行/最优成交/资金曲线/摘要) + 排行CSV + summary.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    written: list[Path] = []

    ranking = pd.DataFrame([row_to_dict(r) for r in out.rows])
    if not ranking.empty and "训练排名" in ranking:
        ranking = ranking.sort_values(
            by=["训练排名", "下限", "上限"], na_position="last").reset_index(drop=True)
    csv_path = out_dir / f"参数排行_{stamp}.csv"
    ranking.to_csv(csv_path, index=False, encoding="utf-8-sig")
    written.append(csv_path)

    summary = {
        "导出时间": stamp, "标的": inst_desc, "锚价": out.anchor,
        "切分行号": out.split_index, "警告": out.warnings,
        "数据元信息": data_meta or {},
        "最优参数": {
            "下限": out.best.params.lower, "上限": out.best.params.upper,
            "格数": out.best.params.cells, "类型": out.best.params.grid_type.value,
            "每格股数": out.best.params.qty_per_grid,
        } if out.best else None,
        "最优训练指标": out.best_train_result.summary_dict() if out.best_train_result else None,
        "最优验证指标": out.best_validation_result.summary_dict() if out.best_validation_result else None,
    }
    json_path = out_dir / f"搜索摘要_{stamp}.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")
    written.append(json_path)

    xlsx_path = out_dir / f"网格搜索报告_{stamp}.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        ranking.to_excel(writer, sheet_name="参数排行", index=False)
        trades_frames, equity_frames = [], []
        for segment, result in (("训练", out.best_train_result), ("验证", out.best_validation_result)):
            if result is not None:
                trades_frames.append(trades_to_df(result, segment))
                equity_frames.append(equity_to_df(result, segment))
        if trades_frames:
            pd.concat(trades_frames).to_excel(writer, sheet_name="最优成交明细", index=False)
        if equity_frames:
            pd.concat(equity_frames).to_excel(writer, sheet_name="最优资金曲线", index=False)
        pd.DataFrame([{"项目": k, "内容": json.dumps(v, ensure_ascii=False, default=str)
                       if isinstance(v, (dict, list)) else v} for k, v in summary.items()]
                     ).to_excel(writer, sheet_name="摘要", index=False)
    written.append(xlsx_path)
    return written
