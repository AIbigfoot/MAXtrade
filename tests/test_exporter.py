"""导出模块测试：合成搜索结果验证 CSV/XLSX/JSON 产物。"""
import json

import pandas as pd
import pytest

from app.core.instruments import identify_instrument
from app.core.models import BacktestConfig
from app.core.optimizer import OptimizeConfig, SearchSpace, run_optimization
from app.report.exporter import export_optimization
from test_optimizer import wave_bars

ETF = identify_instrument("510300", "沪深300ETF")


@pytest.fixture(scope="module")
def output():
    return run_optimization(wave_bars(), ETF, BacktestConfig(),
                            SearchSpace(lower_offsets=[0.05], upper_offsets=[0.05, 0.10],
                                        cells_list=[5, 10]),
                            OptimizeConfig(parallel=False))


def test_export_files(output, tmp_path):
    files = export_optimization(output, tmp_path, "510300 测试ETF T1",
                                {"主数据": {"rows": 180}})
    assert len(files) == 3
    for f in files:
        assert f.exists() and f.stat().st_size > 0

    csv = next(f for f in files if f.suffix == ".csv")
    df = pd.read_csv(csv)
    assert len(df) == len(output.rows)
    assert "训练总收益%" in df.columns and "验证总收益%" in df.columns

    xlsx = next(f for f in files if f.suffix == ".xlsx")
    sheets = pd.read_excel(xlsx, sheet_name=None)
    assert {"参数排行", "最优成交明细", "最优资金曲线", "摘要"} <= set(sheets)
    trades = sheets["最优成交明细"]
    assert set(trades["区间"]) == {"训练", "验证"}
    assert trades["佣金"].sum() == pytest.approx(
        output.best_train_result.metrics.total_commission
        + output.best_validation_result.metrics.total_commission, rel=1e-6)

    js = next(f for f in files if f.suffix == ".json")
    summary = json.loads(js.read_text(encoding="utf-8"))
    assert summary["最优参数"]["格数"] == output.best.params.cells
    assert summary["最优验证指标"]["total_return"] == pytest.approx(
        output.best.validation_metrics.total_return)


def test_export_empty_best(tmp_path):
    from app.core.optimizer import OptimizeOutput
    out = OptimizeOutput(warnings=["全部过滤"])
    files = export_optimization(out, tmp_path)
    assert len(files) == 3  # 空结果也能导出（排行空表+摘要）
