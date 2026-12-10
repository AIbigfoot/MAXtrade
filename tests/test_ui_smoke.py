"""UI 冒烟测试：offscreen 环境下实例化主窗口并走通结果展示全流程（不进入事件循环）。"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QApplication

from app.core.instruments import identify_instrument
from app.core.models import BacktestConfig
from app.core.optimizer import OptimizeConfig, SearchSpace, run_optimization
from app.ui.main_window import MainWindow
from test_optimizer import wave_bars

ETF = identify_instrument("510300", "沪深300ETF")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def output():
    return run_optimization(wave_bars(), ETF, BacktestConfig(),
                            SearchSpace(lower_offsets=[0.05, 0.10], upper_offsets=[0.05],
                                        cells_list=[5, 10]),
                            OptimizeConfig(parallel=False))


def test_mainwindow_full_flow(app, output):
    w = MainWindow()
    w.bars = wave_bars()
    w.inst = ETF
    w.on_search_done(output)  # 填充排行/摘要/资金曲线/K线/热力图

    assert w.ranking_model.rowCount() == len(output.rows)
    assert w.export_btn.isEnabled()
    assert "最优" in w.summary_text.toPlainText()
    assert w.current_train is not None and w.current_valid is not None

    # 区间切换
    w.equity_segment.setCurrentIndex(1)
    w.candle_segment.setCurrentIndex(1)
    w.equity_segment.setCurrentIndex(0)
    w.candle_segment.setCurrentIndex(0)

    # 热力图维度切换
    w.heat_cells.setCurrentIndex(0)
    w.heat_type.setCurrentIndex(1)
    w.heat_type.setCurrentIndex(0)

    # 双击非最优行：DetailWorker 同步等待完成后展示
    best_key = output.best.params.key()
    target = next(i for i, r in enumerate(w.ranking_model.rows)
                  if r.params.key() != best_key and r.train_metrics is not None)
    index = w.ranking_model.index(target, 0)
    w.on_row_activated(index)
    for worker in w._workers:
        worker.wait(10000)
    assert w.current_params is not None
    w.close()


def test_heatmap_with_empty_output(app):
    from app.core.optimizer import OptimizeOutput
    w = MainWindow()
    w.on_search_done(OptimizeOutput(warnings=["全部过滤"]))
    assert not w.export_btn.isEnabled()
    w.close()
