"""主窗口：数据区、参数配置区、结果排行与图表、导出。

交互流程：下载数据 → 开始搜索 → 排行/摘要/资金曲线/K线网格/热力图 → 导出。
双击排行任意行可查看该组合的完整回测图表（后台重跑，不阻塞UI）。
"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QDate, QModelIndex, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTabWidget,
    QTableView, QVBoxLayout, QWidget,
)

from ..core.datafeed import app_data_dir
from ..core.models import (
    AssetType, BacktestConfig, Frequency, GridType, RowStatus, SearchStage,
    Settlement,
)
from ..core.optimizer import OptimizeConfig, SearchSpace
from ..core.instruments import t0_hint
from ..report.exporter import export_optimization
from .charts import COLOR_TRAIN, COLOR_VALID, EquityChart, GridCandleChart, HeatmapChart
from .search_controller import DetailWorker, DownloadWorker, SearchWorker

FREQ_ITEMS = [("日线", Frequency.DAILY), ("5分钟", Frequency.MIN_5),
              ("15分钟", Frequency.MIN_15), ("30分钟", Frequency.MIN_30),
              ("60分钟", Frequency.MIN_60), ("1分钟", Frequency.MIN_1)]
MINUTE_ITEMS = FREQ_ITEMS[1:]


def fmt_pct(x, nd=2):
    return f"{x * 100:.{nd}f}" if x is not None else "--"


def fmt_num(x, nd=3):
    return f"{x:.{nd}f}" if x is not None else "--"


class RankingModel(QAbstractTableModel):
    HEADERS = ["排名", "阶段", "下限", "上限", "格数", "类型", "每格股数",
               "训练收益%", "验证收益%", "训练回撤%", "验证回撤%", "夏普",
               "往返次数", "佣金", "状态/说明"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self._sort_col = 7
        self._sort_desc = True

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = list(rows)
        self.endResetModel()
        self.sort(self._sort_col, Qt.SortOrder.DescendingOrder if self._sort_desc
                  else Qt.SortOrder.AscendingOrder)

    def rowCount(self, parent=QModelIndex()):
        return len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return None

    def _key(self, r, col):
        tm, vm = r.train_metrics, r.validation_metrics
        p = r.params
        return [
            r.train_rank or 999999,
            1 if r.stage == SearchStage.MINUTE_REFINE else 0,
            p.lower, p.upper, p.cells,
            0 if p.grid_type == GridType.ARITHMETIC else 1,
            p.qty_per_grid,
            tm.total_return if tm else -1e9,
            vm.total_return if vm else -1e9,
            tm.max_drawdown if tm else -1e9,
            vm.max_drawdown if vm else -1e9,
            tm.sharpe if tm and tm.sharpe is not None else -1e9,
            tm.completed_grid_cycles if tm else -1,
            tm.total_commission if tm else -1e9,
            0 if r.status == RowStatus.OK else 1,
        ][col]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r = self.rows[index.row()]
        col = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            tm, vm = r.train_metrics, r.validation_metrics
            p = r.params
            stage = {SearchStage.DAILY_SCREEN: "日线粗筛",
                     SearchStage.MINUTE_REFINE: "分钟精测",
                     SearchStage.SINGLE: "单阶段", SearchStage.VALIDATION: "验证"}[r.stage]
            values = [
                r.train_rank or "--", stage, f"{p.lower:.3f}", f"{p.upper:.3f}",
                p.cells, "等差" if p.grid_type == GridType.ARITHMETIC else "等比",
                p.qty_per_grid,
                fmt_pct(tm.total_return) if tm else "--",
                fmt_pct(vm.total_return) if vm else "--",
                fmt_pct(tm.max_drawdown) if tm else "--",
                fmt_pct(vm.max_drawdown) if vm else "--",
                fmt_num(tm.sharpe) if tm else "--",
                tm.completed_grid_cycles if tm else "--",
                f"{tm.total_commission:.0f}" if tm else "--",
                r.status.value if r.status != RowStatus.OK else "OK",
            ]
            if col == 14 and r.message:
                return r.message
            return values[col]
        if role == Qt.ItemDataRole.ForegroundRole and col in (7, 8):
            m = r.train_metrics if col == 7 else r.validation_metrics
            if m:
                from PySide6.QtGui import QBrush, QColor
                return QBrush(QColor("#d43f3f" if m.total_return >= 0 else "#1e9e50"))
        if role == Qt.ItemDataRole.TextAlignmentRole and col not in (14,):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        return None

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self._sort_col = column
        self._sort_desc = order == Qt.SortOrder.DescendingOrder
        self.layoutAboutToBeChanged.emit()
        self.rows.sort(key=lambda r: self._key(r, column), reverse=self._sort_desc)
        self.layoutChanged.emit()

    def row_at(self, visual_row):
        return self.rows[visual_row]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("A股网格交易参数优化系统 v1.0")
        self.resize(1500, 940)
        self.bars = None
        self.minute_bars = None
        self.inst = None
        self.output = None
        self.current_train = None
        self.current_valid = None
        self.current_params = None
        self._workers = []
        self._build_ui()
        self._connect()

    # ---------------------------------------------------------------- UI 构建
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # 顶部数据区
        top = QGroupBox("数据")
        top_layout = QHBoxLayout(top)
        self.symbol_edit = QLineEdit("510300")
        self.symbol_edit.setMaximumWidth(90)
        self.symbol_edit.setPlaceholderText("代码 如510300/600519")
        self.settle_combo = QComboBox()
        self.settle_combo.addItems(["自动", "T+0", "T+1"])
        self.freq_combo = QComboBox()
        for label, _ in FREQ_ITEMS:
            self.freq_combo.addItem(label)
        self.two_stage_check = QCheckBox("日线粗筛+分钟精测")
        self.minute_combo = QComboBox()
        for label, _ in MINUTE_ITEMS:
            self.minute_combo.addItem(label)
        self.minute_combo.setEnabled(False)
        self.start_date = QDateEdit(QDate.currentDate().addDays(-183))
        self.end_date = QDateEdit(QDate.currentDate())
        for d in (self.start_date, self.end_date):
            d.setCalendarPopup(True)
            d.setDisplayFormat("yyyy-MM-dd")
        self.refresh_check = QCheckBox("强制刷新缓存")
        self.download_btn = QPushButton("下载数据")
        top_layout.addWidget(QLabel("代码"))
        top_layout.addWidget(self.symbol_edit)
        top_layout.addWidget(self.settle_combo)
        top_layout.addWidget(self.freq_combo)
        top_layout.addWidget(self.two_stage_check)
        top_layout.addWidget(self.minute_combo)
        top_layout.addWidget(QLabel("起"))
        top_layout.addWidget(self.start_date)
        top_layout.addWidget(QLabel("止"))
        top_layout.addWidget(self.end_date)
        top_layout.addWidget(self.refresh_check)
        top_layout.addWidget(self.download_btn)
        root.addWidget(top)

        splitter = QSplitter()
        root.addWidget(splitter, stretch=1)

        # 左侧配置区
        left = QWidget()
        left.setMaximumWidth(330)
        left_layout = QVBoxLayout(left)
        cfg = QGroupBox("资金与费用")
        form = QFormLayout(cfg)
        self.cash_spin = QDoubleSpinBox()
        self.cash_spin.setRange(1000, 100000000)
        self.cash_spin.setValue(100000)
        self.cash_spin.setSingleStep(10000)
        self.cash_spin.setGroupSeparatorShown(True)
        self.qty_combo = QComboBox()
        self.qty_combo.addItems(["每格数量资金自适应", "固定每格股数"])
        self.qty_spin = QSpinBox()
        self.qty_spin.setRange(100, 1000000)
        self.qty_spin.setSingleStep(100)
        self.qty_spin.setValue(100)
        self.qty_spin.setEnabled(False)
        self.commission_spin = QDoubleSpinBox()
        self.commission_spin.setDecimals(5)
        self.commission_spin.setRange(0.0, 0.01)
        self.commission_spin.setValue(0.00025)
        self.commission_spin.setSingleStep(0.00005)
        self.min_comm_spin = QDoubleSpinBox()
        self.min_comm_spin.setRange(0, 100)
        self.min_comm_spin.setValue(5.0)
        self.slip_spin = QDoubleSpinBox()
        self.slip_spin.setRange(0, 100)
        self.slip_spin.setValue(0)
        form.addRow("初始资金(元)", self.cash_spin)
        form.addRow(self.qty_combo)
        form.addRow("每格股数", self.qty_spin)
        form.addRow("佣金率", self.commission_spin)
        form.addRow("最低佣金(元)", self.min_comm_spin)
        form.addRow("滑点(bps)", self.slip_spin)
        left_layout.addWidget(cfg)

        space_box = QGroupBox("搜索空间（百分比逗号分隔）")
        sform = QFormLayout(space_box)
        self.lower_edit = QLineEdit("3,5,8,10,15,20,25")
        self.upper_edit = QLineEdit("3,5,8,10,15,20,25")
        self.cells_edit = QLineEdit("5,8,10,15,20,30,40,60")
        self.gt_combo = QComboBox()
        self.gt_combo.addItems(["等差+等比", "仅等差", "仅等比"])
        sform.addRow("下限偏移%", self.lower_edit)
        sform.addRow("上限偏移%", self.upper_edit)
        sform.addRow("格数候选", self.cells_edit)
        sform.addRow("网格类型", self.gt_combo)
        left_layout.addWidget(space_box)

        opt_box = QGroupBox("优化设置")
        oform = QFormLayout(opt_box)
        self.ratio_spin = QDoubleSpinBox()
        self.ratio_spin.setRange(0.5, 0.9)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setValue(2 / 3)
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(10, 1000)
        self.topk_spin.setValue(100)
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 64)
        self.workers_spin.setValue(max(1, (os.cpu_count() or 2) - 1))
        self.parallel_check = QCheckBox("多进程并行")
        self.parallel_check.setChecked(True)
        self.validate_spin = QSpinBox()
        self.validate_spin.setRange(-1, 10000)
        self.validate_spin.setValue(100)
        self.validate_spin.setSpecialValueText("全部")
        self.validate_spin.setToolTip("样本外验证前 N 名参数组合的验证段表现（不参与选优）。-1 表示全部，0 表示关闭")
        oform.addRow("训练区间比例", self.ratio_spin)
        oform.addRow("精测TopK", self.topk_spin)
        oform.addRow("验证前N名", self.validate_spin)
        oform.addRow("进程数", self.workers_spin)
        oform.addRow(self.parallel_check)
        left_layout.addWidget(opt_box)

        self.search_btn = QPushButton("开始搜索")
        self.search_btn.setEnabled(False)
        self.search_btn.setStyleSheet("font-weight:bold; padding:8px;")
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.export_btn = QPushButton("导出结果")
        self.export_btn.setEnabled(False)
        left_layout.addWidget(self.search_btn)
        left_layout.addWidget(self.cancel_btn)
        left_layout.addWidget(self.export_btn)
        self.data_label = QLabel("尚未下载数据")
        self.data_label.setWordWrap(True)
        left_layout.addWidget(self.data_label)
        left_layout.addStretch(1)
        splitter.addWidget(left)

        # 右侧结果 tabs
        self.tabs = QTabWidget()
        self.ranking_view = QTableView()
        self.ranking_model = RankingModel()
        self.ranking_view.setModel(self.ranking_model)
        self.ranking_view.setSortingEnabled(True)
        self.ranking_view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.ranking_view.setAlternatingRowColors(True)
        self.ranking_view.verticalHeader().setVisible(False)
        self.tabs.addTab(self.ranking_view, "参数排行")
        self.summary_text = QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        self.tabs.addTab(self.summary_text, "最优摘要")
        equity_tab = QWidget()
        el = QVBoxLayout(equity_tab)
        self.equity_segment = QComboBox()
        self.equity_segment.addItems(["训练区间", "验证区间"])
        self.equity_chart = EquityChart()
        el.addWidget(self.equity_segment)
        el.addWidget(self.equity_chart)
        self.tabs.addTab(equity_tab, "资金曲线")
        candle_tab = QWidget()
        cl = QVBoxLayout(candle_tab)
        self.candle_segment = QComboBox()
        self.candle_segment.addItems(["训练区间", "验证区间"])
        self.candle_chart = GridCandleChart()
        cl.addWidget(self.candle_segment)
        cl.addWidget(self.candle_chart)
        self.tabs.addTab(candle_tab, "K线网格")
        heat_tab = QWidget()
        hl = QVBoxLayout(heat_tab)
        heat_ctrl = QHBoxLayout()
        self.heat_cells = QComboBox()
        self.heat_type = QComboBox()
        self.heat_type.addItems(["等差", "等比"])
        heat_ctrl.addWidget(QLabel("格数"))
        heat_ctrl.addWidget(self.heat_cells)
        heat_ctrl.addWidget(QLabel("类型"))
        heat_ctrl.addWidget(self.heat_type)
        heat_ctrl.addStretch(1)
        self.heatmap = HeatmapChart()
        hl.addLayout(heat_ctrl)
        hl.addWidget(self.heatmap)
        self.tabs.addTab(heat_tab, "参数热力图")
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)

        # 底部进度与日志
        bottom = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(420)
        self.status_label = QLabel("就绪")
        bottom.addWidget(self.progress_bar)
        bottom.addWidget(self.status_label, stretch=1)
        root.addLayout(bottom)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(110)
        root.addWidget(self.log_text)

    def _connect(self):
        self.download_btn.clicked.connect(self.on_download)
        self.search_btn.clicked.connect(self.on_search)
        self.cancel_btn.clicked.connect(self.on_cancel)
        self.export_btn.clicked.connect(self.on_export)
        self.two_stage_check.toggled.connect(self._on_two_stage)
        self.qty_combo.currentIndexChanged.connect(
            lambda i: self.qty_spin.setEnabled(i == 1))
        self.ranking_view.doubleClicked.connect(self.on_row_activated)
        self.equity_segment.currentIndexChanged.connect(self._refresh_equity)
        self.candle_segment.currentIndexChanged.connect(self._refresh_candle)
        self.heat_cells.currentIndexChanged.connect(self._refresh_heatmap)
        self.heat_type.currentIndexChanged.connect(self._refresh_heatmap)

    def _on_two_stage(self, checked):
        self.minute_combo.setEnabled(checked)
        self.freq_combo.setEnabled(not checked)
        if checked:
            self.freq_combo.setCurrentIndex(0)  # 两阶段主数据固定日线

    # ---------------------------------------------------------------- 数据下载
    def on_download(self):
        symbol = self.symbol_edit.text().strip()
        if not symbol.isdigit() or len(symbol) != 6:
            QMessageBox.warning(self, "代码错误", "请输入6位数字证券代码，如 510300 或 600519")
            return
        asset = AssetType.ETF if symbol.startswith(("5", "15")) else AssetType.STOCK
        override = {0: None, 1: Settlement.T0, 2: Settlement.T1}[self.settle_combo.currentIndex()]
        freq = FREQ_ITEMS[self.freq_combo.currentIndex()][1]
        minute_freq = MINUTE_ITEMS[self.minute_combo.currentIndex()][1] \
            if self.two_stage_check.isChecked() else None
        self._set_busy(True, "下载数据中...")
        w = DownloadWorker(
            symbol, asset, override, freq, minute_freq,
            self.start_date.date().toString("yyyy-MM-dd"),
            self.end_date.date().toString("yyyy-MM-dd"),
            self.two_stage_check.isChecked(),
            self.commission_spin.value(), self.min_comm_spin.value(),
            refresh=self.refresh_check.isChecked())
        w.finished_ok.connect(self.on_data_ready)
        w.failed.connect(self.on_task_failed)
        w.log.connect(self.log)
        self._run_worker(w)

    def on_data_ready(self, payload):
        self.bars = payload["bars"]
        self.minute_bars = payload["minute_bars"]
        self.inst = payload["inst"]
        meta = self.bars.source_metadata
        src_desc = {"eastmoney": "东财", "sina": "新浪"}.get(meta.get("source"), "?")
        adjust_desc = meta.get("adjust", "")
        self.data_label.setText(
            f"{self.inst.symbol} {payload['name']}\n{t0_hint(self.inst)}\n"
            f"{len(self.bars)}根K线[{src_desc}/{adjust_desc}]: "
            f"{meta.get('actual_start')} ~ {meta.get('actual_end')}\n"
            + ("分钟线覆盖不足请求区间，请缩短窗口" if not meta.get("coverage_ok", True) else ""))
        if meta.get("source") == "sina":
            self.log("提示：东财接口不可用，已回退新浪公开数据源"
                     + ("（ETF为不复权数据）" if meta.get("adjust") == "none" else ""))
        if self.minute_bars is not None:
            msrc = self.minute_bars.source_metadata
            self.log(f"分钟线: {len(self.minute_bars)}根 "
                     f"[{msrc.get('source')}/{msrc.get('adjust')}] "
                     f"{msrc.get('actual_start')} ~ {msrc.get('actual_end')}")
        self.search_btn.setEnabled(True)
        self._set_busy(False, "数据就绪，可开始搜索")
        self.log(f"数据下载完成，共{len(self.bars)}根K线" +
                 (f"，分钟线{len(self.minute_bars)}根" if self.minute_bars else ""))

    # ---------------------------------------------------------------- 参数搜索
    def _parse_float_list(self, text):
        return [round(float(x) / 100, 4) for x in text.replace("，", ",").split(",") if x.strip()]

    def _parse_int_list(self, text):
        return [int(x) for x in text.replace("，", ",").split(",") if x.strip()]

    def on_search(self):
        if self.bars is None:
            return
        try:
            space = SearchSpace(
                lower_offsets=self._parse_float_list(self.lower_edit.text()),
                upper_offsets=self._parse_float_list(self.upper_edit.text()),
                cells_list=self._parse_int_list(self.cells_edit.text()),
                grid_types={0: [GridType.ARITHMETIC, GridType.GEOMETRIC],
                            1: [GridType.ARITHMETIC], 2: [GridType.GEOMETRIC]}[
                                self.gt_combo.currentIndex()],
                auto_qty=self.qty_combo.currentIndex() == 0,
                qty_per_grid=self.qty_spin.value(),
            )
            assert space.lower_offsets and space.upper_offsets and space.cells_list
        except (ValueError, AssertionError):
            QMessageBox.warning(self, "参数错误", "搜索空间格式错误，请用逗号分隔数字，如 3,5,8,10")
            return
        config = BacktestConfig(
            initial_cash=self.cash_spin.value(),
            frequency=FREQ_ITEMS[self.freq_combo.currentIndex()][1],
            slippage_bps=self.slip_spin.value(),
        )
        opt = OptimizeConfig(
            train_ratio=self.ratio_spin.value(), top_k=self.topk_spin.value(),
            workers=self.workers_spin.value(), parallel=self.parallel_check.isChecked(),
            validate_top_n=self.validate_spin.value(),
        )
        self._set_busy(True, "搜索中...")
        self.export_btn.setEnabled(False)
        w = SearchWorker(self.bars, self.minute_bars, self.inst, config, space, opt)
        w.progress.connect(self.on_progress)
        w.finished_ok.connect(self.on_search_done)
        w.failed.connect(self.on_task_failed)
        w.cancelled.connect(lambda: self._set_busy(False, "已取消"))
        w.log.connect(self.log)
        self._search_worker = w
        self._run_worker(w)

    def on_progress(self, stage, done, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        stage_cn = {SearchStage.DAILY_SCREEN.value: "日线粗筛",
                    SearchStage.MINUTE_REFINE.value: "分钟精测"}.get(stage, "训练回测")
        self.status_label.setText(f"{stage_cn}: {done}/{total}")

    def on_search_done(self, out):
        self.output = out
        self._set_busy(False, "搜索完成")
        self.export_btn.setEnabled(out.best is not None)
        self.ranking_model.set_rows(out.rows)
        self.ranking_view.resizeColumnsToContents()
        self.ranking_view.setColumnWidth(14, 260)
        for w in out.warnings:
            self.log("警告: " + w)
        # 热力图格数选择器
        self.heat_cells.blockSignals(True)
        self.heat_cells.clear()
        for c in sorted({r.params.cells for r in out.rows}):
            self.heat_cells.addItem(str(c))
        self.heat_cells.blockSignals(False)
        if out.best is not None:
            train_bars, valid_bars = self._detail_bars(out.best)
            self._show_detail(out.best.params, out.best_train_result,
                              out.best_validation_result, train_bars, valid_bars)
        else:
            self.summary_text.setPlainText("无可用参数组合：" + "；".join(out.warnings))
        self._refresh_heatmap()

    def on_cancel(self):
        if getattr(self, "_search_worker", None) is not None:
            self._search_worker.cancel()
            self.status_label.setText("正在取消...")

    # ---------------------------------------------------------------- 详情展示
    def on_row_activated(self, index):
        if self.output is None:
            return
        row = self.ranking_model.row_at(index.row())
        if row.status != RowStatus.OK:
            self.summary_text.setPlainText(f"该组合被过滤：{row.message}")
            return
        if self.output.best is not None and row.params.key() == self.output.best.params.key():
            train_bars, valid_bars = self._detail_bars(row)
            self._show_detail(row.params, self.output.best_train_result,
                              self.output.best_validation_result, train_bars, valid_bars)
            return
        train, valid = self._detail_bars(row)
        w = DetailWorker(row.params, train, valid, self.inst,
                         self.output.best_train_result.config
                         if self.output.best_train_result else BacktestConfig())
        w.finished_ok.connect(
            lambda p, tr, vr, tb=train, vb=valid: self._show_detail(p, tr, vr, tb, vb))
        w.failed.connect(self.on_task_failed)
        self.status_label.setText("正在计算该组合详情...")
        self._run_worker(w)

    def _detail_bars(self, row):
        idx = self.output.split_index
        if row.stage == SearchStage.MINUTE_REFINE and self.minute_bars is not None:
            split_ts = self.bars.timestamps[idx - 1]
            n_train = int((self.minute_bars.timestamps <= split_ts).sum())
            return self.minute_bars.slice(0, n_train), \
                self.minute_bars.slice(n_train, len(self.minute_bars))
        return self.bars.slice(0, idx), self.bars.slice(idx, len(self.bars))

    def _show_detail(self, params, train_result, valid_result, train_bars, valid_bars):
        self.current_params = params
        self.current_train = train_result
        self.current_valid = valid_result
        self.current_train_bars = train_bars
        self.current_valid_bars = valid_bars
        self._refresh_summary()
        self._refresh_equity()
        self._refresh_candle()
        self.status_label.setText("就绪")

    def _refresh_summary(self):
        p, tr, vr = self.current_params, self.current_train, self.current_valid
        if p is None:
            return
        lines = [
            "最优/选中参数组合",
            f"  网格区间: [{p.lower:.3f}, {p.upper:.3f}]  格数: {p.cells}  "
            f"类型: {'等差' if p.grid_type == GridType.ARITHMETIC else '等比'}  "
            f"每格: {p.qty_per_grid}股",
            f"  锚价: {p.anchor_price}  下限偏移: {p.lower_offset_pct}  上限偏移: {p.upper_offset_pct}",
            "",
        ]
        def block(title, r):
            if r is None:
                return [f"{title}: 无"]
            m = r.metrics
            return [
                f"{title}（{r.instrument.settlement.value}，数据{r.data_hash}）",
                f"  总收益 {fmt_pct(m.total_return)}%   年化 {fmt_pct(m.annualized_return)}%"
                f"   买入持有 {fmt_pct(m.benchmark_return)}%   超额 {fmt_pct(m.excess_return)}%",
                f"  最大回撤 {fmt_pct(m.max_drawdown)}%   夏普 {fmt_num(m.sharpe)}"
                f"   卡玛 {fmt_num(m.calmar)}",
                f"  网格往返 {m.completed_grid_cycles} 次   买入 {m.buy_count} 卖出 {m.sell_count}"
                f"   被阻止订单 {m.blocked_order_count}",
                f"  佣金 {m.total_commission:.2f} 元   印花税 {m.total_stamp_tax:.2f} 元"
                f"   持仓暴露 {fmt_pct(m.position_exposure)}%",
                f"  期末权益 {m.final_equity:.2f} 元   期末现金 {m.final_cash:.2f}"
                f"   期末持仓 {m.final_position} 股",
                *(f"  警告: {w}" for w in r.warnings),
                "",
            ]
        lines += block("训练区间", tr)
        lines += block("验证区间（样本外，不参与选优）", vr)
        lines += ["提示: 训练与验证时长不同，总收益不宜直接比较，建议对比年化、回撤与是否跑赢买入持有。",
                  "回测基于前复权K线的理想化成交（默认穿越成交、同K线买后禁卖），实盘存在滑点与排队差异。"]
        self.summary_text.setPlainText("\n".join(lines))

    def _refresh_equity(self):
        use_valid = self.equity_segment.currentIndex() == 1
        result = self.current_valid if use_valid else self.current_train
        self.equity_chart.show_result(result, COLOR_VALID if use_valid else COLOR_TRAIN)

    def _refresh_candle(self):
        use_valid = self.candle_segment.currentIndex() == 1
        result = self.current_valid if use_valid else self.current_train
        bars = getattr(self, "current_valid_bars" if use_valid else "current_train_bars", None)
        if result is None or bars is None:
            return
        self.candle_chart.show_result(bars, result)

    def _refresh_heatmap(self):
        if self.output is None:
            return
        cells_text = self.heat_cells.currentText()
        if not cells_text:
            return
        cells = int(cells_text)
        gt = GridType.ARITHMETIC if self.heat_type.currentIndex() == 0 else GridType.GEOMETRIC
        matrix = np.full((7, 7), np.nan)
        los, ups = set(), set()
        selected = [r for r in self.output.rows
                    if r.params.cells == cells and r.params.grid_type == gt
                    and r.params.lower_offset_pct is not None]
        for r in selected:
            los.add(r.params.lower_offset_pct)
            ups.add(r.params.upper_offset_pct)
        los, ups = sorted(los), sorted(ups)
        matrix = np.full((len(ups), len(los)), np.nan)
        for r in selected:
            if r.train_metrics is None:
                continue
            i, j = ups.index(r.params.upper_offset_pct), los.index(r.params.lower_offset_pct)
            matrix[i, j] = r.train_metrics.total_return * 100
        self.heatmap.show_matrix(matrix, [f"{u * 100:g}" for u in ups],
                                 [f"{l * 100:g}" for l in los])

    # ---------------------------------------------------------------- 导出
    def on_export(self):
        if self.output is None:
            return
        directory = QFileDialog.getExistingDirectory(
            self, "选择导出目录", str(app_data_dir() / "exports"))
        if not directory:
            return
        desc = f"{self.inst.symbol} {self.inst.name} {self.inst.settlement.value}"
        meta = {"主数据": self.bars.source_metadata}
        if self.minute_bars is not None:
            meta["分钟数据"] = self.minute_bars.source_metadata
        files = export_optimization(self.output, directory, desc, meta)
        self.log("已导出: " + "；".join(f.name for f in files))
        QMessageBox.information(self, "导出完成", "已导出以下文件：\n" +
                                "\n".join(str(f) for f in files))

    # ---------------------------------------------------------------- 通用
    def log(self, text):
        self.log_text.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")

    def _set_busy(self, busy, status):
        self.download_btn.setEnabled(not busy)
        self.search_btn.setEnabled(not busy and self.bars is not None)
        self.cancel_btn.setEnabled(busy)
        self.status_label.setText(status)
        if not busy:
            self.progress_bar.reset()

    def on_task_failed(self, message):
        self._set_busy(False, "任务失败")
        self.log(message)
        QMessageBox.critical(self, "错误", message)

    def _run_worker(self, worker):
        self._workers = [w for w in self._workers if w.isRunning()]
        self._workers.append(worker)
        worker.start()

    def closeEvent(self, event):
        for w in self._workers:
            if isinstance(w, SearchWorker):
                w.cancel()
        for w in self._workers:
            w.wait(3000)
        super().closeEvent(event)
