"""后台任务线程：数据下载、参数搜索、单组合详情回测。

所有耗时任务在 QThread 中执行，通过信号与UI通信，主线程不阻塞。
参数搜索内部使用进程池（optimizer），取消时先取消未开始任务再退出。
"""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from ..core.datafeed import DataFeedError, fetch_symbol_name, get_bars
from ..core.engine import run_backtest
from ..core.instruments import identify_instrument
from ..core.optimizer import run_optimization


class DownloadWorker(QThread):
    finished_ok = Signal(dict)   # {bars, minute_bars, inst, name}
    failed = Signal(str)
    log = Signal(str)

    def __init__(self, symbol, asset_type, override_settlement,
                 frequency, minute_frequency, start, end, two_stage,
                 commission_rate, min_commission, refresh=False, parent=None):
        super().__init__(parent)
        self.args = dict(symbol=symbol, asset_type=asset_type,
                         override_settlement=override_settlement,
                         frequency=frequency, minute_frequency=minute_frequency,
                         start=start, end=end, two_stage=two_stage,
                         commission_rate=commission_rate, min_commission=min_commission,
                         refresh=refresh)

    def run(self):
        a = self.args
        try:
            self.log.emit(f"正在识别标的 {a['symbol']} ...")
            name = fetch_symbol_name(a["symbol"], a["asset_type"])
            inst = identify_instrument(
                a["symbol"], name, override_settlement=a["override_settlement"],
                commission_rate=a["commission_rate"], min_commission=a["min_commission"])
            if name:
                self.log.emit(f"标的名称: {name}，结算规则: {inst.settlement.value}")
            else:
                self.log.emit("未能获取标的名称，T+0/T+1按保守默认处理，请人工核对")
            self.log.emit(f"正在获取 {a['frequency'].value} K线 {a['start']}~{a['end']} ...")
            bars = get_bars(a["symbol"], a["asset_type"], a["frequency"],
                            a["start"], a["end"], refresh=a["refresh"])
            minute_bars = None
            if a["two_stage"] and a["minute_frequency"] is not None:
                self.log.emit(f"正在获取 {a['minute_frequency'].value} 分钟K线（两阶段精测）...")
                minute_bars = get_bars(a["symbol"], a["asset_type"], a["minute_frequency"],
                                       a["start"], a["end"], refresh=a["refresh"])
            self.log.emit(f"数据就绪: {len(bars)} 根K线，"
                          f"实际覆盖 {bars.source_metadata.get('actual_start')} ~ "
                          f"{bars.source_metadata.get('actual_end')}")
            if not bars.source_metadata.get("coverage_ok", True):
                self.log.emit("警告：数据未能完全覆盖请求区间起点，请知悉")
            self.finished_ok.emit(dict(bars=bars, minute_bars=minute_bars, inst=inst, name=name))
        except DataFeedError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"数据获取异常: {exc}")


class SearchWorker(QThread):
    progress = Signal(str, int, int)
    finished_ok = Signal(object)  # OptimizeOutput
    failed = Signal(str)
    cancelled = Signal()
    log = Signal(str)

    def __init__(self, bars, minute_bars, inst, config, space, opt, parent=None):
        super().__init__(parent)
        self.bars, self.minute_bars = bars, minute_bars
        self.inst, self.config, self.space, self.opt = inst, config, space, opt
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            self.log.emit(f"开始参数搜索（进程数 {self.opt.workers if self.opt.parallel else 1}）...")
            out = run_optimization(
                self.bars, self.inst, self.config, self.space, self.opt,
                minute_bars=self.minute_bars,
                progress=lambda s, d, t: self.progress.emit(s, d, t),
                cancel_flag=lambda: self._cancelled,
            )
            if out.best is not None:
                p = out.best.params
                self.log.emit(
                    f"搜索完成，最优: 下限{p.lower:.3f} 上限{p.upper:.3f} 格数{p.cells} "
                    f"{p.grid_type.value} 每格{p.qty_per_grid}股，"
                    f"训练收益{out.best.train_metrics.total_return * 100:.2f}%")
            else:
                self.log.emit("搜索完成，无可用参数组合")
            self.finished_ok.emit(out)
        except InterruptedError:
            self.cancelled.emit()
        except ValueError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            import traceback
            self.failed.emit(f"搜索异常: {exc}\n{traceback.format_exc(limit=3)}")


class DetailWorker(QThread):
    """单个参数组合的完整回测（训练+验证），用于排行中任意行的图表展示。"""
    finished_ok = Signal(object, object, object)  # params, train_result, valid_result
    failed = Signal(str)

    def __init__(self, params, train_bars, valid_bars, inst, config, parent=None):
        super().__init__(parent)
        self.params, self.train_bars, self.valid_bars = params, train_bars, valid_bars
        self.inst, self.config = inst, config

    def run(self):
        try:
            train_result = run_backtest(self.train_bars, self.params, self.config, self.inst)
            valid_result = run_backtest(self.valid_bars, self.params, self.config, self.inst)
            self.finished_ok.emit(self.params, train_result, valid_result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"详情回测失败: {exc}")
