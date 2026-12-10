"""pyqtgraph 图表：权益/回撤曲线、K线网格成交叠加、参数热力图。

x 轴统一使用K线索引，刻度文本显示日期，避免大数据量下时间轴性能问题。
颜色约定：买入红色、卖出绿色（A股习惯）。
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPicture, QPainter
from pyqtgraph import GraphicsLayoutWidget

from ..core.models import BacktestResult, BarData, Side
from ..core.grid import build_prices

pg.setConfigOptions(antialias=True, background="w", foreground="k")

COLOR_BUY = "#d43f3f"
COLOR_SELL = "#1e9e50"
COLOR_TRAIN = "#2060c0"
COLOR_VALID = "#c07020"


def _date_ticks(ts: np.ndarray, max_ticks: int = 8):
    """生成稀疏的 (索引, 日期字符串) 刻度。"""
    from datetime import datetime
    n = len(ts)
    if n == 0:
        return []
    step = max(1, n // max_ticks)
    ticks = []
    for i in range(0, n, step):
        dt = datetime.fromtimestamp(int(ts[i]))
        label = dt.strftime("%m-%d %H:%M") if dt.hour or dt.minute else dt.strftime("%y-%m-%d")
        ticks.append((i, label))
    return ticks


class EquityChart(GraphicsLayoutWidget):
    """权益曲线 + 回撤曲线（上下联动）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.equity_plot = self.addPlot(row=0, col=0)
        self.equity_plot.showGrid(x=True, y=True, alpha=0.25)
        self.dd_plot = self.addPlot(row=1, col=0)
        self.dd_plot.showGrid(x=True, y=True, alpha=0.25)
        self.dd_plot.setXLink(self.equity_plot)
        self.equity_plot.setLabel("left", "权益(元)")
        self.dd_plot.setLabel("left", "回撤")
        self.ci.layout.setRowStretchFactor(0, 3)
        self.ci.layout.setRowStretchFactor(1, 1)

    def show_result(self, result: BacktestResult | None, color: str = COLOR_TRAIN):
        self.equity_plot.clear()
        self.dd_plot.clear()
        if result is None or len(result.equity_values) == 0:
            return
        ts = result.equity_timestamps
        eq = result.equity_values
        cash0 = result.config.initial_cash
        x = np.arange(len(eq))
        self.equity_plot.plot(x, eq, pen=pg.mkPen(color, width=2))
        self.equity_plot.addItem(pg.InfiniteLine(
            pos=cash0, angle=0, movable=False,
            pen=pg.mkPen("#999999", style=Qt.PenStyle.DashLine)))
        peak = np.maximum.accumulate(np.concatenate(([cash0], eq)))[1:]
        dd = (peak - eq) / np.where(peak > 0, peak, 1.0)
        self.dd_plot.plot(x, -dd, pen=pg.mkPen("#b03030", width=1), fillLevel=0,
                          brush=pg.mkBrush(QColor(176, 48, 48, 60)))
        ticks = _date_ticks(ts)
        for plot in (self.equity_plot, self.dd_plot):
            plot.getAxis("bottom").setTicks([ticks])


class CandlestickItem(pg.GraphicsObject):
    def __init__(self, bars: BarData):
        super().__init__()
        self.bars = bars
        self.picture = QPicture()
        self._generate()

    def _generate(self):
        painter = QPainter(self.picture)
        w = 0.35
        for i in range(len(self.bars)):
            o, h, l, c = (float(self.bars.open[i]), float(self.bars.high[i]),
                          float(self.bars.low[i]), float(self.bars.close[i]))
            up = c >= o
            color = QColor(COLOR_BUY if up else COLOR_SELL)
            painter.setPen(pg.mkPen(color))
            painter.drawLine(pg.QtCore.QPointF(i, l), pg.QtCore.QPointF(i, h))
            painter.setBrush(pg.mkBrush(color if up else QColor("white")))
            top, bottom = max(o, c), min(o, c)
            height = max(top - bottom, 1e-9)
            painter.drawRect(pg.QtCore.QRectF(i - w, bottom, 2 * w, height))
        painter.end()

    def paint(self, painter, *args):
        self.picture.play(painter)

    def boundingRect(self):
        return pg.QtCore.QRectF(self.picture.boundingRect())


class GridCandleChart(GraphicsLayoutWidget):
    """K线 + 网格价格线 + 成交点。默认只展示末尾 max_bars 根保证流畅。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = self.addPlot()
        self.plot.showGrid(x=True, y=True, alpha=0.25)

    def show_result(self, bars: BarData, result: BacktestResult | None, max_bars: int = 250):
        self.plot.clear()
        if result is None:
            return
        n = len(bars)
        start = max(0, n - max_bars)
        sub = bars.slice(start, n)
        item = CandlestickItem(sub)
        item.setPos(start, 0)  # 子数据索引平移到原始索引坐标
        self.plot.addItem(item)
        prices = build_prices(result.params)
        for j, price in enumerate(prices):
            if j == 0:
                pen = pg.mkPen(COLOR_SELL, width=2)
            elif j == len(prices) - 1:
                pen = pg.mkPen(COLOR_BUY, width=2)
            else:
                pen = pg.mkPen("#888888", style=Qt.PenStyle.DashLine)
            self.plot.addItem(pg.InfiniteLine(pos=price, angle=0, movable=False, pen=pen))
        buys = [t for t in result.trades if t.side != Side.SELL and start <= _index_of(bars, t.timestamp) < n]
        sells = [t for t in result.trades if t.side == Side.SELL and start <= _index_of(bars, t.timestamp) < n]
        for trades, color, symbol in ((buys, COLOR_BUY, "t1"), (sells, COLOR_SELL, "t")):
            if not trades:
                continue
            xs = [_index_of(bars, t.timestamp) for t in trades]
            ys = [t.execution_price for t in trades]
            self.plot.addItem(pg.ScatterPlotItem(
                x=xs, y=ys, symbol=symbol, size=12,
                brush=pg.mkBrush(color), pen=pg.mkPen(color)))
        self.plot.getAxis("bottom").setTicks([_date_ticks(bars.timestamps)])
        self.plot.setXRange(start - 1, n + 1)


def _index_of(bars: BarData, timestamp: int) -> int:
    idx = int(np.searchsorted(bars.timestamps, timestamp))
    return min(idx, len(bars) - 1)


class HeatmapChart(GraphicsLayoutWidget):
    """上限偏移 × 下限偏移 的收益热力图（固定格数与网格类型）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = self.addPlot()
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.colorbar = None
        self.plot.setLabel("bottom", "上限偏移%")
        self.plot.setLabel("left", "下限偏移%")

    def show_matrix(self, matrix: np.ndarray, x_labels: list[str], y_labels: list[str]):
        self.plot.clear()
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        if matrix.size == 0 or np.all(np.isnan(matrix)):
            return
        finite = matrix[np.isfinite(matrix)]
        vmin, vmax = float(finite.min()), float(finite.max())
        # 手工绿-黄-红渐变（高收益红色），不依赖matplotlib色标
        cmap = pg.ColorMap([0.0, 0.5, 1.0],
                           [(30, 158, 80), (255, 255, 210), (212, 63, 63)])
        self.image.setImage(matrix.T, levels=(vmin, vmax), lut=cmap.getLookupTable())
        ny, nx = matrix.shape[1], matrix.shape[0]
        self.image.setRect(0, 0, nx, ny)
        self.plot.getAxis("bottom").setTicks([[(i + 0.5, s) for i, s in enumerate(x_labels)]])
        self.plot.getAxis("left").setTicks([[(i + 0.5, s) for i, s in enumerate(y_labels)]])
        # 单元格数值文本
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                if np.isfinite(v):
                    text = pg.TextItem(f"{v:.1f}", color="k")
                    text.setPos(i + 0.5, j + 0.5)
                    self.plot.addItem(text)
