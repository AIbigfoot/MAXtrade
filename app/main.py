"""程序入口：默认启动GUI；--cli 提供无界面冒烟（打包验证/快速搜索）。

GUI:  python -m app.main
CLI:  python -m app.main --cli --symbol 510300 --days 183 --freq DAILY --workers 1
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys


def run_cli(argv):
    if sys.platform == "win32":
        # 统一CLI输出为UTF-8，并将Windows控制台代码页设为65001，保证管道捕获与控制台均不乱码
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except (AttributeError, OSError):
            pass
    parser = argparse.ArgumentParser(description="网格参数搜索命令行冒烟")
    parser.add_argument("--symbol", default="510300")
    parser.add_argument("--name", default="")
    parser.add_argument("--days", type=int, default=183)
    parser.add_argument("--freq", default="DAILY",
                        choices=["DAILY", "MIN_5", "MIN_15", "MIN_30", "MIN_60", "MIN_1"])
    parser.add_argument("--cash", type=float, default=100000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--validate-top-n", type=int, default=100,
                        help="样本外验证前N名（-1=全部OK行，0=关闭），默认100")
    parser.add_argument("--export", default="")
    args = parser.parse_args(argv)

    from datetime import datetime, timedelta
    from .core.datafeed import get_bars
    from .core.instruments import classify_symbol, identify_instrument
    from .core.models import BacktestConfig, Frequency
    from .core.optimizer import OptimizeConfig, SearchSpace, run_optimization

    symbol = args.symbol
    asset = classify_symbol(symbol)
    inst = identify_instrument(symbol, args.name)
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=args.days)).strftime("%Y-%m-%d")
    print(f"[CLI] 下载 {symbol} {args.freq} {start}~{end} ...", flush=True)
    bars = get_bars(symbol, asset, Frequency(args.freq), start, end)
    print(f"[CLI] {len(bars)} 根K线，覆盖 {bars.source_metadata['actual_start']} ~ "
          f"{bars.source_metadata['actual_end']}", flush=True)
    out = run_optimization(
        bars, inst, BacktestConfig(initial_cash=args.cash), SearchSpace(),
        OptimizeConfig(parallel=args.workers > 1, workers=args.workers,
                       validate_top_n=args.validate_top_n),
        progress=lambda s, d, t: print(f"\r[CLI] {s} {d}/{t}", end="", flush=True))
    print()
    if out.best is None:
        print("[CLI] 无可用参数组合", out.warnings)
        return 2
    p, tm = out.best.params, out.best.train_metrics
    print(f"[CLI] 最优参数: 下限 {p.lower:.3f} 上限 {p.upper:.3f} 格数 {p.cells} "
          f"{p.grid_type.value} 每格 {p.qty_per_grid} 股")
    print(f"[CLI] 训练收益 {tm.total_return * 100:.2f}%  回撤 {tm.max_drawdown * 100:.2f}%  "
          f"买入持有 {tm.benchmark_return * 100:.2f}%  往返 {tm.completed_grid_cycles}")
    if out.best.validation_metrics:
        vm = out.best.validation_metrics
        print(f"[CLI] 验证收益 {vm.total_return * 100:.2f}%  回撤 {vm.max_drawdown * 100:.2f}%  "
              f"买入持有 {vm.benchmark_return * 100:.2f}%")
    if args.export:
        from .report.exporter import export_optimization
        files = export_optimization(out, args.export, f"{symbol} CLI", bars.source_metadata)
        for f in files:
            print(f"[CLI] 已导出 {f}")
    print("[CLI] 完成")
    return 0


def run_gui():
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    window = MainWindow()
    window.show()
    return app.exec()


def main():
    multiprocessing.freeze_support()
    if "--cli" in sys.argv:
        sys.exit(run_cli([a for a in sys.argv[1:] if a != "--cli"]))
    sys.exit(run_gui())


if __name__ == "__main__":
    main()
