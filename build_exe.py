"""PyInstaller one-dir 打包脚本。

用法: python build_exe.py
产物: dist/GridOptimizer/GridOptimizer.exe（控制台保留，支持 --cli 冒烟）
"""
from PyInstaller.utils.hooks import collect_data_files, collect_submodules
import PyInstaller.__main__

hidden = collect_submodules("akshare")
datas = collect_data_files("akshare")

args = [
    "run.py",  # 顶层入口，保证 app 以包形式导入（相对导入在打包后仍有效）
    "--name=GridOptimizer",
    "--onedir",
    "--console",
    "--noconfirm",
    "--clean",
    "--exclude-module=matplotlib",
    "--exclude-module=tkinter",
]
for h in hidden:
    args.append(f"--hidden-import={h}")
for src, dst in datas:
    args.append(f"--add-data={src};{dst}")

PyInstaller.__main__.run(args)
print("打包完成: dist/GridOptimizer/GridOptimizer.exe")
