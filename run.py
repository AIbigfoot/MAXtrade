"""PyInstaller 打包入口：以包形式导入 app，避免相对导入失败。"""
import multiprocessing

from app.main import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
