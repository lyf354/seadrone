"""替代 `yolo` 命令的入口（用于环境被复制到新路径后的情况）。

背景：pip 生成的 `Scripts\yolo.exe` 内部把 python 路径写死了
（形如 `#!E:\\threesave\\miniconda\\envs\\seadrone\\python.exe`）。
整个环境目录被拷到别的路径后，这个 exe 会因为找不到原来的 python 而报错。
本文件用当前解释器直接调用 ultralytics 的入口点，与 `yolo` 命令完全等价。

用法（仓库根目录下）：
    yolo detect train data=configs/data.yaml model=yolov8n.pt imgsz=640 epochs=2 ...
    python scripts/yolo_cli.py detect train ...

若环境路径没变，直接用 yolo 命令即可，不需要本文件。
"""

import sys


def main() -> None:
    from ultralytics.cfg import entrypoint

    sys.argv[0] = "yolo"
    entrypoint()


if __name__ == "__main__":
    main()
