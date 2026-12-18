"""提交前自检：把规划书 8.4 的三条硬纪律变成可执行检查。

检查项：
    1. 单个被跟踪文件 > 50 MB        → 必须走网盘
    2. data/ 下的数据本体被跟踪      → 只有 data/README.md 允许入库
    3. 权重/导出模型被跟踪           → *.pt / *.pth / *.onnx / *.engine
    4. runs/ 被跟踪                  → 训练输出不入库

用法：
    python scripts/check_repo.py

退出码：0 通过；1 有违规。
建议挂在提交前：.git/hooks/pre-commit 里写 `python scripts/check_repo.py`。
"""

from __future__ import annotations

import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path

LIMIT_MB = 50
WEIGHT_PATTERNS = ("*.pt", "*.pth", "*.onnx", "*.engine", "*.torchscript")
ALLOW_DATA = {"data/README.md"}


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False, encoding="utf-8", errors="replace"
    ).stdout


def main() -> int:
    if shutil.which("git") is None:
        print("[ERROR] 找不到 git，先装 Git for Windows 并重开终端", file=sys.stderr)
        return 2

    if git("rev-parse", "--is-inside-work-tree").strip() != "true":
        print("[ERROR] 当前目录不是 git 仓库", file=sys.stderr)
        return 2

    tracked = [p for p in git("ls-files", "-z").split("\0") if p]
    if not tracked:
        print("仓库里还没有被跟踪的文件（首次提交前运行属于正常）")
        return 0

    root = Path(git("rev-parse", "--show-toplevel").strip() or ".")
    problems = []

    for rel in tracked:
        norm = rel.replace("\\", "/")
        path = root / rel
        if not path.is_file():
            continue

        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > LIMIT_MB:
            problems.append(f"[50MB] {norm}  {size_mb:.1f} MB  → 移到网盘，仓库只留路径说明")

        if any(fnmatch.fnmatch(norm, pat) for pat in WEIGHT_PATTERNS):
            problems.append(f"[权重] {norm}  → 权重不入库，README 里写清获取方式或路径")

        if norm.startswith("runs/"):
            problems.append(f"[runs] {norm}  → 训练输出不入库")

        if norm.startswith("data/") and norm not in ALLOW_DATA:
            problems.append(f"[数据] {norm}  → data/ 只允许 README.md")

    print(f"被跟踪文件：{len(tracked)} 个")
    if problems:
        print(f"\n发现 {len(problems)} 处违规：")
        for p in problems:
            print("  " + p)
        print("\n处理后再提交。参照 README「协作纪律」。")
        return 1

    print("通过：无 50MB 以上文件，无数据/权重/runs 入库。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
