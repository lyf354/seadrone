"""SeaDronesSee 数据集一键下载（支持断点续传 + HuggingFace 镜像）。

为什么需要这个脚本：数据 10 GB 量级，W1 最大的不确定项就是下载。huggingface.co 在国内经常
连不上或中途断流，本脚本默认走 hf-mirror.com 镜像，并用 snapshot_download 的增量能力
——中断后**重跑同一条命令**，已完成的文件会跳过，不会从 0 开始。

用法：
    :: 首次先装依赖
    pip install -U huggingface_hub

    :: 下载（默认 hf-mirror，最容易连通）
    python scripts/download_data.py

    :: 指定目录 / 官方源 / 并发数
    python scripts/download_data.py --dest E:\\seadrone-data\\SeaDronesSee --mirror official --workers 2

    :: 只核验（下载完或怀疑文件不全时）
    python scripts/download_data.py --verify-only

下载完的下一步：
    1) 看打印出来的目录结构，确认是不是 images/ + labels/ 的 YOLO 布局
    2) python scripts/factors.py --images <数据>/images --labels <数据>/labels --out results/w2_factors.csv
    3) 把官方 names 贴进 configs/data.yaml，提交一次 = 冻结
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def report(dest: Path) -> int:
    """打印目录结构与关键计数，供核验用。"""
    if not dest.exists():
        print(f"[ERROR] 目录不存在: {dest}", file=sys.stderr)
        return 2

    files = [p for p in dest.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    print()
    print("=" * 64)
    print(f"目录      {dest}")
    print(f"文件数    {len(files)}")
    print(f"总体积    {human(total)}")

    tops = sorted({p.relative_to(dest).parts[0] for p in files})
    print(f"顶层      {', '.join(tops) if tops else '(空)'}")

    n_img = sum(1 for p in files if p.suffix.lower() in IMAGE_EXTS)
    n_lbl = sum(1 for p in files if p.suffix.lower() == ".txt")
    print(f"图片      {n_img}")
    print(f"txt 标签  {n_lbl}")
    if n_img and n_lbl:
        print(f"图像/标注 {n_img / n_lbl:.2f} : 1   （接近 1 说明配对基本完整）")
    print("=" * 64)

    # 找出 images/labels 所在的层级，方便直接喂给 factors.py
    img_dirs = sorted({p.parent for p in files if p.suffix.lower() in IMAGE_EXTS})
    lbl_dirs = sorted({p.parent for p in files if p.suffix.lower() == ".txt"})
    if img_dirs and lbl_dirs:
        print("检测到的图片目录（前 3 个）:")
        for d in img_dirs[:3]:
            print(f"  {d}")
        print("检测到的标签目录（前 3 个）:")
        for d in lbl_dirs[:3]:
            print(f"  {d}")
        print("\n如果上面是 .../images/train、.../labels/train 这种结构，")
        print("把 data 目录下的 images 与 labels 两个目录本身传给 factors.py 的 --images / --labels（不是它们的父目录）。")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SeaDronesSee 下载 / 核验")
    ap.add_argument("--repo", default="dronefreak/SeaDronesSee", help="HuggingFace 数据集 ID")
    ap.add_argument("--dest", default=r"E:\seadrone-data\SeaDronesSee", help="本地保存目录")
    ap.add_argument(
        "--mirror",
        choices=["hf-mirror", "official"],
        default="hf-mirror",
        help="hf-mirror=国内镜像（默认）；official=huggingface.co",
    )
    ap.add_argument("--workers", type=int, default=4, help="并发下载数，网络不稳时降到 2")
    ap.add_argument("--token", default=None, help="私有数据集才需要：HF token")
    ap.add_argument("--verify-only", action="store_true", help="只核验已有文件，不下载")
    args = ap.parse_args(argv)

    dest = Path(args.dest)

    if args.verify_only:
        return report(dest)

    if args.mirror == "hf-mirror":
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"数据集    {args.repo}（dataset）")
    print(f"保存到    {dest}")
    print(f"源        {endpoint}")
    print(f"并发      {args.workers}")
    print()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ERROR] 缺少 huggingface_hub，先执行：pip install -U huggingface_hub", file=sys.stderr)
        return 2

    dest.mkdir(parents=True, exist_ok=True)

    try:
        snapshot_download(
            repo_id=args.repo,
            repo_type="dataset",
            local_dir=str(dest),
            max_workers=args.workers,
            token=args.token,
        )
    except KeyboardInterrupt:
        print("\n[中断] 已下载的部分会保留。重跑同一条命令即可从断点继续，不会重下已有文件。")
        return 130
    except Exception as exc:  # 网络/权限/仓库不存在
        print(f"\n[ERROR] 下载失败：{exc}", file=sys.stderr)
        print("排查顺序：① 换 --mirror official 再试 ② 降并发 --workers 2 "
              "③ 检查磁盘空间 ④ 确认仓库 ID 是否仍有效（镜像可能下架）", file=sys.stderr)
        return 1

    print("\n[完成] 下载结束。")
    return report(dest)


if __name__ == "__main__":
    raise SystemExit(main())
