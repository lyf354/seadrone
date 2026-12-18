"""W2-1 第 8 项：重复 / 近重复帧检查。

SeaDronesSee 的图像来自无人机视频，连续帧天然高度相似，所以这项核验的目的是
**量化**重复程度并在报告中说明它对比值的影响，不是「删掉重复」。

方法：dHash（8×8 水平梯度指纹，64 bit），Hamming 距离 ≤ 阈值视为近重复。
      解码用 JPEG draft 降采样，1000 张约 10 秒。

用法：
    python scripts/dup_check.py --sample 1000          # 随机抽 1000 张（推荐，代表性好）
    python scripts/dup_check.py --sample 1000 --threshold 2
    python scripts/dup_check.py --limit 300            # 前 300 张（通常是同一段视频，仅供对照）

输出：results/duplicates.csv（组号、张数、路径、与组代表的距离）+ 控制台摘要
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SIZE = 8


def dhash(path: Path) -> int | None:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.draft("L", (SIZE * 8, SIZE * 8))  # JPEG 快速降采样
            im = im.convert("L").resize((SIZE + 1, SIZE), Image.BILINEAR)
            px = im.tobytes()
    except Exception:
        return None

    bits = 0
    i = 0
    w = SIZE + 1
    for r in range(SIZE):
        base = r * w
        for c in range(SIZE):
            if px[base + c] < px[base + c + 1]:
                bits |= 1 << i
            i += 1
    return bits


def popcount_matrix(x: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape, dtype=np.uint8)
    t = x.copy()
    while t.any():
        out += (t & np.uint64(1)).astype(np.uint8)
        t >>= np.uint64(1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="重复/近重复帧检查（dHash）")
    ap.add_argument("--images", default=r"E:\seadrone-data\SeaDronesSee\data\images")
    ap.add_argument("--sample", type=int, default=1000, help="随机抽样张数（0=全量，10k 张会较慢）")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张（不做随机）")
    ap.add_argument("--threshold", type=int, default=2, help="Hamming 阈值，2 较严格")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/duplicates.csv")
    args = ap.parse_args(argv)

    root = Path(args.images)
    if not root.is_dir():
        raise SystemExit(f"[ERROR] 图像目录不存在: {root}")

    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    total = len(files)
    if args.limit:
        files = files[: args.limit]
    elif args.sample:
        rng = random.Random(args.seed)
        files = sorted(rng.sample(files, min(args.sample, total)))

    print(f"候选 {total} 张 → 取 {len(files)} 张（阈值 {args.threshold}）...")

    items, bad = [], 0
    for i, p in enumerate(files, 1):
        h = dhash(p)
        if h is None:
            bad += 1
            continue
        items.append((p, h))
        if i % 500 == 0:
            print(f"  ... {i}/{len(files)}", file=sys.stderr)

    if len(items) < 2:
        raise SystemExit("[ERROR] 有效图片不足 2 张")

    hashes = np.array([h for _, h in items], dtype=np.uint64)
    dist = popcount_matrix(np.bitwise_xor(hashes[:, None], hashes[None, :]))
    np.fill_diagonal(dist, 255)

    # 并查集分组
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in np.nonzero(dist[i] <= args.threshold)[0]:
            union(i, int(j))

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    groups = sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)

    dup = sum(len(g) for g in groups)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "group_size", "path", "distance_to_rep"])
        for gi, g in enumerate(groups, 1):
            rep = items[g[0]][1]
            for idx in g:
                w.writerow([gi, len(g), str(items[idx][0]), int(dist[g[0], idx])])

    print()
    print("=" * 58)
    print(f"抽样          {n} 张（全集 {total}）")
    print(f"解码失败      {bad}")
    print(f"近重复        {dup} 张，占抽样的 {dup / n * 100:.2f}%")
    print(f"重复组数      {len(groups)}")
    if groups:
        print(f"最大一组      {len(groups[0])} 张：{items[groups[0][0]][0].name} ...")
    print(f"明细          {out}")
    print("=" * 58)
    print("说明：SeaDronesSee 来自无人机视频，连续帧天然相似；")
    print("      该比例用于说明『评测集内存在相关样本』，不据此删数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
