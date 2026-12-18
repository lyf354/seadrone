"""W2 因子统计：目标尺度分桶 + 图像分辨率分布。

对应规划书 4.4 / 6.2 的 8 项核验中可直接脚本化的 4 项：
    - 图像与标注总量
    - 空标注比例
    - 目标尺度分布（按短边分桶 <16 / 16–32 / 32–64 / 64+，原图坐标系）
    - 图像分辨率分布（含「唯一分辨率占比」，H3 裁决依据）

用法：
    python scripts/factors.py --images <数据集>/images --labels <数据集>/labels --out results/w2_factors.csv

输出 CSV 四列：section,key,count,ratio
    section=overall     总量类
    section=class       每个类别的实例数
    section=scale       短边分桶
    section=resolution  各分辨率的图像数（唯一分辨率占比见 overall/unique_resolution_ratio）

注意：分桶始终在原图坐标系上计算。切片只影响检测过程，不改变评测的尺子。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# 短边分桶（像素）。海上目标多为细长形，短边比面积更能反映「是否看得见」。
BUCKETS = (
    ("b_lt16", 0.0, 16.0),
    ("b_16_32", 16.0, 32.0),
    ("b_32_64", 32.0, 64.0),
    ("b_ge64", 64.0, float("inf")),
)

SMALL_AREA = 32.0 ** 2  # COCO small: area < 32^2


def bucket_of(short_side: float) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= short_side < hi:
            return name
    return BUCKETS[-1][0]


def parse_label_line(line: str):
    """返回 (class_id, w, h)，均为归一化值；无法解析返回 None。

    支持：
        cls cx cy w h                （YOLO bbox）
        cls x1 y1 x2 y2 ...          （YOLO 多边形 / OBB，坐标成对出现）
    """
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(vals) == 4:
        _, _, w, h = vals
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
    else:
        return None

    if w <= 0 or h <= 0:
        return None
    return cls, w, h


def image_size(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (width, height)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="目标尺度分桶 + 图像分辨率分布")
    ap.add_argument("--images", required=True, help="图像根目录（递归扫描）")
    ap.add_argument("--labels", required=True, help="标注根目录（与图像目录同构）")
    ap.add_argument("--out", default="results/w2_factors.csv", help="输出 CSV 路径")
    ap.add_argument("--json", dest="json_out", default=None, help="可选：额外输出 JSON 摘要")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试用，0=全部）")
    args = ap.parse_args(argv)

    images_root = Path(args.images)
    labels_root = Path(args.labels)
    if not images_root.is_dir():
        print(f"[ERROR] 图像目录不存在: {images_root}", file=sys.stderr)
        return 2
    if not labels_root.is_dir():
        print(f"[ERROR] 标注目录不存在: {labels_root}", file=sys.stderr)
        return 2

    files = sorted(p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"[ERROR] 在 {images_root} 下没找到图片", file=sys.stderr)
        return 2

    scale_counts = Counter({name: 0 for name, _, _ in BUCKETS})
    class_counts: Counter = Counter()
    res_counts: Counter = Counter()
    instances = 0
    small_instances = 0
    missing_label = 0
    empty_label = 0
    bad_lines = 0

    for i, img_path in enumerate(files, 1):
        try:
            width, height = image_size(img_path)
        except Exception as exc:  # 损坏图直接跳过，但要计数
            print(f"[WARN] 读不出尺寸，跳过 {img_path}: {exc}", file=sys.stderr)
            continue

        res_counts[(width, height)] += 1

        rel = img_path.relative_to(images_root).with_suffix(".txt")
        label_path = labels_root / rel

        if not label_path.is_file():
            missing_label += 1
            continue

        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            empty_label += 1
            continue

        for line in lines:
            parsed = parse_label_line(line)
            if parsed is None:
                bad_lines += 1
                continue
            cls, nw, nh = parsed
            w_px, h_px = nw * width, nh * height
            scale_counts[bucket_of(min(w_px, h_px))] += 1
            class_counts[cls] += 1
            instances += 1
            if w_px * h_px < SMALL_AREA:
                small_instances += 1

        if i % 500 == 0:
            print(f"  ... {i}/{len(files)} 张", file=sys.stderr)

    n_images = sum(res_counts.values())
    unique_res, unique_count = (res_counts.most_common(1)[0] if res_counts else ((0, 0), 0))
    unique_ratio = round(unique_count / n_images, 4) if n_images else 0.0

    rows = []

    def add(section, key, count, ratio=""):
        rows.append((section, key, count, ratio))

    add("overall", "images_total", n_images)
    add("overall", "files_scanned", len(files))
    add("overall", "missing_label", missing_label, round(missing_label / n_images, 4) if n_images else "")
    add("overall", "empty_label", empty_label, round(empty_label / n_images, 4) if n_images else "")
    add("overall", "instances_total", instances)
    add("overall", "instances_small_coco", small_instances, round(small_instances / instances, 4) if instances else "")
    add("overall", "bad_label_lines", bad_lines)
    # 唯一分辨率占比：H3 裁决依据；占比最高的分辨率见 resolution 段第一行
    add("overall", "unique_resolution_ratio", unique_count, unique_ratio)

    for name, _, _ in BUCKETS:
        c = scale_counts[name]
        add("scale", name, c, round(c / instances, 4) if instances else "")
    add("scale", "median_short_side_note", "见 experiments.csv 的「切片内目标中位短边」", "")

    for cls in sorted(class_counts):
        add("class", f"class_{cls}", class_counts[cls], round(class_counts[cls] / instances, 4) if instances else "")

    for (w, h), c in sorted(res_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        add("resolution", f"{w}x{h}", c, round(c / n_images, 4) if n_images else "")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "key", "count", "ratio"])
        writer.writerows(rows)

    if args.json_out:
        payload = {
            "images_total": n_images,
            "missing_label": missing_label,
            "empty_label": empty_label,
            "instances_total": instances,
            "instances_small_coco": small_instances,
            "scale_buckets": dict(scale_counts),
            "classes": dict(sorted(class_counts.items())),
            "resolutions": {f"{w}x{h}": c for (w, h), c in sorted(res_counts.items(), key=lambda kv: -kv[1])},
            "unique_resolution_ratio": unique_ratio,
            "bad_label_lines": bad_lines,
        }
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 控制台摘要：每项都要有「数字 + 结论」 ----
    print()
    print("=" * 60)
    print(f"图像总数        {n_images}")
    print(f"标注缺失        {missing_label}    空标注文件 {empty_label}")
    print(f"实例总数        {instances}    (COCO small {small_instances}, "
          f"{(small_instances / instances * 100 if instances else 0):.1f}%)")
    print("短边分桶:")
    for name, _, _ in BUCKETS:
        c = scale_counts[name]
        print(f"  {name:<10} {c:>8}   {(c / instances * 100 if instances else 0):5.1f}%")
    print(f"分辨率种类      {len(res_counts)}    唯一分辨率占比 {unique_ratio:.1%} "
          f"({unique_res[0]}x{unique_res[1]})")
    if unique_ratio >= 0.9:
        print("→ H3 预判：唯一分辨率 ≥90%，H3 不适用，W10 改为 E6 深化 + 失败案例分析")
    elif unique_ratio >= 0.5:
        print("→ H3 预判：唯一分辨率 50%–90%，有条件做，W5 再确认一次")
    else:
        print("→ H3 预判：唯一分辨率 <50%，按原计划做 E7")
    print("=" * 60)
    print(f"已写出 {out_path.resolve()}")
    if args.json_out:
        print(f"已写出 {Path(args.json_out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
