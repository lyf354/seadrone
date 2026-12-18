"""YOLO 标注 → COCO GT json（供 pycocotools 计算 APs / APm / APl）。

为什么需要它：实测 `yolo val` 的输出只有 Class / Images / Instances / Box(P) / R /
mAP50 / mAP50-95，**不给小/中/大目标的 AP**（规划书 6.5.2 预测的第一个坑，已证实）。
所以走 6.5.2 的「备选」路径：导出 COCO 格式 → pycocotools 计算。

用法：
    python scripts/yolo2coco.py --data configs/data.yaml --split val --out results/coco/val_gt.json

口径说明（脚本头部固定，改口径 = 全量重跑）：
    - bbox 用 COCO 的 [x, y, w, h]，单位为原图像素，x/y 为左上角
    - YOLO 的归一化 cx,cy,w,h 换算而来；多边形标签取外接矩形
    - iscrowd = 0，area = w * h（pycocotools 用它划分 small/medium/large）
    - category_id = 类别索引 + 1（COCO 从 1 开始）
    - 划分沿用官方 data.yaml，不自行重划
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_data_yaml(path: Path) -> dict:
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} 不是合法的 YOLO data.yaml")
    return cfg


def split_dirs(cfg: dict, split: str, base: Path) -> list[Path]:
    entry = cfg.get(split)
    if entry is None:
        return []
    rels = entry if isinstance(entry, list) else [entry]
    return [base / str(r) for r in rels]


def label_path_for(img: Path, base: Path) -> Path:
    """images/train/shard_000/1.jpg → labels/train/shard_000/1.txt"""
    rel = img.relative_to(base)
    parts = list(rel.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return (base / Path(*parts)).with_suffix(".txt")
    return (base / "labels" / rel).with_suffix(".txt")


def parse_label_line(line: str):
    """返回 (class_id, x, y, w, h) 归一化值；支持 bbox 与多边形。"""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(vals) == 4:
        cx, cy, w, h = vals
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = x2 - x1, y2 - y1
    else:
        return None

    if w <= 0 or h <= 0:
        return None
    return cls, cx, cy, w, h


def build_coco(data_yaml: Path, split: str = "val", limit: int = 0, verbose: bool = True) -> dict:
    from PIL import Image

    cfg = load_data_yaml(data_yaml)
    base = Path(cfg.get("path", "."))
    names = cfg.get("names") or {}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    images, annotations, skipped = [], [], 0
    ann_id = 1
    img_id = 1

    dirs = split_dirs(cfg, split, base)
    if not dirs:
        raise SystemExit(f"[ERROR] data.yaml 里没有 {split} 划分，或路径为空")

    files: list[Path] = []
    for d in dirs:
        if not d.exists():
            print(f"[WARN] 目录不存在，跳过：{d}", file=sys.stderr)
            continue
        files.extend(sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"[ERROR] {split} 划分下没找到图片")

    for i, img_path in enumerate(files, 1):
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception as exc:
            print(f"[WARN] 读不出尺寸，跳过 {img_path}: {exc}", file=sys.stderr)
            skipped += 1
            continue

        images.append(
            {
                "id": img_id,
                "file_name": str(img_path.relative_to(base)).replace("\\", "/"),
                "width": width,
                "height": height,
            }
        )

        lbl = label_path_for(img_path, base)
        if lbl.is_file():
            for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parsed = parse_label_line(line.strip())
                if parsed is None:
                    continue
                cls, cx, cy, w, h = parsed
                bw, bh = w * width, h * height
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cls + 1,
                        "bbox": [round((cx - w / 2) * width, 2), round((cy - h / 2) * height, 2),
                                 round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        img_id += 1
        if verbose and i % 500 == 0:
            print(f"  ... {i}/{len(files)} 张", file=sys.stderr)

    coco = {
        "info": {"description": "SeaDronesSee v2 (YOLO→COCO)", "version": "1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": int(k) + 1, "name": str(v), "supercategory": "object"}
                       for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))],
    }
    if verbose:
        print(f"[OK] {split}: 图像 {len(images)}，标注 {len(annotations)}，跳过 {skipped}")
    return coco


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="YOLO → COCO GT json")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", default="results/coco/val_gt.json")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张（调试用）")
    args = ap.parse_args(argv)

    coco = build_coco(Path(args.data), args.split, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] 写出 {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
