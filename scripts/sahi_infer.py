"""SAHI 切片推理（E1–E4）。

对应规划书 6.4 的五步：切图 → 逐片检测 → 坐标映射 → 合并去重 → 原图坐标评测。
本脚本负责前三步 + 合并，并同时导出：
    <out>/vis/<name>.png            带框图（三格/四联图素材）
    <out>/predictions_coco.json     预演用预测（坐标已还原到原图；正式指标请直接跑 evaluate.py）
    <out>/per_image.csv             每张图的检出数与耗时
    <out>/summary.json              均值/中位数时延、检出总数

用法：
    python scripts/sahi_infer.py --weights runs/train/e0_seed0/weights/best.pt ^
        --source E:/seadrone-data/SeaDronesSee/data/images/val --slice 640 --overlap 0.2 ^
        --imgsz 640 --out results/E2_vis

参数口径（与 6.4 一致）：
    slice 512/640/800，overlap 0.2/0.3，conf 0.25（E6 另测 0.15/0.35），iou 0.5（跨片合并阈值）
    与 evaluate.py 的切片评测保持一致：保留 SAHI 的整图那一路，postprocess=NMS、match=IOU；
    **正式 AP 指标一律由 evaluate.py 计算**，本脚本只用于预演与导出可视化。

注意：切片结果必须还原到原图坐标再匹配，否则数字虚高且无法与他人对比。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(source: Path):
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SAHI 切片推理（ultralytics 后端）")
    ap.add_argument("--weights", required=True, help="训练好的 best.pt")
    ap.add_argument("--source", required=True, help="图片或目录")
    ap.add_argument("--slice", dest="slice_size", type=int, default=640, help="切片边长：512/640/800")
    ap.add_argument("--overlap", type=float, default=0.2, help="重叠比例：0.2/0.3")
    ap.add_argument("--imgsz", type=int, default=640, help="每片送进模型的尺寸")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", dest="merge_iou", type=float, default=0.5, help="跨片重复框合并阈值")
    ap.add_argument("--device", default=None, help="cuda:0 / cpu，默认自动")
    ap.add_argument("--out", required=True, help="输出目录，如 results/E2")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    args = ap.parse_args(argv)

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"[ERROR] 权重不存在: {weights}", file=sys.stderr)
        return 2

    try:
        from PIL import Image
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
    except ImportError as exc:
        print(f"[ERROR] 缺少依赖：{exc}. 请先 pip install -r requirements.txt", file=sys.stderr)
        return 2

    source = Path(args.source)
    images = collect_images(source)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"[ERROR] 在 {source} 下没找到图片", file=sys.stderr)
        return 2

    device = args.device
    if device is None:
        try:
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    out_dir = Path(args.out)
    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"权重      {weights}")
    print(f"切片      {args.slice_size} / overlap {args.overlap} / imgsz {args.imgsz}")
    print(f"设备      {device}")
    print(f"图片      {len(images)} 张 -> {out_dir}")

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights),
        confidence_threshold=args.conf,
        device=device,
        image_size=args.imgsz,
    )

    coco_images = []
    coco_annotations = []
    per_image = []
    latencies = []
    ann_id = 1

    for idx, img_path in enumerate(images, 1):
        with Image.open(img_path) as im:
            width, height = im.size

        t0 = time.perf_counter()
        result = get_sliced_prediction(
            str(img_path),
            model,
            slice_height=args.slice_size,
            slice_width=args.slice_size,
            overlap_height_ratio=args.overlap,
            overlap_width_ratio=args.overlap,
            perform_standard_pred=True,    # 与 evaluate.py 的切片口径一致（SAHI 官方默认）
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=args.merge_iou,
            verbose=0,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        anns = result.to_coco_annotations()  # 坐标已还原到原图
        coco_images.append({"id": idx, "file_name": img_path.name, "width": width, "height": height})
        for ann in anns:
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": ann.get("category_id", -1),
                    "category_name": ann.get("category_name", ""),
                    "bbox": [float(v) for v in ann["bbox"]],   # [x, y, w, h]，原图坐标（转 float，numpy 类型不能直接 JSON）
                    "score": float(ann.get("score", 0.0)),
                    "area": ann["bbox"][2] * ann["bbox"][3],
                }
            )
            ann_id += 1

        try:
            result.export_visuals(export_dir=str(vis_dir), file_name=img_path.stem)
        except Exception as exc:  # 可视化失败不影响指标
            print(f"[WARN] 可视化失败 {img_path.name}: {exc}", file=sys.stderr)

        per_image.append((img_path.name, len(anns), round(latency_ms, 1)))
        print(f"  [{idx}/{len(images)}] {img_path.name}  检出 {len(anns):>4}  {latency_ms:8.1f} ms")

    med = statistics.median(latencies) if latencies else 0.0
    mean = statistics.fmean(latencies) if latencies else 0.0

    with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "detections", "latency_ms"])
        writer.writerows(per_image)

    (out_dir / "predictions_coco.json").write_text(
        json.dumps({"images": coco_images, "annotations": coco_annotations}, ensure_ascii=False),
        encoding="utf-8",
    )

    summary = {
        "weights": str(weights),
        "slice": args.slice_size,
        "overlap": args.overlap,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "merge_iou": args.merge_iou,
        "device": device,
        "images": len(images),
        "detections": len(coco_annotations),
        "latency_ms_mean": round(mean, 1),
        "latency_ms_median": round(med, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("=" * 60)
    print(f"图片 {len(images)}    检出 {len(coco_annotations)}")
    print(f"时延 中位数 {med:.1f} ms    平均 {mean:.1f} ms")
    print(f"预测  {(out_dir / 'predictions_coco.json').resolve()}")
    print("=" * 60)
    print("提醒：切片数与时延要一起报告；APs 需用统一评测脚本在原图坐标下计算。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
