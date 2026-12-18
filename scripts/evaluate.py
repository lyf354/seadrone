"""统一评测脚本 v1：任意推理方式 → COCO 检测结果 → APs / APm / APl。

背景（规划书 6.5.2，已实测确认）：
    `yolo val` 只输出 mAP50 / mAP50-95 / P / R / 每类 AP，**不输出小/中/大目标 AP**。
    APs 是本项目主指标，因此走备选路径：导出 COCO 格式 → pycocotools 计算。

用法：
    整图（E0 / E-1）：
        python scripts/evaluate.py --weights runs/train/e0_seed0/weights/best.pt --imgsz 640 --out results/E0 --conf 0.25
    切片（E1–E4）：
        python scripts/evaluate.py --weights ... --slice 640 --overlap 0.2 --imgsz 640 --out results/E2 --conf 0.25

固定口径（改了就全量重跑，并在报告里说明）：
    - conf = 0.25（与全部已记录结果一致；低阈值时切片会产生大量框，maxDets=100 会被低分框挤占）
    - NMS IoU = 0.5；pycocotools 的 maxDets = [1, 10, 100]
    - 面积划分按 GT 的 area：small <32²，medium 32²–96²，large >96²
    - 切片结果先还原到原图坐标再匹配（SAHI 已保证这一点）

产出（<out>/）：
    metrics.csv    指标名 + 数值
    per_class.csv  每类 AP / AP50
    summary.json   元信息 + 全部指标
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolo2coco import build_coco  # noqa: E402


def to_coco_bbox(xyxy, width, height):
    x1, y1, x2, y2 = xyxy
    x1 = max(0.0, min(float(x1), width))
    y1 = max(0.0, min(float(y1), height))
    x2 = max(0.0, min(float(x2), width))
    y2 = max(0.0, min(float(y2), height))
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def run_ultralytics(weights: str, files: list[Path], imgsz: int, conf: float, iou: float, device):
    """逐张推理。

    注意：不能把整个文件列表一次性丢给 model.predict —— ultralytics 会把列表里所有图片
    先读成 PIL/ndarray 再推理，1547 张 4K 图会直接把内存吃光（MemoryError）。
    逐张调用虽然慢一点，但内存恒定。
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    dets = []
    for idx, p in enumerate(files, 1):
        res = model.predict(
            source=str(p), imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False
        )
        if not res:
            continue
        item = res[0]
        h, w = item.orig_shape[:2]
        boxes = item.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            score = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, score):
                bbox = to_coco_bbox((x1, y1, x2, y2), w, h)
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue
                dets.append({"image_id": idx, "category_id": int(c) + 1, "bbox": bbox, "score": float(s)})
        if idx % 200 == 0:
            print(f"  ... {idx}/{len(files)} 张", file=sys.stderr)
    return dets


def run_sahi(weights: str, files: list[Path], imgsz: int, conf: float, slice_size: int,
             overlap: float, device, postprocess: str = "NMS", match_metric: str = "IOU",
             match_threshold: float = 0.5, standard_pred: bool = True):
    from PIL import Image
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=weights,
        confidence_threshold=conf,
        device=device or "cuda:0",
        image_size=imgsz,
    )
    dets = []
    for idx, p in enumerate(files, 1):
        with Image.open(p) as im:
            width, height = im.size
        result = get_sliced_prediction(
            str(p),
            model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=standard_pred,
            postprocess_type=postprocess,
            postprocess_match_metric=match_metric,
            postprocess_match_threshold=match_threshold,
            verbose=0,
        )
        for ann in result.to_coco_annotations():
            bbox = to_coco_bbox(
                (ann["bbox"][0], ann["bbox"][1],
                 ann["bbox"][0] + ann["bbox"][2], ann["bbox"][1] + ann["bbox"][3]),
                width, height,
            )
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue
            dets.append(
                {
                    "image_id": idx,
                    "category_id": int(ann["category_id"]) + 1,
                    "bbox": bbox,
                    "score": float(ann.get("score", 0.0)),
                }
            )
        if idx % 100 == 0:
            print(f"  ... {idx}/{len(files)} 张", file=sys.stderr)
    return dets


def coco_eval(gt: dict, dets: list[dict], cat_ids=None, quiet: bool = True):
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not dets:
        return None, None

    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()

    coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    if cat_ids:
        ev.params.catIds = cat_ids
    ev.params.maxDets = [1, 10, 100]
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
    else:
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats, ev


def clean(v) -> float:
    """pycocotools 用 -1 表示「该类没有 GT / 无有效结果」，统一转成 nan。"""
    f = float(v)
    return f if f >= 0 else float("nan")


def fmt(v: float) -> str:
    return "n/a" if v != v else f"{v:.4f}"  # nan != nan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="统一评测：APs / APm / APl")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="统一工作点；所有已记录结果均用 0.25（低阈值 + maxDets=100 会失真）")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU")
    ap.add_argument("--slice", dest="slice_size", type=int, default=0, help=">0 走 SAHI 切片")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--postprocess", default="NMS", choices=["NMS", "GREEDYNMM", "NMM"],
                    help="切片结果合并方式，默认 NMS（SAHI 推荐；GREEDYNMM+IOS 会产生碎片框）")
    ap.add_argument("--match-metric", dest="match_metric", default="IOU", choices=["IOU", "IOS"])
    ap.add_argument("--match-threshold", dest="match_threshold", type=float, default=0.5)
    ap.add_argument("--no-standard-pred", dest="standard_pred", action="store_false",
                    help="关掉 SAHI 的整图那一路，只保留切片（默认开启，与 SAHI 官方一致）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True, help="输出目录，如 results/E0")
    ap.add_argument("--limit", type=int, default=0, help="只评前 N 张（调试用）")
    ap.add_argument("--gt-cache", default=None, help="复用已生成的 COCO GT json")
    args = ap.parse_args(argv)

    if not Path(args.weights).is_file():
        print(f"[ERROR] 权重不存在: {args.weights}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 1) GT ----------
    gt_path = Path(args.gt_cache) if args.gt_cache else out / f"gt_{args.split}.json"
    if gt_path.is_file() and not args.limit:
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        print(f"[OK] 复用 GT {gt_path}（图像 {len(gt['images'])}，标注 {len(gt['annotations'])}）")
    else:
        gt = build_coco(Path(args.data), args.split, args.limit)
        gt_path.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] 构建 GT {gt_path}")

    # 用 GT 里的 file_name 还原图片绝对路径（保证顺序与 image_id 一致）
    import yaml

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    files = [base / img["file_name"] for img in gt["images"]]

    # ---------- 2) 推理 ----------
    if args.slice_size > 0:
        print(f"[..] SAHI 切片推理 slice={args.slice_size} overlap={args.overlap}")
        dets = run_sahi(args.weights, files, args.imgsz, args.conf, args.slice_size, args.overlap,
                        args.device, args.postprocess, args.match_metric, args.match_threshold,
                        args.standard_pred)
    else:
        print(f"[..] 整图推理 imgsz={args.imgsz}")
        dets = run_ultralytics(args.weights, files, args.imgsz, args.conf, args.iou, args.device)
    print(f"[OK] 检测框 {len(dets)} 个")

    (out / "predictions_coco.json").write_text(json.dumps(dets, ensure_ascii=False), encoding="utf-8")

    # ---------- 3) 评测 ----------
    stats, _ = coco_eval(gt, dets)
    if stats is None:
        print("[ERROR] 没有任何检测框，无法评测（先确认权重和 conf）", file=sys.stderr)
        return 1

    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl",
            "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    metrics = {k: clean(v) for k, v in zip(keys, stats)}

    # 每类 AP
    per_class = []
    cat_names = {c["id"]: c["name"] for c in gt["categories"]}
    for cat_id in sorted(cat_names):
        s, _ = coco_eval(gt, dets, cat_ids=[cat_id])
        ok = s is not None and len(s) >= 2
        per_class.append(
            {
                "category_id": cat_id,
                "category": cat_names[cat_id],
                "AP": clean(s[0]) if ok else float("nan"),
                "AP50": clean(s[1]) if ok else float("nan"),
            }
        )

    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in metrics.items():
            w.writerow([k, "" if v != v else round(v, 4)])

    with (out / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["category_id", "category", "AP", "AP50"])
        w.writeheader()
        for row in per_class:
            w.writerow({**row, "AP": "" if row["AP"] != row["AP"] else round(row["AP"], 4),
                        "AP50": "" if row["AP50"] != row["AP50"] else round(row["AP50"], 4)})

    summary = {
        "weights": args.weights,
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "slice": args.slice_size or None,
        "overlap": args.overlap if args.slice_size else None,
        "images": len(gt["images"]),
        "detections": len(dets),
        "metrics": metrics,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("=" * 52)
    print(f"{'AP':<10}{fmt(metrics['AP']):>8}")
    print(f"{'AP50':<10}{fmt(metrics['AP50']):>8}")
    print(f"{'AP75':<10}{fmt(metrics['AP75']):>8}")
    print(f"{'APs':<10}{fmt(metrics['APs']):>8}   <- 主指标")
    print(f"{'APm':<10}{fmt(metrics['APm']):>8}")
    print(f"{'APl':<10}{fmt(metrics['APl']):>8}")
    print("=" * 52)
    print("每类 AP:")
    for row in per_class:
        print(f"  {row['category']:<24}{fmt(row['AP']):>8}")
    print(f"\n产出目录 {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
