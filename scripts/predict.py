"""整图推理（E0 基线 / 开箱清单第 10 条「用预训练权重跑一张图」）。

用法：
    # 用 COCO 预训练权重快速验证环境（不需要数据集）
    python scripts/predict.py --weights yolov8n.pt --source path/to/test.jpg

    # 用训练好的权重跑 E0
    python scripts/predict.py --weights runs/train/e0_seed0/weights/best.pt ^
        --source E:/seadrone-data/SeaDronesSee/data/images/val --imgsz 640 --project runs/predict --name e0

产出：runs/predict/<name>/ 下带框图；终端打印张数、每图耗时（均值/中位数）、结果目录。
耗时口径与规划书一致：用 ultralytics 自报的 preprocess+inference+postprocess 单图耗时，
不含模型加载与首次预热；正式报告的「单图时延」取预热后 30 张的中位数，本脚本给的中位数可直接用。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="整图推理（ultralytics YOLO）")
    ap.add_argument("--weights", default="yolov8n.pt", help="权重路径，默认 COCO 预训练 yolov8n.pt")
    ap.add_argument("--source", required=True, help="图片、目录或 glob，如 path/to/img.jpg")
    ap.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸（E-1 用 1280）")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU")
    ap.add_argument("--device", default=None, help="cuda:0 / cpu，默认自动")
    ap.add_argument("--project", default="runs/predict")
    ap.add_argument("--name", default="exp")
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 未安装 ultralytics：pip install -r requirements.txt", file=sys.stderr)
        return 2

    if not Path(args.weights).exists() and not args.weights.endswith(".pt"):
        print(f"[ERROR] 权重不存在: {args.weights}", file=sys.stderr)
        return 2

    model = YOLO(args.weights)

    # ultralytics 会把**相对** project 再嵌一层 runs/detect/，转成绝对路径避免 runs/detect/runs/predict 这种怪路径
    project = str(Path(args.project).expanduser().resolve())

    t0 = time.perf_counter()
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        project=project,
        name=args.name,
        exist_ok=True,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0

    n = len(results)
    boxes = sum(len(r.boxes) for r in results)

    # 每图耗时：preprocess + inference + postprocess（不含模型加载）
    per_image_ms = []
    for r in results:
        speed = getattr(r, "speed", None) or {}
        total = speed.get("preprocess", 0.0) + speed.get("inference", 0.0) + speed.get("postprocess", 0.0)
        if total > 0:
            per_image_ms.append(total)

    print()
    print(f"权重      {args.weights}")
    print(f"张数      {n}")
    print(f"检出框    {boxes}")
    print(f"总耗时    {elapsed:.1f} s（含模型加载，不等于时延）")
    if per_image_ms:
        print(f"单图时延  中位数 {statistics.median(per_image_ms):.1f} ms    "
              f"均值 {statistics.fmean(per_image_ms):.1f} ms（不含加载）")
    print(f"结果目录  {Path(project) / args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
