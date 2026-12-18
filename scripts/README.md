# scripts/ · 脚本清单

| 脚本 | 对应任务 | 用途 | 状态 |
|---|---|---|---|
| `download_data.py` | W1 / 第 9 步 | 数据集下载（断点续传 + hf-mirror 镜像）+ 目录核验 | 可用 |
| `factors.py` | W2-2 / W2-3 | 目标短边分桶 + 图像分辨率分布（H3 裁决依据） | 可用 |
| `plot_w2.py` | W2-3 出图 | 由 `w2_factors.csv` 画出尺度图与分辨率图 | 可用 |
| `dup_check.py` | W2-1 第 8 项 | dHash 量化重复/近重复帧（val 41.8%） | 可用 |
| `yolo2coco.py` | 卡 5 | YOLO 标注 → COCO GT json（APs 评价的前提） | 可用 |
| `evaluate.py` | **W5-3 统一评测脚本 v1** | 整图/切片 → COCO 检测 → **APs / APm / APl** + 每类 AP | 可用 |
| `predict.py` | 开箱清单 #10 / E0 | 整图推理，生成带框图 | 可用 |
| `sahi_infer.py` | 卡 6 / E1–E4 | SAHI 切片预演，导出可视化素材（指标口径用 `evaluate.py`） | 可用 |
| `check_repo.py` | 8.4 纪律 | 提交前自检：50MB 上限、数据/权重禁入 | 可用 |
| `yolo_cli.py` | HANDOFF | 环境迁移后替代 `yolo` 命令的入口 | 可用 |
| `h3_rule.py` | W10-2 | 分辨率自适应规则（G2 不通过后 E7/H3 已取消） | 已取消 |

> **为什么必须有 `evaluate.py`**：实测 `yolo val` 只输出 Class / Images / Instances /
> Box(P) / R / mAP50 / mAP50-95，**不给小/中/大目标 AP**。APs 是本项目主指标，
> 所以按规划书 6.5.2 走备选路径：COCO 格式 + pycocotools。
> 交叉验证：同一权重下 `yolo val` 的 mAP50 = 0.518，本脚本 AP50 = 0.503，
> 差 1.5 pp（COCO 101 点插值 vs ultralytics 自有实现），量级一致即视为可信。

## 常用命令

```bat
:: 数据集下载（中断就重跑同一条，自动续传）
pip install -U huggingface_hub
python scripts/download_data.py --dest E:\seadrone-data\SeaDronesSee

:: 只核验目录与文件数
python scripts/download_data.py --verify-only --dest E:\seadrone-data\SeaDronesSee

:: 数据集因子统计
python scripts/factors.py --images E:\seadrone-data\SeaDronesSee\data\images ^
    --labels E:\seadrone-data\SeaDronesSee\data\labels --out results\w2_factors.csv

:: 统一评测：APs / APm / APl（主指标）
python scripts/evaluate.py --weights runs/train/e0_seed0/weights/best.pt --imgsz 640 --out results/E0 --conf 0.25
python scripts/evaluate.py --weights runs/train/e0_seed0/weights/best.pt --imgsz 640 ^
    --slice 640 --overlap 0.2 --out results/E2 --conf 0.25

:: 环境自检：用 COCO 预训练权重跑一张图
python scripts/predict.py --weights yolov8n.pt --source path\to\test.jpg

:: E0：整图 640
python scripts/predict.py --weights runs/train/e0_seed0/weights/best.pt ^
    --source E:\seadrone-data\SeaDronesSee\data\images\val --imgsz 640 --name e0

:: E2：切片 640 / overlap 0.2
python scripts/sahi_infer.py --weights runs/train/e0_seed0/weights/best.pt ^
    --source E:\seadrone-data\SeaDronesSee\data\images\val ^
    --slice 640 --overlap 0.2 --imgsz 640 --out results/E2_vis

:: 提交前自检
python scripts/check_repo.py
```

## 约定

- **路径一律用英文绝对路径**，不要相对路径、不要中文、不要空格（`E:\seadrone-data\...` 这种）。
- 脚本的默认参数与 `configs/*.yaml` 保持一致；改参数先改配置，再改脚本注释。
- 切片评测**保留** SAHI 的整图那一路（`perform_standard_pred=True`，与官方默认一致）；关掉会让大目标 AP 崩掉（实测 AP50 0.65→0.47）。`sahi_infer.py` 与 `evaluate.py` 已对齐；**只有 `evaluate.py` 用于产出指标**，`sahi_infer.py` 只做预演/可视化。
- 所有实验的 AP 必须由**同一份**评测脚本在原图坐标下算出。脚本改动须写明原因并全量重跑。

## 评测口径（改动须全量重跑）

| 项 | 取值 | 说明 |
|---|---|---|
| 推理阈值 conf | **0.25** | 统一口径。曾用 0.001，但切片会产生 100+ 框/图，`maxDets=100` 被低分框挤占，指标失真（实测切片 APs 0.167 vs 0.241） |
| NMS IoU | 0.5 | 与训练/推理一致 |
| maxDets | 1 / 10 / 100 | COCO 标准三档召回 |
| 面积划分 | GT 的 area：<32² / 32²–96² / >96² | pycocotools 默认，对应 APs / APm / APl |
| 坐标 | 一律原图像素 | 切片结果先还原再匹配，否则数字虚高 |
| 切片合并 | NMS / IoU 0.5 | SAHI 默认；GREEDYNMM+IOS 与 NMS 在合并后框数相同，无差异 |

## TODO（按计划表推进）

- `h3_rule.py`：G2 不通过后 E7 已取消，本脚本不再需要（保留此条作历史记录）。
- `evaluate.py` 的 `--slice` 分支已可跑，但 W7 才需要大规模使用，届时再补「切片数」统计。
