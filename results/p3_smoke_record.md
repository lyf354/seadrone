# P3 冒烟训练记录

交接包 11.4 第 3 项。对应 W3-2 / W3-3。

## 一、命令

```bat
yolo detect train data=configs/data.yaml model=yolov8n.pt imgsz=640 epochs=2 batch=8 seed=0 optimizer=SGD lr0=0.01 amp=True workers=2 project=E:\seadrone\runs\train name=smoke
```

## 二、结果

| 项 | 值 |
|---|---|
| 耗时 | **6.3 分钟**（2 epoch，含最后验证） |
| GPU | RTX 5060 Laptop 8 GB，显存占用峰值约 1.4 GB |
| 权重 | `best.pt` / `last.pt`，各 6.5 MB |
| 产物 | `weights/`、`results.csv`、`args.yaml` |

### 损失变化（epoch 1 → 2）

| 损失 | epoch 1 | epoch 2 | 方向 |
|---|---|---|---|
| box_loss | 2.160 | 2.011 | ↓ |
| cls_loss | 1.534 | 1.022 | ↓ |
| dfl_loss | 0.9201 | 0.8862 | ↓ |

**结论**：三条损失同步下降，训练管线有效。

### 验证指标（val，1,547 图 / 9,630 实例）

| Class | Images | Instances | Box(P) | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 1,547 | 9,630 | 0.814 | 0.484 | **0.518** | **0.269** |
| swimmer | 1,286 | 6,206 | 0.672 | 0.593 | 0.536 | 0.174 |
| boat | 915 | 2,214 | 0.859 | 0.840 | 0.863 | 0.519 |
| jetski | 320 | 320 | 0.683 | 0.575 | 0.667 | 0.372 |
| life_saving_appliances | 191 | 330 | 1.000 | 0.000 | 0.0692 | 0.0218 |
| buoy | 352 | 560 | 0.855 | 0.412 | 0.452 | 0.256 |

> 2 epoch 的模型指标**不作为基线**，仅证明管线通。正式 E0 要用 60 epoch 权重重跑。

## 三、关键发现（W3-3 的目的）

**`yolo val` 的输出字段是**：

```
Class | Images | Instances | Box(P) | R | mAP50 | mAP50-95
```

**没有 APs / APm / APl**——规划书 6.5.2 预测的坑被证实。

按 6.5.2 的优先级：
- 首选（yolo val 直接给 APs）：**不可用**
- 备选（COCO + pycocotools）：**已实现并验证**，见 `scripts/evaluate.py` / `scripts/yolo2coco.py`
- 兜底（分桶 P/R）：不需要了

## 四、交叉验证（证明自研评测脚本可信）

同一权重、同一 val 集，两条路径对比：

| 指标 | `yolo val` | `scripts/evaluate.py`（COCO 口径） | 差异 |
|---|---|---|---|
| mAP50 | 0.518 | AP50 = 0.5032 | −1.5 pp |
| mAP50-95 | 0.269 | AP = 0.2631 | −0.6 pp |

差异来自 COCO 101 点插值与 ultralytics 自有实现的细微不同，**量级一致即视为可信**。
两套口径不能混用：报告里统一用 COCO 口径，并注明「API: pycocotools 2.0.11，maxDets=100」。

## 五、报错与处理（完整记录）

| 现象 | 原因 | 处理 |
|---|---|---|
| `cv2.error: Insufficient memory`（workers=8, batch=16） | 8 个 DataLoader 进程各自解码 4K 图（最大 5456×3632，单张 RGB ≈59 MB） | 降为 `workers=2, batch=8` 后通过 |

> 同一错误不重试超过 1 次（规划书 4.7 卡 1 的失败处理），此处重试 1 次即解决。
