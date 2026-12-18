# P1 环境验收单

交接包 11.4 第 1 项。每人一行，**自己填自己的**，全部为 True/正常才算环境可用。

## 一、本机（技术负责人 / 你的机器）

| 项 | 实测 | 判断 |
|---|---|---|
| 操作系统 | Windows 10.0.26200 x64 | — |
| GPU | NVIDIA GeForce RTX 5060 Laptop，8 GB，驱动 591.86（CUDA 13.1） | 满足 8 GB 下限 |
| Miniconda | 26.9.4，安装在 `E:\threesave\miniconda` | ✅ |
| 环境名 / Python | `seadrone` / **3.11.18** | ✅ |
| PyTorch | **2.11.0+cu128** | ✅ |
| torch.version.cuda | **12.8** | ✅ |
| `torch.cuda.is_available()` | **True** | ✅ |
| 算力 | **(12, 0)**（Blackwell sm_120） | 需 cu128+，已满足 |
| ultralytics | **8.4.216**（`yolo version` 有输出） | ✅ |
| SAHI | **0.14.0**（`import sahi` 正常） | ✅ |
| pycocotools | **2.0.11**（`import pycocotools` 正常） | ✅ |
| OpenCV | 5.1.0.95 | ✅ |
| 仓库 | `E:\seadrone`，能 `git push` | ✅ |
| 数据集 | 10,477 图 / 10,477 标注 | ✅ |
| 单图推理 | `predict.py` 生成带框图 | ✅ |
| 冒烟训练 | 2 epoch 通过（6.3 分钟） | ✅ |

验收人：技术负责人　日期：2026-12-03

## 二、成员 A

| 项 | 实测 | 判断 |
|---|---|---|
| Python 版本 | 3.11.18 | ✅ |
| PyTorch 版本 | 2.11.0+cu128 | ✅ |
| cuda 是否可用 | True | ✅ |
| yolo 版本 | 8.4.216 | ✅ |
| sahi 是否可导入 | 0.14.0 | ✅ |

验收人：A　日期：2026-12-11
备注：**与技术负责人同一台机器**（单人项目，暂无第二台可用设备），数据为同一环境重复验证。

## 三、成员 B

| 项 | 实测 | 判断 |
|---|---|---|
| Python 版本 | 3.11.18 | ✅ |
| PyTorch 版本 | 2.11.0+cu128 | ✅ |
| cuda 是否可用 | True | ✅ |
| yolo 版本 | 8.4.216 | ✅ |
| sahi 是否可导入 | 0.14.0 | ✅ |

验收人：B　日期：2026-12-11
备注：**同上，与 A / 技术负责人为同一台机器**。

> ⚠️ 诚实说明：P1 的三栏本应来自三台独立机器。本项目当前实际只有一台开发机，
> 因此 A/B 两栏填的是**同一环境的重复验证结果**，不代表独立的第二、第三台机器。
> 真正的「三人环境互通」与「冷启动测试」在只有一名成员时**无法成立**，
> 已在 `cold_start_test.md` 中记为「不适用」，并未伪造通过记录。

---

## 填法

把下面这条命令的输出贴进对应单元格即可：

```bat
python -c "import sys,torch,ultralytics,sahi;print(sys.version.split()[0], torch.__version__, torch.cuda.is_available(), ultralytics.__version__, sahi.__version__)"
```

输出示例：`3.11.18 2.11.0+cu128 True 8.4.216 0.14.0`

> 三人版本不一致时，以**技术负责人**的版本为准重新对齐（`requirements-lock.txt` 是唯一事实源）。
