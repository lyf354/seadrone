# SeaDrone-Select / 海空小目标检测

大创项目《海空小目标检测》的可复现工程仓库。

**一句话**：在 SeaDronesSee 上，用固定的 YOLOv8n 权重，比较 SAHI 切片推理与整图推理在小目标上的
召回/精度差异与代价，给出能复现的结论。**不改网络结构**，只改「怎么把图喂给模型」。

- 主指标：**APs**（COCO small，面积 < 32² 的平均精度）
- 基线：YOLOv8n 微调 60 epoch，seed 0 / 1 / 2
- 对照：`E0` 整图 640 → `E-1` 整图 1280 → `E1–E4` 切片 → `E6` 工作点 → `E7` 分辨率自适应（条件性）

> 完整环境说明、常见报错见 [RUNBOOK.md](RUNBOOK.md)；把整套环境拷给队友见 [HANDOFF.md](HANDOFF.md)。
> 当前准备期交接状态与待办见 [results/p5_repo_status.md](results/p5_repo_status.md)。

---

## 快速开始（已经装好 Miniconda 的人，7 条命令）

> 终端用开始菜单里的 **Anaconda Prompt (miniconda3)**；用普通 cmd 的话先看下面「第 0 步」的激活命令。

```bat
git clone https://github.com/lyf354/seadrone.git
cd seadrone
conda create -n seadrone python=3.11 -y
conda activate seadrone
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_data.py
```

跑完自检两条：

```bat
python scripts/download_data.py --verify-only
python scripts/predict.py --weights yolov8n.pt --source <任意一张图>
```

期望：`图片 10477 / txt 标签 10477`，以及 `runs/predict/exp/` 下生成带框图。

**没装 Miniconda 的，先做「第 0 步」**——否则 `conda`、`pip`、`python` 全是「不是内部或外部命令」。

---

## 目录结构

```
seadrone/
├─ README.md                  # 本文件：环境、数据、复现步骤
├─ RUNBOOK.md                 # 环境搭建 9 步 + 通过标准 + 常见报错
├─ HANDOFF.md                 # 整套环境拷给队友的 U 盘方案
├─ LICENSE                    # 代码许可（MIT）
├─ requirements.txt           # 可安装依赖（torch 单独装 CUDA 版，见下）
├─ requirements-lock.txt      # pip freeze 快照（含 +cu128 本地版本号，仅作对照）
├─ start_env.cmd              # 双击激活环境（Windows）
├─ train_e0.cmd / eval_e0.cmd # E0 训练 / 评测一键脚本
├─ .gitignore                 # 数据/权重/缓存一律不入库
├─ .gitattributes             # 批处理强制 CRLF（cmd.exe 要求）
├─ configs/
│  ├─ data.yaml               # 数据集路径与类别（冻结后不得改动）
│  ├─ train.yaml              # YOLOv8n 训练配置
│  ├─ e0.yaml                 # E0   整图 640（锚点）
│  ├─ e-1.yaml                # E-1  整图 1280
│  ├─ e1.yaml                 # E1   slice 512 / overlap 0.2
│  ├─ e2.yaml                 # E2   slice 640 / overlap 0.2（最可能的推荐配置）
│  ├─ e3.yaml                 # E3   slice 800 / overlap 0.2
│  ├─ e4.yaml                 # E4   slice 640 / overlap 0.3
│  ├─ e6.yaml                 # E6   conf 三档工作点
│  └─ e7.yaml                 # E7   分辨率自适应规则（W2 裁决后决定是否执行）
├─ data/README.md             # 只放路径说明，数据本体不进仓库
├─ scripts/
│  ├─ README.md               # 脚本清单与用法
│  ├─ download_data.py        # W1 数据下载（断点续传）
│  ├─ factors.py              # W2 因子统计：尺度分桶 + 分辨率分布
│  ├─ plot_w2.py              # W2 两张分布图
│  ├─ dup_check.py            # W2 重复/近重复帧检查
│  ├─ yolo2coco.py            # YOLO 标注 → COCO GT
│  ├─ evaluate.py             # 统一评测：APs/APm/APl（pycocotools）
│  ├─ predict.py              # 整图推理（E0 / 步骤 10 单图验证）
│  ├─ sahi_infer.py           # SAHI 切片预演 / 可视化
│  ├─ check_repo.py           # 提交前自检：50MB 上限、禁入项
│  └─ yolo_cli.py             # 环境迁移后的 yolo 入口
├─ results/
│  ├─ README.md               # 实验记录规则
│  ├─ experiments.csv         # 唯一事实源：一行一次实验（含结论）
│  ├─ w2_factors.csv / duplicates_val.csv
│  ├─ p1_env_acceptance.md … p5_repo_status.md   # 交接包 P1–P5
│  ├─ w5_kickoff_agenda.md / cold_start_test.md / g2_review.md
│  └─ E0/ E-1/ E1/ E2/ E3/    # 每次实验一个目录：指标 CSV、日志、可视化
└─ report/
   ├─ README.md               # 报告与图表规范
   ├─ 数据核验报告_v0.1.md
   └─ figures/                # 图表（编号 + 说明）
```

> 数据与权重**不在**仓库里。`data/` 只放一份路径说明；`runs/`、`*.pt`、`*.onnx` 由 `.gitignore` 屏蔽。
> 仓库的唯一标准：**陌生人 clone 下来照 README 能跑**。

---

## 环境

本机实测（2026-11，Windows 11 + RTX 5060 Laptop 8 GB）：

| 组件 | 版本 | 验证命令 |
|---|---|---|
| Python | 3.11.18 | `python -V` |
| PyTorch | 2.11.0+cu128 | `python -c "import torch;print(torch.__version__)"` |
| CUDA 构建 | 12.8 | `python -c "import torch;print(torch.version.cuda)"` |
| GPU 可用 | `True`，算力 `(12, 0)` | `python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_capability(0))"` |
| ultralytics | 8.4.216 | `yolo version` |
| SAHI | 0.14.0 | `python -c "import sahi;print(sahi.__version__)"` |
| OpenCV | 5.1.0.95 | `python -c "import cv2;print(cv2.__version__)"` |

### 第 0 步：先装 Miniconda（**这一步没做，后面全都会报「不是内部或外部命令」**）

从 <https://docs.conda.io/en/latest/miniconda.html> 下载 **Miniconda3 Windows 64-bit**，一路默认安装。
装完**关掉所有 cmd 窗口，重新开一个**（PATH 只在新建窗口生效）。

Miniconda 默认**不会**把 `conda` 加进 PATH，所以有两种用法，任选其一：

**方式 A（推荐）**：开始菜单搜 `Anaconda Prompt (miniconda3)`，用它当终端。

**方式 B**：普通 cmd 里先激活（路径按你的实际安装位置改）：

```bat
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" "%USERPROFILE%\miniconda3"
conda --version
```

装成全用户（Admin）的话，路径通常是 `C:\ProgramData\miniconda3`。

> 自检：`conda --version` 能打印版本号，才说明第 0 步过了。

### 安装（顺序不能反）

```bat
conda create -n seadrone python=3.11 -y
conda activate seadrone

:: 1) 先装 CUDA 版 torch —— 不要用 pip install torch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

:: 2) 再装其余依赖
pip install -r requirements.txt
```

> **为什么 torch 必须单独装**：PyPI 上 Windows 的 `torch` 是 CPU 版，清华等国内 pypi 镜像里的也是
> CPU 版。RTX 50 系（Blackwell, sm_120）必须用 **cu128 及以上**的官方轮子，否则能装成功、但一跑就报
> `no kernel image is available for execution on the device`。
> 顺序反了的话，`ultralytics` 会顺手从 PyPI 拉一个 CPU 版 torch 把 CUDA 版覆盖掉。

### 自检（四条全过才算环境可用）

```bat
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
yolo version
python -c "import sahi;print(sahi.__version__)"
python scripts/predict.py --weights yolov8n.pt --source <任意一张图>
```

最后一条能生成带框图（`runs/predict/` 下），说明路径、权重、绘图三件事都通了。

版本锁定：装好当天 `pip freeze > requirements-lock.txt` 并提交；升级先在分支上试，跑通一次完整评测再合并。

---

## 数据

**SeaDronesSee v2**（YOLO 格式），来源：HuggingFace 镜像 `dronefreak/SeaDronesSee`（含 `data/` 目录）。

数据**不进仓库**。推荐放在仓库外的独立目录，例如 `E:\seadrone-data\SeaDronesSee`；镜像内的 `data/`
子目录是数据根，`configs/data.yaml` 的 `path` 指向它（即 `E:/seadrone-data/SeaDronesSee/data`）。
详见 [`data/README.md`](data/README.md)：下载命令、目录要求、8 项核验表、双备份要求。

下载后必须做的事：

1. 核对文件数与目录结构是否与 `data.yaml` 一致，把数字记进交接包 P2；
2. 移动硬盘与网盘各留一份副本；
3. 数据落盘后**只读**：路径写进配置，任何人不许在数据目录内改名或覆盖；
4. 数据许可条款必须看，报告与仓库都要写清来源与使用方式（学术规范，评审会查）。

小目标口径：沿用 COCO（面积 <32² 为 small），**额外按短边分桶** `<16 / 16–32 / 32–64 / 64+`
——海上目标多为细长形，短边更能反映「是否看得见」。所有分桶都在**原图坐标系**上计算，切片不改变评测的尺子。

---

## 复现步骤

### 1. 冻结数据集配置

把官方 `data.yaml` 的 `names` 原样粘进 `configs/data.yaml` 的 `names`，补上本地 `path`，
提交一次即视为冻结（之后只允许改 `path`）。

```bat
python scripts/factors.py --images E:\seadrone-data\SeaDronesSee\data\images ^
  --labels E:\seadrone-data\SeaDronesSee\data\labels --out results/w2_factors.csv
```

这条命令输出尺度分桶（`b_lt16` / `b_16_32` / `b_32_64` / `b_ge64`）与图像分辨率分布，
是 G1 与 H3 裁决的直接输入。

### 2. 训练基线权重（E0 的锚点）

```bat
yolo detect train data=configs/data.yaml model=yolov8n.pt imgsz=640 epochs=60 batch=8 ^
  seed=0 optimizer=SGD lr0=0.01 patience=15 amp=True workers=2 ^
  project=runs/train name=e0_seed0
```

- 8 GB 显存机器实测 `batch=16 / workers=8` 会 OOM，本仓库的 E0 训练命令与配置统一为 `batch=8 / workers=2`（见 `configs/train.yaml` 与 `train_e0.cmd`）
- `seed` 依次取 0 / 1 / 2，用于衡量训练方差；后续切片实验统一用**中位数种子**的权重
- 产出归档：`best.pt` / `last.pt` / `results.csv` / `args.yaml`
- 收敛检查：最佳 epoch 不应落在最后 10 个 epoch 内，否则延长到 80 epoch 并记录原因

### 3. 整图基线 E0

```bat
python scripts/evaluate.py --weights runs/train/e0_seed0/weights/best.pt ^
  --out results/E0 --imgsz 640 --conf 0.25
python scripts/predict.py --weights runs/train/e0_seed0/weights/best.pt --source <一张测试图> --imgsz 640
```

> `yolo val` 只给 mAP50 / mAP50-95 / P / R，**不给 APs**；正式指标一律用 `evaluate.py`（pycocotools）。

### 4. 分辨率对照 E-1

```bat
python scripts/evaluate.py --weights runs/train/e0_seed0/weights/best.pt ^
  --out results/E-1 --imgsz 1280 --conf 0.25
```

> 显存不足（8 GB 卡常见）时改用 `1024`，并在记录表里注明。

### 5. 切片推理 E1–E4

```bat
:: 正式指标（与 results/E2 保持同一口径）
python scripts/evaluate.py --weights runs/train/e0_seed0/weights/best.pt ^
  --slice 640 --overlap 0.2 --imgsz 640 --out results/E2 --conf 0.25

:: 仅用于导出带框图 / 观察切片效果，不作为指标口径
python scripts/sahi_infer.py --weights runs/train/e0_seed0/weights/best.pt ^
  --source E:\seadrone-data\SeaDronesSee\data\images\val --slice 640 --overlap 0.2 --imgsz 640 --out results/E2_vis
```

`--slice` / `--overlap` 按 `configs/e1.yaml`–`e4.yaml` 取值。**切片结果先还原到原图坐标再匹配**，
否则数字虚高且无法与他人对比。`evaluate.py` 的切片口径是 SAHI 官方默认的「切片 + 整图那一路」、
合并 NMS/IOU 0.5；`sahi_infer.py` 已同步这一口径，但只负责可视化。

### 6. 记录

每次实验在 `results/experiments.csv` 新增**一行**（禁止覆盖旧行），写好一句话结论；
指标、日志、可视化放进 `results/<EXP_ID>/`。字段定义见 [`results/README.md`](results/README.md)。

---

## 实验矩阵

| 编号 | 切片 | overlap | imgsz | 有效缩放比 | 目的 |
|---|---|---|---|---|---|
| **E0** | 整图 | — | 640 | ≈0.30（按 4K） | 基线，一切对比的锚点 |
| **E-1** | 整图 | — | 1280 | ≈0.59（按 4K） | 只提分辨率、不切片 |
| **E1** | 512 | 0.2 | 640 | 1.25 | 最小切片，验证增益上限与代价 |
| **E2** | 640 | 0.2 | 640 | 1.00 | 与训练输入同尺寸，最可能的推荐配置 |
| **E3** | 800 | 0.2 | 640 | 0.80 | 看增益是否随切片增大而衰减 |
| **E4** | 640 | 0.3 | 640 | 1.00 | 提高重叠，看边界目标是否改善 |
| **E6** | 640 | 0.2 | 640 | 1.00 | 工作点敏感性：conf 取 0.15 / 0.25 / 0.35 |
| **E7** | 分段 | 0.2 | 640 | 随 H 变 | 分辨率自适应规则（条件性；G2 不通过后已取消） |

**有效缩放比 = imgsz ÷ 切片尺寸**；每组实验必须同时记录「有效缩放比」与「切片内目标中位短边」，
这两个数是解释增益来源的必要条件。

已知局限（必须写进报告）：模型在整图 640 上训练，切片时目标相对尺寸大于训练分布，这一尺度偏移会
限制 SAHI 的增益上限。因此结论只能表述为**工程性对比**，不是「切片机制的因果结论」。

---

## 指标口径

| 指标 | 含义 | 记录方式 |
|---|---|---|
| **APs** | 小目标平均精度（主指标） | 必须单独报告 |
| APm / APl | 中 / 大目标平均精度 | 与 APs 同表 |
| mAP50 | IoU=0.5 的平均精度均值 | 四位小数 |
| mAP50-95 | IoU 0.5–0.95 逐档平均 | 四位小数 |
| P / R | 精确率 / 召回率 | 固定 conf，配套虚警数 |
| 每类 AP | 按类别拆分 | 重点看小船、浮标、落水者 |
| 单图时延 | ms/张 | 预热 10 张后取 30 张中位数 |
| 切片数 | 平均每图切片数量 | 与时延一起报告 |
| 峰值显存 | GB | 同一张图测量 |

指标产出路径已实测确认：`yolo val` **不直接输出 APs**，本仓库统一走备选路径
`scripts/yolo2coco.py` + `scripts/evaluate.py`（COCO + pycocotools）。

统一口径：**conf=0.25、NMS IoU=0.5、maxDets=[1,10,100]**（`evaluate.py` 默认值已同步为 0.25）。
`E0 / E-1` 整图评测与 `E1–E4 / E6` 切片评测必须使用同一份 `evaluate.py` 和同一份 GT。

---

## 协作纪律

1. **数据与权重不进仓库**：`.gitignore` 已写死 `data/*`（保留 `README.md`）、`runs/`、`*.pt`、`*.onnx`、
   `__pycache__/`。
2. **单文件超过 50 MB 一律走网盘**，仓库里只留路径说明。
3. **任何一次提交前先 `git pull`**，避免覆盖队友的记录表。

提交信息写「做了什么 + 为什么」，例如：

```
feat(scripts): add factors.py for scale buckets and resolution stats

W2 需要尺度分桶与唯一分辨率占比才能裁决 G1/H3，手写统计易错，改为脚本一条命令产出。
```

提交前可以跑一遍自检：

```bat
python scripts/check_repo.py
```

---

## 数据来源与许可

- 数据集：SeaDronesSee（HuggingFace 镜像 `dronefreak/SeaDronesSee`）。**镜像可下载 ≠ 可任意使用**，
  使用前必须阅读其许可条款，报告与仓库中注明来源与使用方式。
- 本仓库的**代码**采用 [MIT 许可](LICENSE)；数据集不在此许可范围内，仍遵循其原始条款。
- 工具链：`ultralytics`（AGPL-3.0）、`SAHI`（MIT）、`PyTorch`（BSD-3-Clause）。
  AGPL-3.0 对「分发」有传染性要求，若后续要做软著或闭源分发，先确认许可边界。

---

## 验收（DoD，对应规划书 8.4）

- [x] `README.md` 写清环境、数据、复现步骤（随实验更新）
- [x] `requirements.txt` + `requirements-lock.txt` 齐全，版本可复现
- [x] `configs/` 里数据配置已冻结，实验配置与矩阵一一对应
- [x] `data/` 只有路径说明，无数据本体
- [x] `scripts/` 脚本可运行，且有用法说明
- [x] `results/` 每次实验一个目录，记录表一行，含一句话结论
- [x] `report/` 图表有编号与说明
- [ ] 陌生人 clone 后按 README 能跑出同量级数字（**待 W4-6 冷启动测试**；目前 P1 为同机重复验证）
