# RUNBOOK · 从零到能跑（W1 交接物）

给**没参与过搭建**的人看的一页纸。每步都有「通过标准」，全部通过才算环境可用。

## 前置

- Windows 10/11 64 位，**纯英文、无空格**的安装路径（如 `D:\miniconda3` 或 `E:\threesave\miniconda`）
- 已装 NVIDIA 驱动（`nvidia-smi` 有输出）
- 已装 Git for Windows（`git --version` 有输出）

> 想把已经跑通的整套环境（Miniconda + 数据 + 仓库）直接拷给队友，见 [HANDOFF.md](HANDOFF.md)。

## 0. 装 Miniconda

- 下载 <https://docs.conda.io/en/latest/miniconda.html> → **Miniconda3 Windows 64-bit**
- 一路默认，装完**关掉所有 cmd 窗口重开**

**通过标准**：在新窗口里执行下面任一能出结果

```bat
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" "%USERPROFILE%\miniconda3"
conda --version
```

或开始菜单用 `Anaconda Prompt (miniconda3)`，直接 `conda --version`。

## 1. 建环境

```bat
conda create -n seadrone python=3.11 -y
conda activate seadrone
```

**通过标准**：`conda env list` 里有 `seadrone`；提示符变成 `(seadrone)`

**常见失败**：`CondaToSNonInteractiveError` → 按提示执行三条 `conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main`（r 与 msys2 各一条），再重试。

## 2. 装 CUDA 版 PyTorch

```bat
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

**通过标准**：

```bat
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

输出 `2.11.0+cu128 True 12.8`。

**常见失败**：`False` 且版本不带 `+cu128` → 装成 CPU 版，卸了重装；RTX 50 系必须是 cu128 及以上。

## 3. 装其余依赖

```bat
pip install -r requirements.txt
```

**通过标准**：`yolo version` 有输出、`python -c "import sahi;print(sahi.__version__)"` 有输出、
`python -c "import pycocotools"` 与 `python -c "import matplotlib"` 不报错。

## 4. 拿代码

```bat
git clone https://github.com/lyf354/seadrone.git
cd seadrone
```

**通过标准**：`README.md`、`configs/`、`scripts/` 都在；`git log --oneline` 有提交。

## 5. 下数据

```bat
python scripts/download_data.py
```

默认下到 `E:\seadrone-data\SeaDronesSee`，约 6.9 GB，**断了重跑同一条命令即可续传**。

**通过标准**：

```bat
python scripts/download_data.py --verify-only
```

应看到 `图片 10477 / txt 标签 10477 / 图像-标注 1.00 : 1`。

**常见失败**：`429 Rate limited` → 换镜像或降低 `--workers`；`ImportError: huggingface_hub` → `pip install -r requirements.txt` 没跑。

## 6. 跑一张图（链路自检）

```bat
python scripts/predict.py --weights yolov8n.pt --source <任意一张图>
```

**通过标准**：`runs/predict/exp/` 下生成带框图，框的位置肉眼正确。

## 7. 冒烟训练（1–2 epoch）

```bat
yolo detect train data=configs/data.yaml model=yolov8n.pt imgsz=640 epochs=2 batch=8 seed=0 optimizer=SGD lr0=0.01 amp=True workers=2 project=<绝对路径>\runs\train name=smoke
```

**通过标准**：两个 epoch 跑完、损失下降、`weights/best.pt` 生成。

**常见失败**：`cv2.error ... Insufficient memory` → Windows + 4K 图的经典坑，把 `workers` 降到 2、`batch` 降到 8（本机实测就是这样跑通的）。

## 8. 评测（APs 从哪来）

```bat
python scripts/evaluate.py --weights runs/train/smoke/weights/best.pt --out results/E0 --imgsz 640 --conf 0.25
```

**通过标准**：输出 AP / AP50 / **APs** / APm / APl 与每类 AP。

**注意**：`yolo val` **不给** APs（只有 P/R/mAP50/mAP50-95），必须走本脚本的 pycocotools 路径。
统一口径为 `conf=0.25 / NMS IoU=0.5 / maxDets=[1,10,100]`（`evaluate.py` 默认值也是 0.25）。

---

## 常见报错速查（覆盖 80% 的坑）

| 现象 | 原因 | 处理 |
|---|---|---|
| `cuda.is_available()` 为 False | 装成 CPU 版 / CUDA 版本不匹配 | 重装对应 CUDA 版本；先确认驱动版本 |
| `import sahi` 正常但推理报错 | 缺 ultralytics 扩展 | `pip install "sahi[ultralytics]"` |
| 路径报错、文件找不到 | 中文 / 空格 / 相对路径 | 全部改英文绝对路径，写进配置 |
| 框整体偏移 | 坐标未归一化或未还原 | 检查转换脚本的宽高与中心点计算 |
| 图片颜色异常 | OpenCV 是 BGR，PIL 是 RGB | 转换通道顺序 |
| 训练中断 | 网络 / 断电 | 开 `resume`，日志落盘 |
| `python` 提示 `Python was not found`（弹微软商店） | 命中的是 Windows 的**应用执行别名占位符**，机器上根本没有 Python | 别点「打开商店」。装 Miniconda 后在 **Anaconda Prompt** 里跑，或用完整路径 |
| `py -3 --version` 报 `No Installed Pythons Found` | 同上，说明只有启动器、没有解释器 | 同上 |
| `conda` 命令找不到 | 安装时没勾「加入 PATH」 | 开始菜单搜 **Anaconda Prompt (miniconda3)**，或按上面的 `activate.bat` 调用 |
| `yolo` 命令找不到 / 被当前目录同名脚本劫持 | PATH 或环境迁移问题 | 用 `python scripts\yolo_cli.py <参数>`，与官方 `yolo` 等价 |
| `cv2.error: Insufficient memory` | 4K 图 + 多 worker | 降到 `workers=2, batch=8` |

---

## 卡住了怎么办（三级升级）

| 级别 | 先找谁 | 时限 | 适用 |
|---|---|---|---|
| S0 自查 | 本文件、HANDOFF、报错搜索 | 立刻 | 90% 的问题在这一级 |
| S1 团队 | 群里提问 + 学长 | 24 h | 数据集格式、指标口径、连续两天无进展 |
| S2 技术负责人 | 微信直发（附完整报错 + 已尝试操作） | 48 h | SAHI / 训练 / 评测脚本相关 |

---

## 下载实测（待填）

> 换网络、换镜像、换时间段都补一行。目的是让下一个人知道「大概要多久、会不会断」。

| 日期 | 网络 | 镜像 | 总体积 | 实测速度 | 总耗时 | 断点续传 | 遇到的问题 |
|---|---|---|---|---|---|---|---|
| | | | | | | 是 / 否 | |
| | | | | | | | |

```bat
python scripts/download_data.py --dest E:\seadrone-data\SeaDronesSee --verify-only
python scripts/download_data.py --dest E:\seadrone-data\SeaDronesSee
```

---

## 一句话总结

`conda activate seadrone` → `python scripts/download_data.py --verify-only`
→ `python scripts/predict.py --weights yolov8n.pt --source <一张图>`，
这三条都能过，说明环境、数据、推理链全部就绪；再跑一次 `evaluate.py --conf 0.25` 确认 APs 路径可用。
