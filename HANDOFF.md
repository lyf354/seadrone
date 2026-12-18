# 交接说明 · 把整套环境原样搬给队友

适用场景：队友**什么都没装**（没 Miniconda、没 PyTorch、没数据），
只想要一个能直接跑的环境。做法不是让他照着 README 装，而是**把已经跑通的目录整块拷过去**。

---

## 一、要拷什么（三样，共约 13.7 GB）

| 源目录（你机器上） | 体积 | 对方放哪（强烈建议一致） |
|---|---|---|
| `E:\threesave\miniconda` | 6.76 GB | `E:\miniconda` |
| `E:\seadrone-data\SeaDronesSee` | 6.92 GB | `E:\seadrone-data\SeaDronesSee` |
| `E:\seadrone` | 20 MB | `E:\seadrone` |

> 再算上 `start_env.cmd` 等仓库内文件，一个 ≥16 GB 的 U 盘刚好够。

**为什么建议路径一致**：
- `configs/data.yaml` 里写的是绝对路径 `E:/seadrone-data/SeaDronesSee/data`
- 环境里某些 exe（如 `Scripts\yolo.exe`）把旧的 python 路径写死在文件里

路径一致 = 零修改；路径不一致 = 只需改两处（见第五节）。

---

## 二、在你这台机器上打包（拷到 U 盘）

假设 U 盘是 `F:`，先建目标目录：

```bat
robocopy "E:\threesave\miniconda"            "F:\seadrone-handoff\miniconda"            /E /NFL /NDL /NJH /NJS
robocopy "E:\seadrone-data\SeaDronesSee"     "F:\seadrone-handoff\SeaDronesSee"         /E /NFL /NDL /NJH /NJS
robocopy "E:\seadrone"                       "F:\seadrone-handoff\seadrone"             /E /NFL /NDL /NJH /NJS /XD runs
```

- `/XD runs` 排除训练输出（几十 MB，且随时可重建；要带权重就删掉这个参数）
- 6.7 + 6.9 GB 用 USB 3.0 大约 **5–10 分钟**
- 数据里的 `.cache` 目录别删——`download_data.py` 靠它判断哪些文件已下完

## 三、在对方机器上还原

把 U 盘里三个文件夹摆成：

```
E:\miniconda\
E:\seadrone-data\SeaDronesSee\
E:\seadrone\
```

然后双击 `E:\seadrone\start_env.cmd`（如果他把 Miniconda 放在别处，先改这个文件里的 `CONDA_ROOT`）。

窗口里应出现 `(seadrone) E:\seadrone>`。

## 四、验证（两条就够）

```bat
python -V
```
期望 `Python 3.11.18`

```bat
python scripts\download_data.py --verify-only
```
期望 `图片 10477 / txt 标签 10477 / 图像-标注 1.00 : 1`

再跑一张图验证推理链：

```bat
python scripts\yolo_cli.py predict model=yolov8n.pt source=<任意图片>
```
（用 `scripts\yolo_cli.py` 代替 `yolo`，它与官方命令完全等价；权重首次运行会自动下载 6 MB）

---

## 五、路径不一致时改两处

1. **启动器**：`start_env.cmd` 里的 `CONDA_ROOT` 和 `PROJECT_ROOT`
2. **数据路径**：`configs/data.yaml` 的 `path:` 一行（这是该文件唯一允许改的字段）

另外：

- `Scripts\yolo.exe` 里写死了旧 python 路径，换路径后会失效；
  所以统一改用 `python scripts\yolo_cli.py <参数>`（与 `yolo` 完全等价）。
- 如果连 `python` 都不认识，说明没通过 `start_env.cmd` 启动，或者改坏了 `CONDA_ROOT`。

---

## 六、已知限制

| 限制 | 说明 |
|---|---|
| 仅 Windows x64 | 拷贝的是 Windows 版解释器和 DLL |
| GPU 驱动不在包里 | 对方仍需自己装 NVIDIA 驱动；没有 N 卡能跑 CPU，但训练极慢 |
| 环境绑路径 | 所以才有 `yolo_cli.py` / `start_env.cmd` 这层适配 |
| 别用中文或带空格的路径 | `E:\我的项目\` 这种会出各种问题 |
| 体积大 | 13.7 GB，网盘传很慢，U 盘最实际 |

---

## 七、更轻的替代方案

如果只是想让队友**能照着装**，而不是拷环境：直接给他仓库地址 + README 的「快速开始」七条命令，
数据用 `python scripts/download_data.py` 现下（6.92 GB，支持断点续传）。
总下载量约 7 GB，网络正常 1 小时左右，但省掉了 13.7 GB 的搬运。
