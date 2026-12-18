# P4 问题清单

交接包 11.4 第 4 项。编号 / 问题 / 已尝试 / 需要谁 / 是否阻塞。

状态说明：`已解决` = 不再阻塞；`待验证` = 有方案未验证；`阻塞` = 无解，需要外部支持。

| # | 问题 | 已尝试 | 结论 / 处理 | 需要谁 | 状态 |
|---|---|---|---|---|---|
| 1 | `conda create` 报 `CondaToSNonInteractiveError`（服务条款未接受） | 读报错、查官方文档 | 执行三条 `conda tos accept --override-channels --channel <url>`（main / r / msys2），一次生效 | 无 | 已解决 |
| 2 | Miniconda 安装目录改名（`E:\three save` → `E:\threesave`）后，开始菜单快捷方式失效 | 直接运行 `activate.bat` | conda/python/pip 仍可用；只是快捷方式指向旧路径。改路径后别再用旧快捷方式 | 无 | 已解决 |
| 3 | `conda` 不在 PATH，普通 cmd 里全报「不是内部或外部命令」 | 试 PATH、试 Anaconda Prompt | 用 `call "<root>\Scripts\activate.bat" "<root>"` 先进 base；README 已补「第 0 步」 | 无 | 已解决 |
| 4 | PyTorch 装成 CPU 版（`cuda.is_available()=False`） | 检查 `torch.version.cuda` | 必须用 `--index-url https://download.pytorch.org/whl/cu128`；RTX 50 系需 cu128+ | 无 | 已解决 |
| 5 | 数据集下载极慢（约 0.45 MB/s，预计 5 小时） | 换镜像、关 xet、升并发 | `HF_HUB_DISABLE_XET=1` + `--workers 8`，实测 1.4 MB/s | 无 | 已解决 |
| 6 | HF 匿名请求 `429 Rate limited` | 降并发、换官方源 | 自动重试可继续；根治需 HF token（可不做） | 无 | 已解决（带重试） |
| 7 | 训练崩：`cv2.error Insufficient memory` | 降 batch / workers | 根因是 8 个 worker 各解码 4K 图；改 `workers=2, batch=8` 通过 | 无 | 已解决 |
| 8 | `yolo val` 不输出 APs/APm/APl | 查 ultralytics 文档、实测字段 | 走备选：`yolo2coco.py` + `evaluate.py`（pycocotools），已与 yolo val 交叉验证 | 无 | 已解决 |
| 9 | 训练输出目录嵌套成 `runs\detect\runs\train\` | 观察路径 | `project=` 传**绝对路径**即可 | 无 | 已解决 |
| 10 | 队友机器 `conda/pip/python` 全不认识 | 看截图 | 他跳过了「装 Miniconda」；README 已加第 0 步与快速开始 | 成员 A/B | 待验证 |
| 11 | 队友尚未拿到环境（无 Miniconda、无数据） | 计划拷 U 盘 | 走 `HANDOFF.md` 的三目录拷贝方案 | 成员 A/B | 待验证 |
| 12 | 仓库仍为私有，不符合 8.4「公开仓」 | — | 2026-12-18 已转 Public（并迁移到 `lyf354/seadrone`） | 技术负责人 | 已解决 |
| 13 | 重复帧比例偏高（val 41.8%），可能虚高指标 | dHash 抽样 | 已量化并写入 P2 / 报告；不删数据，报告里说明局限 | 无 | 已解决（记录局限） |
| 14 | Windows 批处理 `.cmd` 乱码：`'ect' 不是内部或外部命令` | 逐行排查 | 两个原因叠加：UTF-8 中文（cmd 按 GBK 读）+ LF 换行（必须 CRLF）。全部改为纯 ASCII + CRLF | 无 | 已解决 |
| 15 | 仓库根目录 `yolo.cmd` 静默劫持 `yolo` 命令 | 对比 PATH 解析顺序 | cmd 优先执行当前目录同名脚本，且该文件自身编码也是坏的。已删除，改用 `scripts\yolo_cli.py` | 无 | 已解决 |
| 16 | 切片评测指标异常（APs 0.167，比整图还低） | 可视化 + 四组配置 A/B | ① 关掉 `perform_standard_pred` 导致大目标全丢；② conf=0.001 下切片产生 100+ 框/图，`maxDets=100` 被低分框挤占。改为 conf=0.25 + 保留整图那一路 + NMS/IoU0.5 | 无 | 已解决 |
| 17 | `sahi_infer.py` 写 JSON 崩 `float32 is not JSON serializable` | 复现 | numpy 类型未转 Python float，已加 `float()` 兜底 | 无 | 已解决 |

---

## 汇总

- **阻塞项**：0
- **待办项**：2（#10 / #11：队友的独立环境到位与验证；W4-6 冷启动仍未执行，见 `p5_repo_status.md`）
- **已解决**：15

> 规则：同一问题最多重试 1 次，第 2 次失败必须记录并升级（S1 学长 / S2 技术负责人）。
