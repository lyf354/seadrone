# data/ · 只放路径说明，不放数据

规划书 8.4 的硬纪律：**数据与权重不进仓库**。本目录只负责回答「数据在哪、怎么来的、怎么核验」，
数据本体放在仓库之外。

## 数据放在哪

推荐放在仓库外的独立目录，例如：

```
E:\seadrone-data\SeaDronesSee\
└─ data\                        # configs/data.yaml 的 path 指向这里
   ├─ images\
   │  ├─ train\shard_000\ …     # 3 个 shard，共 8,930 张
   │  └─ val\shard_000\         # 1 个 shard，共 1,547 张
   └─ labels\
      ├─ train\shard_000\ …
      └─ val\shard_000\
```

把绝对路径写进 `configs/data.yaml` 的 `path` 字段（**只改路径，不改 names**）。

> 本镜像只提供 **train / val**，没有公开的 test（竞赛测试集无公开标注），所以数据目录里没有 `test\`。

> 为什么不放在仓库里：实际数据约 6.9 GB（20,962 个文件），git 会把每个版本都存一份；一旦提交，仓库就再也瘦不下来。
> 也不要把数据放在 `C:\Users\...\Desktop` 或中文路径下——中文/空格/相对路径是新手最常踩的坑。

## 从哪来

SeaDronesSee v2 的公开镜像（含 `data/` 目录）：

- HuggingFace 数据集：`dronefreak/SeaDronesSee`
- 数据集页：<https://huggingface.co/datasets/dronefreak/SeaDronesSee>

**最省事的方式**：仓库里的 `scripts/download_data.py` 已经把镜像、续传、核验包好了。

```bat
pip install -U huggingface_hub
python scripts/download_data.py --dest E:\seadrone-data\SeaDronesSee
```

- 默认走 `hf-mirror.com`（国内可直连），换官方源加 `--mirror official`
- 中断后**重跑同一条命令**即可续传，已下载文件不会重下
- 下完自动打印目录结构、图片数与标签数；也可单独核验：`--verify-only`

下面的原始命令是等价写法，供对照：

```bat
pip install -U huggingface_hub

:: 新版 CLI
hf download dronefreak/SeaDronesSee --repo-type dataset --local-dir E:\seadrone-data\SeaDronesSee

:: 旧版 CLI 等价写法
huggingface-cli download dronefreak/SeaDronesSee --repo-type dataset --local-dir E:\seadrone-data\SeaDronesSee
```

或走 git-lfs：

```bat
git lfs install
git clone https://huggingface.co/datasets/dronefreak/SeaDronesSee E:\seadrone-data\SeaDronesSee
```

**断点续传**：`hf download` 默认就支持——中断后**重跑同一条命令**，已完成的文件会跳过，不会从头再来。
网络不稳时加 `--max-workers 2` 降低并发，减少断流。

下载这条路本身是 W1 最大的不确定项，规划书也把它列为风险：**镜像随时可能下架，本地副本不会**。
落盘后立刻在移动硬盘和网盘各留一份副本。

## 下载后必须做的核验（交接包 P2 的 8 项）

| 核验项 | 怎么取 | 判断标准 |
|---|---|---|
| 类别清单 | 读 `data.yaml` 的 `names` | 与任务一致；类别名与 id 固定并写入配置 |
| 图像与标注总量 | 统计 `images/` `labels/` 文件数 | 数量基本对应；空标注图单独计数 |
| 空标注比例 | 零字节 txt 计数 | 过高说明漏标，需抽样目视确认 |
| 训练/验证/测试划分 | 查看目录与 yaml | 确认官方划分，**不自行重划** |
| 类别实例分布 | 解析全部标签 | 记录每类实例数；长尾类别单独说明 |
| 目标尺度分布 | 按短边分桶 | `<16 / 16–32 / 32–64 / 64+` 的占比 |
| 图像分辨率分布 | 读图像头信息 | 记录唯一分辨率占比（H3 裁决依据） |
| 重复/近重复帧 | 抽样 100 张目视 | 比例高需说明对指标的影响 |

其中「文件数」「尺度分布」「分辨率分布」「空标注」四项可以直接用脚本产出：

```bat
python scripts/factors.py --images E:/seadrone-data/SeaDronesSee/data/images ^
    --labels E:/seadrone-data/SeaDronesSee/data/labels --out results/w2_factors.csv
```

脚本末尾会打印 H3 预判（唯一分辨率 ≥90% 则不适用），把结论抄进记录表。

## 三条纪律

1. **落盘后只读**：路径写进配置，任何人不许在数据目录内改名、移动、覆盖。
2. **双备份**：移动硬盘 + 网盘各一份；镜像失效时，本地副本是唯一退路。
3. **写清来源**：镜像可下载 ≠ 可任意使用。许可证条款必须读，报告与仓库里都要注明来源与使用方式
   ——省级评审里这属于「学术规范」，写漏了比数字不好看更扣分。

## 相关文件

- `configs/data.yaml` —— 数据集路径与类别，冻结后不得改动
- `results/w2_factors.csv` —— 因子统计产出（W2 交付物）
- 下载记录见 [RUNBOOK.md 的「下载实测」一节](../RUNBOOK.md#下载实测待填)
