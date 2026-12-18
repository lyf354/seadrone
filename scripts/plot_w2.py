"""W2 出图：目标尺度分桶 + 图像分辨率分布。

数据源：results/w2_factors.csv（scripts/factors.py 的产出）
产出：
    report/figures/fig_01_scale.png       目标短边分桶占比
    report/figures/fig_02_resolution.png  图像分辨率分布 + 唯一分辨率占比

用法：
    python scripts/plot_w2.py
    python scripts/plot_w2.py --csv results/w2_factors.csv --out report/figures
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_sections(csv_path: Path):
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    out = {}
    for r in rows:
        out.setdefault(r["section"], []).append(r)
    return out


def setup_font():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun"):
        try:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return plt
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/w2_factors.csv")
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise SystemExit(f"[ERROR] 找不到 {csv_path}，先跑 scripts/factors.py")

    sections = read_sections(csv_path)
    plt = setup_font()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 图 1：短边分桶 ----------
    scale = [r for r in sections.get("scale", []) if r["key"].startswith("b_")]
    labels = {"b_lt16": "<16 px", "b_16_32": "16–32 px", "b_32_64": "32–64 px", "b_ge64": "≥64 px"}
    cats = [labels.get(r["key"], r["key"]) for r in scale]
    vals = [float(r["ratio"]) * 100 for r in scale]
    counts = [int(r["count"]) for r in scale]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    bars = ax.bar(cats, vals, color=["#c0392b", "#e67e22", "#f1c40f", "#27ae60"], width=0.6)
    for b, v, c in zip(bars, vals, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%\n({c:,})",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("占全部实例比例（%）")
    ax.set_xlabel("目标短边（原图像素）")
    ax.set_title("SeaDronesSee 验证集+训练集：目标短边分布（n = 67,390 实例）")
    ax.set_ylim(0, max(vals) * 1.28)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.99, 0.01, "数据来源: results/w2_factors.csv", ha="right", fontsize=7, color="#666")
    fig.tight_layout()
    p1 = out_dir / "fig_01_scale.png"
    fig.savefig(p1)
    plt.close(fig)

    # ---------- 图 2：分辨率分布 ----------
    res = sorted(sections.get("resolution", []), key=lambda r: -int(r["count"]))
    overall = {r["key"]: r for r in sections.get("overall", [])}
    unique_ratio = float(overall.get("unique_resolution_ratio", {}).get("ratio", 0)) * 100
    images_total = int(overall.get("images_total", {}).get("count", 0))

    top = res[:10]
    names = [r["key"] for r in top]
    cnt = [int(r["count"]) for r in top]
    ratio = [float(r["ratio"]) * 100 for r in top]

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=160)
    bars = ax.barh(range(len(top)), cnt, color="#2980b9", height=0.65)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    for i, (c, r) in enumerate(zip(cnt, ratio)):
        ax.text(c + max(cnt) * 0.01, i, f"{c:,} 张（{r:.1f}%）", va="center", fontsize=8.5)
    ax.set_xlabel("图像数量")
    ax.set_title(f"图像分辨率分布（共 {images_total:,} 张 / {len(res)} 种分辨率；"
                 f"唯一分辨率 3840×2160 占 {unique_ratio:.1f}%）")
    ax.set_xlim(0, max(cnt) * 1.25)
    ax.grid(axis="x", alpha=0.3)
    fig.text(0.99, 0.01, "数据来源: results/w2_factors.csv", ha="right", fontsize=7, color="#666")
    fig.tight_layout()
    p2 = out_dir / "fig_02_resolution.png"
    fig.savefig(p2)
    plt.close(fig)

    print(f"[OK] {p1}")
    print(f"[OK] {p2}")
    print(f"     唯一分辨率占比 {unique_ratio:.1f}% → H3 "
          f"{'不适用' if unique_ratio >= 90 else ('有条件做' if unique_ratio >= 50 else '按原计划做')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
