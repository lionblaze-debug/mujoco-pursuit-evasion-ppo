"""Figure for the 800 -> 1200 episode-budget change.

Panel A: the controlled experiment. Same episodes (seeds 220000+), same weights, only the
         truncation horizon moves: 800 vs 1200, and 1200 with/without rescaling the
         observation's time feature to 1200.
Panel B: the final candidates on two independent held-out seed sets (230000+ / 250000+).
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-orig", default="results/budget_probe_original_5.json")
    ap.add_argument("--probe-co", default="results/budget_probe_cornerobs_5.json")
    ap.add_argument("--set-a", default="results/final_b1200_paired_5.json")
    ap.add_argument("--set-b", default="results/final_b1200_paired_5_seed250k.json")
    ap.add_argument("--out", default="results/budget1200_summary.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    po = json.load(open(args.probe_orig, encoding="utf-8"))["rows"]
    pc = json.load(open(args.probe_co, encoding="utf-8"))["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # ---------------- Panel A: controlled 800 vs 1200 ----------------
    labels = ["800 步预算\n(时间特征/800)", "1200 步预算\n(时间特征仍/800)", "1200 步预算\n(时间特征/1200)"]
    keys = ["A_800_800", "B_1200_800", "C_1200_1200"]
    orig = [po[k]["success_rate"] * 100 for k in keys]
    co = [pc[k]["success_rate"] * 100 for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, orig, w, label="原模型 (33 维观测)", color="#2471a3")
    b2 = ax1.bar(x + w / 2, co, w, label="角点观测模型 (37 维)", color="#c0392b")
    for bars in (b1, b2):
        for r in bars:
            ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.1f}",
                     ha="center", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(60, 78)
    ax1.set_ylabel("成功率 (%)")
    ax1.set_title("A. 受控对照：仅改变回合预算（权重不变，蓝色车速 5.0 m/s）\n同批回合 seeds 220000+，n=250", fontsize=11)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(axis="y", alpha=0.25)

    # ---------------- Panel B: final candidates on two held-out sets ----------------
    A = json.load(open(args.set_a, encoding="utf-8"))["rows"]
    B = json.load(open(args.set_b, encoding="utf-8"))["rows"]
    order = ["original_800trained", "original_ft1200", "cornerobs_800trained", "cornerobs_ft1200"]
    nice = {"original_800trained": "原模型\n(未续训)", "original_ft1200": "原模型\n+1200 续训",
            "cornerobs_800trained": "角点观测\n(未续训)", "cornerobs_ft1200": "角点观测\n+1200 续训"}
    names = [n for n in order if n in A and n in B]
    xa = [A[n]["success_rate"] * 100 for n in names]
    xb = [B[n]["success_rate"] * 100 for n in names]
    x = np.arange(len(names))
    b1 = ax2.bar(x - w / 2, xa, w, label="留出集 seeds 230000+ (较难)", color="#5d6d7e")
    b2 = ax2.bar(x + w / 2, xb, w, label="留出集 seeds 250000+ (较易)", color="#7fb3d5")
    for bars in (b1, b2):
        for r in bars:
            ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.5, f"{r.get_height():.1f}",
                     ha="center", fontsize=8.5)
    for i, n in enumerate(names):
        mean = (xa[i] + xb[i]) / 2
        ax2.plot([i - 0.44, i + 0.44], [mean, mean], color="#154360", lw=1.6, ls="--", zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([nice[n] for n in names], fontsize=9)
    ax2.set_ylim(60, 84)
    ax2.set_ylabel("成功率 (%)")
    ax2.set_title("B. 四个候选在两组独立留出集上的成功率（蓝色车速 5.0 m/s，1200 步预算）\n虚线 = 两组的均值，n=250/组", fontsize=11)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
