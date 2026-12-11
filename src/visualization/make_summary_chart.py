"""Build the deliverable figure: success rate vs blue-car speed.

Panel A: baseline model vs curriculum model across blue speeds.
Panel B: the curriculum itself (best success rate reached at each level).

Usage: python src/visualization/make_summary_chart.py --out results/speedup_summary.png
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
    ap.add_argument("--baseline", default="results/speed_curve_baseline.json")
    ap.add_argument("--final", default="results/speed_curve_final.json")
    ap.add_argument("--run", default="results/curriculum_run.json")
    ap.add_argument("--red-mean", type=float, default=3.78)
    ap.add_argument("--red-max", type=float, default=5.0)
    ap.add_argument("--out", default="results/speedup_summary.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    def series(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        x = [r["target_speed"] for r in d["rows"]]
        y = [r["success_rate"] * 100 for r in d["rows"]]
        return x, y

    xb, yb = series(args.baseline)
    xf, yf = series(args.final)

    ax1.plot(xb, yb, "o--", color="#7f8c8d", lw=2, ms=7, label="original best model (trained at 1.5 m/s)")
    ax1.plot(xf, yf, "o-", color="#c0392b", lw=2.4, ms=8, label="curriculum model (this run)")
    for x, y in zip(xf, yf):
        ax1.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=9, color="#7b241c")
    ax1.axvline(args.red_mean, color="#2471a3", ls=":", lw=1.8)
    ax1.axvline(args.red_max, color="#1a5276", ls="--", lw=1.8)
    ax1.annotate(f"red mean {args.red_mean:.2f} m/s", xy=(args.red_mean, 30), xytext=(-50, 0),
                 textcoords="offset points", color="#2471a3", fontsize=9, rotation=90,
                 va="bottom", ha="center")
    ax1.annotate(f"red max {args.red_max:.1f} m/s", xy=(args.red_max, 30), xytext=(-14, 0),
                 textcoords="offset points", color="#1a5276", fontsize=9, rotation=90,
                 va="bottom", ha="center")
    ax1.set_xlabel("blue car (evader) speed  [m/s]")
    ax1.set_ylabel("capture success rate  [%]")
    ax1.set_title("success rate vs evader speed  (stage-12 arena, 100 seeded episodes / point)")
    ax1.set_ylim(0, 100)
    ax1.grid(alpha=0.3, ls="--")
    ax1.legend(loc="lower left", fontsize=9)

    with open(args.run, encoding="utf-8") as f:
        run = json.load(f)
    lv = [s["target_speed"] for s in run["stages"]]
    sr = [s["best"]["success_rate"] * 100 for s in run["stages"]]
    bars = ax2.bar([f"{v:.1f}" for v in lv], sr, color="#c0392b", alpha=0.85, edgecolor="black", lw=0.5)
    for b, y in zip(bars, sr):
        ax2.text(b.get_x() + b.get_width() / 2, y + 1.5, f"{y:.0f}%", ha="center", fontsize=9,
                 fontweight="bold")
    ax2.axhline(79.6, color="#7f8c8d", ls="--", lw=1.4)
    ax2.set_title("curriculum: one checkpoint per level (2.34 M steps)\ndashed = original best model 79.6%",
                  fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("curriculum level: blue speed  [m/s]")
    ax2.set_ylabel("best success rate at that level  [%]")
    
    ax2.grid(axis="y", alpha=0.3, ls="--")

    plt.tight_layout()
    plt.savefig(args.out, dpi=190, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
