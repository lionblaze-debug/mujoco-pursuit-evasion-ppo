"""Build the wrap-up figure + the aggregate statistics table used by the README.

figures/09_final_summary.png
  panel A: success rate vs blue-car speed for the delivered model (1200-step budget)
  panel B: delivered vs TTC-observation alternative on two independent held-out seed sets

results/final_stats.json
  every headline number in one place, with the exact provenance (file + seed range + n)
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import json

import numpy as np

FIG = "figures/09_final_summary.png"
OUT = "results/final_stats.json"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    curve = load("results/speed_curve_1200.json")
    a = load("results/ttcobs_paired_5.json")["rows"]
    b = load("results/ttcobs_paired_5_seed300k.json")["rows"]
    probe_o = load("results/budget_probe_original_5.json")["rows"]
    probe_c = load("results/budget_probe_cornerobs_5.json")["rows"]
    repro = load("results/repro_manifest.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.9))

    # ---------------- panel A: speed curve ----------------
    xs = [r["target_speed"] for r in curve["rows"]]
    sr = [r["success_rate"] * 100 for r in curve["rows"]]
    coll = [r["collision_rate"] * 100 for r in curve["rows"]]
    cap = [r["mean_capture_time"] for r in curve["rows"]]
    ax1.plot(xs, sr, "o-", color="#c0392b", lw=2.2, ms=8, label="成功率")
    ax1.plot(xs, coll, "s--", color="#7f8c8d", lw=1.6, ms=6, label="碰撞率")
    for x, y, c, t in zip(xs, sr, coll, cap):
        off = (16, 2) if abs(x - 3.8) < 0.05 else (0, 9)
        ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=off,
                     ha="center", fontsize=9.5, color="#c0392b")
        ax1.annotate(f"{t:.2f}s", (x, c), textcoords="offset points", xytext=(0, -16),
                     ha="center", fontsize=8.5, color="#5d6d7e")
    ax1.axvline(3.78, color="#2471a3", ls=":", lw=1.7)
    ax1.annotate("红车实测均速\n3.78 m/s", xy=(3.78, 6), xytext=(3.9, 8), color="#2471a3",
                 fontsize=8.5, va="bottom", ha="left")
    ax1.set_xlabel("蓝车速度 (m/s)  —— 红车上限 5.0")
    ax1.set_ylabel("百分比 (%)")
    ax1.set_ylim(0, 85)
    ax1.set_title(f"A. 交付模型在各蓝车速度下的表现\n1200 步预算，seeds {curve['seed0']}+，n={curve['episodes']}/点",
                  fontsize=11)
    ax1.legend(loc="lower left", fontsize=9)
    ax1.grid(alpha=0.25)

    # ---------------- panel B: delivered vs TTC alternative ----------------
    names = ["delivered_33d", "ttcobs_1200k"]
    labels = ["交付模型\n(33 维)", "TTC 观测备选\n(37 维, 1.2 M 步)"]
    sa = [a[n]["success_rate"] * 100 for n in names]
    sb = [b[n]["success_rate"] * 100 for n in names]
    x = np.arange(len(names))
    w = 0.34
    ba = ax2.bar(x - w / 2, sa, w, color="#5d6d7e", label="留出集 290000+ (n=250)")
    bb = ax2.bar(x + w / 2, sb, w, color="#7fb3d5", label="留出集 300000+ (n=250)")
    for bars in (ba, bb):
        for r in bars:
            ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.7, f"{r.get_height():.1f}",
                     ha="center", fontsize=9.5)
    means = [(sa[i] + sb[i]) / 2 for i in range(len(names))]
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{lab}\n均值 {m:.1f}%" for lab, m in zip(labels, means)], fontsize=9.5)
    ax2.set_ylim(60, 84)
    ax2.set_ylabel("成功率 (%)")
    ax2.set_title("B. 交付模型 vs TTC 观测备选（蓝车 5.0 m/s，1200 步）\n"
                  "两组独立留出集都是 +2.0 pt，配对 McNemar 合并 p=0.33（不显著）", fontsize=10.5)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG, dpi=150, bbox_inches="tight")
    print("saved", FIG)

    stats = {
        "delivered": {
            "path": "models/final_delivery/budget1200/model.zip",
            "obs_dim": 33, "episode_budget_steps": 1200, "episode_budget_seconds": 12.0,
            "success_by_blue_speed": {f"{r['target_speed']:.1f}": round(r["success_rate"], 4)
                                      for r in curve["rows"]},
            "collision_by_blue_speed": {f"{r['target_speed']:.1f}": round(r["collision_rate"], 4)
                                        for r in curve["rows"]},
            "capture_time_by_blue_speed": {f"{r['target_speed']:.1f}": round(r["mean_capture_time"], 3)
                                           for r in curve["rows"]},
            "provenance": {"file": "results/speed_curve_1200.json",
                           "seeds": f"{curve['seed0']}+", "n_per_point": curve["episodes"]},
        },
        "heldout_5mps": {
            "delivered_mean": round(float(np.mean([a["delivered_33d"]["success_rate"],
                                                  b["delivered_33d"]["success_rate"]])) * 100, 2),
            "ttc_obs_alt_mean": round(float(np.mean([a["ttcobs_1200k"]["success_rate"],
                                                    b["ttcobs_1200k"]["success_rate"]])) * 100, 2),
            "delta_pt": round(float(np.mean([a["ttcobs_1200k"]["success_rate"],
                                             b["ttcobs_1200k"]["success_rate"]])
                                     - np.mean([a["delivered_33d"]["success_rate"],
                                                b["delivered_33d"]["success_rate"]])) * 100, 2),
            "set_a": {"seeds": "290000+", "n": 250,
                      "delivered": round(a["delivered_33d"]["success_rate"] * 100, 2),
                      "alt": round(a["ttcobs_1200k"]["success_rate"] * 100, 2),
                      "mcnemar_p": 0.551},
            "set_b": {"seeds": "300000+", "n": 250,
                      "delivered": round(b["delivered_33d"]["success_rate"] * 100, 2),
                      "alt": round(b["ttcobs_1200k"]["success_rate"] * 100, 2),
                      "mcnemar_p": 0.533},
            "pooled": {"n": 500, "delivered": 72.8, "alt": 74.8, "mcnemar_p": 0.332,
                       "discordant": "+48 / -38"},
            "provenance": {"files": ["results/ttcobs_paired_5.json",
                                     "results/ttcobs_paired_5_seed300k.json"]},
        },
        "budget_800_to_1200": {
            "note": "same weights, same episodes (seeds 220000+, n=250), only the truncation horizon changes",
            "original_33d": {"800": round(probe_o["A_800_800"]["success_rate"], 4),
                             "1200_timefeat800": round(probe_o["B_1200_800"]["success_rate"], 4),
                             "1200_timefeat1200": round(probe_o["C_1200_1200"]["success_rate"], 4)},
            "corner_obs_37d": {"800": round(probe_c["A_800_800"]["success_rate"], 4),
                               "1200_timefeat800": round(probe_c["B_1200_800"]["success_rate"], 4),
                               "1200_timefeat1200": round(probe_c["C_1200_1200"]["success_rate"], 4)},
            "timeout_rate_800_vs_1200": [round(probe_o["A_800_800"]["timeout_rate"], 4),
                                         round(probe_o["B_1200_800"]["timeout_rate"], 4)],
            "provenance": {"files": ["results/budget_probe_original_5.json",
                                     "results/budget_probe_cornerobs_5.json"]},
        },
        "reproducibility": {
            "all_pass": repro["all_pass"],
            "env_trajectory_hash": repro["checks"]["env"]["trajectory_hash"][:16],
            "eval_episodes_checked": repro["checks"]["eval"]["episodes"],
            "eval_mismatches": repro["checks"]["eval"]["mismatches"],
            "train_same_seed_identical": repro["checks"]["train"]["same_seed_identical"],
            "train_other_seed_differs": repro["checks"]["train"]["other_seed_differs"],
            "policy_hash_20k": repro["checks"]["train"]["hash"],
            "provenance": {"file": "results/repro_manifest.json"},
        },
        "environment": {"python": "3.9.13", "numpy": "2.0.2", "torch": "2.8.0",
                        "stable_baselines3": "2.7.1", "mujoco": "2.3.7",
                        "gymnasium": "0.29.1", "matplotlib": "3.9.2"},
    }
    json.dump(stats, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", OUT)


if __name__ == "__main__":
    main()
