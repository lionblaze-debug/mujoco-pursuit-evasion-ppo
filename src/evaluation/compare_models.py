"""Benchmark every saved 'best' model in models/ under an identical, seeded protocol.

Protocol (identical for all candidates, fully reproducible):
  * stage 12 environment (16 obstacles, 1.0 m success radius, 800 step budget)
  * episode k uses seed k (k = 0..N-1), which fixes obstacle layout AND start poses
  * deterministic policy actions
  * observations normalised with that model's own VecNormalize statistics

Outputs:
  results/model_comparison.json   full per-model metrics + per-episode rows
  results/model_comparison.png    success-rate / capture-time chart
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import os
import sys
import time

import numpy as np

import rl_boot  # noqa: F401  (must precede stable_baselines3)
from stable_baselines3 import PPO

from eval_lib import ObsNormalizer, SeedableEnv, evaluate, dump_json

CANDIDATES = [
    ("best_model", "models/best_stage_12/best_model.zip", "models/best_stage_12/best_vec_normalize.pkl", "基线 Stage12 专项模型"),
    ("best_model1", "models/best_stage_12_big/best_model1.zip", "models/best_stage_12_big/best_vec_normalize1.pkl", "大型障碍物专项模型"),
    ("best_model2", "models/best_stage_12_improved_normal/best_model2.zip", "models/best_stage_12_improved_normal/best_vec_normalize2.pkl", "改进版一般模型"),
    ("best_model3", "models/best_stage_12_hard/best_model3.zip", "models/best_stage_12_hard/best_vec_normalize3.pkl", "困难场景专项模型"),
    ("best_model4", "models/best_stage_12_corner/best_model4.zip", "models/best_stage_12_corner/best_vec_normalize4.pkl", "角落聚焦专项模型"),
    ("best_model5", "models/best_stage_12_corner_continue/best_model5.zip", "models/best_stage_12_corner_continue/best_vec_normalize5.pkl", "强化角落聚焦专项模型"),
    ("best_model6", "models/best_stage_12_penalty/best_model6.zip", "models/best_stage_12_penalty/best_vec_normalize6.pkl", "靠近/角落惩罚专项模型"),
    ("best_model7", "models/best_stage_12_safe/best_model7.zip", "models/best_stage_12_safe/best_vec_normalize7.pkl", "安全绕行专项模型"),
    ("best_model8", "models/best_stage_12_safe_v2/best_model8.zip", "models/best_stage_12_safe_v2/best_vec_normalize8.pkl", "增强版安全绕行专项模型"),
]

N_EPISODES = int(os.environ.get("EVAL_EPISODES", "250"))


def main():
    results = []
    for name, mpath, npath, desc in CANDIDATES:
        if not os.path.exists(mpath):
            print(f"skip {name}: missing {mpath}")
            continue
        t0 = time.time()
        model = PPO.load(mpath, device="cpu", custom_objects={"learning_rate": 5e-5})
        normalizer = ObsNormalizer(npath)
        r = evaluate(model, normalizer, n_episodes=N_EPISODES, seed0=0, max_steps=800, stage=12)
        r.update(name=name, desc=desc, model_path=mpath, norm_path=npath, eval_seconds=round(time.time() - t0, 1))
        results.append(r)
        print(
            f"{name:12s} | {desc:16s} | SR {r['success_rate_pct']:5.1f}% | "
            f"coll {r['collision_rate_pct']:5.1f}% | to {r['timeout_rate_pct']:5.1f}% | "
            f"t {r['mean_time_success']:4.2f}s | v_red {r['red_speed_mean']:4.2f} m/s",
            flush=True,
        )

    results.sort(key=lambda x: x["success_rate"], reverse=True)
    dump_json({"n_episodes": N_EPISODES, "protocol": "stage12, seed_k=k, deterministic", "results": results},
              "results/model_comparison.json")

    print("\n=== ranking (by success rate) ===")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['name']:12s} {r['success_rate_pct']:5.1f}%  ({r['desc']})")

    if results:
        scores = [r["success_rate_pct"] for r in results]
        times = [r["mean_time_success"] for r in results]
        labels = [r["name"] for r in results]
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            axes[0].bar(labels, scores, color="#c0392b", alpha=0.85, edgecolor="black", linewidth=0.5)
            axes[0].set_ylim(0, 105)
            axes[0].set_ylabel("success rate (%)")
            axes[0].set_title(f"final models, stage-12 env, {N_EPISODES} seeded episodes")
            axes[0].tick_params(axis="x", rotation=35)
            axes[0].grid(axis="y", ls="--", alpha=0.3)
            for i, s in enumerate(scores):
                axes[0].text(i, s + 1.5, f"{s:.1f}%", ha="center", fontsize=10, fontweight="bold")
            axes[1].bar(labels, times, color="#2471a3", alpha=0.85, edgecolor="black", linewidth=0.5)
            axes[1].set_ylabel("mean capture time (s)")
            axes[1].set_title("mean capture time of successful episodes")
            axes[1].tick_params(axis="x", rotation=35)
            axes[1].grid(axis="y", ls="--", alpha=0.3)
            for i, t in enumerate(times):
                axes[1].text(i, t + 0.04, f"{t:.2f}", ha="center", fontsize=10, fontweight="bold")
            plt.tight_layout()
            plt.savefig("results/model_comparison.png", dpi=200, bbox_inches="tight")
            print("chart -> results/model_comparison.png")
        except Exception as e:  # pragma: no cover
            print("plot skipped:", e)


if __name__ == "__main__":
    main()
    sys.exit(0)
