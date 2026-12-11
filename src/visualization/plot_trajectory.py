"""Draw top-down pursuit trajectories of a saved policy (one panel per episode).

Usage:
    python plot_trajectory.py --model models/curriculum_speed/final_model.zip \
        --norm models/curriculum_speed/final_vec_normalize.pkl --level-speed 3.80 --speed 3.80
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
import os
import pickle

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import REWARD, SpeedCurriculumEnv, normalise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--level-speed", type=float, required=True)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=90000)
    ap.add_argument("--max-steps", type=int, default=None, help="episode budget (default 800)")
    ap.add_argument("--corner-obs", type=int, default=0, help="1 if the checkpoint takes 37 inputs")
    ap.add_argument("--out", default="results/trajectories.png")
    args = ap.parse_args()
    speed = args.speed if args.speed is not None else args.level_speed

    with open(args.norm, "rb") as f:
        vec = pickle.load(f)
    mean = vec.obs_rms.mean.astype(np.float64).copy()
    var = vec.obs_rms.var.astype(np.float64)
    keep = (args.level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)
    mean[30] = speed - keep * np.sqrt(var[30] + 1e-8)

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    env = SpeedCurriculumEnv(target_speed=speed, reward=REWARD, corner_obs=bool(args.corner_obs),
                             max_steps=args.max_steps)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, args.episodes, figsize=(5.2 * args.episodes, 5.4))
    if args.episodes == 1:
        axes = [axes]
    for k in range(args.episodes):
        obs, _ = env.reset(seed=args.seed0 + k)
        n_obs = normalise(obs, mean, var)
        rp, tp = [np.array(env.data.qpos[0:2])], [np.array(env.data.qpos[3:5])]
        steps, done, succ = 0, False, False
        while not done and steps < env.max_steps:
            a, _ = model.predict(n_obs, deterministic=True)
            obs, _, done, trunc, info = env.step(a)
            n_obs = normalise(obs, mean, var)
            rp.append(np.array(env.data.qpos[0:2]))
            tp.append(np.array(env.data.qpos[3:5]))
            steps += 1
            done = done or trunc
        succ = bool(info["is_success"])

        ax = axes[k]
        for o in env.obstacle_data:
            ax.add_patch(plt.Rectangle((o["pos"][0] - o["size"], o["pos"][1] - o["size"]),
                                       2 * o["size"], 2 * o["size"], color="#9aa0a6", alpha=0.75, zorder=2))
        ax.add_patch(plt.Rectangle((-10, -10), 20, 20, fill=False, edgecolor="#34495e", lw=1.4))
        rp, tp = np.array(rp), np.array(tp)
        ax.plot(rp[:, 0], rp[:, 1], color="#c0392b", lw=2.0, label="red (pursuer, policy)", zorder=3)
        ax.plot(tp[:, 0], tp[:, 1], color="#2471a3", lw=2.0, label="blue (evader)", zorder=3)
        ax.scatter(*rp[0], color="#c0392b", marker="o", s=45, zorder=4)
        ax.scatter(*tp[0], color="#2471a3", marker="o", s=45, zorder=4)
        ax.scatter(*rp[-1], color="#c0392b", marker="X", s=90, zorder=5)
        ax.scatter(*tp[-1], color="#2471a3", marker="X", s=90, zorder=5)
        tag = "CAUGHT" if succ else ("CRASH" if steps < env.max_steps else "TIMEOUT")
        color = "#1e8449" if succ else "#b03a2e"
        ax.set_title(f"ep {k}: {tag}  {steps*0.01:.2f}s  blue={speed:.2f} m/s",
                     fontsize=11, color=color, fontweight="bold")
        ax.set_xlim(-10.5, 10.5)
        ax.set_ylim(-10.5, 10.5)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="lower left", fontsize=8)
    plt.suptitle("stage-12 arena, 16 obstacles, policy-driven red car vs scripted blue car", fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.savefig(args.out, dpi=180, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
