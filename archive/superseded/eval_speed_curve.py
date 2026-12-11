"""Evaluate success rate as a function of the BLUE car's speed (the curriculum variable).

For each model we re-centre only the target-speed feature of its own VecNormalize statistics,
so the policy sees exactly the input it was trained with. Everything else is untouched.

Usage:
    python eval_speed_curve.py --model models/curriculum_speed/final_model.zip \
        --norm models/curriculum_speed/final_vec_normalize.pkl --level-speed 3.80 \
        --speeds 1.5 2.0 2.5 3.0 3.5 3.8 4.4 5.0 --label curriculum --episodes 100
"""
import argparse
import json
import os
import pickle

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import REWARD, SpeedCurriculumEnv, evaluate


def load_stats(path):
    with open(path, "rb") as f:
        vec = pickle.load(f)
    return vec.obs_rms.mean.astype(np.float64), vec.obs_rms.var.astype(np.float64), float(vec.clip_obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--level-speed", type=float, required=True,
                    help="blue speed the checkpoint was trained at (used to recover the normalisation offset)")
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.4, 5.0])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--label", default="model")
    ap.add_argument("--out", default="results/speed_curve.json")
    args = ap.parse_args()

    mean, var, clip = load_stats(args.norm)
    keep = (args.level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})

    rows = []
    for v in args.speeds:
        m = mean.copy()
        m[30] = v - keep * np.sqrt(var[30] + 1e-8)

        class _Stats:
            pass

        stats = _Stats()
        stats.mean, stats.var = m, var
        r = evaluate(model, stats, v, REWARD, n_episodes=args.episodes, seed0=70000)
        r["target_speed"] = v
        rows.append(r)
        print(f"{args.label} @ blue {v:.2f} m/s : SR {r['success_rate']*100:5.1f}% | "
              f"t {r['mean_capture_time']:.2f}s | coll {r['collision_rate']*100:4.1f}% | "
              f"timeout {r['timeout_rate']*100:4.1f}%", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {"label": args.label, "model": args.model, "norm": args.norm,
               "level_speed": args.level_speed, "episodes": args.episodes, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
