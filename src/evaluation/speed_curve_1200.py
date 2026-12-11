"""Measure the delivered model's success rate against blue-car speed, at the 1200-step budget.

Produces results/speed_curve_1200.json, used by make_final_figures.py for the summary figure.

Usage: python src/evaluation/speed_curve_1200.py --speeds 1.5 2.5 3.8 5.0 --episodes 200 --seed0 310000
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
import pickle

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import evaluate
from reward_v3 import REWARDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final_delivery/budget1200/model.zip")
    ap.add_argument("--norm", default="models/final_delivery/budget1200/vec_normalize.pkl")
    ap.add_argument("--level-speed", type=float, default=1.5)
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.5, 2.5, 3.8, 5.0])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=310000)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--out", default="results/speed_curve_1200.json")
    args = ap.parse_args()

    with open(args.norm, "rb") as f:
        rms = pickle.load(f).obs_rms
    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    rows = []
    for v in args.speeds:
        mean = rms.mean.astype(np.float64).copy()
        var = rms.var.astype(np.float64)
        keep = (args.level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)
        mean[30] = v - keep * np.sqrt(var[30] + 1e-8)
        s = type("S", (), {})()
        s.mean, s.var = mean, var
        r = evaluate(model, s, v, dict(REWARDS["legacy"]), n_episodes=args.episodes,
                     seed0=args.seed0, hash_seeds=True, max_steps=args.max_steps,
                     time_norm_steps=args.max_steps)
        rec = {"target_speed": v, **{k: val for k, val in r.items() if k != "rows"}}
        rows.append(rec)
        print(f"{v:4.1f} m/s  SR {r['success_rate']*100:5.1f}%  coll {r['collision_rate']*100:4.1f}%"
              f"  to {r['timeout_rate']*100:4.1f}%  t {r['mean_capture_time']:.2f}s", flush=True)

    json.dump({"model": args.model, "level_speed": args.level_speed, "episodes": args.episodes,
               "seed0": args.seed0, "max_steps": args.max_steps, "rows": rows},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
