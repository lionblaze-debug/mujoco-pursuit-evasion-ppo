"""Paired comparison of candidate checkpoints at a fixed blue speed, on identical episodes.

Using the same episode seeds for every candidate removes scene-difficulty variance, so the
difference between two models is the policy only.

Usage: python src/evaluation/paired_eval.py --speed 5.0 --episodes 200 --seed0 90000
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
import os
import pickle

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import REWARD, evaluate

CANDIDATES = [
    ("original_best", "models/best_stage_12_corner/best_model4.zip",
     "models/best_stage_12_corner/best_vec_normalize4.pkl", 1.5),
    ("curriculum_3.80", "models/curriculum_speed/level_3.80/model.zip",
     "models/curriculum_speed/level_3.80/vec_normalize.pkl", 3.8),
    ("curriculum_5.00", "models/curriculum_speed/level_5.00/model.zip",
     "models/curriculum_speed/level_5.00/vec_normalize.pkl", 5.0),
    ("curriculum_5.00_polish", "models/curriculum_speed/level_5.00_polish/model.zip",
     "models/curriculum_speed/level_5.00_polish/vec_normalize.pkl", 5.0),
]


class Stats:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=90000)
    ap.add_argument("--spec", default=None,
                    help="JSON list of [name, model, vec_normalize, level_speed]; overrides defaults")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="episode budget (default: the env's own 800)")
    ap.add_argument("--time-norm-steps", type=int, default=None,
                    help="denominator of the obs time feature (default: --max-steps)")
    ap.add_argument("--hash-seeds", action="store_true",
                    help="decorrelate episode seed indices (recommended for larger samples)")
    ap.add_argument("--out", default="results/paired_eval.json")
    args = ap.parse_args()

    global CANDIDATES
    if args.spec:
        with open(args.spec, encoding="utf-8") as f:
            CANDIDATES = [tuple(x) for x in json.load(f)]

    out = {"speed": args.speed, "episodes": args.episodes, "seed0": args.seed0, "rows": {}}
    for cand in CANDIDATES:
        name, mpath, npath, level_speed = cand[0], cand[1], cand[2], cand[3]
        if not os.path.exists(mpath):
            print("skip", name)
            continue
        with open(npath, "rb") as f:
            vec = pickle.load(f)
        mean = vec.obs_rms.mean.astype(np.float64).copy()
        var = vec.obs_rms.var.astype(np.float64)
        keep = (level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)
        mean[30] = args.speed - keep * np.sqrt(var[30] + 1e-8)
        s = Stats()
        s.mean, s.var = mean, var

        model = PPO.load(mpath, device="cpu", custom_objects={"learning_rate": 1e-4})
        corner_obs = bool(cand[4]) if len(cand) > 4 else False
        corner_ttc = bool(cand[5]) if len(cand) > 5 else False
        r = evaluate(model, s, args.speed, REWARD, n_episodes=args.episodes, seed0=args.seed0,
                     hash_seeds=args.hash_seeds, corner_obs=corner_obs,
                     max_steps=args.max_steps, time_norm_steps=args.time_norm_steps,
                     corner_ttc_obs=corner_ttc)
        out["rows"][name] = r
        print(f"{name:22s} SR {r['success_rate']*100:5.1f}%  t {r['mean_capture_time']:.2f}s  "
              f"coll {r['collision_rate']*100:4.1f}%  to {r['timeout_rate']*100:4.1f}%", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
