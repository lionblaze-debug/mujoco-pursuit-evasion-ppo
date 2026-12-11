"""Headline benchmark: the original best model vs the curriculum deliverable, same protocol.

200 seeded episodes per (model, blue speed) point -> +-3% resolution.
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
import os
import pickle

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import REWARD, SpeedCurriculumEnv, evaluate

CASES = [
    ("original_best", "models/best_stage_12_corner/best_model4.zip",
     "models/best_stage_12_corner/best_vec_normalize4.pkl", 1.5),
    ("curriculum_final", "models/curriculum_speed/level_5.00_polish/model.zip",
     "models/curriculum_speed/level_5.00_polish/vec_normalize.pkl", 5.0),
]
SPEEDS = [1.5, 3.8, 5.0]
EPISODES = 200
SEED0 = 80000


def main():
    out = {}
    for name, mpath, npath, level_speed in CASES:
        with open(npath, "rb") as f:
            vec = pickle.load(f)
        mean = vec.obs_rms.mean.astype(np.float64).copy()
        var = vec.obs_rms.var.astype(np.float64)
        keep = (level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)

        model = PPO.load(mpath, device="cpu", custom_objects={"learning_rate": 1e-4})
        rows = []
        for v in SPEEDS:
            m = mean.copy()
            m[30] = v - keep * np.sqrt(var[30] + 1e-8)

            class S:
                pass

            s = S()
            s.mean, s.var = m, var
            r = evaluate(model, s, v, REWARD, n_episodes=EPISODES, seed0=SEED0)
            r["target_speed"] = v
            rows.append(r)
            print(f"{name:17s} @ {v:.2f} m/s : SR {r['success_rate']*100:5.1f}%  "
                  f"t {r['mean_capture_time']:.2f}s  coll {r['collision_rate']*100:4.1f}%  "
                  f"to {r['timeout_rate']*100:4.1f}%", flush=True)
        out[name] = {"model": mpath, "norm": npath, "level_speed": level_speed, "rows": rows}

    os.makedirs("results", exist_ok=True)
    with open("results/final_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"episodes": EPISODES, "seed0": SEED0, "cases": out}, f, ensure_ascii=False, indent=2)
    print("saved results/final_benchmark.json")


if __name__ == "__main__":
    main()
