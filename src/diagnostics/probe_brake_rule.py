"""DIAGNOSTIC ONLY -- not a deliverable, no rule-based takeover in the shipped policy.

Question the v3 experiment could not answer: is the remaining 23-28% collision rate a *learning*
problem (the policy could avoid the corner but never learned to) or a *physics/information*
problem (no action sequence could have avoided it)?

Cheap way to find out: keep the network's steering, but override the throttle with the simplest
possible safety rule and see whether the success rate moves at all.

    a0 <- min(a0, cap)            when min(lidar) < thr          (brake earlier)
    a0 <- a0 * (min(lidar)/thr)   when min(lidar) < thr          (ease off proportionally)

If no rule improves on 70-75%, the crashes are not reachable by "brake a bit earlier" and the
binding constraint is perception/geometry rather than the reward.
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

from curriculum_speed_train import SpeedCurriculumEnv, normalise
from reward_v3 import REWARDS


def run(model, mean, var, speed, reward, n, seed0, mode, thr, cap):
    env = SpeedCurriculumEnv(target_speed=speed, reward=reward, hash_seeds=True, max_steps=1200)
    succ = coll = to = 0
    times = []
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        n_obs = normalise(obs, mean, var)
        steps, done = 0, False
        while not done and steps < env.max_steps:
            a, _ = model.predict(n_obs, deterministic=True)
            a = np.array(a, dtype=np.float64)
            lidar = obs[15:31]
            ml = float(np.min(lidar))
            if mode != "off" and ml < thr:
                if mode == "cap":
                    a[0] = min(a[0], cap)
                elif mode == "scale":
                    a[0] = a[0] * float(np.clip(ml / thr, 0.0, 1.0))
                elif mode == "brake":
                    a[0] = -1.0
            obs, _, done, trunc, info = env.step(a)
            n_obs = normalise(obs, mean, var)
            steps += 1
            done = done or trunc
        if info["is_success"]:
            succ += 1
            times.append(steps * 0.01)
        elif steps >= env.max_steps:
            to += 1
        else:
            coll += 1
    return {"success_rate": succ / n, "collision_rate": coll / n, "timeout_rate": to / n,
            "mean_capture_time": float(np.mean(times)) if times else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final_delivery/budget1200/model.zip")
    ap.add_argument("--norm", default="models/final_delivery/budget1200/vec_normalize.pkl")
    ap.add_argument("--level-speed", type=float, default=1.5)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--episodes", type=int, default=250)
    ap.add_argument("--seed0", type=int, default=280000)
    ap.add_argument("--out", default="results/brake_rule_probe.json")
    args = ap.parse_args()

    with open(args.norm, "rb") as f:
        rms = pickle.load(f).obs_rms
    mean = rms.mean.astype(np.float64).copy()
    var = rms.var.astype(np.float64)
    keep = (args.level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)
    mean[30] = args.speed - keep * np.sqrt(var[30] + 1e-8)
    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    reward = dict(REWARDS["legacy"])

    grid = [("off", 0.0, 1.0)]
    grid += [("scale", thr, 1.0) for thr in (0.4, 0.6, 1.0, 1.5)]
    grid += [("cap", thr, 0.0) for thr in (0.5, 1.0)]
    rows = {}
    for mode, thr, cap in grid:
        name = f"{mode}{'' if mode == 'off' else f'_{thr:.1f}'}{'_cap0' if mode == 'cap' else ''}"
        r = run(model, mean, var, args.speed, reward, args.episodes, args.seed0, mode, thr, cap)
        rows[name] = r
        print(f"{name:16s} SR {r['success_rate']*100:5.1f}%  coll {r['collision_rate']*100:4.1f}%  "
              f"to {r['timeout_rate']*100:4.1f}%  t {r['mean_capture_time']:.2f}s", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "rows": rows}, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
