"""Probe: what exactly does lengthening the episode budget 800 -> 1200 do?

Three configurations on the exact same episodes:
  A  800 / 800     baseline (reproduces the shipped numbers)
  B 1200 / 800     truncation lengthened, observation time-feature unchanged
  C 1200 / 1200    truncation lengthened and the time feature rescaled with it

B vs C tells us whether the input shift alone costs anything; C is what a model trained
from scratch with a 1200-step budget would see.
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
import time

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import REWARD, make_seeded_env, normalise


def load_norm(path):
    with open(path, "rb") as f:
        return pickle.load(f).obs_rms


def run_episodes(model, rms, speed, reward, n, seed0, corner_obs, max_steps, time_norm):
    env = make_seeded_env(speed, reward, hash_seeds=True, corner_obs=corner_obs,
                          max_steps=max_steps, time_norm_steps=time_norm)
    succ, cols, tos, flags, times = 0, 0, 0, [], []
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        n_obs = normalise(obs, rms.mean, rms.var)
        steps, done = 0, False
        while not done and steps < env.max_steps:
            action, _ = model.predict(n_obs, deterministic=True)
            obs, _, done, trunc, info = env.step(action)
            n_obs = normalise(obs, rms.mean, rms.var)
            steps += 1
            done = done or trunc
        if info["is_success"]:
            succ += 1
            times.append(steps * 0.01)
        elif steps >= env.max_steps:
            tos += 1
        else:
            cols += 1
        flags.append(bool(info["is_success"]))
    return {"success_rate": succ / n, "collision_rate": cols / n, "timeout_rate": tos / n,
            "mean_capture_time": float(np.mean(times)) if times else 0.0, "flags": flags}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--corner-obs", type=int, default=0)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--episodes", type=int, default=250)
    ap.add_argument("--seed0", type=int, default=220000)
    ap.add_argument("--level-speed", type=float, default=1.5,
                    help="blue speed the checkpoint's normaliser belongs to")
    ap.add_argument("--reward", default="v2", choices=["v2", "legacy"])
    ap.add_argument("--out", default="results/budget_probe.json")
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    rms = load_norm(args.norm)
    # the speed feature at index 30 must be re-centred, exactly like paired_eval.py does,
    # otherwise the policy sees a wildly out-of-distribution target speed
    keep = (args.level_speed - rms.mean[30]) / np.sqrt(rms.var[30] + 1e-8)
    rms.mean = rms.mean.astype(np.float64).copy()
    rms.var = rms.var.astype(np.float64)
    rms.mean[30] = args.speed - keep * np.sqrt(rms.var[30] + 1e-8)
    reward = REWARD
    if args.reward == "legacy":
        from corner_aware_train import LEGACY
        reward = dict(LEGACY, corner=0.0, corner_turn=0.0)

    configs = [("A_800_800", 800, 800), ("B_1200_800", 1200, 800), ("C_1200_1200", 1200, 1200)]
    out = {"model": args.model, "speed": args.speed, "episodes": args.episodes,
           "seed0": args.seed0, "hash_seeds": True, "rows": {}}
    base = None
    for name, ms, tn in configs:
        t0 = time.time()
        r = run_episodes(model, rms, args.speed, reward, args.episodes, args.seed0,
                         bool(args.corner_obs), ms, tn)
        flags = r.pop("flags")
        out["rows"][name] = dict(r, max_steps=ms, time_norm_steps=tn)
        if base is None:
            base = flags
        rescued = sum(1 for a, b in zip(base, flags) if (not a) and b)
        lost = sum(1 for a, b in zip(base, flags) if a and (not b))
        print(f"{name:12s} SR {r['success_rate']*100:5.1f}% | t {r['mean_capture_time']:.2f}s | "
              f"coll {r['collision_rate']*100:4.1f}% | to {r['timeout_rate']*100:4.1f}% | "
              f"vs A: +{rescued} rescued / -{lost} lost | {time.time()-t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
