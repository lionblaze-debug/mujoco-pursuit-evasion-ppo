"""Diagnose HOW the red car crashes: frontal impact vs corner clip while turning.

For every collision we log, from the state *before* the fatal step:
  * corner_clear  : distance from the car's own 4 corners to the nearest obstacle box / wall
  * |omega|       : yaw rate (rad/s)
  * |v|           : speed (m/s)
  * bearing error : angle between heading and the direction to the blue car

Usage: python src/diagnostics/diag_collisions.py --model ... --norm ... --level-speed 1.5 --speed 1.5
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

BASE_REWARD = {  # original reward, corner terms off
    "progress": 40.0, "align": 5.0, "speed": 2.5, "speed_gate": 0.80, "intercept": 0.0,
    "warning": 30.0, "warning_zone": 0.12, "stall": 2.0, "step": 0.30, "turn": 1.00,
    "channel": 1.0, "success": 3000.0, "success_time": 2.0, "collision": 700.0,
    "early_collision": 500.0, "corner": 0.0, "corner_turn": 0.0, "corner_warn": 0.45,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--level-speed", type=float, default=1.5)
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--episodes", type=int, default=250)
    ap.add_argument("--seed0", type=int, default=140000)
    ap.add_argument("--out", default="results/collision_diagnosis.json")
    args = ap.parse_args()

    with open(args.norm, "rb") as f:
        vec = pickle.load(f)
    mean = vec.obs_rms.mean.astype(np.float64).copy()
    var = vec.obs_rms.var.astype(np.float64)
    keep = (args.level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)
    mean[30] = args.speed - keep * np.sqrt(var[30] + 1e-8)

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    env = SpeedCurriculumEnv(target_speed=args.speed, reward=BASE_REWARD)

    rows = []
    succ = 0
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed0 + ep)
        n_obs = normalise(obs, mean, var)
        steps, done = 0, False
        clear_prev, omega_prev, v_prev = env.corner_clearance(), 0.0, 0.0
        while not done and steps < env.max_steps:
            a, _ = model.predict(n_obs, deterministic=True)
            prev_omega = float(env.data.qvel[2])
            obs, _, done, trunc, info = env.step(a)
            n_obs = normalise(obs, mean, var)
            steps += 1
            done = done or trunc
            if info["collision"]:
                rows.append({
                    "episode": ep,
                    "step": steps,
                    "corner_clear_prev": clear_prev,
                    "omega_prev": abs(prev_omega),
                    "speed_prev": v_prev,
                    "corner_clear_now": info["corner_clear"],
                })
                break
            clear_prev = env.corner_clearance()
            v_prev = float(np.linalg.norm(env.data.qvel[0:2]))
        if info["is_success"]:
            succ += 1

    crashes = rows
    early = [c for c in crashes if c["step"] <= 20]
    print(f"episodes {args.episodes} | success {succ} ({succ/args.episodes*100:.1f}%) | crashes {len(crashes)} "
          f"(early<=20 steps: {len(early)})")
    if crashes:
        cp = np.array([c["corner_clear_prev"] for c in crashes])
        om = np.array([c["omega_prev"] for c in crashes])
        sp = np.array([c["speed_prev"] for c in crashes])
        turn_close = ((cp < 0.20) & (om > 1.0)).mean()
        frontal = ((cp > 0.30)).mean()
        print(f"  pre-crash corner clearance: mean {cp.mean():.2f}  median {np.median(cp):.2f}  "
              f"=> {(cp < 0.20).mean()*100:.0f}% were already inside the 0.20 m corner ring")
        print(f"  turning (|omega|>1) & clearance<0.20: {turn_close*100:.0f}% of crashes")
        print(f"  clearance>0.30 (frontal / not corner-related): {frontal*100:.0f}%")
        print(f"  pre-crash speed mean {sp.mean():.2f} m/s, |omega| mean {om.mean():.2f} rad/s")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "speed": args.speed, "episodes": args.episodes,
                   "success": succ, "crashes": crashes}, f, ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
