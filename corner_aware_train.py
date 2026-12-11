"""Targeted fix for the original policy's dominant failure: clipping obstacle CORNERS while
turning.

The original reward only "sees" obstacles through the 16 centre rays of the lidar, so the
car's own footprint corners (0.583 m from the centre, sweeping outward when yawing at up to
3 rad/s) are invisible to it. We therefore keep the ORIGINAL reward exactly as it was and
only ADD two corner terms:

    r -= corner_w * max(0, warn - clearance)
    r -= corner_turn_w * max(0, warn - clearance) * (|omega|/3) * (|v|/5)

`clearance` is the distance from each of the car's 4 corners to the nearest obstacle box/wall.

Nothing else changes: same policy network, same observations, same actions. Still no teacher,
no rule-based takeover -- only reward shaping.

Usage:
    python corner_aware_train.py --model models/best_stage_12_corner/best_model4.zip \
        --norm models/best_stage_12_corner/best_vec_normalize4.pkl \
        --level-speed 1.5 --target-speed 1.5 --steps 240000 \
        --out models/curriculum_speed/corner_fix_1.50
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import rl_boot  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from curriculum_speed_train import SpeedCurriculumEnv, StageLogger, evaluate, recentre_speed_feature, set_seed

# ---- the ORIGINAL reward (train_gemini.step) verbatim, plus the two corner terms -------
LEGACY = {
    "progress": 40.0,
    "align": 5.0,
    "speed": 2.5,
    "speed_gate": 0.80,
    "intercept": 0.0,
    "warning": 30.0,
    "warning_zone": 0.12,
    "stall": 2.0,
    "step": 0.30,
    "turn": 1.00,
    "channel": 1.0,
    "success": 3000.0,
    "success_time": 2.0,
    "collision": 700.0,
    "early_collision": 500.0,
    "corner": 25.0,
    "corner_turn": 20.0,
    "corner_warn": 0.45,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--level-speed", type=float, default=1.5, help="speed the checkpoint's normaliser belongs to")
    ap.add_argument("--target-speed", type=float, default=1.5, help="blue speed to train at")
    ap.add_argument("--steps", type=int, default=240_000)
    ap.add_argument("--chunk", type=int, default=60_000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--corner", type=float, default=LEGACY["corner"])
    ap.add_argument("--corner-turn", type=float, default=LEGACY["corner_turn"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--val-seed0", type=int, default=130_000)
    ap.add_argument("--corner-obs", action="store_true", help="37-dim observation (4 corner clearances)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reward = dict(LEGACY)
    reward["corner"] = args.corner
    reward["corner_turn"] = args.corner_turn

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=args.target_speed, reward=reward,
                                                corner_obs=args.corner_obs)
                       for _ in range(args.n_envs)])
    venv = VecNormalize.load(args.norm, env)
    venv.training = True
    venv.norm_reward = True
    if abs(args.target_speed - args.level_speed) > 1e-9:
        keep = (args.level_speed - venv.obs_rms.mean[30]) / np.sqrt(venv.obs_rms.var[30] + 1e-8)
        recentre_speed_feature(venv, args.target_speed, keep)

    model = PPO.load(args.model, env=venv, device="cpu", custom_objects={"learning_rate": args.lr})
    model.learning_rate = args.lr
    model.ent_coef = args.ent_coef
    model.target_kl = 0.02
    model.max_grad_norm = 0.5
    model.clip_range = lambda _: 0.15
    model.batch_size = 256
    model.n_epochs = 4
    model.verbose = 0
    model._setup_lr_schedule()
    model.seed = args.seed
    model.set_random_seed(args.seed)

    start = evaluate(model, venv.obs_rms, args.target_speed, reward, n_episodes=150,
                     seed0=args.val_seed0, corner_obs=args.corner_obs)
    print(f"validation start: SR {start['success_rate']*100:5.1f}%  coll {start['collision_rate']*100:4.1f}%  "
          f"to {start['timeout_rate']*100:4.1f}%  t {start['mean_capture_time']:.2f}s", flush=True)
    best = dict(start, steps=0)
    model.save(f"{args.out}/model")
    venv.save(f"{args.out}/vec_normalize.pkl")

    history = []
    done = 0
    t0 = time.time()
    while done < args.steps:
        model.learn(total_timesteps=args.chunk, reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)
        done += args.chunk
        ev = evaluate(model, venv.obs_rms, args.target_speed, reward, n_episodes=150,
                      seed0=args.val_seed0, corner_obs=args.corner_obs)
        print(f"[{done:>7,}] val SR {ev['success_rate']*100:5.1f}% | t {ev['mean_capture_time']:.2f}s "
              f"| coll {ev['collision_rate']*100:4.1f}% | to {ev['timeout_rate']*100:4.1f}%", flush=True)
        history.append({"steps": done, **ev})
        if ev["success_rate"] > best["success_rate"]:
            best = dict(ev, steps=done)
            model.save(f"{args.out}/model")
            venv.save(f"{args.out}/vec_normalize.pkl")
            print(f"  new best (val) -> saved  SR {ev['success_rate']*100:.1f}%")

    payload = {"init_model": args.model, "target_speed": args.target_speed, "reward": reward,
               "best": best, "history": history, "val_seed0": args.val_seed0,
               "trained_steps": done, "lr": args.lr, "ent_coef": args.ent_coef,
               "seed": args.seed, "elapsed_s": round(time.time() - t0, 1)}
    with open(f"results/corner_fix_{args.target_speed:.2f}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"best validation SR {best['success_rate']*100:.1f}% at {best['steps']:,} steps -> {args.out}")


if __name__ == "__main__":
    main()
