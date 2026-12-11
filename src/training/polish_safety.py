"""Top-level safety polish at the red car's own speed limit (5.0 m/s blue).

Why: at 5.0 m/s the remaining failures are dominated by collisions (~20%), not by failing to
close the gap, so the last curriculum level is continued with a *collision-focused* reward:
higher collision cost, wider and stronger obstacle-proximity penalty, bigger success bonus.

Checkpoint selection uses a validation seed range (120000+) that is disjoint from both the
training stream and the final test range (90000+), so the reported number is not a
winner's-curse artefact.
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
import time

import numpy as np
import torch

import rl_boot  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from curriculum_speed_train import REWARD, SpeedCurriculumEnv, StageLogger, evaluate, set_seed

SAFETY = dict(REWARD)
SAFETY.update({
    "collision": 1200.0,
    "early_collision": 800.0,
    "warning": 60.0,
    "warning_zone": 0.16,
    "progress": 50.0,
    "success": 3000.0,
    "step": 0.50,
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=float, default=5.0)
    ap.add_argument("--src", default="models/curriculum_speed/level_5.00")
    ap.add_argument("--out", default="models/curriculum_speed/level_5.00_safety")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--chunk", type=int, default=60_000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--val-seed0", type=int, default=120_000)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=args.level, reward=SAFETY)
                       for _ in range(args.n_envs)])
    venv = VecNormalize.load(f"{args.src}/vec_normalize.pkl", env)
    venv.training = True
    venv.norm_reward = True

    model = PPO.load(f"{args.src}/model.zip", env=venv, device="cpu",
                     custom_objects={"learning_rate": args.lr})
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

    start = evaluate(model, venv.obs_rms, args.level, SAFETY, n_episodes=150, seed0=args.val_seed0)
    print(f"validation start: SR {start['success_rate']*100:.1f}% coll {start['collision_rate']*100:.1f}%")
    best = {"success_rate": start["success_rate"], "val": True, "steps": 0, **start}
    model.save(f"{args.out}/model")
    venv.save(f"{args.out}/vec_normalize.pkl")

    history = []
    done = 0
    t0 = time.time()
    while done < args.steps:
        model.learn(total_timesteps=args.chunk, reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)
        done += args.chunk
        ev = evaluate(model, venv.obs_rms, args.level, SAFETY, n_episodes=150, seed0=args.val_seed0)
        print(f"[{done:>7,}] val SR {ev['success_rate']*100:5.1f}% | t {ev['mean_capture_time']:.2f}s "
              f"| coll {ev['collision_rate']*100:4.1f}% | to {ev['timeout_rate']*100:4.1f}%", flush=True)
        history.append({"steps": done, **ev})
        if ev["success_rate"] > best["success_rate"]:
            best = dict(ev, steps=done)
            model.save(f"{args.out}/model")
            venv.save(f"{args.out}/vec_normalize.pkl")
            print(f"  new best (val) -> saved  SR {ev['success_rate']*100:.1f}%")

    with open("results/polish_safety.json", "w", encoding="utf-8") as f:
        json.dump({"level": args.level, "reward": SAFETY, "best": best, "history": history,
                   "val_seed0": args.val_seed0, "trained_steps": done, "lr": args.lr,
                   "elapsed_s": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print(f"best validation SR {best['success_rate']*100:.1f}% at {best['steps']:,} steps")


if __name__ == "__main__":
    main()
