"""Second-stage polish of the hardest curriculum level (blue speed == red speed limit).

The 5.0 m/s level is still improving when the curriculum budget runs out (61.7% -> 74%),
so this script continues exactly that level, with a slightly lower learning rate, and keeps
the best checkpoint. It never touches any other level, so the results stay comparable.

Usage:
    python continue_level.py --level 5.00 --steps 480000 --lr 6e-5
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=480_000)
    ap.add_argument("--chunk", type=int, default=80_000)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--src", default="models/curriculum_speed/level_{level:.2f}")
    ap.add_argument("--out", default="models/curriculum_speed/level_{level:.2f}_polish")
    args = ap.parse_args()

    set_seed(args.seed)
    src = args.src.format(level=args.level)
    out = args.out.format(level=args.level)
    os.makedirs(out, exist_ok=True)

    env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=args.level, reward=REWARD)
                       for _ in range(args.n_envs)])
    venv = VecNormalize.load(f"{src}/vec_normalize.pkl", env)
    venv.training = True
    venv.norm_reward = True

    model = PPO.load(f"{src}/model.zip", env=venv, device="cpu", custom_objects={"learning_rate": args.lr})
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

    best = None
    history = []
    t0 = time.time()
    done = 0
    while done < args.steps:
        model.learn(total_timesteps=args.chunk, reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)
        done += args.chunk
        ev = evaluate(model, venv.obs_rms, args.level, REWARD, n_episodes=150, seed0=50000)
        print(f"[{done:>7,} steps @ {args.level:.2f}] SR {ev['success_rate']*100:5.1f}% | "
              f"t {ev['mean_capture_time']:.2f}s | coll {ev['collision_rate']*100:4.1f}% | "
              f"to {ev['timeout_rate']*100:4.1f}%", flush=True)
        history.append({"steps": done, **ev})
        if best is None or ev["success_rate"] > best["success_rate"]:
            best = dict(ev, steps=done)
            model.save(f"{out}/model")
            venv.save(f"{out}/vec_normalize.pkl")
            print(f"  new best -> saved (SR {ev['success_rate']*100:.1f}%)")

    payload = {"level": args.level, "trained_steps": done, "best": best, "history": history,
               "lr": args.lr, "ent_coef": args.ent_coef, "seed": args.seed,
               "elapsed_s": round(time.time() - t0, 1)}
    with open(f"results/polish_level_{args.level:.2f}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"polish done: best SR {best['success_rate']*100:.1f}% at {best['steps']:,} steps")


if __name__ == "__main__":
    main()
