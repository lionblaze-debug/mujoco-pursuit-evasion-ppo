"""Fine-tune the delivered policy on reward v3 (TTC-based crash term, re-balanced weights).

Only the reward changes; observations, actions, physics, episode budget (1200) and the initial
weights all stay as delivered. Every chunk is checkpointed so the final choice can be made on
held-out seeds instead of on the validation curve.

Usage:
    python ttc_reward_train.py --reward v3 --steps 300000 --target-speed 5.0 \
        --out models/reward_v3/speed_5.00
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

import rl_boot  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from curriculum_speed_train import (SpeedCurriculumEnv, StageLogger, evaluate,
                                    recentre_speed_feature, set_seed)
from reward_v3 import REWARDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final_delivery/budget1200/model.zip")
    ap.add_argument("--norm", default="models/final_delivery/budget1200/vec_normalize.pkl")
    ap.add_argument("--level-speed", type=float, default=1.5)
    ap.add_argument("--target-speed", type=float, default=5.0)
    ap.add_argument("--reward", default="v3", choices=sorted(REWARDS))
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--chunk", type=int, default=60_000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--corner-obs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-seed0", type=int, default=131_000)
    ap.add_argument("--val-episodes", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reward = dict(REWARDS[args.reward])
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": args.lr})
    n_envs = int(model.n_envs)
    print(f"checkpoint n_envs = {n_envs} | reward = {args.reward}", flush=True)

    env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=args.target_speed, reward=reward,
                                                 corner_obs=bool(args.corner_obs),
                                                 max_steps=args.max_steps)
                       for _ in range(n_envs)])
    if args.corner_obs:
        import pickle
        from stable_baselines3.common.buffers import RolloutBuffer
        with open(args.norm, "rb") as f:
            saved = pickle.load(f)
        venv = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=float(saved.clip_obs),
                            gamma=float(saved.gamma))
        venv.obs_rms = saved.obs_rms
        venv.ret_rms = saved.ret_rms
        model.set_env(venv)
        model.rollout_buffer = RolloutBuffer(model.n_steps, model.observation_space,
                                             model.action_space, device=model.device,
                                             gamma=model.gamma, gae_lambda=model.gae_lambda,
                                             n_envs=model.n_envs)
    else:
        venv = VecNormalize.load(args.norm, env)
        model.set_env(venv)
    venv.training = True
    venv.norm_reward = True
    if abs(args.target_speed - args.level_speed) > 1e-9:
        keep = (args.level_speed - venv.obs_rms.mean[30]) / np.sqrt(venv.obs_rms.var[30] + 1e-8)
        recentre_speed_feature(venv, args.target_speed, keep)
    if args.reward != "legacy":
        # return statistics were collected under the old reward; restart them so the advantage
        # normalisation does not mix two scales
        venv.ret_rms = type(venv.ret_rms)()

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

    kw = dict(corner_obs=bool(args.corner_obs), max_steps=args.max_steps)
    ev = evaluate(model, venv.obs_rms, args.target_speed, reward, n_episodes=args.val_episodes,
                  seed0=args.val_seed0, **kw)
    print(f"validation start: SR {ev['success_rate']*100:5.1f}% coll {ev['collision_rate']*100:4.1f}% "
          f"to {ev['timeout_rate']*100:4.1f}% t {ev['mean_capture_time']:.2f}s", flush=True)
    best = dict(ev, steps=0)
    model.save(f"{args.out}/model")
    venv.save(f"{args.out}/vec_normalize.pkl")

    history = [{"steps": 0, **ev}]
    done = 0
    t0 = time.time()
    while done < args.steps:
        model.learn(total_timesteps=args.chunk, reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)
        done += args.chunk
        model.save(f"{args.out}/model_{done // 1000:03d}k")
        venv.save(f"{args.out}/vec_{done // 1000:03d}k.pkl")
        ev = evaluate(model, venv.obs_rms, args.target_speed, reward, n_episodes=args.val_episodes,
                      seed0=args.val_seed0, **kw)
        print(f"[{done:>7,}] val SR {ev['success_rate']*100:5.1f}% | t {ev['mean_capture_time']:.2f}s "
              f"| coll {ev['collision_rate']*100:4.1f}% | to {ev['timeout_rate']*100:4.1f}%", flush=True)
        history.append({"steps": done, **{k: v for k, v in ev.items() if k != "rows"}})
        if ev["success_rate"] > best["success_rate"]:
            best = dict(ev, steps=done)
            model.save(f"{args.out}/model")
            venv.save(f"{args.out}/vec_normalize.pkl")
            print(f"  new best (val) -> saved  SR {ev['success_rate']*100:.1f}%")

    payload = {"init_model": args.model, "reward": args.reward, "reward_weights": reward,
               "target_speed": args.target_speed, "max_steps": args.max_steps, "best": best,
               "history": history, "val_seed0": args.val_seed0,
               "val_episodes": args.val_episodes, "trained_steps": done, "lr": args.lr,
               "ent_coef": args.ent_coef, "seed": args.seed,
               "elapsed_s": round(time.time() - t0, 1)}
    with open(f"results/{args.reward}_{args.target_speed:.2f}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"best validation SR {best['success_rate']*100:.1f}% at {best['steps']:,} -> {args.out}")


if __name__ == "__main__":
    main()
