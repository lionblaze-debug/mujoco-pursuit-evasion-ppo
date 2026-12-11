"""Option A from REPORT §12: put the *predictive* corner signal into the observation.

The 4 clearance columns of the previous attempt (33 -> 37 by appending corner gaps) only reached
~1% of the first-layer weight norm, and the monitor explained why: "0.4 m from a corner" carries
no information about whether that 0.4 m is shrinking. This run replaces those columns with

    obs[33:37] = per-corner time-to-collision, ttc_i = c_i / max(0.1, -dc_i/dt), clipped to 2 s

Everything else is held fixed so the experiment isolates one variable:
  * same weights at step 0 (the 4 new columns are zero-initialised -> bit-identical policy)
  * same reward as the delivered model (LEGACY, no extra shaping)
  * same 1200-step budget, same blue speed (5.0 m/s), same 16 parallel envs, seed 42

Usage:
    python ttc_obs_train.py --steps 1200000 --out models/corner_ttc_obs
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
import torch

import rl_boot  # noqa: F401
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from curriculum_speed_train import (SpeedCurriculumEnv, StageLogger, evaluate,
                                    recentre_speed_feature, set_seed)
from expand_obs_train import OLD_DIM, NEW_DIM, expand_policy_input, extend_norm
from reward_v3 import REWARDS

LEGACY = dict(REWARDS["legacy"])


def build_env(speed, reward, max_steps):
    return SpeedCurriculumEnv(target_speed=speed, reward=reward, corner_ttc_obs=True,
                              max_steps=max_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final_delivery/budget1200/model.zip")
    ap.add_argument("--norm", default="models/final_delivery/budget1200/vec_normalize.pkl")
    ap.add_argument("--level-speed", type=float, default=1.5)
    ap.add_argument("--target-speed", type=float, default=5.0)
    ap.add_argument("--reward", default="legacy", choices=sorted(REWARDS))
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=1_200_000)
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-seed0", type=int, default=132_000)
    ap.add_argument("--val-episodes", type=int, default=120)
    ap.add_argument("--val-every", type=int, default=200_000)
    ap.add_argument("--out", default="models/corner_ttc_obs")
    args = ap.parse_args()

    reward = dict(REWARDS[args.reward])
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---- identity check: widening must not change the policy at step 0 ----------------
    ref = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    rng = np.random.RandomState(0)
    probe33 = rng.randn(8, OLD_DIM).astype(np.float32)
    probe37 = np.concatenate([probe33, rng.randn(8, NEW_DIM - OLD_DIM).astype(np.float32)], axis=1)
    ref_a = np.stack([ref.predict(p, deterministic=True)[0] for p in probe33])
    ref_v = np.stack([ref.policy.predict_values(torch.as_tensor(p[None])).detach().numpy().ravel()
                      for p in probe33])

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    n_envs = int(model.n_envs)

    env = DummyVecEnv([lambda: build_env(args.target_speed, reward, args.max_steps)
                       for _ in range(n_envs)])
    with open(args.norm, "rb") as f:
        saved = pickle.load(f)
    venv = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=float(saved.clip_obs),
                        gamma=float(saved.gamma))
    venv.obs_rms = saved.obs_rms
    venv.ret_rms = saved.ret_rms
    extend_norm(venv)
    venv.training = True
    venv.norm_reward = True
    keep = (args.level_speed - venv.obs_rms.mean[30]) / np.sqrt(venv.obs_rms.var[30] + 1e-8)
    recentre_speed_feature(venv, args.target_speed, keep)

    model = expand_policy_input(model)
    model.set_env(venv)
    model.rollout_buffer = RolloutBuffer(model.n_steps, model.observation_space,
                                         model.action_space, device=model.device,
                                         gamma=model.gamma, gae_lambda=model.gae_lambda,
                                         n_envs=model.n_envs)
    new_a = np.stack([model.predict(p, deterministic=True)[0] for p in probe37])
    new_v = np.stack([model.policy.predict_values(torch.as_tensor(p[None])).detach().numpy().ravel()
                      for p in probe37])
    d_act = float(np.max(np.abs(new_a - ref_a)))
    d_val = float(np.max(np.abs(new_v - ref_v)))
    print(f"n_envs={n_envs} | widened {OLD_DIM}->{NEW_DIM} | identity max|dAction|={d_act:.2e} "
          f"max|dValue|={d_val:.2e}", flush=True)
    assert d_act < 1e-6 and d_val < 1e-5, "widening changed the policy -- aborting"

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

    kw = dict(corner_ttc_obs=True, max_steps=args.max_steps)
    ev = evaluate(model, venv.obs_rms, args.target_speed, reward, n_episodes=args.val_episodes,
                  seed0=args.val_seed0, **kw)
    print(f"start: SR {ev['success_rate']*100:5.1f}% coll {ev['collision_rate']*100:4.1f}% "
          f"to {ev['timeout_rate']*100:4.1f}% t {ev['mean_capture_time']:.2f}s", flush=True)
    best = dict(ev, steps=0)
    model.save(f"{args.out}/model")
    venv.save(f"{args.out}/vec_normalize.pkl")

    history = [{"steps": 0, **{k: v for k, v in ev.items() if k != "rows"}}]
    done = 0
    t0 = time.time()
    while done < args.steps:
        model.learn(total_timesteps=args.chunk, reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)
        done += args.chunk
        model.save(f"{args.out}/model_{done // 1000:04d}k")
        venv.save(f"{args.out}/vec_{done // 1000:04d}k.pkl")
        if done % args.val_every == 0 or done >= args.steps:
            ev = evaluate(model, venv.obs_rms, args.target_speed, reward,
                          n_episodes=args.val_episodes, seed0=args.val_seed0, **kw)
            print(f"[{done:>9,}] val SR {ev['success_rate']*100:5.1f}% | t {ev['mean_capture_time']:.2f}s "
                  f"| coll {ev['collision_rate']*100:4.1f}% | to {ev['timeout_rate']*100:4.1f}% "
                  f"| {round(time.time()-t0)}s", flush=True)
            history.append({"steps": done, **{k: v for k, v in ev.items() if k != "rows"}})
            if ev["success_rate"] > best["success_rate"]:
                best = dict(ev, steps=done)
                model.save(f"{args.out}/model")
                venv.save(f"{args.out}/vec_normalize.pkl")
                print(f"  new best -> saved (SR {ev['success_rate']*100:.1f}%)", flush=True)

    payload = {"init_model": args.model, "reward": args.reward, "reward_weights": reward,
               "obs": "33 + 4 corner-TTC", "target_speed": args.target_speed,
               "max_steps": args.max_steps, "best": best, "history": history,
               "val_seed0": args.val_seed0, "val_episodes": args.val_episodes,
               "trained_steps": done, "lr": args.lr, "seed": args.seed, "n_envs": n_envs,
               "identity_dAction": d_act, "identity_dValue": d_val,
               "elapsed_s": round(time.time() - t0, 1)}
    with open(f"results/corner_ttc_obs_{args.target_speed:.2f}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"done in {round((time.time()-t0)/60,1)} min | best val SR {best['success_rate']*100:.1f}% "
          f"@ {best['steps']:,} -> {args.out}")


if __name__ == "__main__":
    main()
