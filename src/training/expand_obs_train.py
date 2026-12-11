"""Warm-start fine-tuning with the widened observation (33 -> 37 dims).

Instead of retraining the 12-stage curriculum from scratch (which needs ~15 M steps at the
original budgets and looked hopeless under a compressed budget), we widen the first layer of
the two MLPs and copy the existing 33 columns, leaving the 4 new columns at exactly zero:

    W_new[:, 0:33] = W_old          W_new[:, 33:37] = 0

So at step 0 the policy is *bit-identical* to the delivered model (verified below), and the
corner features only start to matter as gradient descent assigns them weights. That isolates
one variable: "can the policy use corner perception?".

Two phases: fine-tune at 1.5 m/s (the speed the base model knows), then at 5.0 m/s.

Usage:
    python expand_obs_train.py --out models/corner_obs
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

REWARD = {
    "progress": 40.0, "align": 5.0, "speed": 2.5, "speed_gate": 0.80, "intercept": 0.0,
    "warning": 30.0, "warning_zone": 0.12, "stall": 2.0, "step": 0.30, "turn": 1.00,
    "channel": 1.0, "success": 3000.0, "success_time": 2.0, "collision": 700.0,
    "early_collision": 500.0, "corner": 30.0, "corner_turn": 25.0, "corner_warn": 0.45,
}
OLD_DIM, NEW_DIM = 33, 37


def expand_policy_input(model):
    """Widen the first Linear of policy_net / value_net, copy old columns, zero the new ones."""
    for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
        old = net[0]
        assert isinstance(old, torch.nn.Linear) and old.in_features == OLD_DIM, old
        new = torch.nn.Linear(NEW_DIM, old.out_features)
        with torch.no_grad():
            new.weight[:, :OLD_DIM] = old.weight.detach()
            new.weight[:, OLD_DIM:] = 0.0
            new.bias.copy_(old.bias.detach())
        net[0] = new
    box = spaces.Box(low=-np.inf, high=np.inf, shape=(NEW_DIM,), dtype=np.float32)
    model.observation_space = box
    model.policy.observation_space = box
    # CRITICAL: the optimizer still holds references to the *old* Linear parameters, so the
    # replaced layers would silently stay frozen (the new columns forever 0.0). Rebuild it.
    opt_cls = model.policy.optimizer_class
    opt_kwargs = dict(model.policy.optimizer_kwargs)
    model.policy.optimizer = opt_cls(model.policy.parameters(), **opt_kwargs)
    return model


def extend_norm(venv):
    """Neutral statistics for the 4 new features (mean 0, var 1 -> raw value passes through)."""
    venv.obs_rms.mean = np.concatenate([venv.obs_rms.mean, np.zeros(NEW_DIM - OLD_DIM)])
    venv.obs_rms.var = np.concatenate([venv.obs_rms.var, np.ones(NEW_DIM - OLD_DIM)])


def build_env(speed):
    return SpeedCurriculumEnv(target_speed=speed, reward=REWARD, corner_obs=True)


def phase(model, venv, speed, steps, chunk, lr, ent, val_seed0, out_dir, episodes=150):
    model.set_env(venv)
    model._last_obs = None
    model._last_episode_starts = None
    model.learning_rate = lr
    model._setup_lr_schedule()
    model.ent_coef = ent

    start = evaluate(model, venv.obs_rms, speed, REWARD, n_episodes=episodes,
                     seed0=val_seed0, corner_obs=True)
    print(f"  start @ {speed:.2f} m/s: SR {start['success_rate']*100:5.1f}% "
          f"coll {start['collision_rate']*100:4.1f}% to {start['timeout_rate']*100:4.1f}%", flush=True)
    best = dict(start, steps=0)
    model.save(f"{out_dir}/speed_{speed:.2f}")
    venv.save(f"{out_dir}/speed_{speed:.2f}_vec_normalize.pkl")

    done, history = 0, []
    while done < steps:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)
        done += chunk
        ev = evaluate(model, venv.obs_rms, speed, REWARD, n_episodes=episodes,
                      seed0=val_seed0, corner_obs=True)
        print(f"  [{done:>7,}] val SR {ev['success_rate']*100:5.1f}% | t {ev['mean_capture_time']:.2f}s "
              f"| coll {ev['collision_rate']*100:4.1f}% | to {ev['timeout_rate']*100:4.1f}%", flush=True)
        history.append({"steps": done, **ev})
        if ev["success_rate"] > best["success_rate"]:
            best = dict(ev, steps=done)
            model.save(f"{out_dir}/speed_{speed:.2f}")
            venv.save(f"{out_dir}/speed_{speed:.2f}_vec_normalize.pkl")
            print(f"    new best -> saved (SR {ev['success_rate']*100:.1f}%)", flush=True)
    return model, venv, best, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final_delivery/final_model.zip")
    ap.add_argument("--norm", default="models/final_delivery/final_vec_normalize.pkl")
    ap.add_argument("--out", default="models/corner_obs")
    ap.add_argument("--steps-1p5", type=int, default=240_000)
    ap.add_argument("--steps-5p0", type=int, default=320_000)
    ap.add_argument("--chunk", type=int, default=80_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---- identity check: widening must not change the policy at step 0 ----------------
    ref = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    probe33 = np.random.RandomState(0).randn(8, OLD_DIM).astype(np.float32)
    probe37 = np.concatenate([probe33, np.random.RandomState(1).randn(8, NEW_DIM - OLD_DIM).astype(np.float32)],
                             axis=1)
    ref_actions = np.stack([ref.predict(p, deterministic=True)[0] for p in probe33])
    ref_values = np.stack([ref.policy.predict_values(torch.as_tensor(p[None])).detach().numpy().ravel()
                           for p in probe33])

    # the checkpoint was trained with a fixed number of envs and set_env() requires a match
    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    args.n_envs = int(model.n_envs)
    print(f"checkpoint n_envs = {args.n_envs}", flush=True)

    env = DummyVecEnv([lambda: build_env(1.5) for _ in range(args.n_envs)])
    # VecNormalize.load() asserts identical obs shapes, and the saved stats are 33-dim, so we
    # rebuild the wrapper around the 37-dim env and copy its statistics by hand.
    with open(args.norm, "rb") as f:
        saved = pickle.load(f)
    venv = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=float(saved.clip_obs),
                        gamma=float(saved.gamma))
    venv.obs_rms = saved.obs_rms
    venv.ret_rms = saved.ret_rms
    extend_norm(venv)
    venv.training = True
    venv.norm_reward = True

    # the checkpoint still says 33-dims, so widen it first and bind the env afterwards
    model = expand_policy_input(model)
    model.set_env(venv)
    # the rollout buffer was shaped for 33 features -> rebuild it (do NOT call _setup_model(),
    # that would re-initialise the weights)
    model.rollout_buffer = RolloutBuffer(
        model.n_steps, model.observation_space, model.action_space, device=model.device,
        gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs)
    new_actions = np.stack([model.predict(p, deterministic=True)[0] for p in probe37])
    new_values = np.stack([model.policy.predict_values(torch.as_tensor(p[None])).detach().numpy().ravel()
                           for p in probe37])
    d_act = float(np.max(np.abs(new_actions - ref_actions)))
    d_val = float(np.max(np.abs(new_values - ref_values)))
    print(f"widened first layer {OLD_DIM}->{NEW_DIM}; identity check: max|dAction|={d_act:.2e} "
          f"max|dValue|={d_val:.2e}", flush=True)
    assert d_act < 1e-6 and d_val < 1e-5, "widening changed the policy -- aborting"

    model.batch_size = 256
    model.n_epochs = 4
    model.target_kl = 0.02
    model.max_grad_norm = 0.5
    model.clip_range = lambda _: 0.15
    model.verbose = 0
    model.seed = args.seed
    model.set_random_seed(args.seed)

    record = {"init_model": args.model, "obs_dim": NEW_DIM, "reward": REWARD, "seed": args.seed,
              "n_envs": args.n_envs, "identity_dAction": d_act, "identity_dValue": d_val}
    t0 = time.time()

    print("\n" + "=" * 80)
    print(f">>> phase 1: blue 1.50 m/s, {args.steps_1p5:,} steps")
    print("=" * 80, flush=True)
    model, venv, best, history = phase(model, venv, 1.5, args.steps_1p5, args.chunk, 6e-5, 0.003,
                                       130_000, args.out)
    record["speed_1.50"] = {"best": best, "history": history, "seconds": round(time.time() - t0, 1)}
    with open("results/corner_obs_finetune.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print(f">>> phase 2: blue 5.00 m/s, {args.steps_5p0:,} steps")
    print("=" * 80, flush=True)
    keep = (1.5 - venv.obs_rms.mean[30]) / np.sqrt(venv.obs_rms.var[30] + 1e-8)
    venv.close()
    new_env = DummyVecEnv([lambda: build_env(5.0) for _ in range(args.n_envs)])
    venv2 = VecNormalize.load(f"{args.out}/speed_1.50_vec_normalize.pkl", new_env)
    venv2.training = True
    venv2.norm_reward = True
    recentre_speed_feature(venv2, 5.0, keep)
    model, venv2, best, history = phase(model, venv2, 5.0, args.steps_5p0, args.chunk, 5e-5, 0.002,
                                        131_000, args.out)
    record["speed_5.00"] = {"best": best, "history": history, "seconds": round(time.time() - t0, 1)}
    with open("results/corner_obs_finetune.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print(f"\ntotal {round((time.time() - t0) / 60, 1)} min")
    print("final:", f"{args.out}/speed_5.00.zip")


if __name__ == "__main__":
    main()
