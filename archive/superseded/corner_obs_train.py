"""Full restart with the FIXED observation: 33 -> 37 dims, the 4 extra numbers are the
clearance of the car's own footprint corners (front-left, front-right, rear-left, rear-right).

Why a restart: the corner is invisible in the original 16-ray centre lidar, which is exactly
why 91% of collisions happen while turning. Adding perception is the only way the policy can
avoid it; that changes the input layer, so the network must be trained from scratch.

Pipeline: the original 12-stage difficulty ladder (target speed 0 -> 1.5 m/s, obstacles
0 -> 16) followed by the speed ramp 1.5 -> 5.0 m/s, identical reward (original + corner
terms), identical architecture (64x64 MLP) -> the only difference vs the baseline is what the
policy can SEE and the corner reward.

Budget: ~2.6 M steps (~50 min on this CPU).

Reproducible: --seed 42, single torch thread, deterministic algorithms, DummyVecEnv.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

import rl_boot  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from curriculum_speed_train import SpeedCurriculumEnv, StageLogger, evaluate, set_seed

# original reward (pursuit_curriculum.step) + corner terms
REWARD = {
    "progress": 40.0, "align": 5.0, "speed": 2.5, "speed_gate": 0.80, "intercept": 0.0,
    "warning": 30.0, "warning_zone": 0.12, "stall": 2.0, "step": 0.30, "turn": 1.00,
    "channel": 1.0, "success": 3000.0, "success_time": 2.0, "collision": 700.0,
    "early_collision": 500.0, "corner": 30.0, "corner_turn": 25.0, "corner_warn": 0.45,
}

STAGES = [
    dict(name="S01_static_shrinking4.0", speed=0.0, obs=0, sd=4.0, steps=60_000, lr=3e-4, ent=0.010),
    dict(name="S02_static_shrinking3.0", speed=0.0, obs=0, sd=3.0, steps=60_000, lr=3e-4, ent=0.010),
    dict(name="S03_static_shrinking2.0", speed=0.0, obs=0, sd=2.0, steps=60_000, lr=3e-4, ent=0.010),
    dict(name="S04_slow0.3", speed=0.3, obs=0, sd=2.0, steps=80_000, lr=3e-4, ent=0.010),
    dict(name="S05_slow0.6", speed=0.6, obs=0, sd=1.5, steps=100_000, lr=3e-4, ent=0.010),
    dict(name="S06_1.0_obs4", speed=1.0, obs=4, sd=1.5, steps=150_000, lr=3e-4, ent=0.010),
    dict(name="S07_1.5_obs8", speed=1.5, obs=8, sd=1.0, steps=250_000, lr=2.5e-4, ent=0.006),
    dict(name="S08_1.5_obs12", speed=1.5, obs=12, sd=1.0, steps=300_000, lr=2.5e-4, ent=0.006),
    dict(name="S09_1.5_obs16", speed=1.5, obs=16, sd=1.0, steps=400_000, lr=2e-4, ent=0.006),
    dict(name="S10_speed2.0", speed=2.0, obs=16, sd=1.0, steps=200_000, lr=2e-4, ent=0.005),
    dict(name="S11_speed2.5", speed=2.5, obs=16, sd=1.0, steps=200_000, lr=2e-4, ent=0.005),
    dict(name="S12_speed3.0", speed=3.0, obs=16, sd=1.0, steps=220_000, lr=1.5e-4, ent=0.004),
    dict(name="S13_speed3.8", speed=3.8, obs=16, sd=1.0, steps=240_000, lr=1.5e-4, ent=0.004),
    dict(name="S14_speed5.0", speed=5.0, obs=16, sd=1.0, steps=320_000, lr=1.5e-4, ent=0.004),
]


def make_env(st):
    return SpeedCurriculumEnv(target_speed=st["speed"], reward=REWARD, corner_obs=True,
                              success_distance=st["sd"], num_obstacles=st["obs"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--out", default="models/corner_obs")
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--resume", action="store_true", help="continue from the last saved stage")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    vec = DummyVecEnv([lambda: make_env(STAGES[0]) for _ in range(args.n_envs)])
    venv = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", venv, verbose=0, n_steps=1024, batch_size=256, n_epochs=6,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=STAGES[0]["ent"],
                learning_rate=STAGES[0]["lr"], vf_coef=0.5, max_grad_norm=0.5,
                target_kl=0.03, policy_kwargs=dict(net_arch=[64, 64]), seed=args.seed,
                device="cpu")
    model.set_random_seed(args.seed)

    record = {
        "config": {
            "seed": args.seed, "n_envs": args.n_envs, "obs_dim": 37,
            "obs_note": "indices 33..36 = footprint corner clearance /2 clipped to [0,1]",
            "reward": REWARD, "stages": STAGES, "net_arch": [64, 64],
            "n_steps": 1024, "batch_size": 256, "n_epochs": 6,
            "versions": {"torch": torch.__version__,
                         "sb3": __import__("stable_baselines3").__version__},
        },
        "stages": [],
    }

    t0 = time.time()
    for i, st in enumerate(STAGES):
        print("\n" + "=" * 84)
        print(f">>> [{i + 1}/{len(STAGES)}] {st['name']}  blue={st['speed']} m/s  obstacles={st['obs']}  "
              f"success_r={st['sd']}  steps={st['steps']:,}  lr={st['lr']}")
        print("=" * 84, flush=True)

        if i > 0:
            new_vec = DummyVecEnv([lambda: make_env(st) for _ in range(args.n_envs)])
            new_norm = VecNormalize(new_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)
            new_norm.obs_rms = copy.deepcopy(venv.obs_rms)
            new_norm.ret_rms = copy.deepcopy(venv.ret_rms)
            venv.close()
            venv, vec = new_norm, new_vec
            model.set_env(venv)
            model._last_obs = None
            model._last_episode_starts = None

        model.learning_rate = st["lr"]
        model._setup_lr_schedule()
        model.ent_coef = st["ent"]
        model.learn(total_timesteps=st["steps"], reset_num_timesteps=False,
                    callback=StageLogger(), progress_bar=False)

        model.save(f"{args.out}/{st['name']}")
        venv.save(f"{args.out}/{st['name']}_vec_normalize.pkl")

        ev = evaluate(model, venv.obs_rms, st["speed"], REWARD, n_episodes=args.eval_episodes,
                      seed0=60000, hash_seeds=True, corner_obs=True)
        print(f"  stage eval: SR {ev['success_rate']*100:5.1f}% | t {ev['mean_capture_time']:.2f}s | "
              f"coll {ev['collision_rate']*100:4.1f}% | to {ev['timeout_rate']*100:4.1f}% | "
              f"{round(time.time() - t0) / 60:.1f} min elapsed", flush=True)
        record["stages"].append({"name": st["name"], "speed": st["speed"], "obstacles": st["obs"],
                                 "success_distance": st["sd"], "steps": st["steps"],
                                 "eval": ev, "elapsed_s": round(time.time() - t0, 1)})
        with open("results/corner_obs_curriculum.json", "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    total = sum(s["steps"] for s in STAGES)
    print(f"\ndone: {total:,} steps in {round((time.time() - t0) / 60, 1)} min")
    print("final model:", f"{args.out}/{STAGES[-1]['name']}.zip")


if __name__ == "__main__":
    main()
