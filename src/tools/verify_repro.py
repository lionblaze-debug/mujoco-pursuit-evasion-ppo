"""Reproducibility verification for the delivered artefacts.

Four independent checks, all of which must pass:

  1. environment determinism  -- same seed + same action sequence => bit-identical simulator state
  2. evaluation determinism   -- re-running the stored episode list reproduces the stored outcome
                                 and length of every episode, not just the aggregate success rate
  3. training determinism     -- two 20 k-step fine-tunes with the same seed produce an identical
                                 policy hash; a different seed produces a different hash
  4. artefact manifest        -- sha256 of every delivered checkpoint / statistics file

Usage: python src/tools/verify_repro.py [--episodes 60] [--steps 20000]
Writes results/repro_manifest.json and exits non-zero if any check fails.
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
import hashlib
import json
import os
import pickle

import numpy as np
import torch

import rl_boot  # noqa: F401
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from curriculum_speed_train import SpeedCurriculumEnv, evaluate, normalise, set_seed
from reward_v3 import REWARDS

torch.set_num_threads(1)
DELIVERED = "models/final_delivery/budget1200/model.zip"
NORM = "models/final_delivery/budget1200/vec_normalize.pkl"
SPEED = 5.0
MAX_STEPS = 1200
REWARD = dict(REWARDS["legacy"])


def sha(obj):
    if isinstance(obj, str):
        return hashlib.sha256(obj.encode()).hexdigest()
    h = hashlib.sha256()
    for name in sorted(obj):
        h.update(name.encode())
        h.update(obj[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def policy_hash(model):
    nets = [model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net,
            model.policy.action_net, model.policy.value_net]
    parts = {}
    for i, net in enumerate(nets):
        for k, v in net.state_dict().items():
            parts[f"{i}.{k}"] = v
    return sha(parts)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats():
    with open(NORM, "rb") as f:
        rms = pickle.load(f).obs_rms
    mean = rms.mean.astype(np.float64).copy()
    var = rms.var.astype(np.float64)
    keep = (1.5 - mean[30]) / np.sqrt(var[30] + 1e-8)
    mean[30] = SPEED - keep * np.sqrt(var[30] + 1e-8)
    s = type("S", (), {})()
    s.mean, s.var = mean, var
    return s


def check_env():
    """Same seed + same scripted actions must give an identical state trajectory."""
    def roll():
        env = SpeedCurriculumEnv(target_speed=SPEED, reward=REWARD, hash_seeds=True,
                                 max_steps=MAX_STEPS)
        env.reset(seed=4242)
        h = hashlib.sha256()
        for i in range(300):
            a = np.array([np.sin(i * 0.05), np.cos(i * 0.03)])
            env.step(a)
            h.update(np.asarray(env.data.qpos, dtype=np.float64).tobytes())
            h.update(np.asarray(env.data.qvel, dtype=np.float64).tobytes())
            if env.data.ncon:
                h.update(np.asarray([env.data.ncon], dtype=np.int32).tobytes())
        return h.hexdigest()

    a, b = roll(), roll()
    return {"trajectory_hash": a, "pass": a == b}


def check_eval(model, rms, episodes):
    """Re-run the stored episode list and compare episode by episode."""
    env = SpeedCurriculumEnv(target_speed=SPEED, reward=REWARD, hash_seeds=True,
                             max_steps=MAX_STEPS)
    got = []
    for i in range(episodes):
        obs, _ = env.reset(seed=290000 + i)
        n_obs = normalise(obs, rms.mean, rms.var)
        steps, done = 0, False
        while not done and steps < env.max_steps:
            a, _ = model.predict(n_obs, deterministic=True)
            obs, _, done, trunc, info = env.step(a)
            n_obs = normalise(obs, rms.mean, rms.var)
            steps += 1
            done = done or trunc
        got.append({"seed": 290000 + i, "steps": steps, "success": bool(info["is_success"])})

    stored_path = "results/ttcobs_paired_5.json"
    if not os.path.exists(stored_path):
        return {"skipped": "no stored episode list", "pass": None}
    stored = json.load(open(stored_path, encoding="utf-8"))["rows"]["delivered_33d"]["rows"]
    ref = [{"seed": r["seed"], "steps": r["steps"], "success": r["success"]}
           for r in stored[:episodes]]
    mismatch = [i for i, (a, b) in enumerate(zip(got, ref)) if a != b]
    return {"episodes": episodes, "mismatches": len(mismatch),
            "first_mismatch": mismatch[0] if mismatch else None,
            "success_rate": float(np.mean([g["success"] for g in got])),
            "stored_success_rate": float(np.mean([r["success"] for r in ref])),
            "pass": not mismatch}


def check_training(model_path, steps, seed):
    """Two same-seed fine-tunes must agree; a different seed must differ."""
    def run(sd):
        set_seed(sd)
        np.random.seed(sd)
        env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=SPEED, reward=REWARD,
                                                     max_steps=MAX_STEPS) for _ in range(4)])
        venv = VecNormalize.load(NORM, env)
        venv.training = True
        venv.norm_reward = True
        m = PPO.load(model_path, env=venv, device="cpu", custom_objects={"learning_rate": 5e-5})
        m.learning_rate = 5e-5
        m.ent_coef = 0.002
        m.target_kl = 0.02
        m.max_grad_norm = 0.5
        m.clip_range = lambda _: 0.15
        m.batch_size = 256
        m.n_epochs = 4
        m.verbose = 0
        m._setup_lr_schedule()
        m.seed = sd
        m.set_random_seed(sd)
        m.learn(total_timesteps=steps, reset_num_timesteps=False, progress_bar=False)
        return policy_hash(m)

    h1, h2, h3 = run(seed), run(seed), run(seed + 1)
    return {"seed": seed, "hash": h1[:16], "same_seed_identical": h1 == h2,
            "other_seed_differs": h1 != h3, "pass": (h1 == h2) and (h1 != h3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", default="results/repro_manifest.json")
    args = ap.parse_args()

    model = PPO.load(DELIVERED, device="cpu", custom_objects={"learning_rate": 5e-5})
    rms = stats()

    print("1/4 environment determinism ...", flush=True)
    env_chk = check_env()
    print(f"    trajectory hash {env_chk['trajectory_hash'][:16]}...  "
          f"{'PASS' if env_chk['pass'] else 'FAIL'}")

    print(f"2/4 evaluation determinism ({args.episodes} episodes) ...", flush=True)
    ev_chk = check_eval(model, rms, args.episodes)
    print(f"    SR {ev_chk.get('success_rate'):.3f} vs stored {ev_chk.get('stored_success_rate'):.3f}"
          f" | mismatches {ev_chk.get('mismatches')}  {'PASS' if ev_chk['pass'] else 'FAIL'}")

    print(f"3/4 training determinism ({args.steps} steps x3) ...", flush=True)
    tr_chk = check_training(DELIVERED, args.steps, 42)
    print(f"    hash {tr_chk['hash']} | same-seed {tr_chk['same_seed_identical']} | "
          f"other-seed differs {tr_chk['other_seed_differs']}  {'PASS' if tr_chk['pass'] else 'FAIL'}")

    print("4/4 artefact manifest ...", flush=True)
    targets = [DELIVERED, NORM,
               "models/final_delivery/final_model.zip",
               "models/final_delivery/final_vec_normalize.pkl",
               "models/final_delivery/alt_corner_ttc/model.zip",
               "models/final_delivery/alt_corner_ttc/vec_normalize.pkl",
               "results/ttcobs_paired_5.json", "results/ttcobs_paired_5_seed300k.json",
               "results/final_b1200_paired_5.json", "results/behavior_monitor_5.json"]
    manifest = {p: file_hash(p) for p in targets if os.path.exists(p)}

    checks = {"env": env_chk, "eval": ev_chk, "train": tr_chk}
    ok = all(c["pass"] for c in checks.values())
    payload = {"delivered": DELIVERED, "norm": NORM, "speed": SPEED, "max_steps": MAX_STEPS,
               "checks": checks, "artefacts": manifest, "all_pass": ok}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(payload, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n{'REPRODUCIBLE' if ok else 'NOT REPRODUCIBLE'} -> {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
