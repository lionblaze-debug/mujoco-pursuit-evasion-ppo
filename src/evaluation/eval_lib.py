"""Shared evaluation helpers: deterministic environment seeding + manual VecNormalize application.

Why manual normalization: loading VecNormalize adds vectorization nondeterminism and makes
per-episode seeding awkward. We apply exactly the same transform
    clip((obs - mean) / sqrt(var + 1e-8), -clip_obs, clip_obs)
that stable-baselines3 uses, so predictions are bit-identical to the original pipeline.
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import json
import os
import pickle
import random

import numpy as np
import torch

from pursuit_curriculum import IntegratedPursuitEnv


def set_global_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)  # MLP forward is deterministic on CPU already


class SeedableEnv(IntegratedPursuitEnv):
    """IntegratedPursuitEnv whose whole episode (scene + initial poses) is a pure function of a seed."""

    def reset(self, seed=None, options=None):
        if seed is not None:
            # The parent env draws scene layout AND start poses from the global np.random stream,
            # so seeding it before reset makes the episode fully reproducible.
            np.random.seed(int(seed))
        return super().reset(seed=seed)


class ObsNormalizer:
    def __init__(self, norm_path=None, clip_obs=10.0, mean=None, var=None):
        if norm_path is not None and os.path.exists(norm_path):
            with open(norm_path, "rb") as f:
                vec = pickle.load(f)
            self.mean = np.asarray(vec.obs_rms.mean, dtype=np.float64)
            self.var = np.asarray(vec.obs_rms.var, dtype=np.float64)
            self.clip_obs = float(getattr(vec, "clip_obs", 10.0))
        else:
            self.mean = np.asarray(mean if mean is not None else np.zeros(33), dtype=np.float64)
            self.var = np.asarray(var if var is not None else np.ones(33), dtype=np.float64)
            self.clip_obs = float(clip_obs)

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float64)
        return np.clip((obs - self.mean) / np.sqrt(self.var + 1e-8), -self.clip_obs, self.clip_obs).astype(np.float32)


def run_episode(model, env, normalizer, seed, max_steps=800, deterministic=True):
    obs, _ = env.reset(seed=seed)
    norm_obs = normalizer(obs)
    steps = 0
    done = False
    red_speeds = []
    info = {"is_success": False}
    dists = [float(np.linalg.norm(env.data.qpos[3:5] - env.data.qpos[0:2]))]
    while not done and steps < max_steps:
        action, _ = model.predict(norm_obs, deterministic=deterministic)
        obs, _, done, truncated, info = env.step(action)
        norm_obs = normalizer(obs)
        steps += 1
        red_speeds.append(float(np.linalg.norm(env.data.qvel[0:2])))
        dists.append(info["distance"])
        done = done or truncated
    return {
        "success": bool(info.get("is_success", False)),
        "steps": steps,
        "red_speed_mean": float(np.mean(red_speeds)) if red_speeds else 0.0,
        "red_speed_max": float(np.max(red_speeds)) if red_speeds else 0.0,
        "dist_init": float(dists[0]),
        "dist_final": float(dists[-1]),
    }


def evaluate(model, normalizer, n_episodes=200, seed0=0, max_steps=800, stage=12):
    env = SeedableEnv(stage=stage)
    rows = [run_episode(model, env, normalizer, seed0 + i, max_steps=max_steps) for i in range(n_episodes)]
    succ = [r for r in rows if r["success"]]
    return {
        "episodes": n_episodes,
        "success_rate": len(succ) / n_episodes,
        "success_rate_pct": 100.0 * len(succ) / n_episodes,
        "mean_time_success": float(np.mean([r["steps"] for r in succ]) * 0.01) if succ else 0.0,
        "collision_rate_pct": 100.0 * sum(1 for r in rows if not r["success"] and r["steps"] < max_steps) / n_episodes,
        "timeout_rate_pct": 100.0 * sum(1 for r in rows if r["steps"] >= max_steps) / n_episodes,
        "red_speed_mean": float(np.mean([r["red_speed_mean"] for r in rows])),
        "red_speed_mean_success": float(np.mean([r["red_speed_mean"] for r in succ])) if succ else 0.0,
        "red_speed_max": float(np.max([r["red_speed_max"] for r in rows])),
        "rows": rows,
    }


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
