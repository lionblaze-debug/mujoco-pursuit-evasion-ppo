"""Curriculum fine-tuning: keep the pursuit success rate high while the BLUE (evader) car is
progressively accelerated up to the RED (pursuer) car's speed.

Design constraints honoured:
  * the red car is controlled ONLY by the PPO policy  (no scripted controller, no action
    override, no teacher policy, no rule-based takeover anywhere in the control loop);
  * the blue car keeps its original scripted escape behaviour -- that is the *environment*
    (the task), not a teacher. Its speed is the curriculum variable;
  * reward shape and hyper-parameters are allowed to change (both are modified here);
  * everything is seeded, so a run is reproducible bit-for-bit on the same machine.

Curriculum: speed gate v -> v' only when the rolling evaluation success rate is high enough.
Each speed level keeps its own checkpoint, so the process never trades away success rate.

Usage:
    python curriculum_speed_train.py --init safe            # uses models/best_stage_12_safe
    python curriculum_speed_train.py --init safe --max-speed 3.8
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
import random
import time

import gymnasium as gym
import numpy as np
import torch

import rl_boot  # noqa: F401  (must precede stable_baselines3)
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import mujoco
from pursuit_curriculum import IntegratedPursuitEnv

# ---------------------------------------------------------------- reward definition
# v2 = original shaping (so the pre-trained policy transfers) + two additions that matter
# when the evader moves as fast as the pursuer:
#   * speed bonus is stronger and applies from a looser alignment gate
#   * a lead-pursuit (intercept) shaping term rewards heading toward where the blue car
#     WILL be, not where it is now -- pure pursuit cannot close a gap on an equally fast
#     evader, interception can.
REWARD = {
    "progress": 45.0,        # per metre of closing distance (was 40)
    "align": 5.0,            # heading-vs-bearing bonus (was 5)
    "speed": 3.0,            # bonus for using speed while aligned (was 2.5, gate 0.8)
    "speed_gate": 0.70,
    "intercept": 1.2,        # NEW: lead-pursuit shaping weight
    "warning": 30.0,         # obstacle proximity penalty weight (was 30)
    "warning_zone": 0.12,
    "stall": 2.0,
    "step": 0.45,            # constant per-step cost (was 0.3)
    "turn": 0.80,            # steering cost (was 1.0)
    "channel": 1.0,
    "success": 2500.0,       # was 3000
    "success_time": 2.5,     # per remaining step (was 2.0)
    "collision": 700.0,
    "early_collision": 500.0,
    # corner awareness (0 = disabled, keeps the earlier runs reproducible):
    # the failures of the original policy are dominated by clipping obstacle CORNERS while
    # turning, which the centre-ray lidar cannot see. These terms look at the car's own four
    # corners instead, and punish turning while close.
    "corner": 0.0,
    "corner_turn": 0.0,
    "corner_warn": 0.45,
}

BASE_MODELS = {
    "safe": ("models/best_stage_12_safe/best_model7.zip", "models/best_stage_12_safe/best_vec_normalize7.pkl"),
    "corner": ("models/best_stage_12_corner/best_model4.zip", "models/best_stage_12_corner/best_vec_normalize4.pkl"),
}


def resolve_init(name):
    """'auto' picks the winner of results/model_comparison.json, i.e. the saved model with the
    highest success rate under the common seeded protocol."""
    if name != "auto":
        return BASE_MODELS[name]
    with open("results/model_comparison.json", encoding="utf-8") as f:
        data = json.load(f)
    top = data["results"][0]
    print(f"auto-init: {top['name']} ({top['desc']}) SR={top['success_rate_pct']:.1f}%")
    return top["model_path"], top["norm_path"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-6)


class SpeedCurriculumEnv(IntegratedPursuitEnv):
    """Stage-12 arena with a configurable blue-car speed and the v2 reward."""

    def __init__(self, target_speed=1.5, reward=None, stage=12, hash_seeds=False,
                 corner_obs=False, success_distance=None, num_obstacles=None,
                 max_steps=None, time_norm_steps=None, corner_ttc_obs=False):
        self._target_speed = float(target_speed)
        self.hash_seeds = hash_seeds
        self.corner_obs = corner_obs
        self.corner_ttc_obs = bool(corner_ttc_obs)
        self._success_distance_override = success_distance
        self._num_obstacles_override = num_obstacles
        self._max_steps_override = max_steps
        self._time_norm_steps = time_norm_steps
        # super().__init__() calls reset() which calls _get_obs(), so the denominator has to
        # exist before the parent constructor runs.
        self.time_norm_steps = int(time_norm_steps) if time_norm_steps else int(max_steps or 800)
        self.w = dict(REWARD if reward is None else reward)
        self._trace = None       # monitoring hook: list of per-step reward components
        super().__init__(stage=stage)
        if self._max_steps_override is not None:
            self.max_steps = int(self._max_steps_override)
        # obs[31] is steps/max_steps. Keeping a separate denominator lets us lengthen the
        # episode budget without shifting the policy's input distribution.
        self.time_norm_steps = int(self._time_norm_steps) if self._time_norm_steps else self.max_steps
        self.config = dict(self.config)          # never mutate STAGE_CONFIGS
        self.config["target_speed"] = self._target_speed
        if self._success_distance_override is not None:
            self.config["success_distance"] = float(self._success_distance_override)
        if self._num_obstacles_override is not None:
            self.config["num_obstacles"] = int(self._num_obstacles_override)
        if self.corner_obs:
            # 33 original features + 4 footprint-corner clearances
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(37,), dtype=np.float32)
        if self.corner_ttc_obs:
            # 33 original features + 4 predictive corner time-to-collision values
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(37,), dtype=np.float32)
        self.reset()                             # re-draw a scene consistent with the new speed

    # ------------------------------------------------------------------ physics
    def step(self, action):
        self.steps += 1
        self._clear_cache = None
        theta = self.data.qpos[2]

        target_omega = action[1] * 3.0
        self.data.qvel[2] = 0.5 * self.data.qvel[2] + 0.5 * target_omega

        speed_val = action[0] * 5.0
        self.data.qvel[0] = speed_val * np.cos(theta)
        self.data.qvel[1] = speed_val * np.sin(theta)

        # ---- blue car escape policy: unchanged from the original environment ----
        if self.config["target_speed"] > 0:
            tp, pp = self.data.qpos[3:5], self.data.qpos[0:2]
            flee_dir = (tp - pp) / (np.linalg.norm(tp - pp) + 1e-6)
            repulse_dir = np.zeros(2)
            for obs_i in self.obstacle_data:
                diff = tp - obs_i["pos"]
                dist_i = np.linalg.norm(diff)
                if dist_i < 2.0:
                    repulse_dir += (diff / (dist_i + 1e-6)) * (2.0 - dist_i) * 6.0
            if tp[0] > 8.0:
                repulse_dir[0] -= (tp[0] - 8.0) * 10.0
            elif tp[0] < -8.0:
                repulse_dir[0] += (-8.0 - tp[0]) * 10.0
            if tp[1] > 8.0:
                repulse_dir[1] -= (tp[1] - 8.0) * 10.0
            elif tp[1] < -8.0:
                repulse_dir[1] += (-8.0 - tp[1]) * 10.0
            final_dir = flee_dir + repulse_dir
            final_dir /= (np.linalg.norm(final_dir) + 1e-6)
            target_angle = np.arctan2(final_dir[1], final_dir[0])
            angle_diff = (target_angle - self.data.qpos[5] + np.pi) % (2 * np.pi) - np.pi
            self.data.qvel[3:5] = self.config["target_speed"] * final_dir
            self.data.qvel[5] = np.clip(angle_diff * 5.0, -4.0, 4.0)
        # -----------------------------------------------------------------------

        mujoco.mj_step(self.model, self.data)
        if self.corner_ttc_obs:
            self._update_corner_ttc()
        obs = self._get_obs()
        dist = np.linalg.norm(self.data.qpos[3:5] - self.data.qpos[0:2])
        success = dist <= self.config["success_distance"]
        collided = self._check_coll()

        reward = self._reward(obs, action, dist, success, collided)

        self.prev_distance = dist
        if dist < self.best_distance:
            self.best_distance = dist
        info = {
            "is_success": float(success),
            "distance": dist,
            "red_speed": float(np.linalg.norm(self.data.qvel[0:2])),
            "target_speed": self._target_speed,
            "collision": float(collided),
            "corner_clear": self.corner_clearance(),
        }
        return obs, float(reward), bool(success or collided), self.steps >= self.max_steps, info

    def corner_clearances(self):
        """Per-corner clearance (front-left, front-right, rear-left, rear-right), metres.

        Cached per step: obs, reward and info all need it, and it is the single most
        expensive extra computation of this env (~2x step cost when computed three times).
        """
        if getattr(self, "_clear_cache", None) is not None:
            return self._clear_cache
        th = float(self.data.qpos[2])
        c, s_ = np.cos(th), np.sin(th)
        corners = np.array([
            [c * 0.5 - s_ * 0.3, s_ * 0.5 + c * 0.3],
            [c * 0.5 + s_ * 0.3, s_ * 0.5 - c * 0.3],
            [-c * 0.5 + s_ * 0.3, -s_ * 0.5 - c * 0.3],
            [-c * 0.5 - s_ * 0.3, -s_ * 0.5 + c * 0.3],
        ]) + self.data.qpos[0:2]
        wall = self.WALL_INNER - np.max(np.abs(corners), axis=1)
        if not self.obstacle_data:
            out = np.minimum(wall, 5.0)
            self._clear_cache = out
            return out
        cx = np.array([o["pos"][0] for o in self.obstacle_data])
        cy = np.array([o["pos"][1] for o in self.obstacle_data])
        sz = np.array([o["size"] for o in self.obstacle_data])
        dx = np.abs(corners[:, 0][:, None] - cx[None, :]) - sz[None, :]
        dy = np.abs(corners[:, 1][:, None] - cy[None, :]) - sz[None, :]
        d = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        d = np.where((dx <= 0) & (dy <= 0), -np.minimum(-dx, -dy), d)
        out = np.minimum(d.min(axis=1), wall)
        self._clear_cache = out
        return out

    def _update_corner_ttc(self):
        """Per-corner time-to-collision: clearance / closing speed.

        The monitor showed the static clearance is useless as an input (its 4 columns only
        reached ~1% of the weight norm), most likely because "0.4 m from a corner" does not
        encode whether that distance is shrinking. TTC does:
        ttc_i = c_i / max(0.1, -dc_i/dt), smoothed so per-step noise does not dominate.
        """
        c = np.maximum(self.corner_clearances(), 0.0)
        prev = getattr(self, "_prev_corner_clear", None)
        if prev is None:
            self._ttc_rate_vec = np.zeros(4)
            self._corner_ttc = np.full(4, 2.0)
        else:
            rate = (c - prev) / 0.01
            self._ttc_rate_vec = 0.6 * self._ttc_rate_vec + 0.4 * rate
            closing = np.maximum(0.1, -self._ttc_rate_vec)
            ttc = np.where(self._ttc_rate_vec < -0.05, c / closing, 2.0)
            self._corner_ttc = np.clip(ttc, 0.0, 2.0)
        self._prev_corner_clear = c
        return self._corner_ttc

    def _get_obs(self):
        obs = super()._get_obs().copy()
        obs[31] = float(self.steps) / float(self.time_norm_steps)
        if self.corner_ttc_obs:
            extra = np.clip(getattr(self, "_corner_ttc", np.full(4, 2.0)) / 2.0, 0.0, 1.0)
            return np.concatenate([obs, extra.astype(np.float32)]).astype(np.float32)
        if not self.corner_obs:
            return obs
        extra = np.clip(self.corner_clearances() / 2.0, 0.0, 1.0).astype(np.float32)
        return np.concatenate([obs, extra]).astype(np.float32)

    def corner_clearance(self):
        """Min distance from the pursuer's own 4 footprint corners to any obstacle / wall.

        A 1.0 x 0.6 box rotating at up to 3 rad/s sweeps its corners far outside the
        centre-ray lidar fan, which is why the original policy clips obstacle corners
        mid-turn. Cheap: 4 corners x ~16 boxes, vectorised for x and y.
        """
        th = float(self.data.qpos[2])
        c, s = np.cos(th), np.sin(th)
        corners = np.array([
            [c * 0.5 - s * 0.3, s * 0.5 + c * 0.3],
            [c * 0.5 + s * 0.3, s * 0.5 - c * 0.3],
            [-c * 0.5 + s * 0.3, -s * 0.5 - c * 0.3],
            [-c * 0.5 - s * 0.3, -s * 0.5 + c * 0.3],
        ]) + self.data.qpos[0:2]
        best = self.WALL_INNER - float(np.max(np.abs(corners)))
        if not self.obstacle_data:
            return best
        cx = np.array([o["pos"][0] for o in self.obstacle_data])
        cy = np.array([o["pos"][1] for o in self.obstacle_data])
        sz = np.array([o["size"] for o in self.obstacle_data])
        dx = np.abs(corners[:, 0][:, None] - cx[None, :]) - sz[None, :]
        dy = np.abs(corners[:, 1][:, None] - cy[None, :]) - sz[None, :]
        d = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        d = np.where((dx <= 0) & (dy <= 0), -np.minimum(-dx, -dy), d)
        return float(min(best, np.min(d)))

    def _reward(self, obs, action, dist, success, collided):
        w = self.w
        parts = {}                                           # filled only for monitoring
        df = self.prev_distance - dist                       # >0 when the gap closes
        r = w["progress"] * df
        parts["progress"] = w["progress"] * df

        # lidar slicing kept identical to the original code so the pre-trained policy's
        # learned reward model stays valid
        lidar_data = obs[15:31]
        min_lidar = float(np.min(lidar_data))
        front_cone = float(min(lidar_data[0], lidar_data[1], lidar_data[15]))

        align_weight = float(np.clip((front_cone - 0.1) / 0.2, 0.0, 1.0))
        alignment = float(np.dot(self.p_f, obs[4:6]))
        parts["align"] = alignment * w["align"] * align_weight
        r += parts["align"]

        p_v = self.data.qvel[0:2]
        v_mag = float(np.linalg.norm(p_v))
        parts["speed"] = 0.0
        if alignment > w["speed_gate"] and min_lidar > w.get("speed_lidar_gate", 0.0):
            parts["speed"] = (v_mag / 5.0) * w["speed"] * align_weight
            r += parts["speed"]

        # lead pursuit: reward velocity pointing at the evader's predicted position
        parts["intercept"] = 0.0
        if v_mag > 0.3:
            tau = float(np.clip(dist / (v_mag + 1e-6), 0.15, 1.5))
            intercept = self.data.qpos[3:5] + self.data.qvel[3:5] * tau
            to_intercept = unit(intercept - self.data.qpos[0:2])
            parts["intercept"] = (w["intercept"] * float(np.dot(unit(p_v), to_intercept))
                                  * (v_mag / 5.0) * align_weight)
            r += parts["intercept"]

        parts["warning"] = 0.0
        if min_lidar < w["warning_zone"]:
            parts["warning"] = -w["warning"] * (w["warning_zone"] - min_lidar)
            r += parts["warning"]

        # ---- corner clearance (side/rear corners are invisible to the centre-ray lidar) ----
        clear = self.corner_clearance()
        parts["corner"] = 0.0
        if w["corner"] > 0.0 and clear < w["corner_warn"]:
            edge = w["corner_warn"] - clear
            parts["corner"] = -w["corner"] * edge
            parts["corner"] -= w["corner_turn"] * edge * (abs(float(self.data.qvel[2])) / 3.0) * (v_mag / 5.0)
            r += parts["corner"]

        # ---- time-to-collision: the only term that can charge for a crash BEFORE it happens.
        # ttc = clearance / closing speed, so it fires ~0.6 s early at 5 m/s instead of the
        # 0.12 m / 14 ms window that the plain proximity term uses.
        prev_clear = getattr(self, "_prev_clear", None)
        ttc_val = float("inf")
        if prev_clear is not None:
            rate = (clear - prev_clear) / 0.01                     # m/s, negative when closing
            self._ttc_rate = 0.6 * getattr(self, "_ttc_rate", 0.0) + 0.4 * rate
            if self._ttc_rate < 0.0:
                ttc_val = clear / max(0.1, -self._ttc_rate)
        self._prev_clear = clear
        self._ttc = ttc_val
        parts["ttc"] = 0.0
        ttc_w = float(w.get("ttc", 0.0))
        if ttc_w > 0.0 and ttc_val < float(w.get("ttc_warn", 0.6)):
            parts["ttc"] = -ttc_w * (float(w["ttc_warn"]) - ttc_val)
            r += parts["ttc"]

        if abs(df) < 0.01 and dist > 1.5:
            self.stall_steps += 1
        else:
            self.stall_steps = 0
        parts["stall"] = 0.0
        if self.stall_steps > 40:
            parts["stall"] = -w["stall"]
            r += parts["stall"]

        parts["step"] = -w["step"]
        parts["turn"] = -abs(action[1]) * w["turn"]
        r += parts["step"] + parts["turn"]

        left_dist = float(min(lidar_data[11], lidar_data[12], lidar_data[13]))
        right_dist = float(min(lidar_data[3], lidar_data[4], lidar_data[5]))
        parts["channel"] = 0.0
        if (left_dist < 0.4 and right_dist < 0.4 and front_cone > 1.2 * max(left_dist, right_dist)
                and alignment > 0.7 and action[0] > 0.0):
            parts["channel"] = min(w["channel"] * (0.4 - min(left_dist, right_dist)), 0.5)
            r += parts["channel"]

        parts["success"] = 0.0
        parts["collision"] = 0.0
        if success:
            parts["success"] = w["success"] + (self.max_steps - self.steps) * w["success_time"]
            r += parts["success"]
        if collided:
            if self.steps < 20:
                parts["collision"] -= w["early_collision"] * (20 - self.steps) / 20
            parts["collision"] -= w["collision"]
            r += parts["collision"]

        trace = getattr(self, "_trace", None)
        if trace is not None:
            parts["_total"] = r
            parts["_df"] = df
            parts["_align_raw"] = alignment
            parts["_align_weight"] = align_weight
            parts["_min_lidar"] = min_lidar
            parts["_clear"] = clear
            parts["_v_mag"] = v_mag
            parts["_omega"] = abs(float(self.data.qvel[2]))
            parts["_ttc"] = ttc_val if ttc_val != float("inf") else 99.0
            trace.append(parts)
        return r

    def reset(self, seed=None, options=None):
        if seed is not None:
            s = int(seed)
            if self.hash_seeds:
                # decorrelate consecutive episode indices before seeding the legacy RNG
                s = (s * 2654435761 + 12345) & 0xFFFFFFFF
            np.random.seed(s)
        self._prev_clear = None
        self._ttc_rate = 0.0
        self._ttc = float("inf")
        self._prev_corner_clear = None
        self._ttc_rate_vec = np.zeros(4)
        self._corner_ttc = np.full(4, 2.0)
        return super().reset(seed=seed)


# ---------------------------------------------------------------- evaluation helper
def make_seeded_env(target_speed, reward, hash_seeds=False, corner_obs=False,
                    max_steps=None, time_norm_steps=None, corner_ttc_obs=False):
    return SpeedCurriculumEnv(target_speed=target_speed, reward=reward, hash_seeds=hash_seeds,
                              corner_obs=corner_obs, max_steps=max_steps,
                              time_norm_steps=time_norm_steps, corner_ttc_obs=corner_ttc_obs)


def speed_feature_offset(venv, base_speed=1.5):
    """Normalised value the policy currently receives for the target-speed input.

    VecNormalize statistics were frozen when the speed was 1.5, so a new speed would look
    like a huge input. We keep this normalised value constant across curriculum steps by
    shifting only that single mean -> zero distribution shift when the level changes.
    """
    mean, var = venv.obs_rms.mean, venv.obs_rms.var
    return float((base_speed - mean[30]) / np.sqrt(var[30] + 1e-8))


def recentre_speed_feature(venv, new_speed, keep_norm):
    mean, var = venv.obs_rms.mean, venv.obs_rms.var
    mean[30] = new_speed - keep_norm * np.sqrt(var[30] + 1e-8)


def normalise(obs, mean, var, clip=10.0):
    return np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip, clip).astype(np.float32)


def evaluate(model, obs_rms, target_speed, reward, n_episodes=100, seed0=50000, hash_seeds=False,
             corner_obs=False, max_steps=None, time_norm_steps=None, corner_ttc_obs=False):
    env = make_seeded_env(target_speed, reward, hash_seeds=hash_seeds, corner_obs=corner_obs,
                          max_steps=max_steps, time_norm_steps=time_norm_steps,
                          corner_ttc_obs=corner_ttc_obs)
    succ, times, cols, tos = [], [], 0, 0
    rows = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        n_obs = normalise(obs, obs_rms.mean, obs_rms.var)
        steps, done = 0, False
        while not done and steps < env.max_steps:
            action, _ = model.predict(n_obs, deterministic=True)
            obs, _, done, trunc, info = env.step(action)
            n_obs = normalise(obs, obs_rms.mean, obs_rms.var)
            steps += 1
            done = done or trunc
        if info["is_success"]:
            succ.append(steps)
            outcome = "success"
        elif steps >= env.max_steps:
            tos += 1
            outcome = "timeout"
        else:
            cols += 1
            outcome = "collision"
        rows.append({"seed": seed0 + i, "steps": steps, "success": bool(info["is_success"]),
                     "outcome": outcome})
    return {
        "episodes": n_episodes,
        "success_rate": len(succ) / n_episodes,
        "mean_capture_time": float(np.mean(succ) * 0.01) if succ else 0.0,
        "collision_rate": cols / n_episodes,
        "timeout_rate": tos / n_episodes,
        "rows": rows,
    }


class StageLogger(BaseCallback):
    """Rolling success-rate monitor (training-time, vectorised envs)."""

    def __init__(self, window=200, verbose=0):
        super().__init__(verbose)
        self.window = window
        self.buf = []
        self.history = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.buf.append(float(info.get("is_success", 0.0)))
        if len(self.buf) >= self.window:
            sr = float(np.mean(self.buf[-self.window:]))
            self.history.append((int(self.num_timesteps), sr))
            if self.n_calls % 4000 == 0:
                print(f"    [{self.num_timesteps:>9,} steps] rolling SR {sr*100:5.1f}%")
        return True


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="safe")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-speed", type=float, default=5.0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--gate", type=float, default=0.85, help="success rate needed to level up")
    ap.add_argument("--floor", type=float, default=0.72, help="below this we stop and keep the last good level")
    ap.add_argument("--out", default="models/curriculum_speed")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    model_path, norm_path = resolve_init(args.init)
    speeds = [1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.4, 5.0]
    speeds = [s for s in speeds if s <= args.max_speed + 1e-9]

    env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=speeds[0], reward=REWARD) for _ in range(args.n_envs)])
    venv = VecNormalize.load(norm_path, env)
    venv.training = True
    venv.norm_reward = True
    keep_norm = speed_feature_offset(venv, base_speed=speeds[0])

    model = PPO.load(model_path, env=venv, device="cpu", custom_objects={"learning_rate": args.lr})
    model.learning_rate = args.lr
    model.ent_coef = args.ent_coef
    model.target_kl = 0.02
    model.max_grad_norm = 0.5
    model.clip_range = lambda _: 0.15
    # fewer, larger gradient steps than the original run: fine-tuning needs stability, not
    # 2560 mini-batch updates per rollout.
    # NOTE: never call _setup_model() here -- it would re-initialise (destroy) the loaded
    # policy weights and the rollout buffer is already correctly sized.
    model.batch_size = 256
    model.n_epochs = 4
    model.verbose = 0
    model._setup_lr_schedule()
    model.seed = args.seed
    model.set_random_seed(args.seed)
    print(f"loaded {model_path} | n_steps={model.n_steps} batch={model.batch_size} epochs={model.n_epochs}")

    record = {
        "config": {
            "init_model": model_path,
            "init_norm": norm_path,
            "seed": args.seed,
            "n_envs": args.n_envs,
            "lr": args.lr,
            "ent_coef": args.ent_coef,
            "gate": args.gate,
            "floor": args.floor,
            "speeds": speeds,
            "reward": REWARD,
            "n_steps": int(model.n_steps),
            "batch_size": int(model.batch_size),
            "n_epochs": int(model.n_epochs),
            "gamma": float(model.gamma),
            "gae_lambda": float(model.gae_lambda),
            "eval_seeds": "50000..+99",
            "versions": {
                "python": ".".join(map(str, __import__("sys").version_info[:3])),
                "torch": torch.__version__,
                "mujoco": mujoco.__version__,
                "sb3": __import__("stable_baselines3").__version__,
            },
        },
        "stages": [],
    }

    t_start = time.time()
    for idx, v in enumerate(speeds):
        print("\n" + "=" * 78)
        print(f">>> curriculum level {idx + 1}/{len(speeds)} : blue speed = {v:.2f} m/s")
        print("=" * 78)

        if idx > 0:
            env = DummyVecEnv([lambda: SpeedCurriculumEnv(target_speed=v, reward=REWARD) for _ in range(args.n_envs)])
            venv = VecNormalize.load(f"{args.out}/level_{speeds[idx-1]:.2f}/vec_normalize.pkl", env)
            venv.training = True
            venv.norm_reward = True
            recentre_speed_feature(venv, v, keep_norm)
            model.set_env(venv)
            model._last_obs = None
            model._last_episode_starts = None

        budget = 260_000 if idx > 0 else 120_000
        min_steps = 100_000 if idx > 0 else 60_000
        chunk = 60_000
        sr_info = evaluate(model, venv.obs_rms, v, REWARD, n_episodes=60, seed0=50000)
        print(f"  start-of-level eval: SR {sr_info['success_rate']*100:.1f}% "
              f"(coll {sr_info['collision_rate']*100:.1f}% / to {sr_info['timeout_rate']*100:.1f}%)")

        done_steps = 0
        extensions_left = 1
        best = {"success_rate": -1.0}
        while done_steps < budget:
            model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                        callback=StageLogger(), progress_bar=False)
            done_steps += chunk
            ev = evaluate(model, venv.obs_rms, v, REWARD, n_episodes=100, seed0=50000)
            print(f"  [{done_steps:>7,} steps @ {v:.2f} m/s] SR {ev['success_rate']*100:5.1f}% | "
                  f"t {ev['mean_capture_time']:.2f}s | coll {ev['collision_rate']*100:.1f}% | "
                  f"to {ev['timeout_rate']*100:.1f}%")
            if ev["success_rate"] > best["success_rate"]:
                best = dict(ev, steps=done_steps)
                os.makedirs(f"{args.out}/level_{v:.2f}", exist_ok=True)
                model.save(f"{args.out}/level_{v:.2f}/model")
                venv.save(f"{args.out}/level_{v:.2f}/vec_normalize.pkl")
            if done_steps >= min_steps and ev["success_rate"] >= args.gate:
                print(f"  -> gate passed ({ev['success_rate']*100:.1f}% >= {args.gate*100:.0f}%)")
                break
            if done_steps >= budget and best["success_rate"] >= args.floor and extensions_left > 0:
                extensions_left -= 1
                budget += 100_000
                print(f"  -> below gate, extending this level by 100k steps (best "
                      f"{best['success_rate']*100:.1f}%)")

        record["stages"].append({"target_speed": v, "trained_steps": done_steps, "best": best,
                                 "elapsed_s": round(time.time() - t_start, 1)})
        with open("results/curriculum_run.json", "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

        if best["success_rate"] < args.floor:
            print(f"  !! success rate fell to {best['success_rate']*100:.1f}% (< {args.floor*100:.0f}%) "
                  f"at blue speed {v:.2f} m/s -- curriculum stops here, previous level kept.")
            break

    print("\ncurriculum finished in", round((time.time() - t_start) / 60, 1), "min")

    passed = [s for s in record["stages"] if s["best"].get("success_rate", 0) >= args.gate]
    if passed:
        last = passed[-1]
        src = f"{args.out}/level_{last['target_speed']:.2f}"
        import shutil
        shutil.copyfile(f"{src}/model.zip", f"{args.out}/final_model.zip")
        shutil.copyfile(f"{src}/vec_normalize.pkl", f"{args.out}/final_vec_normalize.pkl")
        record["final"] = {
            "target_speed": last["target_speed"],
            "success_rate": last["best"]["success_rate"],
            "mean_capture_time": last["best"]["mean_capture_time"],
            "model": f"{args.out}/final_model.zip",
            "vec_normalize": f"{args.out}/final_vec_normalize.pkl",
        }
        print(f"final model: blue speed {last['target_speed']:.2f} m/s @ "
              f"SR {last['best']['success_rate']*100:.1f}%")
    with open("results/curriculum_run.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)



if __name__ == "__main__":
    main()
