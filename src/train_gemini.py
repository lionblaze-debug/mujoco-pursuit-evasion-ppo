
# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import rl_boot  # noqa: F401  (must precede stable_baselines3)

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ==================== 1. 完整 12 階段課程配置 ====================
STAGE_CONFIGS = {
    1: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 4.0, 'steps': 800000, 'lr': 3e-4},
    2: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 3.0, 'steps': 800000, 'lr': 3e-4},
    3: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 2.0, 'steps': 800000, 'lr': 3e-4},
    4: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 1.5, 'steps': 800000, 'lr': 3e-4},
    5: {'target_speed': 0.3, 'num_obstacles': 0, 'success_distance': 2.0, 'steps': 1000000, 'lr': 2e-4},
    6: {'target_speed': 0.6, 'num_obstacles': 0, 'success_distance': 1.5, 'steps': 1000000, 'lr': 2e-4},
    7: {'target_speed': 0.8, 'num_obstacles': 2, 'success_distance': 2.0, 'steps': 1200000, 'lr': 1e-4},
    8: {'target_speed': 1.0, 'num_obstacles': 3, 'success_distance': 1.5, 'steps': 1200000, 'lr': 1e-4},
    9: {'target_speed': 1.5, 'num_obstacles': 4, 'success_distance': 1.0, 'steps': 1500000, 'lr': 1e-4},
    10: {'target_speed': 1.5, 'num_obstacles': 8,  'success_distance': 1.0, 'steps': 2000000, 'lr': 8e-5},
    11: {'target_speed': 1.5, 'num_obstacles': 12, 'success_distance': 1.0, 'steps': 2000000, 'lr': 5e-5},
    12: {'target_speed': 1.5, 'num_obstacles': 16, 'success_distance': 1.0, 'steps': 3000000, 'lr': 5e-5}, 
}

# ==================== 2. 核心回調：巔峰成功率保存（閾值 70.4%）===================
class BestSuccessRateCallback(BaseCallback):
    def __init__(self, check_freq: int, stage: int, save_path: str):
        super().__init__()
        self.check_freq = check_freq
        self.stage = stage
        self.save_path = save_path
        self.successes = []
        self.best_success_rate = -1.0
        self.target_threshold = 0.704   # 70.4%

    def _on_step(self) -> bool:
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.successes.append(float(info.get('is_success', False)))

        if self.n_calls % max(1, (self.check_freq // self.training_env.num_envs)) == 0 and self.successes:
            current_sr = np.mean(self.successes)
            timestamp = datetime.now().strftime('%H:%M:%S')
            
            print(f"[{timestamp}] 階段 {self.stage} | 當前成功率: {current_sr*100:.1f}% | 歷史最高: {self.best_success_rate*100:.1f}%")

            if current_sr >= self.best_success_rate:
                self.best_success_rate = current_sr
                if current_sr >= self.target_threshold:
                    os.makedirs(self.save_path, exist_ok=True)
                    self.model.save(os.path.join(self.save_path, "best_model"))
                    if isinstance(self.training_env, VecNormalize):
                        self.training_env.save(os.path.join(self.save_path, "best_vec_normalize.pkl"))
                    print(f"🏆 成功率突破 {self.target_threshold*100:.1f}%！巔峰模型已保存至 {self.save_path}")

            self.successes = []
        return True


class IntegratedPursuitEnv(gym.Env):
    def __init__(self, stage=1):
        super().__init__()
        self.stage = stage
        self.config = STAGE_CONFIGS.get(stage, STAGE_CONFIGS[1])
        self.max_steps = 800 if self.stage >= 10 else 500
        self.best_distance = float('inf')
        self.lidar_num_rays = 16      
        self.lidar_max_range = 10.0   
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(33,), dtype=np.float32)
        self.stall_steps = 0 
        self.reset()

    def _generate_random_xml(self):
        num_obs, obs_xml, self.obstacle_data = self.config['num_obstacles'], "", []
        # 简约单色障碍物 - 使用统一的深灰色
        for i in range(num_obs):
            for _ in range(500): 
                size_min = 0.4 if self.stage >= 10 else 0.6
                pos, size = np.random.uniform(-7.5, 7.5, 2), np.random.uniform(size_min, 0.9)
                overlap = any(np.linalg.norm(pos - o['pos']) < (size + o['size'] + 1.0) for o in self.obstacle_data)
                if np.linalg.norm(pos) >= 4.0 and not overlap:
                    obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
                    self.obstacle_data.append({'pos': pos, 'size': size}); break
        
        wall_xml = ""
        if self.stage >= 5:
            # 墙壁使用深灰色，更清晰可见
            wall_xml = """
            <geom name="wall_n" type="box" pos="0 10 0.5" size="10.5 0.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            <geom name="wall_s" type="box" pos="0 -10 0.5" size="10.5 0.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            <geom name="wall_e" type="box" pos="10 0 0.5" size="0.5 10.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            <geom name="wall_w" type="box" pos="-10 0 0.5" size="0.5 10.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            """
            
        return f"""
    <mujoco>
        <option timestep="0.01" gravity="0 0 -9.81"/>
        
        <!-- 基础光照设置 -->
        <visual>
            <headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/>
        </visual>

        <worldbody>
            <!-- 浅灰色地面，带简单网格线 -->
            <geom name="floor" type="plane" size="20 20 0.1" rgba="0.85 0.85 0.85 1" friction="1 0.05 0.0001"/>
            <geom name="grid_x" type="box" pos="0 0 0.02" size="20 0.02 0.02" rgba="0.6 0.6 0.6 0.2" contype="0" conaffinity="0"/>
            <geom name="grid_y" type="box" pos="0 0 0.02" size="0.02 20 0.02" rgba="0.6 0.6 0.6 0.2" contype="0" conaffinity="0"/>
            
            {wall_xml} {obs_xml}
            
            <!-- 追击者 (红色) -->
            <body name="pursuer" pos="0 0 0.2">
                <joint name="p_x" type="slide" axis="1 0 0"/><joint name="p_y" type="slide" axis="0 1 0"/><joint name="p_z" type="hinge" axis="0 0 1"/>
                <geom name="pursuer_body" type="box" size="0.5 0.3 0.2" rgba="0.9 0.2 0.2 1" friction="0.9 0.1 0.01"/>
            </body>
            
            <!-- 目标 (蓝色) -->
            <body name="target" pos="0 0 0.2">
                <joint name="t_x" type="slide" axis="1 0 0"/><joint name="t_y" type="slide" axis="0 1 0"/><joint name="t_z" type="hinge" axis="0 0 1"/>
                <geom name="target_body" type="box" size="0.5 0.3 0.2" rgba="0.2 0.4 0.9 1" friction="0.9 0.1 0.01"/>
            </body>
            
            <!-- 基本光源 -->
            <light name="light1" pos="0 0 10" dir="0 0 -1" diffuse="0.8 0.8 0.8" ambient="0.3 0.3 0.3"/>
            <light name="light2" pos="5 5 8" dir="-0.5 -0.5 -1" diffuse="0.5 0.5 0.5"/>
        </worldbody>
    </mujoco>"""

    def _get_lidar_data(self):
        theta = self.data.qpos[2]
        ray_origin = np.array([self.data.qpos[0], self.data.qpos[1], 0.2], dtype=np.float64)
        lidar_ranges = np.zeros(self.lidar_num_rays, dtype=np.float32)
        raw_geomid = np.zeros(1, dtype=np.int32)
        
        for i in range(self.lidar_num_rays):
            angle = i * (2.0 * np.pi / self.lidar_num_rays)
            ray_dir = np.array([np.cos(theta + angle), np.sin(theta + angle), 0.0], dtype=np.float64)
            dist = mujoco.mj_ray(self.model, self.data, ray_origin, ray_dir, None, 1, self.p_body_id, raw_geomid)
            if raw_geomid[0] != -1 and raw_geomid[0] != self.t_geom_id:
                lidar_ranges[i] = np.clip(dist / self.lidar_max_range, 0, 1)
            else:
                lidar_ranges[i] = 1.0
        return lidar_ranges

    def _get_obs(self):
        p_p, t_p = self.data.qpos[0:2].copy(), self.data.qpos[3:5].copy()
        p_v, t_v = self.data.qvel[0:2].copy(), self.data.qvel[3:5].copy()
        theta = self.data.qpos[2]
        self.p_f = np.array([np.cos(theta), np.sin(theta)])
        rel_p, rel_v = t_p - p_p, t_v - p_v
        dist = np.linalg.norm(rel_p)
        dir_u = rel_p / (dist + 1e-6)
        
        return np.concatenate([
            rel_p/10., rel_v/5., dir_u, self.p_f, p_v/5., t_v/5., 
            [dist/10.], [self.best_distance/10.], self._get_lidar_data(), 
            [self.config['target_speed']], [self.steps/self.max_steps], [self.data.qvel[2]/3.]
        ]).astype(np.float32)

    def step(self, action):
        self.steps += 1
        theta = self.data.qpos[2]
        
        target_omega = action[1] * 3.0
        self.data.qvel[2] = 0.5 * self.data.qvel[2] + 0.5 * target_omega
        
        speed_val = action[0] * 5.0
        self.data.qvel[0], self.data.qvel[1] = speed_val * np.cos(theta), speed_val * np.sin(theta)
        
        # 藍車逃逸邏輯
        if self.stage >= 5 and self.config['target_speed'] > 0:
            tp, pp = self.data.qpos[3:5], self.data.qpos[0:2]
            flee_dir = (tp - pp) / (np.linalg.norm(tp - pp) + 1e-6)
            repulse_dir = np.zeros(2)
            
            for obs in self.obstacle_data:
                diff = tp - obs['pos']
                dist = np.linalg.norm(diff)
                if dist < 2.0: 
                    repulse_dir += (diff/(dist+1e-6)) * (2.0-dist) * 6.0
            
            if tp[0] > 8.0: repulse_dir[0] -= (tp[0]-8.0)*10.0
            elif tp[0] < -8.0: repulse_dir[0] += (-8.0-tp[0])*10.0
            if tp[1] > 8.0: repulse_dir[1] -= (tp[1]-8.0)*10.0
            elif tp[1] < -8.0: repulse_dir[1] += (-8.0-tp[1])*10.0
            
            final_dir = (flee_dir + repulse_dir)
            final_dir /= (np.linalg.norm(final_dir)+1e-6)
            
            target_angle = np.arctan2(final_dir[1], final_dir[0])
            angle_diff = (target_angle - self.data.qpos[5] + np.pi) % (2*np.pi) - np.pi
            self.data.qvel[3:5] = self.config['target_speed'] * final_dir
            self.data.qvel[5] = np.clip(angle_diff * 5.0, -4.0, 4.0)

        mujoco.mj_step(self.model, self.data)
        obs = self._get_obs()
        dist = np.linalg.norm(self.data.qpos[3:5] - self.data.qpos[0:2])
        success = dist <= self.config['success_distance']
        collided = self._check_coll()
        
        # 獎勵計算
        df = self.prev_distance - dist
        reward = df * 40.0 
        
        lidar_data = obs[15:31]
        min_lidar = np.min(lidar_data)
        front_cone = min(lidar_data[0], lidar_data[1], lidar_data[15])
        
        align_weight = np.clip((front_cone - 0.1) / 0.2, 0.0, 1.0)
        alignment = np.dot(self.p_f, obs[4:6])
        reward += alignment * 5.0 * align_weight
        if alignment > 0.8: 
            reward += np.linalg.norm(obs[8:10]) * 2.5 * align_weight

        warning_zone = 0.12
        if min_lidar < warning_zone: 
            reward -= 30.0 * (warning_zone - min_lidar)
        
        if abs(df) < 0.01 and dist > 1.5:
            self.stall_steps += 1
        else:
            self.stall_steps = 0
        if self.stall_steps > 40: 
            reward -= 2.0 
        
        reward += -0.3 - abs(action[1]) * 1.0 

        # 通道穿越獎勵（稀釋）
        left_dist = min(lidar_data[11], lidar_data[12], lidar_data[13])
        right_dist = min(lidar_data[3], lidar_data[4], lidar_data[5])
        front_dist = front_cone
        narrow_threshold = 0.4
        if left_dist < narrow_threshold and right_dist < narrow_threshold and \
           front_dist > 1.2 * max(left_dist, right_dist) and \
           alignment > 0.7 and action[0] > 0.0:
            channel_reward = 1.0 * (narrow_threshold - min(left_dist, right_dist))
            reward += min(channel_reward, 0.5)

        if success: 
            reward += 3000.0 + (self.max_steps - self.steps) * 2.0
        if collided: 
            if self.steps < 20:
                early_penalty = -500 * (20 - self.steps) / 20
                reward += early_penalty
            reward -= 700.0
        
        self.prev_distance = dist
        if dist < self.best_distance: 
            self.best_distance = dist
        return obs, reward, success or collided, self.steps >= self.max_steps, {"is_success": success, "distance": dist}

    def _check_coll(self):
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self.p_geom_id or c.geom2 == self.p_geom_id) and \
               c.geom1 not in [self.t_geom_id, self.f_geom_id] and \
               c.geom2 not in [self.t_geom_id, self.f_geom_id]: 
                return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.xml = self._generate_random_xml()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        
        self.t_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_body")
        self.p_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pursuer")
        self.p_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pursuer_body")
        self.f_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        
        p_p, t_p, dist_init = self._sample_start_poses()
        
        self.data.qpos[0:2], self.data.qpos[3:5] = p_p, t_p
        self.data.qpos[2], self.data.qpos[5] = np.random.uniform(0, 2*np.pi), 0.0
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.stall_steps = 0 
        self.prev_distance = self.best_distance = dist_init
        return self._get_obs(), {}

    # car footprint half-diagonal: a 1.0 x 0.6 box needs 0.583 m of clearance from its centre
    CAR_HALF_DIAG = 0.583
    WALL_INNER = 9.5

    def _box_clearance(self, point, center, half):
        """Distance from a point to an axis-aligned box (negative inside)."""
        dx = abs(point[0] - center[0]) - half
        dy = abs(point[1] - center[1]) - half
        if dx <= 0.0 and dy <= 0.0:
            return -min(-dx, -dy)          # inside the box
        return float(np.hypot(max(dx, 0.0), max(dy, 0.0)))

    def _pose_is_clear(self, pos, margin=None):
        """True when a car centred at `pos` does not overlap any obstacle or the walls.

        The old check compared centre distance with `size + 0.8`, which lets a car corner
        stick into a large obstacle's corner -> ~4% of episodes started already colliding.
        Circle-vs-box distance with the car's half-diagonal fixes that.
        """
        margin = self.CAR_HALF_DIAG + 0.02 if margin is None else margin
        if max(abs(pos[0]), abs(pos[1])) + margin > self.WALL_INNER:
            return False
        for o in self.obstacle_data:
            if self._box_clearance(pos, o['pos'], o['size']) < margin:
                return False
        return True

    def _sample_start_poses(self):
        lo = self.config['success_distance'] + 2.0
        for _ in range(2000):
            p_p, t_p = np.random.uniform(-8, 8, 2), np.random.uniform(-8, 8, 2)
            dist_init = float(np.linalg.norm(t_p - p_p))
            if not (lo < dist_init < 11.0):
                continue
            if self._pose_is_clear(p_p) and self._pose_is_clear(t_p):
                return p_p, t_p, dist_init
        # deterministic fallback: coarse grid scan (never spawns inside an obstacle)
        grid = np.arange(-8.0, 8.01, 0.5)
        cand = [np.array([x, y]) for x in grid for y in grid if self._pose_is_clear(np.array([x, y]))]
        for p_p in cand:
            for t_p in cand:
                d = float(np.linalg.norm(t_p - p_p))
                if lo < d < 11.0:
                    return p_p, t_p, d
        # last resort: opposite corners of the arena
        p_p, t_p = np.array([-7.5, -7.5]), np.array([7.5, 7.5])
        return p_p, t_p, float(np.linalg.norm(t_p - p_p))

def run_rl():
    print("🚀 啟動 v7.15 通道穿越 + 巔峰保存 (70.4% 閾值)...")
    os.makedirs("models", exist_ok=True)
    
    choice = input("\n[1] 從 Stage 1 從頭訓練 \n[2] 載入 Stage 9 繼續訓練 \n[3] 🚨 載入 Stage 12 進行「高階破局」微調\n請選擇 (1/2/3): ")
    
    if choice == '3':
        s = 12
        print(f"\n" + "="*20 + f" 階段 {s} (大師級調參微調) " + "="*20)
        
        n_envs = 16 
        env = make_vec_env(lambda: IntegratedPursuitEnv(stage=s), n_envs=n_envs)
        
        # 學習率線性衰減 (5e-5 -> 1e-5)
        new_lr = lambda progress_remaining: 1e-5 + (5e-5 - 1e-5) * progress_remaining
        
        try:
            env = VecNormalize.load(f"models/vec_normalize_stage_{s}.pkl", env)
            env.training, env.norm_reward = True, True
            
            custom_objects = {
                'learning_rate': new_lr,
                'clip_range': 0.15,
                'ent_coef': 0.01,
                'max_grad_norm': 1.0,
                'n_steps': 2048         
            }
            
            # 🔁 優先嘗試載入最佳模型
            best_model_path = f"models/best_stage_{s}/best_model"
            stage_model_path = f"models/stage_{s}"
            
            if os.path.exists(best_model_path + ".zip"):
                print(f"🏆 找到巔峰模型，將載入 {best_model_path}")
                model = PPO.load(best_model_path, env=env, custom_objects=custom_objects)
            else:
                print(f"⚠️ 未找到巔峰模型，回退至階段模型 {stage_model_path}")
                model = PPO.load(stage_model_path, env=env, custom_objects=custom_objects)
            
            model.ent_coef = 0.01 
            print("✅ 成功載入大模型！已注入高階超參數與動態對齊邏輯！")
        except Exception as e:
            print(f"❌ 載入失敗: {e}")
            return
        
        best_callback = BestSuccessRateCallback(
            check_freq=16000, 
            stage=s, 
            save_path=f"models/best_stage_{s}/"
        )
        
        model.learn(total_timesteps=3000000, progress_bar=True, callback=best_callback)
        
        model.save(f"models/stage_{s}")
        env.save(f"models/vec_normalize_stage_{s}.pkl")
        print("🎉 高階微調完成！")
        return

    # [選項 1 和 2 的訓練邏輯]
    start_stage = 10 if choice == '2' else 1
    for s in range(start_stage, 13):
        print(f"\n" + "="*20 + f" 階段 {s} " + "="*20)
        env = make_vec_env(lambda: IntegratedPursuitEnv(stage=s), n_envs=8)
        new_lr = STAGE_CONFIGS[s]['lr']
        if s == 1:
            env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
            model = PPO("MlpPolicy", env, verbose=1, ent_coef=0.01, clip_range=0.2, learning_rate=new_lr)
        else:
            try:
                env = VecNormalize.load(f"models/vec_normalize_stage_{s-1}.pkl", env)
                env.training, env.norm_reward = True, True
                model = PPO.load(f"models/stage_{s-1}", env=env, custom_objects={'learning_rate': new_lr, 'clip_range': 0.2})
            except Exception as e:
                print(f"❌ 載入 Stage {s-1} 失敗: {e}")
                return
        class SimpleLogger(BaseCallback):
            def __init__(self, check_freq, stage):
                super().__init__()
                self.check_freq, self.stage, self.successes = check_freq, stage, []
            def _on_step(self):
                for done, info in zip(self.locals['dones'], self.locals['infos']):
                    if done: self.successes.append(float(info.get('is_success', False)))
                if self.n_calls % max(1, (self.check_freq // self.training_env.num_envs)) == 0 and self.successes:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 階段 {self.stage} | 成功率: {np.mean(self.successes)*100:.1f}%")
                    self.successes = []
                return True
        model.learn(total_timesteps=STAGE_CONFIGS[s]['steps'], progress_bar=True, callback=SimpleLogger(16000, s))
        model.save(f"models/stage_{s}")
        env.save(f"models/vec_normalize_stage_{s}.pkl")

if __name__ == "__main__":
    run_rl()