import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecNormalize
import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ==================== 1. 完整 9 階段課程配置 ====================
STAGE_CONFIGS = {
    1: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 4.0, 'steps': 800000, 'lr': 2e-4},
    2: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 3.0, 'steps': 800000, 'lr': 2e-4},
    3: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 2.0, 'steps': 800000, 'lr': 2e-4},
    4: {'target_speed': 0.0, 'num_obstacles': 0, 'success_distance': 1.5, 'steps': 800000, 'lr': 2e-4},
    5: {'target_speed': 0.3, 'num_obstacles': 0, 'success_distance': 2.0, 'steps': 800000, 'lr': 1e-4},
    6: {'target_speed': 0.6, 'num_obstacles': 0, 'success_distance': 1.5, 'steps': 800000, 'lr': 1e-4},
    7: {'target_speed': 0.8, 'num_obstacles': 2, 'success_distance': 2.0, 'steps': 1000000, 'lr': 1e-4},
    8: {'target_speed': 1.0, 'num_obstacles': 3, 'success_distance': 1.5, 'steps': 1000000, 'lr': 1e-4},
    9: {'target_speed': 1.5, 'num_obstacles': 4, 'success_distance': 1.0, 'steps': 1200000, 'lr': 1e-4},
}

class RewardParams:
    @staticmethod
    def get_params(stage: int):
        p_map = {
            1: {'dist_coef': 30.0, 'dist_p': 3.0, 'align': 1.0, 'speed': 0.5, 'coll': -100.0, 'success': 2500.0, 'time': -0.2},
            2: {'dist_coef': 25.0, 'dist_p': 2.5, 'align': 1.0, 'speed': 0.5, 'coll': -200.0, 'success': 2000.0, 'time': -0.2},
        }
        return p_map.get(stage, p_map[2] if stage > 2 else p_map[1])

# ==================== 2. 日誌回調 ====================
class SuccessRateLogger(BaseCallback):
    def __init__(self, check_freq: int, stage: int):
        super().__init__()
        self.check_freq, self.stage, self.successes = check_freq, stage, []
    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done: self.successes.append(float(info.get('is_success', False)))
        if self.n_calls % max(1, (self.check_freq // self.training_env.num_envs)) == 0 and self.successes:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 階段 {self.stage} | 步數: {self.num_timesteps} | 成功率: {np.mean(self.successes)*100:.1f}%")
            self.successes = []
        return True

# ==================== 3. 物理環境 ====================
class IntegratedPursuitEnv(gym.Env):
    def __init__(self, stage=1):
        super().__init__()
        self.stage = stage
        self.config = STAGE_CONFIGS.get(stage, STAGE_CONFIGS[1])
        self.reward_params = RewardParams.get_params(stage)
        self.max_steps = 500
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32)
        self.reset()

    def _generate_random_xml(self):
        num_obs, obs_xml, self.obstacle_data = self.config['num_obstacles'], "", []
        for i in range(num_obs):
            for _ in range(100):
                pos, size = np.random.uniform(-7.5, 7.5, 2), np.random.uniform(0.6, 0.9)
                overlap = any(np.linalg.norm(pos - o['pos']) < (size + o['size'] + 0.8) for o in self.obstacle_data)
                if np.linalg.norm(pos) >= 4.0 and not overlap:
                    obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
                    self.obstacle_data.append({'pos': pos, 'size': size}); break
                    
        # 🚨 實體邊界圍牆 (Stage 7 及以後生效)
        wall_xml = ""
        if self.stage >= 7:
            wall_xml = """
            <geom name="wall_n" type="box" pos="0 10 0.5" size="10.5 0.5 0.5" rgba="0.3 0.4 0.5 1"/>
            <geom name="wall_s" type="box" pos="0 -10 0.5" size="10.5 0.5 0.5" rgba="0.3 0.4 0.5 1"/>
            <geom name="wall_e" type="box" pos="10 0 0.5" size="0.5 10.5 0.5" rgba="0.3 0.4 0.5 1"/>
            <geom name="wall_w" type="box" pos="-10 0 0.5" size="0.5 10.5 0.5" rgba="0.3 0.4 0.5 1"/>
            """
            
        return f"""
<mujoco>
    <option timestep="0.01" gravity="0 0 -9.81"/>
    <worldbody>
        <geom name="floor" type="plane" size="20 20 0.1" rgba="0.8 0.9 0.8 1"/>
        {wall_xml}
        {obs_xml}
        <body name="pursuer" pos="0 0 0.2"><joint name="p_j" type="free"/><geom name="pursuer_body" type="box" size="0.5 0.3 0.2" rgba="1 0 0 1"/></body>
        <body name="target" pos="5 5 0.2"><joint name="t_j" type="free"/><geom name="target_body" type="box" size="0.5 0.3 0.2" rgba="0 0 1 1"/></body>
    </worldbody>
    <sensor><framepos name="p_p" objtype="body" objname="pursuer"/><framepos name="t_p" objtype="body" objname="target"/></sensor>
</mujoco>"""

    def _get_obs(self):
        p_p, t_p = self.data.sensor("p_p").data[:2].copy(), self.data.sensor("t_p").data[:2].copy()
        p_v, t_v = self.data.qvel[0:2].copy(), self.data.qvel[6:8].copy()
        rel_p, rel_v, q = t_p - p_p, t_v - p_v, self.data.qpos[3:7]
        dist = np.linalg.norm(rel_p)
        self.p_f = np.array([1-2*(q[2]**2+q[3]**2), 2*(q[1]*q[2]+q[0]*q[3])])
        dir_u = rel_p / (dist + 1e-6)
        
        m_dist, m_dir = 1.0, np.array([0.0, 0.0])
        for o in self.obstacle_data:
            v = o['pos'] - p_p
            d = (np.linalg.norm(v) - o['size']) / 10.0
            if d < m_dist: m_dist, m_dir = d, v/(np.linalg.norm(v)+1e-6)
            
        return np.concatenate([
            rel_p/10., rel_v/5., dir_u, self.p_f, p_v/5., t_v/5., 
            [dist/10.], [self.best_distance/10.], [m_dist], m_dir, 
            [self.config['target_speed']], [self.steps/500.], [self.data.qvel[5]/3.]
        ]).astype(np.float32)

    def step(self, action):
        self.steps += 1
        self.data.qvel[0:2] = action[0] * 5.0 * self.p_f
        self.data.qvel[5] = action[1] * 3.0
        
        # 🚨 目標車智能逃逸系統 (加入牆壁與障礙物斥力)
        if self.config['target_speed'] > 0:
            tp, pp = self.data.sensor("t_p").data[:2], self.data.sensor("p_p").data[:2]
            flee_dir = (tp - pp) / (np.linalg.norm(tp - pp) + 1e-6)
            
            repulse_dir = np.zeros(2)
            # 1. 障礙物斥力
            for obs in self.obstacle_data:
                diff = tp - obs['pos']
                dist = np.linalg.norm(diff)
                if dist < 1.5:
                    repulse_dir += (diff / (dist + 1e-6)) * (1.5 - dist)
                    
            # 2. 牆壁斥力 (離牆 2.0 米內產生推力，防止貼牆卡死)
            if self.stage >= 7:
                if tp[0] > 8.0: repulse_dir[0] -= (tp[0] - 8.0) * 2.0
                elif tp[0] < -8.0: repulse_dir[0] += (-8.0 - tp[0]) * 2.0
                if tp[1] > 8.0: repulse_dir[1] -= (tp[1] - 8.0) * 2.0
                elif tp[1] < -8.0: repulse_dir[1] += (-8.0 - tp[1]) * 2.0
            
            # 融合向量，斥力權重 1.5 確保避險優先
            final_dir = flee_dir + repulse_dir * 1.5
            final_dir = final_dir / (np.linalg.norm(final_dir) + 1e-6)
            self.data.qvel[6:8] = self.config['target_speed'] * final_dir
            
        mujoco.mj_step(self.model, self.data)
        obs = self._get_obs()
        dist = np.linalg.norm(self.data.sensor("t_p").data[:2] - self.data.sensor("p_p").data[:2])
        
        success = dist <= self.config['success_distance']
        collided = self._check_coll()
        
        # 獎勵計算
        p, df = self.reward_params, self.prev_distance - dist
        reward = df * p['dist_coef'] if df >= 0 else df * p['dist_coef'] * p['dist_p']
        alignment = np.dot(self.p_f, obs[4:6])
        reward += alignment * p['align']
        
        p_speed = np.linalg.norm(obs[8:10]) * 5.0
        if alignment > 0.7: reward += p_speed * p['speed']
        elif alignment < 0: reward -= p_speed * (p['speed'] * 0.5)
        
        if self.stage >= 5:
            closing_speed = -np.dot(obs[2:4]*5.0, obs[4:6])
            reward += closing_speed * 5.0
            
        reward -= abs(action[1]) * 0.5 
        reward += p['time']
        
        if success:
            reward += p['success']
            reward += (self.max_steps - self.steps) * 2.0
        if collided: reward += p['coll'] # 撞牆會在這裡自動扣 200 分！
        
        self.prev_distance = dist
        if dist < self.best_distance: self.best_distance = dist
        return obs, reward, success or collided, self.steps >= self.max_steps, {"is_success": success, "distance": dist}

    def _check_coll(self):
        # 因為加上了牆壁，只要碰到的 geom_id 不是目標車也不是地板，就判定為碰撞！
        p_id, t_id, f_id = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ["pursuer_body", "target_body", "floor"]]
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == p_id or c.geom2 == p_id) and c.geom1 not in [t_id, f_id] and c.geom2 not in [t_id, f_id]: return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.xml = self._generate_random_xml()
        self.model, self.data = mujoco.MjModel.from_xml_string(self.xml), mujoco.MjData(mujoco.MjModel.from_xml_string(self.xml))
        while True:
            # 限制初始位置不要太靠近牆邊 (-7 到 7 之間)
            p_p, t_p = np.random.uniform(-7, 7, 2), np.random.uniform(-7, 7, 2)
            dist_init = np.linalg.norm(t_p - p_p)
            if self.config['success_distance'] + 2.0 < dist_init < 10.0: break
        self.data.qpos[0:2], self.data.qpos[7:9], self.data.qpos[3:7] = p_p, t_p, [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        
        self.steps = 0
        self.prev_distance = self.best_distance = dist_init
        return self._get_obs(), {}

# ==================== 4. 模式執行 (繼承 Stage 6) ====================
def run_rl():
    print("🚀 啟動終極競技場版！繼承 Stage 6 大模型，進入 Stage 7...")
    os.makedirs("models", exist_ok=True)
    
    # 🚨 關鍵：從 Stage 7 開始跑
    for s in range(7, 10):
        print(f"\n" + "="*20 + f" 階段 {s} " + "="*20)
        env = make_vec_env(lambda: IntegratedPursuitEnv(stage=s), n_envs=8)
        
        # 載入上一階段的歸一化統計數據 (VecNormalize)
        env = VecNormalize.load(f"models/vec_normalize_stage_{s-1}.pkl", env)
        env.training = True     # 繼續更新均值和方差
        env.norm_reward = True  # 繼續歸一化獎勵
        
        new_lr = STAGE_CONFIGS[s]['lr']
        # 載入上一階段的模型神經網絡權重
        model = PPO.load(f"models/stage_{s-1}", env=env, custom_objects={'learning_rate': new_lr, 'clip_range': 0.2})
        
        model.lr_schedule = get_schedule_fn(new_lr)
        model.learn(total_timesteps=STAGE_CONFIGS[s]['steps'], progress_bar=True, callback=SuccessRateLogger(16000, s))
        
        model.save(f"models/stage_{s}")
        env.save(f"models/vec_normalize_stage_{s}.pkl")

if __name__ == "__main__":
    c = input("\n[1] 測試模型 (Stage 9) | [2] 斷點續傳 (從 Stage 7 開始): ")
    if c == '2': 
        run_rl()
    elif c == '1':
        # 測試代碼 (可選)
        env = make_vec_env(lambda: IntegratedPursuitEnv(stage=9), n_envs=1)
        try:
            env = VecNormalize.load("models/vec_normalize_stage_9.pkl", env)
            env.training = False
            env.norm_reward = False
            model = PPO.load("models/stage_9", env=env)
            o = env.reset()
            for _ in range(1000):
                a, _ = model.predict(o, deterministic=True)
                o, r, d, info = env.step(a)
                if d[0]: o = env.reset()
        except: print("請先完成訓練。")