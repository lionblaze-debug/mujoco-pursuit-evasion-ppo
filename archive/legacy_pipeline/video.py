import time
import os
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import gymnasium as gym
from gymnasium import spaces

# ==================== 环境类定义 ====================
STAGE_CONFIGS = {
    1: {'target_speed': 1.5, 'num_obstacles': 0, 'success_distance': 1.0, 'steps': 800000, 'lr': 3e-4},
    2: {'target_speed': 1.5, 'num_obstacles': 0, 'success_distance': 1.0, 'steps': 800000, 'lr': 3e-4},
    3: {'target_speed': 1.5, 'num_obstacles': 0, 'success_distance': 1.0, 'steps': 800000, 'lr': 3e-4},
    4: {'target_speed': 1.5, 'num_obstacles': 0, 'success_distance': 1.0, 'steps': 800000, 'lr': 3e-4},
    5: {'target_speed': 1.5, 'num_obstacles': 0, 'success_distance': 1.0, 'steps': 1000000, 'lr': 2e-4},
    6: {'target_speed': 1.5, 'num_obstacles': 0, 'success_distance': 1.0, 'steps': 1000000, 'lr': 2e-4},
    7: {'target_speed': 1.5, 'num_obstacles': 2, 'success_distance': 1.0, 'steps': 1200000, 'lr': 1e-4},
    8: {'target_speed': 1.5, 'num_obstacles': 3, 'success_distance': 1.0, 'steps': 1200000, 'lr': 1e-4},
    9: {'target_speed': 1.5, 'num_obstacles': 4, 'success_distance': 1.0, 'steps': 1500000, 'lr': 1e-4},
    10: {'target_speed': 1.5, 'num_obstacles': 8, 'success_distance': 1.0, 'steps': 2000000, 'lr': 8e-5},
    11: {'target_speed': 1.5, 'num_obstacles': 12, 'success_distance': 1.0, 'steps': 2000000, 'lr': 5e-5},
    12: {'target_speed': 1.5, 'num_obstacles': 16, 'success_distance': 1.0, 'steps': 3000000, 'lr': 5e-5},
}

class IntegratedPursuitEnv(gym.Env):
    def __init__(self, stage=12, fixed_scene=None):
        super().__init__()
        self.stage = stage
        self.config = STAGE_CONFIGS.get(stage, STAGE_CONFIGS[12])
        self.max_steps = 800
        self.best_distance = float('inf')
        self.lidar_num_rays = 16
        self.lidar_max_range = 10.0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(33,), dtype=np.float32)
        self.stall_steps = 0
        self.fixed_scene = fixed_scene
        self.obstacle_data = []
        self.reset()

    def _generate_fixed_scene(self, scene_name):
        obs_xml = ""
        self.obstacle_data = []
        
        if scene_name == "empty":
            pass
        elif scene_name == "single_obstacle":
            pos = [2, 0]
            size = 0.8
            obs_xml += f'<geom name="obs0" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
            self.obstacle_data.append({'pos': np.array(pos), 'size': size})
        elif scene_name == "narrow_passage":
            pos1 = [1, 1.5]
            size1 = 0.6
            pos2 = [1, -1.5]
            size2 = 0.6
            obs_xml += f'<geom name="obs0" type="box" pos="{pos1[0]} {pos1[1]} 0.5" size="{size1} {size1} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
            obs_xml += f'<geom name="obs1" type="box" pos="{pos2[0]} {pos2[1]} 0.5" size="{size2} {size2} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
            self.obstacle_data.append({'pos': np.array(pos1), 'size': size1})
            self.obstacle_data.append({'pos': np.array(pos2), 'size': size2})
        elif scene_name == "intercept":
            angles = np.linspace(-0.8, 0.8, 5)
            for i, angle in enumerate(angles):
                x = 3
                y = angle * 3
                size = 0.5
                obs_xml += f'<geom name="obs{i}" type="box" pos="{x} {y} 0.5" size="{size} {size} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
                self.obstacle_data.append({'pos': np.array([x, y]), 'size': size})
        elif scene_name == "general":
            positions = [
                [-7, -7], [7, -7], [-7, 7], [7, 7],  # 四个角落
                [-5, -2], [5, 2], [-5, 2], [5, -2],  # 中间偏外
                [-2, -5], [2, 5], [-2, 5], [2, -5],  # 另一个方向
                [0, -3], [0, 3], [-3, 0], [3, 0]      # 中心轴附近
            ]
            sizes = [0.5] * 16  # 统一大小
            for i, (pos, size) in enumerate(zip(positions, sizes)):
                obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
                self.obstacle_data.append({'pos': np.array(pos), 'size': size})
        return obs_xml

    def _generate_random_xml(self):
        if self.fixed_scene:
            obs_xml = self._generate_fixed_scene(self.fixed_scene)
        else:
            num_obs = self.config['num_obstacles']
            obs_xml = ""
            self.obstacle_data = []
            for i in range(num_obs):
                for _ in range(500):
                    size_min = 0.4
                    size_max = 0.9
                    pos = np.random.uniform(-7.5, 7.5, 2)
                    size = np.random.uniform(size_min, size_max)
                    overlap = any(np.linalg.norm(pos - o['pos']) < (size + o['size'] + 1.0) for o in self.obstacle_data)
                    if np.linalg.norm(pos) >= 4.0 and not overlap:
                        obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.3 0.3 0.35 1" friction="0.8 0.05 0.01"/>\n'
                        self.obstacle_data.append({'pos': pos, 'size': size})
                        break
        
        wall_xml = ""
        if self.stage >= 5:
            wall_xml = """
            <geom name="wall_n" type="box" pos="0 10 0.5" size="10.5 0.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            <geom name="wall_s" type="box" pos="0 -10 0.5" size="10.5 0.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            <geom name="wall_e" type="box" pos="10 0 0.5" size="0.5 10.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            <geom name="wall_w" type="box" pos="-10 0 0.5" size="0.5 10.5 0.5" rgba="0.2 0.2 0.25 1" friction="0.8 0.05 0.01"/>
            """
            
        return f"""
<mujoco>
    <option timestep="0.01" gravity="0 0 -9.81"/>
    <visual>
        <headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/>
    </visual>
    <worldbody>
        <geom name="floor" type="plane" size="20 20 0.1" rgba="0.85 0.85 0.85 1" friction="1 0.05 0.0001"/>
        <geom name="grid_x" type="box" pos="0 0 0.02" size="20 0.02 0.02" rgba="0.6 0.6 0.6 0.2" contype="0" conaffinity="0"/>
        <geom name="grid_y" type="box" pos="0 0 0.02" size="0.02 20 0.02" rgba="0.6 0.6 0.6 0.2" contype="0" conaffinity="0"/>
        {wall_xml} {obs_xml}
        <body name="pursuer" pos="0 0 0.2">
            <joint name="p_x" type="slide" axis="1 0 0"/><joint name="p_y" type="slide" axis="0 1 0"/><joint name="p_z" type="hinge" axis="0 0 1"/>
            <geom name="pursuer_body" type="box" size="0.5 0.3 0.2" rgba="0.9 0.2 0.2 1" friction="0.9 0.1 0.01"/>
        </body>
        <body name="target" pos="0 0 0.2">
            <joint name="t_x" type="slide" axis="1 0 0"/><joint name="t_y" type="slide" axis="0 1 0"/><joint name="t_z" type="hinge" axis="0 0 1"/>
            <geom name="target_body" type="box" size="0.5 0.3 0.2" rgba="0.2 0.4 0.9 1" friction="0.9 0.1 0.01"/>
        </body>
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
        
        # ========== 修改后的蓝车强制移动逻辑 ==========
        if self.config['target_speed'] > 0:
            tp = self.data.qpos[3:5].copy()  # 蓝车当前位置
            pp = self.data.qpos[0:2].copy()  # 红车当前位置
            
            # 1. 逃离红车的力（吸引力？其实是排斥力）
            flee_dir = (tp - pp) / (np.linalg.norm(tp - pp) + 1e-6)
            flee_force = flee_dir * 1.5  # 逃离系数
            
            # 2. 障碍物排斥力
            obstacle_force = np.zeros(2)
            for obs in self.obstacle_data:
                diff = tp - obs['pos']
                dist = np.linalg.norm(diff)
                if dist < 3.0:  # 障碍物影响范围
                    # 距离越近，排斥力越大
                    magnitude = (3.0 - dist) * 2.0
                    obstacle_force += (diff / (dist + 1e-6)) * magnitude
            
            # 3. 墙壁排斥力
            wall_force = np.zeros(2)
            wall_margin = 2.0  # 墙壁安全距离
            # 左墙
            if tp[0] < -8.0 + wall_margin:
                wall_force[0] += (8.0 - abs(tp[0])) * 3.0
            # 右墙
            if tp[0] > 8.0 - wall_margin:
                wall_force[0] -= (tp[0] - (8.0 - wall_margin)) * 3.0
            # 下墙
            if tp[1] < -8.0 + wall_margin:
                wall_force[1] += (8.0 - abs(tp[1])) * 3.0
            # 上墙
            if tp[1] > 8.0 - wall_margin:
                wall_force[1] -= (tp[1] - (8.0 - wall_margin)) * 3.0
            
            # 4. 随机扰动（避免陷入局部极小值）
            random_force = np.zeros(2)
            if np.random.rand() < 0.05:  # 5%的概率添加随机力
                random_force = np.random.uniform(-0.5, 0.5, 2)
            
            # 合成最终方向
            total_force = flee_force + obstacle_force + wall_force + random_force
            force_norm = np.linalg.norm(total_force)
            if force_norm > 1e-6:
                final_dir = total_force / force_norm
            else:
                final_dir = flee_dir  # 保底方向
            
            # 设置蓝车速度
            target_speed = self.config['target_speed']
            self.data.qvel[3:5] = target_speed * final_dir
            
            # 蓝车转向（朝向运动方向）
            target_angle = np.arctan2(final_dir[1], final_dir[0])
            angle_diff = (target_angle - self.data.qpos[5] + np.pi) % (2*np.pi) - np.pi
            self.data.qvel[5] = np.clip(angle_diff * 3.0, -3.0, 3.0)
        # =============================================

        mujoco.mj_step(self.model, self.data)
        obs = self._get_obs()
        dist = np.linalg.norm(self.data.qpos[3:5] - self.data.qpos[0:2])
        success = dist <= self.config['success_distance']
        collided = self._check_coll()
        
        df = self.prev_distance - dist
        reward = df * 40.0
        if success:
            reward += 3000.0
        if collided:
            reward -= 500.0
        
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
        
        if self.fixed_scene == "general":
            # 调整初始位置，让红车不要背对墙壁
            p_p = np.array([-6, -6])  # 从角落向里移一点
            t_p = np.array([6, 6])     # 蓝车也相应调整
        else:
            # 其他场景也调整一下，让红车面向蓝车
            p_p = np.array([-6, 0])    # 从-8改为-6
            t_p = np.array([6, 0])
        
        # 设置红车朝向蓝车
        direction_to_target = (t_p - p_p) / (np.linalg.norm(t_p - p_p) + 1e-6)
        self.data.qpos[2] = np.arctan2(direction_to_target[1], direction_to_target[0])  # 红车朝向蓝车
        
        self.data.qpos[0:2], self.data.qpos[3:5] = p_p, t_p
        self.data.qpos[5] = 0.0  # 蓝车初始朝向
        
        # 设置蓝车初始速度指向远离红车的方向
        direction = (t_p - p_p) / (np.linalg.norm(t_p - p_p) + 1e-6)
        self.data.qvel[3:5] = self.config['target_speed'] * direction
        
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.stall_steps = 0
        self.prev_distance = self.best_distance = np.linalg.norm(t_p - p_p)
        return self._get_obs(), {}


# ==================== 可视化主函数 ====================
def visualize():
    print("🎮 开始可视化运行...")
    
    model_path = "models/best_stage_12_safe/best_model7"
    norm_path = "models/best_stage_12_safe/best_vec_normalize7.pkl"
    
    # 只录制最后一个环境
    scene_name = "general"
    scene_desc = "一般环境（16障碍物-分散布局）"
    repeats = 5
    
    print(f"\n📹 场景: {scene_desc}")
    
    for rep in range(repeats):
        print(f"  第 {rep+1}/{repeats} 次...")
        
        # 创建环境
        env = make_vec_env(lambda: IntegratedPursuitEnv(stage=12, fixed_scene=scene_name), n_envs=1)
        
        try:
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False
        except:
            pass
        
        # 加载模型
        model = PPO.load(model_path, env=env)
        
        # 获取底层环境
        raw_env = env.envs[0].unwrapped
        
        # 重置环境
        obs = env.reset()
        
        # 先弹出窗口
        with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
            print(f"    ⏳ 窗口已弹出，等待10秒调整视角（第{rep+1}次）...")
            for i in range(10, 0, -1):
                print(f"    {i}...")
                time.sleep(1)
            
            print(f"    🎬 开始运行！")
            
            done = False
            step_count = 0
            success = False
            
            while not done and step_count < 800 and viewer.is_running():
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, info = env.step(action)
                viewer.sync()
                time.sleep(0.012)
                step_count += 1
                
                if done:
                    success = info[0]['is_success']
                    break
            
            result = "成功" if success else "失败"
            print(f"    结果: {result}, 步数: {step_count}")
        
        # 每局之间暂停2秒
        time.sleep(2)

if __name__ == "__main__":
    visualize()