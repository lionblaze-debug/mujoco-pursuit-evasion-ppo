import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import os
import warnings
import signal
import sys
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CallbackList
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy

warnings.filterwarnings("ignore")

# ==================== 基础配置 ====================
STAGE_CONFIG = {
    'target_speed': 1.5,
    'num_obstacles': 16,
    'success_distance': 1.0,
    'steps': 3000000,
    'lr': 5e-5
}

# ==================== 迷宫环境 ====================
class MazeEnv(gym.Env):
    """
    以一定概率生成迷宫布局（弯曲通道），其余时间生成常规随机障碍物。
    """
    def __init__(self, stage=12, maze_prob=0.3):
        super().__init__()
        self.stage = stage
        self.config = STAGE_CONFIG
        self.max_steps = 1200
        self.best_distance = float('inf')
        self.lidar_num_rays = 16
        self.lidar_max_range = 10.0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(33,), dtype=np.float32)
        
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.stall_steps = 0
        self.current_target_speed = 0.0
        self.start_dist = None
        self.maze_prob = maze_prob
        self.reset()

    def _generate_random_xml(self):
        if np.random.rand() < self.maze_prob:
            return self._generate_maze_xml()
        else:
            return self._generate_regular_xml()

    def _generate_regular_xml(self):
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
                    obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
                    self.obstacle_data.append({'pos': pos, 'size': size})
                    break
        wall_xml = self._get_wall_xml()
        return self._build_mujoco_xml(wall_xml, obs_xml)

    def _generate_maze_xml(self):
        """
        生成一个简单迷宫：由一系列障碍物组成的弯曲通道。
        这里生成三个并排的长条形障碍物，中间形成通道，并随机弯曲。
        """
        obs_xml = ""
        self.obstacle_data = []
        # 通道参数
        wall_length = 8.0
        wall_width = 0.5
        channel_width = 1.2  # 足够车通过（车宽约0.6）
        num_segments = 3
        segment_offsets = np.cumsum([0, wall_length * 0.8, wall_length * 0.8])
        # 随机弯曲方向：0=直线，1=左弯，2=右弯
        bends = np.random.choice([0, 1, 2], size=num_segments-1)
        # 生成每一段的两侧墙壁
        for seg in range(num_segments):
            x_center = segment_offsets[seg] - 4.0
            if seg == 0:
                y_center = 0.0
            else:
                prev_bend = bends[seg-1]
                if prev_bend == 1:  # 左弯
                    y_center = -1.0 * seg
                elif prev_bend == 2:  # 右弯
                    y_center = 1.0 * seg
                else:
                    y_center = 0.0
            # 左侧墙
            left_x = x_center
            left_y = y_center + channel_width/2 + wall_width/2
            obs_xml += f'<geom name="maze_left_{seg}" type="box" pos="{left_x} {left_y} 0.5" size="{wall_length/2} {wall_width/2} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            self.obstacle_data.append({'pos': np.array([left_x, left_y]), 'size': wall_length/2})
            # 右侧墙
            right_x = x_center
            right_y = y_center - channel_width/2 - wall_width/2
            obs_xml += f'<geom name="maze_right_{seg}" type="box" pos="{right_x} {right_y} 0.5" size="{wall_length/2} {wall_width/2} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            self.obstacle_data.append({'pos': np.array([right_x, right_y]), 'size': wall_length/2})
        # 在通道两端各加一些随机障碍物（凑够数量）
        remaining = self.config['num_obstacles'] - 2 * num_segments
        for i in range(remaining):
            for _ in range(500):
                size = np.random.uniform(0.4, 0.9)
                pos = np.random.uniform(-7.5, 7.5, 2)
                overlap = any(np.linalg.norm(pos - o['pos']) < (size + o['size'] + 1.0) for o in self.obstacle_data)
                if np.linalg.norm(pos) >= 4.0 and not overlap:
                    obs_xml += f'<geom name="extra{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
                    self.obstacle_data.append({'pos': pos, 'size': size})
                    break
        wall_xml = self._get_wall_xml()
        return self._build_mujoco_xml(wall_xml, obs_xml)

    def _get_wall_xml(self):
        return """
        <geom name="wall_n" type="box" pos="0 10 0.5" size="10.5 0.5 0.5" rgba="0.3 0.4 0.5 1"/>
        <geom name="wall_s" type="box" pos="0 -10 0.5" size="10.5 0.5 0.5" rgba="0.3 0.4 0.5 1"/>
        <geom name="wall_e" type="box" pos="10 0 0.5" size="0.5 10.5 0.5" rgba="0.3 0.4 0.5 1"/>
        <geom name="wall_w" type="box" pos="-10 0 0.5" size="0.5 10.5 0.5" rgba="0.3 0.4 0.5 1"/>
        """

    def _build_mujoco_xml(self, wall_xml, obs_xml):
        return f"""
<mujoco>
    <option timestep="0.01" gravity="0 0 -9.81"/>
    <worldbody>
        <geom name="floor" type="plane" size="20 20 0.1" rgba="0.8 0.9 0.8 1" friction="1 0.05 0.0001"/>
        {wall_xml}
        {obs_xml}
        <body name="pursuer" pos="0 0 0.2">
            <joint name="p_x" type="slide" axis="1 0 0"/><joint name="p_y" type="slide" axis="0 1 0"/><joint name="p_z" type="hinge" axis="0 0 1"/>
            <geom name="pursuer_body" type="box" size="0.5 0.3 0.2" rgba="1 0 0 1"/>
        </body>
        <body name="target" pos="0 0 0.2">
            <joint name="t_x" type="slide" axis="1 0 0"/><joint name="t_y" type="slide" axis="0 1 0"/><joint name="t_z" type="hinge" axis="0 0 1"/>
            <geom name="target_body" type="box" size="0.5 0.3 0.2" rgba="0 0 1 1"/>
        </body>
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

        # 蓝车逃逸逻辑
        if self.config['target_speed'] > 0:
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

        # 奖励函数（沿用之前优化过的版本）
        df = self.prev_distance - dist
        base_dist_reward = df * 40.0
        lidar_data = obs[15:31]
        min_lidar = np.min(lidar_data)
        front_cone = min(lidar_data[0], lidar_data[1], lidar_data[15])
        align_weight = np.clip((front_cone - 0.1) / 0.2, 0.0, 1.0)
        alignment = np.dot(self.p_f, obs[4:6])
        alignment_reward = alignment * 5.0 * align_weight
        if alignment > 0.8:
            alignment_reward += np.linalg.norm(obs[8:10]) * 2.5 * align_weight
        warning_zone = 0.12
        obstacle_penalty = 30.0 * (warning_zone - min_lidar) if min_lidar < warning_zone else 0.0
        left_dist = min(lidar_data[11], lidar_data[12], lidar_data[13])
        right_dist = min(lidar_data[3], lidar_data[4], lidar_data[5])
        speed = np.linalg.norm(self.data.qvel[0:2])
        side_threshold = 0.22
        base_side_penalty = 30.0
        side_penalty = 0.0
        speed_factor = 1.0 + 0.2 * speed
        if left_dist < side_threshold:
            side_penalty += base_side_penalty * speed_factor * (side_threshold - left_dist)
        if right_dist < side_threshold:
            side_penalty += base_side_penalty * speed_factor * (side_threshold - right_dist)
        safe_threshold = 0.42
        safety_reward = 0.0
        if left_dist > safe_threshold and right_dist > safe_threshold:
            safety_reward = 2.5 * (min(left_dist, right_dist) - safe_threshold)
            safety_reward = min(safety_reward, 1.5)
        turn_reward = 0.0
        turn_angular_speed = abs(self.data.qvel[2])
        if turn_angular_speed > 0.5 and left_dist > 0.3 and right_dist > 0.3:
            turn_reward = 0.3 * turn_angular_speed
        if abs(df) < 0.01 and dist > 1.5:
            self.stall_steps += 1
        else:
            self.stall_steps = 0
        stall_penalty = 5.0 if self.stall_steps > 20 else 0.0
        time_turn_penalty = -0.3 - abs(action[1]) * 1.0
        action_change_penalty = -0.5 * abs(action[1] - self.prev_action[1])
        narrow_threshold = 0.4
        channel_reward = 0.0
        if left_dist < narrow_threshold and right_dist < narrow_threshold and \
           front_cone > 1.2 * max(left_dist, right_dist) and \
           alignment > 0.7 and action[0] > 0.0:
            channel_reward = 1.0 * (narrow_threshold - min(left_dist, right_dist))
            channel_reward = min(channel_reward, 0.5)
        target_dir = obs[4:6]
        lateral = np.cross(self.p_f, target_dir)
        detour_reward = 0.2 * abs(lateral) if front_cone < 0.3 else 0.0
        front_factor = np.clip(front_cone / 0.3, 0.2, 1.0)
        dist_reward = base_dist_reward * front_factor
        success_reward = 3000.0 + (self.max_steps - self.steps) * 2.0 if success else 0.0
        collision_penalty = 0.0
        if collided:
            if self.steps < 20:
                collision_penalty = -500 * (20 - self.steps) / 20
            collision_penalty -= 500.0
        reward = (dist_reward + alignment_reward - obstacle_penalty - stall_penalty +
                  time_turn_penalty + action_change_penalty + channel_reward +
                  detour_reward + success_reward + collision_penalty -
                  side_penalty + safety_reward + turn_reward)

        self.prev_action = action.copy()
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
        for _ in range(1000):
            p_p, t_p = np.random.uniform(-8, 8, 2), np.random.uniform(-8, 8, 2)
            dist_init = np.linalg.norm(t_p - p_p)
            if not (10.0 < dist_init < 14.0):
                continue
            overlap = any(np.linalg.norm(p_p-o['pos']) < o['size']+0.8 or np.linalg.norm(t_p-o['pos']) < o['size']+0.8 for o in self.obstacle_data)
            if not overlap:
                break
        else:
            dist_init = 11.0
        self.data.qpos[0:2], self.data.qpos[3:5] = p_p, t_p
        self.data.qpos[2], self.data.qpos[5] = np.random.uniform(0, 2*np.pi), 0.0
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.stall_steps = 0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.prev_distance = self.best_distance = dist_init
        self.start_dist = dist_init
        return self._get_obs(), {}


# ==================== 自定义EvalCallback，同时基于奖励和成功率保存最佳模型 ====================
class EvalWithNormCallback(EvalCallback):
    def __init__(self, *args, norm_save_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_save_path = norm_save_path
        self.best_success_rate = -np.inf

    def _on_step(self) -> bool:
        # 当达到评估频率时，手动评估并记录 success
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # 保存当前训练状态
            self._log_info()
            # 手动评估，收集成功信息
            successes = []
            def callback(locals_, globals_):
                if locals_['dones'][0]:  # 单个环境
                    info = locals_['infos'][0]
                    successes.append(info.get('is_success', False))
            # 调用 evaluate_policy，注意 deterministic=True
            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True,
                render=False,
                callback=callback,
                return_episode_rewards=True,
                warn=False
            )
            mean_reward = np.mean(episode_rewards)
            success_rate = np.mean(successes) if successes else 0.0

            # 记录日志
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/success_rate", float(success_rate))
            self.logger.record("eval/mean_ep_length", np.mean(episode_lengths))
            self.logger.dump(self.num_timesteps)

            # 基于奖励保存最佳模型
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                # 保存模型
                path = os.path.join(self.best_model_save_path, "best_model")
                self.model.save(path)
                if self.norm_save_path is not None and isinstance(self.training_env, VecNormalize):
                    norm_path = os.path.join(self.norm_save_path, "best_vec_normalize.pkl")
                    self.training_env.save(norm_path)
                    print(f"📊 基于奖励的最佳模型已保存至 {path}.zip 和 {norm_path}")

            # 基于成功率保存最佳模型
            if success_rate > self.best_success_rate:
                self.best_success_rate = success_rate
                path_sr = os.path.join(self.best_model_save_path, "best_model_sr")
                self.model.save(path_sr)
                if self.norm_save_path is not None and isinstance(self.training_env, VecNormalize):
                    norm_path_sr = os.path.join(self.norm_save_path, "best_sr_vec_normalize.pkl")
                    self.training_env.save(norm_path_sr)
                    print(f"🏆 基于成功率的最佳模型已保存至 {path_sr}.zip 和 {norm_path_sr}")

        return True


# ==================== 课程学习回调 ====================
class CurriculumCallback(BaseCallback):
    def __init__(self, initial_prob=0.3, final_prob=0.5, total_timesteps=8_000_000):
        super().__init__()
        self.initial_prob = initial_prob
        self.final_prob = final_prob
        self.total_timesteps = total_timesteps
    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / self.total_timesteps)
        current_prob = self.initial_prob + (self.final_prob - self.initial_prob) * progress
        for env in self.training_env.envs:
            env.unwrapped.maze_prob = current_prob
        return True

# ==================== 熵系数衰减回调 ====================
class EntropyCoeffCallback(BaseCallback):
    def __init__(self, initial_ent=0.0002, final_ent=0.00005, total_timesteps=8_000_000):
        super().__init__()
        self.initial_ent = initial_ent
        self.final_ent = final_ent
        self.total_timesteps = total_timesteps
    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / self.total_timesteps)
        current_ent = self.initial_ent + (self.final_ent - self.initial_ent) * progress
        self.model.ent_coef = current_ent
        return True

# ==================== 训练主函数 ====================
def train_maze():
    print("🚀 启动迷宫环境训练（基于 best_model7 微调）...")
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # 训练环境（16并行，初始 maze_prob=0.3）
    train_env = make_vec_env(lambda: MazeEnv(stage=12, maze_prob=0.3), n_envs=16)

    # 加载归一化统计（best_model7 的统计）
    try:
        train_env = VecNormalize.load("models/best_stage_12_safe/best_vec_normalize7.pkl", train_env)
        train_env.training = True
        train_env.norm_reward = True
        print("✅ 成功加载归一化统计")
    except Exception as e:
        print(f"⚠️ 未找到归一化统计，将重新创建: {e}")
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 评估环境（纯一般环境，maze_prob=0.0）
    eval_env = make_vec_env(lambda: MazeEnv(stage=12, maze_prob=0.0), n_envs=1)
    eval_env = VecNormalize.load("models/best_stage_12_safe/best_vec_normalize7.pkl", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    # 学习率调度
    lr_schedule = lambda progress_remaining: 3e-8 + (3e-7 - 3e-8) * progress_remaining

    custom_objects = {
        'learning_rate': lr_schedule,
        'clip_range': 0.15,
        'max_grad_norm': 1.0,
        'n_steps': 2048,
        'target_kl': 0.01,
    }

    model_path = "models/best_stage_12_safe/best_model7"
    if not os.path.exists(model_path + ".zip"):
        print(f"❌ 未找到原最佳模型 {model_path}.zip")
        return
    print(f"📥 正在加载原模型: {model_path}")
    model = PPO.load(model_path, env=train_env, custom_objects=custom_objects)
    model.ent_coef = 0.0002

    total_timesteps = 8_000_000  # 800万步

    curriculum_cb = CurriculumCallback(initial_prob=0.3, final_prob=0.5, total_timesteps=total_timesteps)
    entropy_cb = EntropyCoeffCallback(initial_ent=0.0002, final_ent=0.00005, total_timesteps=total_timesteps)

    # 使用自定义EvalCallback，同时保存奖励和成功率最佳模型
    eval_cb = EvalWithNormCallback(
        eval_env,
        best_model_save_path="models/best_stage_12_maze/",
        log_path="logs/",
        eval_freq=200000,
        n_eval_episodes=1000,
        deterministic=True,
        render=False,
        verbose=1,
        norm_save_path="models/best_stage_12_maze/"
    )
    callback = CallbackList([curriculum_cb, entropy_cb, eval_cb])

    print(f"⏳ 开始训练，总步数: {total_timesteps}（可按 Ctrl+C 安全停止）")

    def signal_handler(sig, frame):
        print("\n🛑 检测到中断，正在保存模型...")
        model.save("models/stage_12_maze_interrupted")
        train_env.save("models/vec_normalize_stage_12_maze_interrupted.pkl")
        print("💾 模型已保存至 models/stage_12_maze_interrupted")
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    model.learn(total_timesteps=total_timesteps, progress_bar=True, callback=callback)

    # 正常结束后保存最终模型
    final_model_path = "models/stage_12_maze"
    model.save(final_model_path)
    train_env.save("models/vec_normalize_stage_12_maze.pkl")
    print(f"💾 最终模型已保存至 {final_model_path}")
    print("🎉 迷宫训练完成！最佳模型位于: models/best_stage_12_maze/ (包含 best_model 和 best_model_sr 及其归一化统计)")

if __name__ == "__main__":
    train_maze()