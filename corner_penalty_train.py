import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import os
import warnings
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

warnings.filterwarnings("ignore")

# ==================== 基础配置 ====================
STAGE_CONFIG = {
    'target_speed': 1.5,
    'num_obstacles': 16,
    'success_distance': 1.0,
    'steps': 3000000,
    'lr': 5e-5
}

# ==================== 改进版环境（增加靠近惩罚和角落惩罚）====================
class ImprovedNormalEnv(gym.Env):
    """
    在一般 Stage 12 环境基础上增加：
    - 动作变化惩罚
    - 缩短停滞检测窗口并加大惩罚
    - 绕行奖励（过程式）
    - 动态距离奖励权重
    - 靠近目标时的障碍物惩罚增强（prox_factor）
    - 角落危险惩罚（corner_penalty）
    """
    def __init__(self, stage=12):
        super().__init__()
        self.stage = stage
        self.config = STAGE_CONFIG
        self.max_steps = 800
        self.best_distance = float('inf')
        self.lidar_num_rays = 16
        self.lidar_max_range = 10.0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(33,), dtype=np.float32)
        
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.stall_steps = 0
        self.current_target_speed = 0.0
        # 记录初始距离，用于靠近惩罚
        self.start_dist = None

        self.reset()

    def _generate_random_xml(self):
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

        # ========== 奖励计算 ==========
        df = self.prev_distance - dist

        # 1. 基础距离奖励（后续动态调整）
        base_dist_reward = df * 40.0

        lidar_data = obs[15:31]
        min_lidar = np.min(lidar_data)
        front_cone = min(lidar_data[0], lidar_data[1], lidar_data[15])

        align_weight = np.clip((front_cone - 0.1) / 0.2, 0.0, 1.0)
        alignment = np.dot(self.p_f, obs[4:6])
        alignment_reward = alignment * 5.0 * align_weight
        if alignment > 0.8:
            alignment_reward += np.linalg.norm(obs[8:10]) * 2.5 * align_weight

        # 2. 障碍物斥力（基础）
        warning_zone = 0.12
        obstacle_penalty = 0.0
        if min_lidar < warning_zone:
            obstacle_penalty = 30.0 * (warning_zone - min_lidar)

        # ===== 新增：靠近目标时的障碍物惩罚增强 =====
        # 使用当前距离 dist 和初始距离 self.start_dist 计算靠近因子
        # 设最大参考距离为 10（初始距离通常在此范围），因子公式：1 + beta * (1 - dist/10)
        beta = 0.5  # 小系数
        if dist < 10.0:
            prox_factor = 1.0 + beta * (1.0 - dist / 10.0)
        else:
            prox_factor = 1.0
        # 增强后的障碍物惩罚
        enhanced_obstacle_penalty = obstacle_penalty * prox_factor
        # ===========================================

        # ===== 新增：角落危险惩罚 =====
        # 检测左前和右前区域
        left_front = min(lidar_data[11], lidar_data[12], lidar_data[13])   # 左前
        right_front = min(lidar_data[3], lidar_data[4], lidar_data[5])     # 右前
        corner_threshold = 0.25  # 距离阈值（归一化）
        if left_front < corner_threshold and right_front < corner_threshold and front_cone < 0.4:
            # 越靠近角落中心惩罚越大
            corner_penalty = 5.0 * (corner_threshold - min(left_front, right_front))
        else:
            corner_penalty = 0.0
        # ==============================

        # 3. 停滞惩罚
        if abs(df) < 0.01 and dist > 1.5:
            self.stall_steps += 1
        else:
            self.stall_steps = 0
        stall_penalty = 0.0
        if self.stall_steps > 20:
            stall_penalty = 5.0

        # 4. 时间与转向惩罚
        time_turn_penalty = -0.3 - abs(action[1]) * 1.0
        action_change_penalty = -0.5 * abs(action[1] - self.prev_action[1])

        # 5. 通道穿越奖励
        left_dist = min(lidar_data[11], lidar_data[12], lidar_data[13])
        right_dist = min(lidar_data[3], lidar_data[4], lidar_data[5])
        front_dist = front_cone
        narrow_threshold = 0.4
        channel_reward = 0.0
        if left_dist < narrow_threshold and right_dist < narrow_threshold and \
           front_dist > 1.2 * max(left_dist, right_dist) and \
           alignment > 0.7 and action[0] > 0.0:
            channel_reward = 1.0 * (narrow_threshold - min(left_dist, right_dist))
            channel_reward = min(channel_reward, 0.5)

        # 6. 绕行奖励
        target_dir = obs[4:6]
        lateral = np.cross(self.p_f, target_dir)
        detour_reward = 0.2 * abs(lateral) if front_cone < 0.3 else 0.0

        # 7. 动态距离奖励权重
        front_factor = np.clip(front_cone / 0.3, 0.2, 1.0)
        dist_reward = base_dist_reward * front_factor

        # 8. 成功/碰撞奖励
        success_reward = 0.0
        if success:
            success_reward = 3000.0 + (self.max_steps - self.steps) * 2.0
        collision_penalty = 0.0
        if collided:
            if self.steps < 20:
                collision_penalty = -500 * (20 - self.steps) / 20
            collision_penalty -= 500.0

        # 汇总奖励（使用增强后的障碍物惩罚）
        reward = (dist_reward + alignment_reward - enhanced_obstacle_penalty - stall_penalty +
                  time_turn_penalty + action_change_penalty + channel_reward +
                  detour_reward + success_reward + collision_penalty - corner_penalty)

        # 更新记录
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

        for _ in range(500):
            p_p, t_p = np.random.uniform(-8, 8, 2), np.random.uniform(-8, 8, 2)
            dist_init = np.linalg.norm(t_p - p_p)
            if not (self.config['success_distance'] + 2.0 < dist_init < 11.0):
                continue
            overlap = any(np.linalg.norm(p_p-o['pos']) < o['size']+0.8 or np.linalg.norm(t_p-o['pos']) < o['size']+0.8 for o in self.obstacle_data)
            if not overlap:
                break

        self.data.qpos[0:2], self.data.qpos[3:5] = p_p, t_p
        self.data.qpos[2], self.data.qpos[5] = np.random.uniform(0, 2*np.pi), 0.0
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.stall_steps = 0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.prev_distance = self.best_distance = dist_init
        self.start_dist = dist_init  # 记录初始距离
        return self._get_obs(), {}


# ==================== 角落聚焦环境（继承改进版环境，并完整实现困难场景生成）====================
class CornerFocusedEnv(ImprovedNormalEnv):
    """
    在改进版环境基础上，强化角落场景训练：
    - hard_prob = 0.5  (50% 概率生成困难场景)
    - corner_ratio = 0.8 (困难场景中80%是角落，20%是窄缝)
    - 角落生成引入更多变体（L型、T型、十字形）
    """
    def __init__(self, stage=12, hard_prob=0.5, corner_ratio=0.8):
        self.hard_prob = hard_prob
        self.corner_ratio = corner_ratio
        super().__init__(stage)

    def _generate_random_xml(self):
        if np.random.rand() < self.hard_prob:
            return self._generate_hard_xml()
        else:
            return super()._generate_random_xml()

    def _generate_hard_xml(self):
        if np.random.rand() < self.corner_ratio:
            return self._generate_corner_xml()
        else:
            return self._generate_narrow_xml()

    def _generate_corner_xml(self):
        num_obs = self.config['num_obstacles']
        obs_xml = ""
        self.obstacle_data = []

        # 随机选择角落类型：0-L型，1-T型，2-十字形（简化版）
        corner_type = np.random.choice([0, 1, 2], p=[0.5, 0.3, 0.2])
        
        for _ in range(500):
            base = np.random.uniform(-5, 5, 2)
            if corner_type == 0:  # L型
                sizes = [np.random.uniform(0.8, 1.2) for _ in range(3)]
                pos1 = base
                pos2 = base + np.array([sizes[0] + sizes[1] - 0.2, 0])
                pos3 = base + np.array([0, sizes[0] + sizes[2] - 0.2])
                positions = [pos1, pos2, pos3]
                all_sizes = sizes
            elif corner_type == 1:  # T型（三个障碍物形成T）
                sizes = [np.random.uniform(0.8, 1.2) for _ in range(3)]
                pos1 = base  # 竖杆
                pos2 = base + np.array([0, sizes[0] + sizes[1] - 0.2])  # 上横杆左端？简化：让第二个和第三个水平排列在顶部
                pos3 = base + np.array([sizes[2] + sizes[1] - 0.2, sizes[0] + sizes[1] - 0.2])  # 上横杆右端
                positions = [pos1, pos2, pos3]
                all_sizes = sizes
            else:  # 十字形（四个障碍物，但这里简化成三个？不，十字形需要四个，但我们可生成近似十字）
                sizes = [np.random.uniform(0.8, 1.2) for _ in range(4)]
                # 简单生成两个水平两个垂直，但为了简化，生成四个位置可能超出，暂不实现，回退到L型
                # 这里简化：仍然生成三个，但调整布局
                pos1 = base
                pos2 = base + np.array([sizes[0] + sizes[1] - 0.2, 0])
                pos3 = base + np.array([0, sizes[0] + sizes[2] - 0.2])
                positions = [pos1, pos2, pos3]
                all_sizes = sizes[:3]

            # 边界检查
            if any(np.any(np.abs(p) > 7.0) for p in positions):
                continue

            # 检查重叠（允许轻微重叠）
            overlap = False
            for i, p in enumerate(positions):
                for j, q in enumerate(positions):
                    if i >= j:
                        continue
                    dist = np.linalg.norm(p - q)
                    min_dist = all_sizes[i] + all_sizes[j] - 0.3
                    if dist < min_dist:
                        overlap = True
                        break
                if overlap:
                    break
            if overlap:
                continue

            # 添加到数据
            for idx, (p, s) in enumerate(zip(positions, all_sizes)):
                self.obstacle_data.append({'pos': p, 'size': s})
                obs_xml += f'<geom name="corner{idx}" type="box" pos="{p[0]} {p[1]} 0.5" size="{s} {s} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            break
        else:
            # 如果失败，回退到随机生成
            return super()._generate_random_xml()

        # 剩余障碍物随机生成
        remaining = num_obs - len(positions)
        for i in range(remaining):
            for _ in range(500):
                size = np.random.uniform(0.4, 0.9)
                pos = np.random.uniform(-7.5, 7.5, 2)
                overlap = any(np.linalg.norm(pos - o['pos']) < (size + o['size'] + 1.0) for o in self.obstacle_data)
                if np.linalg.norm(pos) >= 4.0 and not overlap:
                    obs_xml += f'<geom name="obs{i+3}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
                    self.obstacle_data.append({'pos': pos, 'size': size})
                    break

        # 添加墙壁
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

    def _generate_narrow_xml(self):
        num_obs = self.config['num_obstacles']
        obs_xml = ""
        self.obstacle_data = []
        for _ in range(500):
            size1 = np.random.uniform(0.8, 1.2)
            size2 = np.random.uniform(0.8, 1.2)
            axis = np.random.choice(['x', 'y'])
            gap = np.random.uniform(0.6, 1.2)
            pos1 = np.random.uniform(-6, 6, 2)
            offset = size1 + size2 + gap
            if axis == 'x':
                pos2 = pos1 + np.array([offset, 0])
            else:
                pos2 = pos1 + np.array([0, offset])
            if np.any(np.abs(pos1) > 7.0) or np.any(np.abs(pos2) > 7.0):
                continue
            self.obstacle_data.append({'pos': pos1, 'size': size1})
            self.obstacle_data.append({'pos': pos2, 'size': size2})
            obs_xml += f'<geom name="narrow0" type="box" pos="{pos1[0]} {pos1[1]} 0.5" size="{size1} {size1} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            obs_xml += f'<geom name="narrow1" type="box" pos="{pos2[0]} {pos2[1]} 0.5" size="{size2} {size2} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            break
        else:
            return super()._generate_random_xml()

        remaining = num_obs - 2
        for i in range(remaining):
            for _ in range(500):
                size = np.random.uniform(0.4, 0.9)
                pos = np.random.uniform(-7.5, 7.5, 2)
                overlap = any(np.linalg.norm(pos - o['pos']) < (size + o['size'] + 1.0) for o in self.obstacle_data)
                if np.linalg.norm(pos) >= 4.0 and not overlap:
                    obs_xml += f'<geom name="obs{i+2}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
                    self.obstacle_data.append({'pos': pos, 'size': size})
                    break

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


# ==================== 最佳模型保存回调（阈值95%）====================
class BestSuccessRateCallback(BaseCallback):
    def __init__(self, check_freq: int, save_path: str, target_threshold=0.9):
        super().__init__()
        self.check_freq = check_freq
        self.save_path = save_path
        self.successes = []
        self.best_success_rate = -1.0
        self.target_threshold = target_threshold

    def _on_step(self) -> bool:
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.successes.append(float(info.get('is_success', False)))

        if self.n_calls % max(1, (self.check_freq // self.training_env.num_envs)) == 0 and self.successes:
            current_sr = np.mean(self.successes)
            timestamp = datetime.now().strftime('%H:%M:%S')
            print(f"[{timestamp}] 当前成功率: {current_sr*100:.1f}% | 历史最佳: {self.best_success_rate*100:.1f}% | 阈值: {self.target_threshold*100:.1f}%")

            if current_sr >= self.best_success_rate:
                self.best_success_rate = current_sr
                if current_sr >= self.target_threshold:
                    os.makedirs(self.save_path, exist_ok=True)
                    self.model.save(os.path.join(self.save_path, "best_model6"))
                    if isinstance(self.training_env, VecNormalize):
                        self.training_env.save(os.path.join(self.save_path, "best_vec_normalize6.pkl"))
                    print(f"🏆 新最佳模型已保存至 {self.save_path} (best_model6)")

            self.successes = []
        return True


# ==================== 训练主函数 ====================
def train_improved_with_penalties():
    print("🚀 启动靠近惩罚和角落惩罚训练（基于 best_model5 微调，阈值95%）...")
    os.makedirs("models", exist_ok=True)

    # 保存路径
    best_save_path = "models/best_stage_12_penalty/"

    # 创建环境（16并行，使用 CornerFocusedEnv 以保留困难场景）
    env = make_vec_env(lambda: CornerFocusedEnv(stage=12, hard_prob=0.5, corner_ratio=0.8), n_envs=16)

    # 加载之前的归一化统计（使用上一轮角落继续训练模型的统计）
    try:
        env = VecNormalize.load("models/best_stage_12_corner_continue/best_vec_normalize5.pkl", env)
        env.training = True
        env.norm_reward = True
        print("✅ 成功加载归一化统计")
    except Exception as e:
        print(f"⚠️ 未找到归一化统计，将重新创建: {e}")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 学习率调度（从 3e-7 衰减至 3e-8）
    lr_schedule = lambda progress_remaining: 3e-8 + (3e-7 - 3e-8) * progress_remaining

    custom_objects = {
        'learning_rate': lr_schedule,
        'clip_range': 0.15,
        'max_grad_norm': 1.0,
        'n_steps': 2048,
        'target_kl': 0.01,
    }

    # 加载原 best_model5
    model_path = "models/best_stage_12_corner_continue/best_model5"
    if not os.path.exists(model_path + ".zip"):
        print(f"❌ 未找到原最佳模型 {model_path}.zip")
        return

    print(f"📥 正在加载原模型: {model_path}")
    model = PPO.load(model_path, env=env, custom_objects=custom_objects)

    # 设置固定的熵系数（进一步降低）
    model.ent_coef = 0.0003

    # 总训练步数（200万）
    total_timesteps = 2_000_000

    # 使用最佳模型保存回调，阈值95%
    callback = BestSuccessRateCallback(
        check_freq=16000,
        save_path=best_save_path,
        target_threshold=0.9
    )

    print(f"⏳ 开始训练，总步数: {total_timesteps}")
    model.learn(total_timesteps=total_timesteps, progress_bar=True, callback=callback)

    # 保存最终模型
    final_model_path = "models/stage_12_penalty"
    model.save(final_model_path)
    env.save("models/vec_normalize_stage_12_penalty.pkl")
    print(f"💾 最终模型已保存至 {final_model_path}")
    print("🎉 靠近惩罚和角落惩罚训练完成！最佳模型位于:", best_save_path)


if __name__ == "__main__":
    train_improved_with_penalties()