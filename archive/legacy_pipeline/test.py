import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import mujoco
from datetime import datetime

# ==================== 导入原始环境 ====================
try:
    from pursuit_curriculum import IntegratedPursuitEnv, STAGE_CONFIGS
except ImportError:
    print("❌ 错误：找不到 pursuit_curriculum.py")
    exit(1)

# ==================== 自定义测试环境 ====================
class TestEnv(IntegratedPursuitEnv):
    def __init__(self, stage=12, custom_scene=None, obstacle_count=None):
        # 先保存参数
        self.custom_scene = custom_scene
        self.obstacle_count = obstacle_count
        
        # 调用父类初始化
        super().__init__(stage=stage)
        
    def _generate_random_xml(self):
        # 自定义场景优先
        if self.custom_scene == "L_type":
            return self._generate_L_scene()
        elif self.custom_scene == "T_type":
            return self._generate_T_scene()
        elif self.custom_scene == "narrow":
            return self._generate_narrow_scene()
        elif self.obstacle_count is not None:
            # 指定障碍物数量
            return self._generate_count_scene(self.obstacle_count)
        else:
            return super()._generate_random_xml()
    
    def _generate_count_scene(self, count):
        """生成指定数量的障碍物"""
        num_obs = count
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
                    self.obstacle_data.append({'pos': np.array(pos), 'size': size})
                    break
        
        wall_xml = self._get_wall_xml()
        return self._build_mujoco_xml(wall_xml, obs_xml)
    
    def _generate_L_scene(self):
        # L型障碍物布局
        obs_xml = ""
        self.obstacle_data = []
        
        positions = [
            [-3, -3], [3, 3], [-3, 3], [3, -3],
            [0, -4], [0, 4], [-4, 0], [4, 0],
            [-2, -2], [2, 2], [-2, 2], [2, -2],
        ]
        sizes = [0.6] * 12
        
        for i, (pos, size) in enumerate(zip(positions, sizes)):
            obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            self.obstacle_data.append({'pos': np.array(pos), 'size': size})
        
        wall_xml = self._get_wall_xml()
        return self._build_mujoco_xml(wall_xml, obs_xml)
    
    def _generate_T_scene(self):
        # T型障碍物布局
        obs_xml = ""
        self.obstacle_data = []
        
        positions = [
            [0, 0], [0, 3], [0, -3],
            [3, 0], [-3, 0],
            [2, 2], [-2, 2], [2, -2], [-2, -2],
        ]
        sizes = [0.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        
        for i, (pos, size) in enumerate(zip(positions, sizes)):
            obs_xml += f'<geom name="obs{i}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            self.obstacle_data.append({'pos': np.array(pos), 'size': size})
        
        wall_xml = self._get_wall_xml()
        return self._build_mujoco_xml(wall_xml, obs_xml)
    
    def _generate_narrow_scene(self):
        # 窄通道
        obs_xml = ""
        self.obstacle_data = []
        
        obs_xml += f'<geom name="obs0" type="box" pos="0 2 0.5" size="4 0.3 0.5" rgba="0.5 0.5 0.5 1"/>\n'
        obs_xml += f'<geom name="obs1" type="box" pos="0 -2 0.5" size="4 0.3 0.5" rgba="0.5 0.5 0.5 1"/>\n'
        self.obstacle_data.append({'pos': np.array([0, 2]), 'size': 4})
        self.obstacle_data.append({'pos': np.array([0, -2]), 'size': 4})
        
        positions = [[-5, -5], [5, 5], [-5, 5], [5, -5], [-3, 0], [3, 0]]
        for i, pos in enumerate(positions):
            size = 0.5
            obs_xml += f'<geom name="obs{i+2}" type="box" pos="{pos[0]} {pos[1]} 0.5" size="{size} {size} 0.5" rgba="0.5 0.5 0.5 1"/>\n'
            self.obstacle_data.append({'pos': np.array(pos), 'size': size})
        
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


# ==================== 测试函数 ====================
def test_model():
    print("=" * 60)
    print("best_model7 多环境测试 (500回合/环境)")
    print("=" * 60)
    
    model_path = "models/best_stage_12_safe/best_model7"
    norm_path = "models/best_stage_12_safe/best_vec_normalize7.pkl"
    
    # 测试场景 - 统一使用stage=12保证target_speed=1.5
    scenes = [
        ("无障碍物", 0, "empty"),
        ("2障碍物", 2, "standard"),
        ("4障碍物", 4, "standard"),
        ("8障碍物", 8, "standard"),
        ("12障碍物", 12, "standard"),
        ("16障碍物", 16, "standard"),
        ("L型障碍物", 12, "L_type"),
        ("T型障碍物", 12, "T_type"),
        ("窄通道", 12, "narrow"),
    ]
    
    n_episodes = 500
    results = {}
    
    for scene_name, obs_count, scene_type in scenes:
        print(f"\n📊 测试场景: {scene_name}")
        
        # 创建环境 - 统一使用stage=12
        if scene_type == "standard":
            env = make_vec_env(lambda: TestEnv(stage=12, obstacle_count=obs_count), n_envs=1)
        else:
            env = make_vec_env(lambda: TestEnv(stage=12, custom_scene=scene_type), n_envs=1)
        
        # 加载归一化统计
        try:
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False
            print(f"  ✅ 归一化统计加载成功")
        except Exception as e:
            print(f"  ⚠️ 归一化统计加载失败: {e}")
        
        # 加载模型
        try:
            model = PPO.load(model_path, env=env)
            print(f"  ✅ 模型加载成功")
        except Exception as e:
            print(f"  ❌ 模型加载失败: {e}")
            continue
        
        # 测试
        successes = 0
        success_times = []
        
        for ep in range(n_episodes):
            obs = env.reset()
            steps = 0
            done = False
            
            while not done and steps < 800:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, info = env.step(action)
                steps += 1
            
            if info[0]['is_success']:
                successes += 1
                success_times.append(steps * 0.01)
            
            if (ep + 1) % 100 == 0:
                print(f"    已完成 {ep+1}/{n_episodes} 回合")
        
        success_rate = successes / n_episodes * 100
        avg_time = np.mean(success_times) if success_times else 0
        
        results[scene_name] = {
            'rate': success_rate,
            'time': avg_time,
            'obs_count': obs_count
        }
        
        print(f"  ✅ 成功率: {success_rate:.2f}%")
        print(f"  ⏱️  平均成功时间: {avg_time:.2f}秒")
    
    # 绘制图表
    plot_results(results)
    
    return results


def plot_results(results):
    """绘制成功率和成功时间图表"""
    scene_names = list(results.keys())
    success_rates = [results[name]['rate'] for name in scene_names]
    success_times = [results[name]['time'] for name in scene_names]
    
    # 设置颜色
    colors = ['#4472C4', '#ED7D31', '#A5A5A5', '#FFC000', '#5B9BD5', '#70AD47', 
              '#9467BD', '#D62728', '#2CA02C']
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # 成功率柱状图
    bars1 = ax1.bar(range(len(scene_names)), success_rates, color=colors[:len(scene_names)], 
                    edgecolor='black', alpha=0.8, linewidth=0.5)
    ax1.set_xlabel('环境类型', fontsize=13)
    ax1.set_ylabel('成功率 (%)', fontsize=13)
    ax1.set_title('best_model7 在不同环境中的成功率', fontsize=15, fontweight='bold')
    ax1.set_xticks(range(len(scene_names)))
    ax1.set_xticklabels(scene_names, rotation=45, ha='right', fontsize=10)
    ax1.set_ylim([0, 105])
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上添加数值标签
    for i, (bar, rate) in enumerate(zip(bars1, success_rates)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 成功时间柱状图
    bars2 = ax2.bar(range(len(scene_names)), success_times, color=colors[:len(scene_names)], 
                    edgecolor='black', alpha=0.8, linewidth=0.5)
    ax2.set_xlabel('环境类型', fontsize=13)
    ax2.set_ylabel('平均成功时间 (秒)', fontsize=13)
    ax2.set_title('best_model7 在不同环境中的平均成功时间', fontsize=15, fontweight='bold')
    ax2.set_xticks(range(len(scene_names)))
    ax2.set_xticklabels(scene_names, rotation=45, ha='right', fontsize=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上添加数值标签
    for i, (bar, tm) in enumerate(zip(bars2, success_times)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{tm:.2f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    # 保存图片
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"best_model7_test_{timestamp}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n📸 图表已保存至: {filename}")
    plt.show()


if __name__ == "__main__":
    results = test_model()
    
    # 输出表格格式
    print("\n" + "=" * 80)
    print("📋 测试结果汇总")
    print("=" * 80)
    print("| 环境类型 | 障碍物数量 | 成功率 | 平均成功时间 |")
    print("|----------|------------|--------|--------------|")
    for name, data in results.items():
        print(f"| {name} | {data['obs_count']} | {data['rate']:.2f}% | {data['time']:.2f}秒 |")