import time
import os
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

# ==================== 尝试导入各种环境 ====================
try:
    from pursuit_curriculum import IntegratedPursuitEnv
    NORMAL_ENV_AVAILABLE = True
except ImportError:
    print("⚠️ 警告：找不到 pursuit_curriculum.py，将无法观看一般环境")
    NORMAL_ENV_AVAILABLE = False

try:
    from obstack import BigObstacleEnv
    BIG_ENV_AVAILABLE = True
except ImportError:
    print("⚠️ 警告：找不到 big_obstack.py，将无法观看大型障碍物环境")
    BIG_ENV_AVAILABLE = False

# 改进版环境类（仅用于可能的导入，实际测试中不会用到，但保留以检查）
try:
    from improve_train import ImprovedNormalEnv
    IMPROVED_ENV_AVAILABLE = True
except ImportError:
    try:
        from obstack import ImprovedNormalEnv
        IMPROVED_ENV_AVAILABLE = True
    except ImportError:
        print("⚠️ 警告：找不到 ImprovedNormalEnv，将无法观看改进版模型（但测试仍可使用一般环境）")
        IMPROVED_ENV_AVAILABLE = False

# 困难场景环境类（同样仅用于检查）
try:
    from improve_train import HardNormalEnv
    HARD_ENV_AVAILABLE = True
except ImportError:
    HARD_ENV_AVAILABLE = False


def watch_agent(model_type='normal', model_stage=None, env_type='normal', env_stage=12, num_episodes=20):
    """
    观看指定模型的表现
    model_type: 
        'normal'          - 一般阶段最佳模型 (best_model)
        'big'             - 大型障碍物专项模型 (best_model1)
        'improved'        - 改进版一般模型 (best_model2)
        'hard'            - 困难场景专项模型 (best_model3)
        'corner'          - 角落聚焦专项模型 (best_model4)
        'corner_continue' - 强化角落聚焦专项模型 (best_model5)
        'penalty'         - 靠近惩罚和角落惩罚专项模型 (best_model6)
        'safe'            - 安全绕行专项模型 (best_model7)
        'safe_v2'         - 增强版安全绕行专项模型 (best_model8)
        'continue'        - 融合改进模型 (best_model_continue)
    model_stage: 若 model_type='normal'，指定模型来源阶段 (9-12)
    env_type: 'normal' 一般环境, 'big' 大型障碍物环境
    env_stage: 若 env_type='normal'，指定测试环境阶段 (9-12)
    """
    # 检查环境可用性
    if env_type == 'normal' and not NORMAL_ENV_AVAILABLE:
        print("❌ 无法载入一般环境，请确认 pursuit_curriculum.py 存在")
        return
    if env_type == 'big' and not BIG_ENV_AVAILABLE:
        print("❌ 无法载入大型障碍物环境，请确认 big_obstack.py 存在")
        return

    # 确定模型路径
    if model_type == 'normal':
        if model_stage is None or model_stage < 9 or model_stage > 12:
            print("❌ 一般模型阶段必须在 9-12 之间")
            return
        model_path = f"models/best_stage_{model_stage}/best_model.zip"
        norm_path = f"models/vec_normalize_stage_{model_stage}.pkl"
        model_desc = f"一般 Stage {model_stage} 最佳模型"
    elif model_type == 'big':
        model_path = "models/best_stage_12_big/best_model1.zip"
        norm_path = "models/best_stage_12_big/best_vec_normalize1.pkl"
        model_desc = "大型障碍物专项模型 (best_model1)"
    elif model_type == 'improved':
        model_path = "models/best_stage_12_improved_normal/best_model2.zip"
        norm_path = "models/best_stage_12_improved_normal/best_vec_normalize2.pkl"
        model_desc = "改进版一般模型 (best_model2)"
    elif model_type == 'hard':
        model_path = "models/best_stage_12_hard/best_model3.zip"
        norm_path = "models/best_stage_12_hard/best_vec_normalize3.pkl"
        model_desc = "困难场景专项模型 (best_model3)"
    elif model_type == 'corner':
        model_path = "models/best_stage_12_corner/best_model4.zip"
        norm_path = "models/best_stage_12_corner/best_vec_normalize4.pkl"
        model_desc = "角落聚焦专项模型 (best_model4)"
    elif model_type == 'corner_continue':
        model_path = "models/best_stage_12_corner_continue/best_model5.zip"
        norm_path = "models/best_stage_12_corner_continue/best_vec_normalize5.pkl"
        model_desc = "强化角落聚焦专项模型 (best_model5)"
    elif model_type == 'penalty':
        model_path = "models/best_stage_12_penalty/best_model6.zip"
        norm_path = "models/best_stage_12_penalty/best_vec_normalize6.pkl"
        model_desc = "靠近惩罚和角落惩罚专项模型 (best_model6)"
    elif model_type == 'safe':
        model_path = "models/best_stage_12_safe/best_model7.zip"
        norm_path = "models/best_stage_12_safe/best_vec_normalize7.pkl"
        model_desc = "安全绕行专项模型 (best_model7)"
    elif model_type == 'safe_v2':
        model_path = "models/best_stage_12_safe_v2/best_model8.zip"
        norm_path = "models/best_stage_12_safe_v2/best_vec_normalize8.pkl"
        model_desc = "增强版安全绕行专项模型 (best_model8)"
    elif model_type == 'continue':
        model_path = "models/best_stage_12_continue/best_model.zip"   # EvalCallback 保存的默认文件名
        # 在 test_new_model.py 中修改
        norm_path = "models/vec_normalize_stage_12_continue_interrupted.pkl"      # 最终归一化统计
        model_desc = "融合改进模型 (best_model_continue)"
    else:
        print("❌ 未知模型类型")
        return

    # 确定测试环境
    if env_type == 'normal':
        if env_stage < 9 or env_stage > 12:
            print("❌ 测试环境阶段必须在 9-12 之间")
            return
        env_class = IntegratedPursuitEnv
        env_stage_actual = env_stage
        env_desc = f"一般 Stage {env_stage} ({env_class(stage=env_stage).config['num_obstacles']}个一般大小障碍物)"
    elif env_type == 'big':
        env_class = BigObstacleEnv
        env_stage_actual = 12  # 大型环境内部固定 stage=12
        env_desc = "大型障碍物环境 (16个大型障碍物 0.8~1.5)"
    else:
        print("❌ 未知环境类型")
        return

    print(f"\n👁️ 正在构建测试环境...")
    print(f"🤖 使用模型：{model_desc}")
    print(f"🌍 测试环境：{env_desc}")

    # 创建测试环境
    env = make_vec_env(lambda: env_class(stage=env_stage_actual), n_envs=1)

    try:
        # 载入归一化统计（使用模型对应的统计）
        env = VecNormalize.load(norm_path, env)
        env.training, env.norm_reward = False, False

        # 载入模型
        if os.path.exists(model_path):
            print(f"🏆 成功载入模型: {model_path}")
            model = PPO.load(model_path[:-4], env=env)
        else:
            print(f"❌ 找不到模型文件: {model_path}")
            return

    except Exception as e:
        print(f"❌ 载入文件发生错误: {e}")
        return

    # 提取底层环境
    raw_env = env.envs[0].unwrapped

    # 🚨 定义强制移动的 reset（确保初始位置合理）
    def patched_reset(seed=None, options=None):
        for _ in range(500):
            p_p, t_p = np.random.uniform(-8, 8, 2), np.random.uniform(-8, 8, 2)
            dist_init = np.linalg.norm(t_p - p_p)
            if not (raw_env.config['success_distance'] + 2.0 < dist_init < 11.0):
                continue
            overlap = any(np.linalg.norm(p_p-o['pos']) < o['size']+0.8 or np.linalg.norm(t_p-o['pos']) < o['size']+0.8 for o in raw_env.obstacle_data)
            if not overlap:
                break

        # 确保目标速度设定正确（部分环境有此属性）
        if hasattr(raw_env, 'current_target_speed'):
            raw_env.current_target_speed = raw_env.config['target_speed']

        raw_env.data.qpos[0:2], raw_env.data.qpos[3:5] = p_p, t_p
        raw_env.data.qpos[2], raw_env.data.qpos[5] = np.random.uniform(0, 2*np.pi), 0.0
        mujoco.mj_forward(raw_env.model, raw_env.data)
        raw_env.steps = 0
        raw_env.stall_steps = 0
        if hasattr(raw_env, 'prev_steer'):
            raw_env.prev_steer = 0.0
        raw_env.prev_distance = raw_env.best_distance = dist_init
        return raw_env._get_obs(), {}

    # 替换 reset
    raw_env.reset = patched_reset
    obs = env.reset()

    print("\n🎮 模拟开始！请在弹出的 3D 窗口中观看...")
    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        for ep in range(num_episodes):
            done = [False]
            while not done[0] and viewer.is_running():
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                viewer.sync()
                time.sleep(0.012)  # 稍微放慢一点

            if viewer.is_running():
                res = '🏆 成功' if info[0]['is_success'] else '💥 失败'
                dist = info[0]['distance']
                print(f"局数 {ep+1:02d}/{num_episodes} | 结果: {res} | 最终距离: {dist:.2f}m")
                time.sleep(1.0)
                obs = env.reset()

if __name__ == "__main__":
    print("="*50)
    print("🚗 模型泛化能力测试控制台")
    print("="*50)

    # 选择模型类型
    print("\n请选择要使用的模型：")
    print(" 1) 一般阶段最佳模型 (需指定阶段)")
    print(" 2) 大型障碍物专项模型 (best_model1)")
    print(" 3) 改进版一般模型 (best_model2)")
    print(" 4) 困难场景专项模型 (best_model3)")
    print(" 5) 角落聚焦专项模型 (best_model4)")
    print(" 6) 强化角落聚焦专项模型 (best_model5)")
    print(" 7) 靠近惩罚和角落惩罚专项模型 (best_model6)")
    print(" 8) 安全绕行专项模型 (best_model7)")
    print(" 9) 增强版安全绕行专项模型 (best_model8)")
    print("10) 融合改进模型 (best_model_continue)")
    model_choice = input("请输入 1-10 [预设 10]: ").strip()

    model_type = 'continue'   # 默认使用最新模型
    model_stage = None
    if model_choice == '1':
        model_type = 'normal'
        stage_input = input("请输入模型来源阶段 (9-12) [预设 12]: ").strip()
        try:
            model_stage = int(stage_input) if stage_input else 12
            if model_stage < 9 or model_stage > 12:
                print("❌ 阶段必须在 9-12 之间，使用预设 12")
                model_stage = 12
        except ValueError:
            print("❌ 输入无效，使用预设 12")
            model_stage = 12
    elif model_choice == '2':
        model_type = 'big'
    elif model_choice == '3':
        model_type = 'improved'
    elif model_choice == '4':
        model_type = 'hard'
    elif model_choice == '5':
        model_type = 'corner'
    elif model_choice == '6':
        model_type = 'corner_continue'
    elif model_choice == '7':
        model_type = 'penalty'
    elif model_choice == '8':
        model_type = 'safe'
    elif model_choice == '9':
        model_type = 'safe_v2'
    # 10 或其他输入默认为 continue

    # 选择测试环境类型
    print("\n请选择测试环境：")
    print(" 1) 一般环境 (Stage 9-12)")
    print(" 2) 大型障碍物环境")
    env_choice = input("请输入 1 或 2 [预设 1]: ").strip()

    env_type = 'normal'
    env_stage = 12
    if env_choice == '2':
        env_type = 'big'
        print("📌 大型障碍物环境固定为 Stage 12")
    else:
        stage_input = input("请输入测试环境阶段 (9-12) [预设 12]: ").strip()
        try:
            env_stage = int(stage_input) if stage_input else 12
            if env_stage < 9 or env_stage > 12:
                print("❌ 阶段必须在 9-12 之间，使用预设 12")
                env_stage = 12
        except ValueError:
            print("❌ 输入无效，使用预设 12")
            env_stage = 12

    # 观看局数
    episodes_input = input("请输入观看局数 [预设 20]: ").strip()
    try:
        num_episodes = int(episodes_input) if episodes_input else 20
    except ValueError:
        num_episodes = 20

    watch_agent(
        model_type=model_type,
        model_stage=model_stage,
        env_type=env_type,
        env_stage=env_stage,
        num_episodes=num_episodes
    )