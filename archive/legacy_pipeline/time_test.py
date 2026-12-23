import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

# 导入环境类（请根据实际文件名调整）
try:
    from pursuit_curriculum import IntegratedPursuitEnv
except ImportError:
    print("❌ 错误：找不到 pursuit_curriculum.py，请确保该文件在相同目录")
    exit(1)

def test_success_time(model_path, norm_path, num_episodes=100, seed=42):
    """
    测试 best_model6 的成功时间（步数）
    """
    print("🚀 开始测试 best_model6 的平均成功时间...")
    
    # 创建测试环境（一般 Stage 12）
    env = make_vec_env(lambda: IntegratedPursuitEnv(stage=12), n_envs=1, seed=seed)
    
    # 加载归一化统计
    try:
        env = VecNormalize.load(norm_path, env)
        env.training = False
        env.norm_reward = False
        print("✅ 归一化统计加载成功")
    except Exception as e:
        print(f"⚠️ 归一化统计加载失败: {e}，将使用未归一化的环境")
        # 重新创建环境（因为 env 可能已被修改）
        env = make_vec_env(lambda: IntegratedPursuitEnv(stage=12), n_envs=1, seed=seed)
    
    # 加载模型
    try:
        model = PPO.load(model_path, env=env)
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    success_steps = []  # 记录成功回合的步数
    obs = env.reset()
    
    for ep in range(num_episodes):
        steps = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = env.step(action)
            steps += 1
        
        if info[0]['is_success']:
            success_steps.append(steps)
        else:
            print(f"  回合 {ep+1}: 失败")
        
        obs = env.reset()
    
    # 统计结果
    success_count = len(success_steps)
    success_rate = success_count / num_episodes * 100
    
    print("\n" + "="*50)
    print("测试结果")
    print("="*50)
    print(f"总测试回合: {num_episodes}")
    print(f"成功回合数: {success_count}")
    print(f"成功率: {success_rate:.2f}%")
    
    if success_steps:
        avg_steps = np.mean(success_steps)
        print(f"平均成功步数: {avg_steps:.2f}")
        # 环境 timestep = 0.01 秒，计算平均时间
        dt = 0.01
        avg_time = avg_steps * dt
        print(f"平均成功时间: {avg_time:.2f} 秒")
    else:
        print("没有成功回合，无法计算平均时间")

if __name__ == "__main__":
    # best_model6 的路径
    model_path = "models/best_stage_12_penalty/best_model6.zip"
    norm_path = "models/best_stage_12_penalty/best_vec_normalize6.pkl"
    
    # 可自定义测试回合数
    test_success_time(model_path, norm_path, num_episodes=100)