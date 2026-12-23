
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
import mujoco
from datetime import datetime

# ==================== 导入原始环境 ====================
try:
    from pursuit_curriculum import IntegratedPursuitEnv
except ImportError:
    print("❌ 错误：找不到 pursuit_curriculum.py")
    exit(1)

# ==================== 模型配置 ====================
MODELS = [
    ("best_model1", "大型障碍物专项模型", "models/best_stage_12_big/best_model1.zip", "models/best_stage_12_big/best_vec_normalize1.pkl"),
    ("best_model2", "改进版一般模型", "models/best_stage_12_improved_normal/best_model2.zip", "models/best_stage_12_improved_normal/best_vec_normalize2.pkl"),
    ("best_model4", "角落聚焦专项模型", "models/best_stage_12_corner/best_model4.zip", "models/best_stage_12_corner/best_vec_normalize4.pkl"),
    ("best_model5", "强化角落聚焦专项模型", "models/best_stage_12_corner_continue/best_model5.zip", "models/best_stage_12_corner_continue/best_vec_normalize5.pkl"),
    ("best_model6", "靠近惩罚和角落惩罚专项模型", "models/best_stage_12_penalty/best_model6.zip", "models/best_stage_12_penalty/best_vec_normalize6.pkl"),
    ("best_model7", "安全绕行专项模型", "models/best_stage_12_safe/best_model7.zip", "models/best_stage_12_safe/best_vec_normalize7.pkl"),
    ("best_model8", "增强版安全绕行专项模型", "models/best_stage_12_safe_v2/best_model8.zip", "models/best_stage_12_safe_v2/best_vec_normalize8.pkl"),
]

def test_model(model_name, model_path, norm_path, num_episodes=1000):
    """测试单个模型在一般Stage 12环境中的表现"""
    print(f"\n📊 正在测试 {model_name} ...")
    
    # 创建环境
    env = make_vec_env(lambda: IntegratedPursuitEnv(stage=12), n_envs=1)
    
    # 加载归一化统计
    try:
        env = VecNormalize.load(norm_path, env)
        env.training = False
        env.norm_reward = False
        print(f"  ✅ 归一化统计加载成功")
    except Exception as e:
        print(f"  ⚠️ 归一化统计加载失败: {e}，使用未归一化环境")
    
    # 加载模型
    try:
        model = PPO.load(model_path, env=env)
        print(f"  ✅ 模型加载成功")
    except Exception as e:
        print(f"  ❌ 模型加载失败: {e}")
        return None
    
    # 测试
    successes = 0
    success_steps = []
    collision_count = 0
    timeout_count = 0
    
    for ep in range(num_episodes):
        obs = env.reset()
        steps = 0
        done = False
        
        while not done and steps < 800:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = env.step(action)
            steps += 1
        
        if info[0]['is_success']:
            successes += 1
            success_steps.append(steps)
        elif done:
            collision_count += 1
        else:
            timeout_count += 1
        
        if (ep + 1) % 200 == 0:
            print(f"    已完成 {ep+1}/{num_episodes} 回合")
    
    success_rate = successes / num_episodes * 100
    avg_steps = np.mean(success_steps) if success_steps else 0
    avg_time = avg_steps * 0.01  # 步数转时间（秒）
    
    print(f"  ✅ 成功率: {success_rate:.2f}% ({successes}/{num_episodes})")
    print(f"  ⏱️  平均成功时间: {avg_time:.2f}秒")
    print(f"  💥 碰撞次数: {collision_count} ({collision_count/num_episodes*100:.2f}%)")
    print(f"  ⏰ 超时次数: {timeout_count} ({timeout_count/num_episodes*100:.2f}%)")
    
    return {
        'name': model_name,
        'rate': success_rate,
        'time': avg_time,
        'steps': avg_steps,
        'collision': collision_count,
        'timeout': timeout_count
    }


def plot_results(results):
    """绘制测试结果图表"""
    model_names = [r['name'] for r in results]
    success_rates = [r['rate'] for r in results]
    success_times = [r['time'] for r in results]
    
    # 设置颜色
    colors = ['#4472C4', '#ED7D31', '#A5A5A5', '#FFC000', '#5B9BD5', '#70AD47', '#9467BD']
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 成功率柱状图
    bars1 = ax1.bar(range(len(model_names)), success_rates, color=colors[:len(model_names)], 
                    edgecolor='black', alpha=0.8, linewidth=0.5)
    ax1.set_xlabel('模型名称', fontsize=12)
    ax1.set_ylabel('成功率 (%)', fontsize=12)
    ax1.set_title('各模型在一般Stage 12环境中的成功率 (1000回合)', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
    ax1.set_ylim([0, 105])
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上添加数值标签
    for i, (bar, rate) in enumerate(zip(bars1, success_rates)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 成功时间柱状图
    bars2 = ax2.bar(range(len(model_names)), success_times, color=colors[:len(model_names)], 
                    edgecolor='black', alpha=0.8, linewidth=0.5)
    ax2.set_xlabel('模型名称', fontsize=12)
    ax2.set_ylabel('平均成功时间 (秒)', fontsize=12)
    ax2.set_title('各模型在一般Stage 12环境中的平均成功时间', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(model_names)))
    ax2.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 在柱子上添加数值标签
    for i, (bar, tm) in enumerate(zip(bars2, success_times)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{tm:.2f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    # 保存图片
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"all_models_comparison_{timestamp}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n📸 图表已保存至: {filename}")
    plt.show()


def main():
    print("="*70)
    print("所有模型对比测试（一般Stage 12环境，1000回合）")
    print("="*70)
    print("注：已排除 best_model3 (困难场景专项模型)")
    
    results = []
    
    for model_id, model_desc, model_path, norm_path in MODELS:
        result = test_model(model_desc, model_path, norm_path, num_episodes=1000)
        if result:
            results.append(result)
    
    if not results:
        print("❌ 没有成功加载任何模型")
        return
    
    # 按成功率排序
    results.sort(key=lambda x: x['rate'], reverse=True)
    
    # 绘制图表
    plot_results(results)
    
    # 输出详细表格
    print("\n" + "="*80)
    print("📋 测试结果汇总 (按成功率排序)")
    print("="*80)
    print("| 排名 | 模型名称 | 成功率 | 平均时间 | 碰撞率 | 超时率 |")
    print("|------|----------|--------|----------|--------|--------|")
    for i, r in enumerate(results, 1):
        print(f"| {i:2d} | {r['name']:<20} | {r['rate']:6.2f}% | {r['time']:6.2f}s | {r['collision']/10:6.1f}% | {r['timeout']/10:6.1f}% |")
    
    # 输出最佳模型
    best = results[0]
    print(f"\n🏆 最佳模型: {best['name']} (成功率: {best['rate']:.2f}%)")


if __name__ == "__main__":
    main()