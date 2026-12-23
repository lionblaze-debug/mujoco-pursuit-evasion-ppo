import time
import os
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

try:
    from pursuit_curriculum import IntegratedPursuitEnv
except ImportError:
    print("❌ 錯誤：找不到 pursuit_curriculum.py")
    exit()

def watch_agent(model_stage, env_stage, num_episodes=20):
    print(f"\n👁️ 正在構建測試環境...")
    print(f"🌍 環境設定：Stage {env_stage} (障礙物數量: {IntegratedPursuitEnv(stage=env_stage).config['num_obstacles']} 個)")
    
    env = make_vec_env(lambda: IntegratedPursuitEnv(stage=env_stage), n_envs=1)
    
    try:
        norm_path = f"models/vec_normalize_stage_{model_stage}.pkl"
        env = VecNormalize.load(norm_path, env)
        env.training, env.norm_reward = False, False
        
        best_path = f"models/best_stage_{model_stage}/best_model.zip"
        final_path = f"models/stage_{model_stage}.zip"
        
        if os.path.exists(best_path):
            print(f"🏆 成功載入巔峰之作 (best_model): {best_path}")
            model = PPO.load(best_path[:-4], env=env)
        elif os.path.exists(final_path):
            print(f"📂 找不到 best_model，載入最終模型: {final_path}")
            model = PPO.load(final_path[:-4], env=env)
        else:
            print("❌ 找不到任何模型！")
            return
            
    except Exception as e:
        print(f"❌ 加載文件發生錯誤: {e}")
        return

    # 提取底層環境
    raw_env = env.envs[0].unwrapped
    
    # 🚨 定義強制移動的 reset
    def patched_reset(seed=None, options=None):
        for _ in range(500):
            p_p, t_p = np.random.uniform(-8, 8, 2), np.random.uniform(-8, 8, 2)
            dist_init = np.linalg.norm(t_p - p_p)
            if not (raw_env.config['success_distance'] + 2.0 < dist_init < 11.0): continue
            overlap = any(np.linalg.norm(p_p-o['pos']) < o['size']+0.8 or np.linalg.norm(t_p-o['pos']) < o['size']+0.8 for o in raw_env.obstacle_data)
            if not overlap: break
            
        # 🌟 確保可視化時，藍車 100% 全速逃跑
        raw_env.current_target_speed = raw_env.config['target_speed']
        
        raw_env.data.qpos[0:2], raw_env.data.qpos[3:5] = p_p, t_p
        raw_env.data.qpos[2], raw_env.data.qpos[5] = np.random.uniform(0, 2*np.pi), 0.0
        mujoco.mj_forward(raw_env.model, raw_env.data)
        raw_env.steps = 0
        raw_env.stall_steps = 0
        raw_env.prev_steer = 0.0
        raw_env.prev_distance = raw_env.best_distance = dist_init
        return raw_env._get_obs(), {}
        
    # 🌟 關鍵修復：先替換函數，再讓 VecEnv 執行 reset，完美保持維度！
    raw_env.reset = patched_reset
    obs = env.reset()

    print("\n🎮 模擬開始！請在彈出的 3D 視窗中觀看...")
    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        for ep in range(num_episodes):
            done = [False]
            while not done[0] and viewer.is_running():
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                viewer.sync()
                time.sleep(0.012) # 稍微放慢一點點幀率，讓你更清楚看到它的細微操作
            
            if viewer.is_running():
                res = '🏆 成功' if info[0]['is_success'] else '💥 失敗'
                dist = info[0]['distance']
                print(f"局數 {ep+1:02d}/{num_episodes} | 結果: {res} | 最終距離: {dist:.2f}m")
                time.sleep(1.0)
                # 直接使用 env.reset()，它會自動呼叫我們的 patched_reset
                obs = env.reset() 

if __name__ == "__main__":
    print("="*40)
    print("🚗 終極模型泛化能力測試控制台")
    print("="*40)
    
    m_stage = input("請輸入大腦來源階段 [直接 Enter 預設為 12]: ")
    m_stage = int(m_stage) if m_stage.strip() else 12
    
    print("\n【環境複雜度選項】")
    print(" 9 : 4 個障礙物 (極度寬敞)")
    print("10 : 8 個障礙物 (輕度阻礙)")
    print("11 : 12 個障礙物 (擁擠巷戰)")
    print("12 : 16 個障礙物 (極限迷宮)")
    
    e_stage = input("\n👉 請輸入你想測試的環境階段 (9-12): ")
    
    try:
        watch_agent(model_stage=m_stage, env_stage=int(e_stage))
    except ValueError:
        print("❌ 輸入無效，請輸入數字！")
    except Exception as e:
        print(f"❌ 運行出錯: {e}")