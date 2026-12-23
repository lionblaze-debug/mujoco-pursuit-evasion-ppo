import os
# 🌟 核心修復：強制 MuJoCo 使用 GLFW 渲染後台，解決 Windows WGL 崩潰問題
os.environ["MUJOCO_GL"] = "glfw" 

import cv2
import time
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

try:
    from pursuit_curriculum import IntegratedPursuitEnv
except ImportError:
    print("❌ 錯誤：找不到 pursuit_curriculum.py，請確保在同一個資料夾下！")
    exit()

def record_video(model_stage, env_stage, num_episodes=15):
    print(f"\n🎬 正在準備錄影棚...")
    print(f"🌍 測試環境：Stage {env_stage} (障礙物數量: {IntegratedPursuitEnv(stage=env_stage).config['num_obstacles']} 個)")
    print(f"🧠 大腦來源：Stage {model_stage} 巔峰模型 (best_model)")
    
    env = make_vec_env(lambda: IntegratedPursuitEnv(stage=env_stage), n_envs=1)
    
    try:
        norm_path = f"models/vec_normalize_stage_{model_stage}.pkl"
        env = VecNormalize.load(norm_path, env)
        env.training, env.norm_reward = False, False
        
        best_path = f"models/best_stage_{model_stage}/best_model.zip"
        final_path = f"models/stage_{model_stage}.zip"
        
        if os.path.exists(best_path):
            print(f"🏆 載入巔峰之作: {best_path}")
            model = PPO.load(best_path[:-4], env=env)
        elif os.path.exists(final_path):
            print(f"📂 載入最終模型: {final_path}")
            model = PPO.load(final_path[:-4], env=env)
        else:
            print("❌ 找不到任何模型檔案！")
            return
    except Exception as e:
        print(f"❌ 模型加載失敗: {e}")
        return

    raw_env = env.envs[0].unwrapped
    
    # 強制藍車移動的 reset 邏輯
    def patched_reset(seed=None, options=None):
        for _ in range(500):
            p_p, t_p = np.random.uniform(-8, 8, 2), np.random.uniform(-8, 8, 2)
            dist_init = np.linalg.norm(t_p - p_p)
            if not (raw_env.config['success_distance'] + 2.0 < dist_init < 11.0): continue
            overlap = any(np.linalg.norm(p_p-o['pos']) < o['size']+0.8 or np.linalg.norm(t_p-o['pos']) < o['size']+0.8 for o in raw_env.obstacle_data)
            if not overlap: break
            
        raw_env.current_target_speed = raw_env.config['target_speed']
        raw_env.data.qpos[0:2], raw_env.data.qpos[3:5] = p_p, t_p
        raw_env.data.qpos[2], raw_env.data.qpos[5] = np.random.uniform(0, 2*np.pi), 0.0
        mujoco.mj_forward(raw_env.model, raw_env.data)
        raw_env.steps = 0
        raw_env.stall_steps = 0
        raw_env.prev_steer = 0.0
        raw_env.prev_distance = raw_env.best_distance = dist_init
        return raw_env._get_obs(), {}
        
    # 先替換函數，再由向量環境調用 reset (防止維度崩潰)
    raw_env.reset = patched_reset
    obs = env.reset()

    # ==========================================
    # 🎥 攝影機與渲染器設定
    # ==========================================
    width, height = 1280, 720
    
    try:
        # 嘗試啟動離線渲染器
        renderer = mujoco.Renderer(raw_env.model, height=height, width=width)
    except Exception as e:
        print(f"\n❌ 無法啟動 MuJoCo 渲染器！底層錯誤: {e}")
        print("💡 診斷：您的系統/顯卡驅動暫時不支援 MuJoCo 的無頭 (Headless) 渲染模式。")
        print("💡 建議：請直接運行 viewer.py，然後使用 Windows 內建的錄影功能 (Win + Alt + R) 進行螢幕錄製，這是最穩定的做法！")
        return
    
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.fixedcamid = -1
    camera.lookat[:] = [0, 0, 0] 
    camera.distance = 25.0       # 調整高度
    camera.elevation = -90.0     # 上帝視角 (垂直向下)
    camera.azimuth = 90.0        
    
    video_filename = f"Showcase_Stage_{env_stage}_GodView.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 50 
    out = cv2.VideoWriter(video_filename, fourcc, fps, (width, height))
    
    print(f"\n🔴 開始錄影: {video_filename}")
    print("💡 提示：在彈出的視訊視窗中，按鍵盤上的 'Q' 鍵可以提早結束錄影。\n")

    global_step = 0
    wins = 0

    for ep in range(num_episodes):
        done = [False]
        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            
            global_step += 1
            
            # 抓取畫面
            if global_step % 2 == 0:
                renderer.update_scene(raw_env.data, camera=camera)
                pixels = renderer.render()
                
                pixels_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                
                # UI 疊加
                cv2.putText(pixels_bgr, f"Stage {env_stage} | Episode: {ep+1}/{num_episodes}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(pixels_bgr, f"Wins: {wins}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                out.write(pixels_bgr)
                
                # 實時預覽
                cv2.imshow("God View Recording Studio", cv2.resize(pixels_bgr, (640, 360)))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n🛑 錄影被手動中斷！")
                    out.release()
                    cv2.destroyAllWindows()
                    renderer.close()
                    return
        
        # 結算
        if info[0]['is_success']:
            wins += 1
            res = '🏆 成功'
        else:
            res = '💥 失敗'
        print(f"局數 {ep+1:02d}/{num_episodes} | 結果: {res} | 最終距離: {info[0]['distance']:.2f}m")
        obs = env.reset()

    out.release()
    cv2.destroyAllWindows()
    renderer.close()
    
    print(f"\n✅ 錄影完成！影片已保存為: {video_filename}")
    print(f"📊 最終成績: 成功 {wins} 次 / 總計 {num_episodes} 次 (勝率: {wins/num_episodes*100:.1f}%)")


if __name__ == "__main__":
    print("="*40)
    print("🎥 強化學習上帝視角錄影棚")
    print("="*40)
    
    m_stage_str = input("請輸入大腦來源階段 [直接 Enter 預設為 12]: ")
    m_stage = int(m_stage_str) if m_stage_str.strip() else 12
    
    print("\n【你想錄製哪種難度？】")
    print(" 9 : 4 個障礙物 (極度寬敞)")
    print("10 : 8 個障礙物 (輕度阻礙)")
    print("11 : 12 個障礙物 (擁擠巷戰)")
    print("12 : 16 個障礙物 (極限迷宮)")
    
    e_stage_str = input("\n👉 請輸入你想錄製的環境階段 (9-12): ")
    
    # 🌟 精確捕捉輸入錯誤，不再隱藏深層 Bug
    try:
        e_stage = int(e_stage_str)
    except ValueError:
        print("❌ 輸入無效，請確保您輸入的是純數字 (例如: 12)！")
        exit()
        
    try:
        record_video(model_stage=m_stage, env_stage=e_stage, num_episodes=15)
    except Exception as e:
        print(f"\n❌ 程式發生未預期的崩潰: {e}")