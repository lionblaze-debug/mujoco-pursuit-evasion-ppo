final_delivery/
  final_model.zip           = models/best_stage_12_corner/best_model4.zip  (原最佳模型，未改动权重)
  final_vec_normalize.pkl   = models/best_stage_12_corner/best_vec_normalize4.zip 对应的 pkl
  budget1200/               【第四轮起的主交付】同一份权重，回合预算 800 -> 1200 步
    model.zip               = 与 final_model.zip 完全相同的权重
    vec_normalize.pkl       = 同一份归一化统计
  budget1200_alt_cornerobs/ 【备选】角点观测(37 维) + 1200 步续训
    model.zip               = models/budget1200/cornerobs_5.00/model.zip
    vec_normalize.pkl

回合预算（重要）：
  本目录下 final_model.zip / final_vec_normalize.pkl 是 800 步时代的交付，保留以便复现历史数字。
  自第四轮起，评测与交付口径改为 1200 步：
      max_steps = 1200
      obs[31]（时间特征）= steps / 1200
  用 SpeedCurriculumEnv(..., max_steps=1200) 或 evaluate(..., max_steps=1200, time_norm_steps=1200)。

为什么主交付仍是"原模型权重"：
  第二轮：红车极限速度 5.0 m/s、n=300（去相关种子）下，原模型 69.3% / 角点奖励 1.5 精修 69.7% /
          角点奖励 5.0 精修 65.0% / 课程模型 63.0% -> 等速续训不优，按约定保留原模型。
  第四轮：只把预算从 800 改成 1200（权重不变）：
          原模型 66.8% -> 68.8%（同一批 seeds 220000+，n=250），超时率 6.0% -> 0.8%。
          再做 300 k 步 1200 预算续训，两个独立留出集上 73.2% / 76.0%，
          相对"同权重不续训"（69.6% / 76.8%）是 wash（配对 McNemar p=0.85）-> 仍按约定保留原模型权重。

两套交付的差别（蓝车 5.0 m/s，1200 步，n=250/组）：
  主交付(33 维)      留出集 230000+ 69.6% | 250000+ 76.8% | 碰撞 27.2% / 20.4%
  备选(37 维，续训)  留出集 230000+ 73.2% | 250000+ 76.0% | 碰撞 22.8% / 20.4%
  1.5 m/s（1200 步）：主交付 80.8%，备选 79.2% -> 低速场景主交付更好。

使用注意：
  - 蓝车速度不是 1.5 时，观测第 30 维需要按该 checkpoint 的训练速度重新居中，
    见 eval_speed_curve.py / paired_eval.py 里的 keep 计算。
  - 备选模型吃 37 维观测（33 + 4 个车角间隙），必须用 corner_obs=True 的 env；
    主交付是 33 维，直接调用 IntegratedPursuitEnv(stage=12) 即可（但记得把预算设成 1200）。
