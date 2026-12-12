# Dual-Car Pursuit (MuJoCo + PPO)

红车（pursuer，纯 PPO 策略）在一个 20×20 m、含 16 个随机障碍物的场地里追捕蓝车（target，脚本逃逸逻辑）。
本仓库记录 **"把蓝车速度从 1.5 m/s 提到红车极限 5.0 m/s（3.3×），并尽量保持高成功率"** 的完整过程：
九模型横评 → 速度课程 → 回合预算 800→1200 → 角点撞击专项（奖励 / 观测 / 权重）→ 行为与奖励信号诊断。

> 所有数字都是**固定种子 + 独立留出集**测出来的；本项目最有价值的产出可能不是那个模型，
> 而是"哪些改动看起来有效、实际是噪声"的记录（见 [`docs/REPORT.md`](docs/REPORT.md)）。

## 亮点（TL;DR）

- **交付策略**：蓝车 1.5 → **5.0 m/s（3.3×，等于红车物理上限）**，成功率仍 **71–73.5%**（5.0 m/s 时 66%），平均捕获 4.1 s。
- **唯一稳定为正的改动**：回合预算 800 → 1200 步，**权重一字不改**，5.0 m/s 成功率 **66.8% → 68.8%**，超时率 **6.0% → 0.8%**。
- **诊断出真凶**：撞角不是"奖励没设计好"，而是**车角扫掠不在观测里**（撞前中心雷达仅 0.060 m ≈ 14 ms）+ **转向常年饱和**
  （5 m/s 下极限转弯半径 1.67 m，绕开 0.9 m 半宽角点需要 < 1.2 m，几何上做不到）。
- **四条被证伪的假设**：角点奖励 / 角点间隙观测 / 角点 TTC 观测 / 奖励权重重配 —— 验证集上都能涨 3–6 pt，
  换独立留出集全部落在噪声内，报告逐条写了为什么（含选点偏差）。
- **一条决定性负结果**：给策略叠加"雷达 < 0.4 m 就收油"的规则，成功率 **69.2% → 44.0%**，碰撞率**一点没降**（27.2% → 27.2%）。
- **可复现**：环境 / 评测 / 训练三项确定性检查全部通过（轨迹哈希、逐回合比对、权重哈希），重构前后逐位一致。

---

## 结果速览

**交付模型**：`models/final_delivery/budget1200/`（33 维观测，1200 步 / 12 s 回合预算）

| 蓝车速度 | 1.5 m/s | 2.5 m/s | 3.8 m/s | 5.0 m/s（= 红车上限） |
|---|---|---|---|---|
| 成功率 | 73.5% | 72.5% | 71.5% | **66.0%** |
| 碰撞率 | 25.0% | 25.0% | 26.0% | 33.5% |
| 平均捕获 | 2.99 s | 3.38 s | 3.93 s | 4.10 s |

<sub>seeds 310000+，n=200/点，`results/speed_curve_1200.json`。红车实测成功回合均速 **3.78 m/s**。</sub>

![final](figures/09_final_summary.png)

**关键单变量结论**：只把回合预算从 800 步改成 1200 步（权重一字不改，同一批 250 回合），
5.0 m/s 下成功率 **66.8% → 68.8%**，超时率 **6.0% → 0.8%**。

![budget](figures/02_budget_800_to_1200.png)

**备选**：`models/final_delivery/alt_corner_ttc/`（37 维观测：33 + 4 个车角 TTC，1.2 M 步续训）
在两组独立留出集上均为 **+2.0 pt**（72.8% → 74.8%），但合并 500 回合配对 McNemar **p=0.33**，
属于"疑似小胜"，未替换主交付。

---

## 快速开始

```bash
# 1) 环境（本机验证过的最省事方式：python 3.9 + 系统站点包 + 两个覆盖安装）
python -m venv --system-site-packages .venv_rl
.venv_rl/Scripts/python.exe -m pip install -r requirements.txt
#   numpy 1.x 反序列化不了这些 checkpoint；sb3 会经 tensorboard→tensorflow 崩溃，
#   所以所有脚本第一行都 import rl_boot（给 torch.utils.tensorboard 打桩）

# 2) 评测交付模型（蓝车 5.0 m/s，1200 步，去相关种子）
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/evaluation/paired_eval.py \
    --spec configs/final_eval_spec.json --speed 5.0 \
    --max-steps 1200 --time-norm-steps 1200 \
    --episodes 250 --seed0 290000 --hash-seeds --out results/my_eval.json

# 3) 各速度表现
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/evaluation/speed_curve_1200.py --episodes 200

# 4) 行为 / 奖励诊断（逐项拆解 12 个奖励项 + 几何量，输出四～六联图）
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/diagnostics/monitor_behavior.py \
    --model models/final_delivery/budget1200/model.zip \
    --norm models/final_delivery/budget1200/vec_normalize.pkl \
    --level-speed 1.5 --speed 5.0 --episodes 200

# 5) 复现性验证（4 项检查，全部必须通过）
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/tools/verify_repro.py
```

加载模型的最小代码：

```python
import sys; sys.path.insert(0, "src")   # 核心模块在 src/
import rl_boot, pickle, numpy as np
from stable_baselines3 import PPO
from curriculum_speed_train import SpeedCurriculumEnv, normalise
from reward_v3 import REWARDS

model = PPO.load("models/final_delivery/budget1200/model.zip", device="cpu",
                 custom_objects={"learning_rate": 1e-4})
rms = pickle.load(open("models/final_delivery/budget1200/vec_normalize.pkl", "rb")).obs_rms
mean, var = rms.mean.astype(np.float64).copy(), rms.var.astype(np.float64)

speed = 5.0
keep = (1.5 - mean[30]) / np.sqrt(var[30] + 1e-8)   # obs[30] 是蓝车速度，必须按目标速度重心
mean[30] = speed - keep * np.sqrt(var[30] + 1e-8)

env = SpeedCurriculumEnv(target_speed=speed, reward=dict(REWARDS["legacy"]),
                         max_steps=1200, hash_seeds=True)
obs, _ = env.reset(seed=0)
done = False
while not done:
    action, _ = model.predict(normalise(obs, mean, var), deterministic=True)
    obs, reward, done, trunc, info = env.step(action)
    done = done or trunc
print(info["is_success"], info["distance"])
```

---

## 可复现性（已验证，不是声明）

`src/tools/verify_repro.py` 四项检查全部通过，结果写入 `results/repro_manifest.json`：

| 检查 | 内容 | 结果 |
|---|---|---|
| 环境确定性 | 同 seed + 同动作序列 300 步 → 状态轨迹哈希 | `86f97bfcfce0b4fb…` 两次一致 |
| 评测确定性 | 重跑 60 个 episode，与存档逐回合比对（长度 + 成败） | **0 处不一致**，SR 0.750 = 存档 0.750 |
| 训练确定性 | 同 seed 两次 20 k 步 → 策略权重哈希；换 seed 必须不同 | `8f0b01a98adc6eb9…` 一致；换 seed 不同 |
| 产物清单 | 10 个交付 checkpoint / 统计文件的 sha256 | 见 manifest |

固定项：`--seed 42`、`OMP_NUM_THREADS=1`、`torch.set_num_threads(1)`、`DummyVecEnv`（无多进程随机流）、
`use_deterministic_algorithms`。聚合指标见 `results/final_stats.json`（每项都带 provenance）。

---

## 目录结构

```
.
├── src/                            # 全部代码；每个脚本都能从任意 cwd 直接运行
│   ├── rl_boot.py                  # 给 sb3 的 tensorboard 依赖打桩（必须第一个 import）
│   ├── train_gemini.py             # 原始 stage-1..12 课程环境（含初始位姿采样修复）
│   ├── curriculum_speed_train.py   # 核心环境：蓝车速度 / 回合预算 / 观测模式可配 + 奖励 + 评测
│   ├── reward_v3.py                # 奖励表：ORIGINAL（交付模型训练用）/ v3（TTC + 权重重配）
│   │
│   ├── training/
│   │   ├── budget1200_train.py     # 1200 步预算下的续训
│   │   ├── corner_aware_train.py   # 角点间隙奖励专项
│   │   ├── expand_obs_train.py     # 33→37 维加宽输入层热启动（既是工具也有 CLI）
│   │   ├── ttc_reward_train.py     # v3 奖励续训
│   │   ├── ttc_obs_train.py        # 33→37 维角点 TTC 观测
│   │   ├── continue_level.py       # 单级课程的加长续训
│   │   └── polish_safety.py        # 顶层安全精修
│   ├── evaluation/
│   │   ├── paired_eval.py          # 同批回合配对评测（--max-steps / --hash-seeds / 观测模式）
│   │   ├── speed_curve_1200.py     # 各蓝车速度的成功率曲线
│   │   ├── compare_models.py       # 九模型横评
│   │   ├── eval_lib.py             # 横评用的轻量 env + 归一化器
│   │   └── final_benchmark.py      # 早期 headline benchmark
│   ├── diagnostics/
│   │   ├── monitor_behavior.py     # 行为 + 奖励信号监控（12 个奖励项逐项拆解）
│   │   ├── diag_collisions.py      # 撞击成因（撞前 5 步的几何量）
│   │   ├── probe_budget.py         # 800→1200 受控对照（含时间特征解耦）
│   │   └── probe_brake_rule.py     # 诊断用：叠加"提前刹车"规则能救多少
│   ├── visualization/
│   │   ├── plot_trajectory.py      # 单回合轨迹图
│   │   ├── make_final_figures.py   # figures/09 + results/final_stats.json
│   │   ├── make_budget_chart.py    # figures/02
│   │   └── make_summary_chart.py   # figures/08
│   └── tools/
│       ├── verify_repro.py         # 可复现性四项检查
│       └── finalize_curriculum.py  # 课程 checkpoint 汇总
│
├── archive/                        # 保留但不在主流程
│   ├── legacy_pipeline/            # 3 月版独立脚本（RL_train / corner_penalty_train / viewer /
│   │                               #   video / record …），已被 src/ 这套取代，互不 import
│   └── superseded/                 # 本轮淘汰的：corner_obs_train.py（从零重训失败）、
│                                   #   eval_speed_curve.py（800 步口径，被 speed_curve_1200.py 取代）
│
├── configs/                        # 评测 spec（模型 + 归一化 + 观测模式）
├── figures/                        # README / 报告用图（按时间顺序编号）
├── results/                        # 所有实验 json（训练曲线、配对评测、诊断、manifest）
├── docs/
│   ├── REPORT.md                   # 完整实验报告（含全部负面结果与踩坑）
│   └── SHOWCASE.md                 # 仓库简介 / Topics / 展示文案（可直接粘贴）
└── models/
    ├── final_delivery/             # 交付：budget1200/（主）、alt_corner_ttc/（备选）、final_*（800 步时代）
    ├── best_stage_12*/             # 早期九模型横评的原始 checkpoint
    ├── curriculum_speed/           # 速度课程每一级的 checkpoint
    ├── corner_obs_v2/              # 角点间隙观测（37 维，报告 §9）
    ├── reward_v3/                  # v3 奖励续训（每 60k 一个 checkpoint）
    └── corner_ttc_obs/             # 角点 TTC 观测（每 100k 一个 checkpoint）
```

**为什么不是标准 package**：这些是一次性实验脚本，文档里的命令要能直接复制执行。
因此 `src/` 被当作**导入根**——根目录放共享模块，子目录按用途分组；每个脚本开头有 6 行
`repo path bootstrap`，把 `src/` 与各子目录插进 `sys.path`。所以

* `python src/evaluation/paired_eval.py ...` 在任意工作目录下都能跑；
* 脚本内部的 `import curriculum_speed_train` / `from reward_v3 import REWARDS` 不用改；
* 交互式使用（notebook / REPL）只需 `sys.path.insert(0, "src")`。

输出路径（`models/`、`results/`、`figures/`）都是相对 cwd 的，**请从仓库根目录运行**。

---

## 关键发现（含负面结果）

1. **回合预算是最干净的正收益**：800→1200 步，权重不变，5.0 m/s 成功率 66.8%→68.8%，超时 6.0%→0.8%。
   但时间特征 `obs[31] = steps/max_steps` 必须跟着改成 ÷1200，否则旧策略掉 2.4 pt。
2. **超时只有 1/3 能转成成功**：其余变成碰撞。蓝车跑出包围圈后是无限期逃逸，多给 4 秒只是"赌一把"。
3. **角点撞击是感知 + 转向饱和问题，不是奖励问题**：
   - 撞前 5 步：车角间隙 0.010 m、`|ω|` 1.95、车速 4.16 m/s、**中心雷达仅 0.060 m（≈14 ms）**；
   - 控制器是 bang-bang：油门中位数在成功/碰撞/超时三种结局下**都是 1.00**，`|a1|` 均值 0.99；
   - 满速满舵的极限转弯半径 5/3 = 1.67 m，绕开 0.9 m 半宽角点需要 ≲1.2 m → **几何上做不到**。
4. **奖励重配无法改变行为**：`align 5→1`、`turn 1.0→0.1`、`collision 700→2500`、加 TTC 惩罚，
   行为指标（刹车占比 11.8%→11.4%、车速 3.81→3.82、撞前状态）几乎不动；
   把速度奖励整个删掉（一个配置失误）车速也没变 → 行为来自先验，300 k 步续训推不动。
5. **"提前刹车"是负收益**：按最近雷达 <0.40 m 收油门，成功率 69.2%→**44.0%**，碰撞率**一点没降**（27.2%→27.2%）。
   因为撞的是车心 16 根射线覆盖不到的车角 —— 看见才刹车永远慢一步。
6. **加观测只换来噪声级的收益**：角点间隙（37 维）与角点 TTC（37 维）两版，新 4 列权重范数分别是
   0.08–0.14 / 0.16–0.26，而原有 33 列是 15.4（≈1%）。TTC 版在两组独立留出集都是 +2.0 pt，但 p=0.33。
7. **种子集方差（±6 pt）足以翻转排序**：早期"1000 回合随机场景"的横评与固定种子横评结论不一致是这个原因。
   所有判定现在就三条纪律：`--hash-seeds` 去相关、n≥250、两组独立留出集 + 配对 McNemar。

---

## 已知问题与后续方向

- **TTC 估计量太吵**：本轮用 1 步差分（60 Hz）+ EMA，且"最近障碍"会在障碍间跳变，`dc/dt` 有尖峰。
  下一步应改成几何投影（速度矢量投到"车角→障碍角点"方向）或 5 步线性拟合，再跑同样的 1.2 M 步。
- **转向饱和**：`|a1|` 常年在 0.99，策略没有转向余量。可试把 `target_omega` 从 3.0 提高，或让转向动作不饱和。
- **碰撞几何**：把红车碰撞盒从 1.0×0.6 缩到 0.9×0.5 / 内切圆，是唯一不需要策略学新技能的改法（但会改任务物理）。
- **验证集选型不可靠**：n=120–150 的验证曲线噪声比真实差异大，选型一律用留出集。

---

## 许可

MIT，见 [`LICENSE`](LICENSE)。

环境与依赖版本：Python 3.9.13 / numpy 2.0.2 / torch 2.8.0 / stable-baselines3 2.7.1 / mujoco 2.3.7 / gymnasium 0.29.1。
