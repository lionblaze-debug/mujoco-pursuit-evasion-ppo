# 仓库展示文案（可直接粘贴）

所有文案都基于仓库里已归档的数字，**没有夸大**：每个说法都能在 `docs/REPORT.md` 找到对应小节。

---

## 1. Repository description（仓库页右上角 About 里的那一行）

> 建议用中文版；如果想让国际同行搜到，用英文版。

**中文（78 字，GitHub 上限 350）**

```
MuJoCo 双车追逃：纯 PPO 红车在 16 个随机障碍的场地里追捕脚本蓝车，蓝车提速 3.3× 到红车极限仍保持 71–73.5% 成功率。含完整负面结果与可复现性验证。
```

**English (208 chars)**

```
MuJoCo pursuit-evasion: a pure-PPO pursuer chases a scripted evader 3.3x faster than baseline while keeping 71-73.5% success. Negative results and reproducibility checks included.
```

---

## 2. Topics（About 面板的齿轮 → Topics，一行粘贴，最多 20 个）

```
reinforcement-learning  ppo  mujoco  pursuit-evasion  stable-baselines3
curriculum-learning  reward-shaping  gymnasium  robotics-simulation
reproducibility  python  experiment-tracking
```

（GitHub 会自动去重、按字母排序；12 个足够，别超过 20。）

---

## 3. 简介：短版（三句话，适合 About 之外的场合：知乎 / 简历 / 项目清单）

```
用 PPO 训练一辆"红车"在 20×20 m、16 个随机障碍的场地里追捕一辆脚本控制的"蓝车"，
并通过课程学习把蓝车速度从 1.5 m/s 提到 5.0 m/s（3.3 倍，红车的物理上限）而成功率维持在 71–73.5%。
仓库的价值不在那个模型，而在于把"哪些改动看起来有效、实际是噪声"一条条用固定种子 + 独立留出集 +
配对检验钉死，并给出可逐位复现的验证脚本。
```

---

## 4. 简介：长版（一段话，适合 README 开头 / 项目主页 / 邮件里介绍）

```
这是一个"把追逃任务做到极限再诚实汇报"的实验仓库：红车是纯 PPO 策略（无教师、无规则接管），
蓝车是同环境内的脚本逃逸逻辑；场景为 20×20 m、16 个随机摆放的障碍物，成功判据是 1 m 内捕获。
项目从九个已有 checkpoint 的横评开始，先选点、再做 12 阶段速度课程（1.5 → 5.0 m/s，2.96 M 步），
接着把回合预算从 800 步放宽到 1200 步，最后针对"拐弯蹭障碍角点"这一主要失败模式做了四轮专项
（角点奖励、角点间隙观测、角点 TTC 观测、奖励权重重配）。结论是：预算那一条是唯一稳定为正的改动
（权重不变、+2 pt、超时率 6.0% → 0.8%），其余四条都落在 ±6 pt 的种子噪声内；真正瓶颈是车角扫掠
不在观测里、转向常年饱和，这两处不改，继续调奖励或加同类特征都不会有量级变化。全部判定都遵循
"去相关种子 + n≥250 + 两组独立留出集 + 配对 McNemar"，环境/评测/训练三项确定性检查可逐位复现。
```

---

## 5. 亮点清单（5 条，适合贴在简介后面或做 PPT 一页）

```
1. 交付策略：蓝车 1.5 → 5.0 m/s（3.3×，=红车上限），成功率 71–73.5%（5.0 m/s 时 66%），平均捕获 4.1 s。
2. 唯一稳定为正的改动：回合预算 800 → 1200 步，权重一字不改，5.0 m/s 下 66.8% → 68.8%，超时率 6.0% → 0.8%。
3. 诊断出真凶：撞角不是奖励没设计好，而是车角扫掠不在观测里（撞前中心雷达仅 0.060 m ≈ 14 ms）
   + 转向常年饱和（5 m/s 下极限转弯半径 1.67 m，绕开 0.9 m 半宽角点需要 < 1.2 m，几何上做不到）。
4. 四条被证伪的假设：角点奖励 / 角点间隙观测 / 角点 TTC 观测 / 奖励权重重配 —— 全部落在种子噪声内，
   报告里逐条写清"验证集好看、留出集洗白"的选点偏差。
5. 一条决定性负结果：给策略叠加"雷达 < 0.4 m 就收油"的规则，成功率 69.2% → 44.0%，碰撞率一点没降
   （27.2% → 27.2%），排除了"只是开太快"这个解释。
```

---

## 6. 社交媒体 / 公众号开头（带钩子，适合发帖）

```
把追捕目标的速度提高 3.3 倍，还能保住 73% 的成功率吗？

我用 PPO 训了一辆红车，在 16 个随机障碍的场地里追一辆脚本蓝车。把蓝车从 1.5 m/s 提速到 5.0 m/s
（红车的物理上限）后，成功率从 79.6% 掉到 66%——然后我花了四轮实验去"修"这个损失，全部失败。

真正有用的改动只有一条：把每回合的时间预算从 8 秒放宽到 12 秒，权重一个字没改，成功率 +2 pt、
超时率从 6.0% 降到 0.8%。

更值得看的是四轮失败：角点奖励、角点进观测、角点接触时间观测、奖励权重重配——每个在验证集上都能
涨 3–6 个点，换独立留出集就全部洗白。原因是撞的不是"看得到的障碍"，而是车角在满速满舵时扫过的
那 0.3 m（中心雷达 14 ms 才看见）；而满速满舵的最小转弯半径 1.67 m，本来就绕不过去。

仓库里所有结论都配了脚本和固定种子，环境/评测/训练三项确定性检查可逐位复现。
```

---

## 7. 英文版（长版，一段；给国际同行看的）

```
A PPO pursuer chasing a scripted evader in a 20x20 m arena with 16 random obstacles. The evader is
accelerated from 1.5 to 5.0 m/s (3.3x, the pursuer's physical ceiling) while success stays at 71-73.5%.
The repo is really about methodology: every claim comes with hashed-seed episodes, two independent
holdout sets and paired McNemar tests, and the four "improvements" that looked good on the validation
set (corner penalty, corner-clearance observations, corner time-to-collision observations, reward
re-weighting) are documented as noise. The only robust win was lengthening the episode budget from 800
to 1200 steps (+2 pt, timeout 6.0% -> 0.8%, weights untouched). Root cause of the remaining crashes:
the 16 lidar rays all originate at the body centre, so the footprint corners - which sweep the obstacle
at full lock - are invisible (0.06 m / 14 ms of warning), and the saturated controller's 1.67 m minimum
turning radius simply cannot clear a 0.9 m half-width corner.
```

---

## 8. 仓库设置清单（About 面板逐项）

| 位置 | 填什么 |
|---|---|
| Description | 第 1 节中文版 |
| Website | 留空，或填 arXiv / 博客（如果有） |
| Topics | 第 2 节那 12 个 |
| Social preview | 上传 `figures/09_final_summary.png`（Settings → General → Social preview → Edit） |
| Releases | 可选：打 `v1.0-delivery` tag，附 `models/final_delivery/budget1200/` 的 zip |

Social preview 建议裁成 1280×640（GitHub 推荐比例）。如果不想裁，直接把 `09_final_summary.png`
传上去也能用，只是上下会有留白。
