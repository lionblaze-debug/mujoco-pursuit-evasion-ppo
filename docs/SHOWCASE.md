# 仓库展示文案（项目级，可直接粘贴）

这份文案描述的是**整个项目**（从环境搭建、12 阶段课程、九条改造路线，到提速 3.3×、角点专项、
行为诊断、可复现性），不是某一轮的工作。项目完整脉络见 [`HISTORY.md`](HISTORY.md)，
每一轮的细节与负结果见 [`REPORT.md`](REPORT.md)。

所有说法都能在仓库里找到出处，**没有夸大**。

---

## 1. Repository description（About 面板那一行，上限 350 字符）

**中文（约 120 字）**

```
MuJoCo 双车追逃的完整实验档案：PPO 追捕车经 12 阶段课程（0→16 个障碍、16.1M 步）训到基线，再提速到红车上限 5.0 m/s（3.3×）。九条改造路线、四轮角点专项、行为诊断与逐位可复现验证全部留档。
```

**English（约 300 字符）**

```
A full experiment archive for MuJoCo pursuit-evasion: a pure-PPO pursuer trained through a 12-stage curriculum (0->16 obstacles, 16.1M steps), then pushed to the pursuer's own 5.0 m/s ceiling (3.3x). Nine reward/scenario variants, four corner-collision attempts, behaviour diagnostics and bit-reproducible checks.
```

---

## 2. Topics（About 面板齿轮 → Topics，一行粘贴）

```
reinforcement-learning  ppo  mujoco  pursuit-evasion  stable-baselines3
curriculum-learning  reward-shaping  gymnasium  robotics-simulation
reproducibility  python  negative-results
```

---

## 3. 短简介（三句话；简历 / 项目清单 / 口头介绍都能用）

```
MuJoCo + PPO 的双车追逃项目：追捕车从零开始，经 9→12 阶段难度阶梯（捕获半径 4.0→1.0 m、障碍 0→16 个、
累计 16.1 M 环境步）学会在密集障碍里追一个脚本逃逸的目标，之后又把目标速度从 1.5 m/s 提到 5.0 m/s
（红车的物理上限，3.3 倍）而成功率保持在 71–73.5%。
其间试过九条互相独立的改造路线（安全裕度、通道穿越、绕行、动态权重、近距惩罚、角落惩罚、角落聚焦…），
每条都训出一个 checkpoint 并统一横评；最后还能用行为监控把"为什么撞"量化到毫秒级。
仓库完整保留了正负结果：哪些改动真的有用、哪些只是验证集上的噪声，以及判定它们的方法。
```

---

## 4. 长简介（一段话；适合 README 开头 / 项目主页 / 邮件自我介绍）

```
这是一个把"追逃"做到物理极限、并把每一轮失败都留下来的实验仓库。
红车是纯 PPO 策略（无教师、无规则接管），蓝车是同环境内的脚本逃逸逻辑；场景 20×20 m、障碍 4–16 个
随机摆放，成功判据 1 m 内捕获。项目先用 9 阶段、再扩到 12 阶段的难度阶梯把"会追"训出来（捕获半径
4.0→1.0 m、障碍 0→16、累计 16.1 M 步），然后并行试了九条独立改造路线——安全裕度奖励、通道穿越奖励、
过程式绕行奖励、动态距离权重、近距障碍惩罚增强、角落危险惩罚、角落场景聚焦等——每条产出一个
checkpoint，再统一横评。横评本身也迭代过：1000 回合随机场景给出 82.4% 的第一名，换成固定种子的
250 回合后名次几乎反转（79.6%），由此定下"去相关种子 + n≥250 + 两组独立留出集 + 配对 McNemar"的
评测纪律。之后把蓝车速度从 1.5 m/s 提红车的 5.0 m/s 上限（3.3 倍，8 级课程 + 顶层精修 2.96 M 步），
并针对"拐弯蹭障碍角点"做了四轮专项（角点奖励、角点间隙观测、角点 TTC 观测、奖励权重重配）——
全部落在 ±6 pt 的种子噪声内；唯一稳定为正的改动是把回合预算从 800 步放宽到 1200 步（权重不变，
+2 pt，超时率 6.0%→0.8%）。行为监控最终把病因量化出来：控制器是 bang-bang（油门中位数在三种结局下
都是 1.00），撞角瞬间中心雷达只剩 0.060 m ≈ 14 ms，而满速满舵的极限转弯半径 1.67 m 本来就绕不过
0.9 m 半宽的角点。环境/评测/训练三项确定性检查可逐位复现。
```

---

## 5. 亮点清单（7 条，覆盖整个项目；PPT 一页或 README 首屏）

```
1. 难度阶梯是双代的：9 阶段（目标 0→1.5 m/s、障碍 0→4）→ 12 阶段（捕获半径 4.0→1.0 m、障碍 0→16、
   单阶段 0.8–3 M 步），第二代的合计训练量 16.1 M 环境步。
2. 九条改造路线各训一个 checkpoint（大型障碍、改进版一般、困难场景、角落聚焦、强化角落聚焦、
   靠近+角落惩罚、安全绕行、增强安全绕行），全部留在库里可任意复评——不是"只留赢家"。
3. 横评口径本身被证伪过：1000 回合随机场景的第一名 82.4%，换固定种子 250 回合后只有 76.8%，
   名次几乎反转；由此定下"去相关种子 + n≥250 + 两组留出集 + 配对 McNemar"。
4. 速度提到红车上限：蓝车 1.5 → 5.0 m/s（3.3×），8 级课程 + 顶层精修 2.96 M 步，
   1.5–3.8 m/s 保持 71–73.5%，5.0 m/s 时 66–72.8%（随种子集）。
5. 唯一稳定为正的改动：回合预算 800 → 1200 步，权重一字不改，5.0 m/s 下 66.8% → 68.8%，
   超时率 6.0% → 0.8%。
6. 四轮角点专项（角点奖励 / 角点间隙观测 / 角点 TTC 观测 / 奖励权重重配）全部落在 ±6 pt 噪声内，
   并逐条给出"验证集为什么好看、留出集为什么洗白"的解释。
7. 诊断到物理层：bang-bang 控制器、撞角前中心雷达仅 0.060 m（≈14 ms）、满速满舵极限转弯半径
   1.67 m vs 绕角所需 <1.2 m —— 结论是"感知覆盖 + 转向饱和"，不是奖励权重。
```

---

## 6. 一句话时间线（帖子开头 / 简历里的"项目描述"可用）

```
环境搭建 → 9 阶段课程 → 12 阶段课程（0→16 障碍，16.1 M 步）→ 九条改造路线各一 checkpoint →
两次横评（随机 vs 固定种子，结论反转）→ 速度课程 1.5→5.0 m/s（3.3×）→ 回合预算 800→1200 →
四轮角点专项（全负）→ 行为与奖励监控（定位到 14 ms 感知窗 + 转向饱和）→ 复现性验证与工程化。
```

---

## 7. 社交媒体 / 公众号开头（带钩子）

```
一个"追捕"任务，我做了十几轮，最后发现最有效的一步是——把每回合的时间从 8 秒放宽到 12 秒，
权重一个字没改，成功率 +2 个点，超时率从 6% 掉到 0.8%。

前面那些更像样的工作反倒全军覆没：九条奖励/场景改造路线（安全裕度、通道穿越、绕行、动态权重、
近距惩罚、角落惩罚、角落聚焦）在验证集上都能涨 3–6 个点，换固定种子的留出集就全部洗白；
四轮"针对拐弯蹭角点"的专项（奖励、间隙观测、TTC 观测、权重重配）也一样。

真正的原因后来用行为监控挖出来了：控制器是 bang-bang（油门中位数在成功/碰撞/超时三种结局下都是
1.00），撞角瞬间中心雷达只剩 0.060 m —— 在 4.16 m/s 下等于 14 毫秒；而满速满舵的极限转弯半径
是 1.67 m，要绕开 0.9 m 半宽的角点需要 <1.2 m，几何上就做不到。

仓库里所有结论都配脚本和固定种子，环境/评测/训练三项确定性检查可逐位复现。
```

---

## 8. 英文长版（给国际同行）

```
A MuJoCo + PPO pursuit-evasion project taken all the way to the physical limit, with every failed
attempt kept. The pursuer is a pure PPO policy (no teacher, no rule-based takeover); the evader is a
scripted flee-with-repulsion policy. The arena is 20x20 m with 4-16 randomly placed obstacles and a
1 m capture radius.

Training history: a 9-stage ladder (target 0 -> 1.5 m/s, 0 -> 4 obstacles) was first extended to a
12-stage ladder (capture radius 4.0 -> 1.0 m, obstacles 0 -> 16, 16.1 M environment steps). On top of
that baseline, nine independent modification routes were trained - safety-margin reward, gap-traversal
reward, process-based detour reward, dynamic distance weighting, proximity-scaled obstacle penalty,
corner hazard penalty, corner-focused scene sampling, and two variants of each - each producing its own
checkpoint, all kept in the repo. The leaderboard itself was falsified once: a 1000-episode random-scene
benchmark put one model at 82.4%, while the same models on fixed hashed seeds dropped it to 76.8% and
reordered the table. That is where the evaluation discipline comes from (decorrelated seeds, n >= 250,
two independent holdout sets, paired McNemar).

Afterwards the evader was accelerated from 1.5 to 5.0 m/s (3.3x, the pursuer's own ceiling) with an
8-level speed curriculum (2.96 M steps), holding 71-73.5% success up to 3.8 m/s and 66-72.8% at 5.0.
Four corner-collision attempts (corner penalty, corner-clearance observations, corner time-to-collision
observations, reward re-weighting) all landed inside the +-6 pt seed noise. The only robust win was
lengthening the episode budget from 800 to 1200 steps: +2 pt, timeout rate 6.0% -> 0.8%, weights
untouched. Behaviour monitoring then localised the real bottleneck: the controller is bang-bang
(throttle median 1.00 in success, collision and timeout episodes alike), the centre-ray lidar reports
0.060 m (14 ms at 4.16 m/s) just before a corner impact, and the saturated controller's 1.67 m minimum
turning radius cannot clear a 0.9 m half-width corner that needs < 1.2 m.
```

---

## 9. 仓库设置清单（About 面板逐项）

| 位置 | 填什么 |
|---|---|
| Description | 第 1 节中文版（或英文版） |
| Website | 留空，有博客/论文再填 |
| Topics | 第 2 节那 12 个 |
| Social preview | `figures/09_final_summary.png`（Settings → General → Social preview，建议裁 1280×640） |
| Releases | 可选：打 `v1.0-full` tag，附 `models/final_delivery/` 与九模型 checkpoint 清单 |

---

## 10. 如果只想要一句"电梯陈述"

```
MuJoCo 双车追逃：从 9 阶段到 12 阶段课程把追捕训到能用，再提到目标车的物理上限 3.3 倍；
九条改造路线 + 四轮角点专项全部留档，最有价值的结论是"哪些改动只是噪声"以及判定它们的方法。
```
