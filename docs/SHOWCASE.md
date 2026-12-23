# Technical highlights (paste-ready for the repo page / resume / slides)

A checklist of *what this project actually designed*: how the environment is built, how the reward is constructed, how the
curriculum is arranged, how evaluation is done. Full narrative in [`HISTORY.md`](HISTORY.md); round-by-round experiments and
negative results in [`REPORT.md`](REPORT.md).

Every parameter is taken from the repository code, with the source noted at the end of each section.

---

## 1. One-sentence positioning

```
Dual-car pursuit-evasion in MuJoCo: a red pursuer (PPO, pure policy, no teacher) hunts a blue target (scripted evasion)
in a 20x20 m arena with 4-16 random obstacles; trained to a baseline through a 9->12-stage curriculum (16.1 M steps),
then the evader is pushed to the pursuer's physical ceiling of 5.0 m/s (3.3x). Nine reward/scene variant branches and
four corner-specific attempts all stay in the repo, with behaviour diagnostics and bit-level reproducibility checks.
```

---

## 2. Environment design

| Item | Setting | Why it is designed this way |
|---|---|---|
| Arena | 20x20 m plane, walls on four sides (enabled from stage >= 5) | a bounded arena is what creates "pinned against a corner" tactics; without walls the target can just run in a straight line |
| Obstacles | 4-16 cuboids (count set by stage), half-width 0.4-0.9 m, pairwise spacing >= sum of radii + 1.0 m, centre distance >= 4 m | the count is the curriculum axis; the spacing constraint guarantees "there is always a gap", avoiding unsolvable scenes |
| Body | red/blue are 1.0x0.6x0.4 m boxes, 3 planar DOF (x, y, theta) | boxes mean corners sweep, which is the geometric origin of the later "clipping corners" problem |
| **Control** | **direct kinematic**: `v = a0 * 5 m/s` (instantaneous), `omega = 0.5*omega + 0.5*(a1 * 3 rad/s)` | strips out low-level dynamics so the experiment focuses on decisions; the price is a bang-bang policy with no physical margin |
| Perception | 16 rays, 10 m range, 22.5 degree spacing, **from the car centre**, rotating with heading; rays 0/1/15 form a "front cone" | low-dimensional and sufficient; but centre rays cannot see the car's own corners -> corner blind spot |
| Observation (33-dim) | relative position/velocity x2, unit direction, heading components, both speeds, distance, **historical closest distance**, 16 lidar rays, target speed, time progress, yaw rate | "historical closest distance" tells the policy whether it is making progress; target speed exposes the curriculum level |
| Stepping | `timestep = 0.01 s` (**100 Hz**), 800 steps = 8 s; later 1200 steps = 12 s | at 100 Hz and 5 m/s each step is 5 cm, which just matches the lidar resolution |
| Evader | script: away-from-pursuer direction + repulsion within 2 m of obstacles (x6) + extra repulsion beyond 8 m out of bounds (x10) | cheap and unpredictable, forcing anticipation instead of memorised paths; slides along walls when cornered |
| Success / collision | success at distance <= 1.0 m; collision on contact with any non-floor, non-evader geom | the success radius is also a curriculum variable (4.0 -> 1.0 m) |
| Initial poses | random distance 3-11 m, with margin **based on body geometry** (fixed 2026-12) | the early test only used centre distance, so about 4.4% of episodes collided on the first step |

> Evidence: `src/pursuit_curriculum.py:80-160` (XML, lidar), `:163-180` (observation), `:186-200` (kinematics + evasion repulsion).

---

## 3. Reward construction

### 3.1 The backbone (10 terms; this is the version the delivered model was trained with)

| Term | Formula | Design intent | Where it was later falsified |
|---|---|---|---|
| progress | `+40 * (d_prev - d)` | the only term that directly rewards approaching | too small in magnitude (a successful episode earns just 0.53 per step) |
| align | `+5 * cos(theta_f, dir) * clip((r_front-0.1)/0.2, 0, 1)` | face the target; auto-downweights near obstacles | **not closed-loop**: full credit with unchanged distance (3.4 per step) |
| speed | `+2.5 * (v/5) * align_weight`, only when `align > 0.8` | speed reward only once aligned | the gate only looks at heading, so full speed next to an obstacle still pays |
| warning | `-30 * (0.12 - r_min)`, only when `r_min < 0.12` | near-obstacle penalty | the 0.12 m window is about 2.3 steps, and the 1.8 fine is below the 4.7 positive income in the same step |
| stall | `-2` (no progress for > 40 steps), later `-5` (> 20 steps) | prevent circling | the window is too long; circling still pays |
| step | `-0.3` | time cost | worth only 0.3 per step, cannot outweigh timeout income |
| turn | `-1.0 * |a1|` | discourage random steering | **directly conflicts with detouring**: steering is the only avoidance tool |
| channel | `+min(1.0*(0.4 - min_side), 0.5)`, requires both sides < 0.4, open front, `align > 0.7` and throttle applied | reward squeezing through a gap | conditions so strict that the contribution is tiny (0.03-0.06 per step) |
| success | `+3000 + (max_steps - steps) * 2.0` | capture | only 1.8x the total timeout income |
| collision | `-700`; extra `-500*(20-steps)/20` within 20 steps | collision | about 190 steps of income (1.9 s), so full-speed charging is still +EV |

### 3.2 Five rounds of extra seasoning (each maps to a checkpoint)

```
(1) lateral safety penalty:  -20 * (0.4 - side distance), per side        -> discourage grazing obstacles
(2) safety-margin reward:    +2.0 * (min(left, right) - 0.4), cap 1.0, needs both sides > 0.4
(3) channel-crossing reward: +1.0 * (0.4 - min_side) (cap 0.5), needs narrow sides, open front, good heading, throttle
(4) detour reward:           +0.2 * |cross(heading, direction to target)|, only when the front cone < 0.3
(5) dynamic distance weight: progress * clip(r_front/0.3, 0.2, 1.0)        -> shrink the closing incentive near obstacles
(6) action-change penalty:   -0.5 * |delta a1|                            -> suppress jitter
(7) amplified proximity:     penalty * prox_factor, prox_factor = 1 + 0.5(1 - d/10)
(8) corner danger penalty:   -5.0 * (0.25 - min(front-left, front-right)), needs three lidar sectors < 0.25
                             and the front cone < 0.4
```

### 3.3 Scene-side modifications

| Modification | Implementation |
|---|---|
| Hard-scene sampling | 60% generate "corner / L-shaped narrow gap" scenes, 40% random |
| Corner focus | within hard scenes, 80% corners and 20% narrow gaps (`corner_ratio = 0.8`) |
| Reinforced corner focus | hard-scene share raised to 50%, pushing corners further |
| Large obstacles | thicker obstacles, forcing a larger margin |

### 3.4 Late re-specification (v3, 2026-12, **negative result**)

`progress 40->60`, `align 5->1.0`, `speed 2.5->1.5` with an `r_min > 0.8` gate, `turn 1.0->0.1`, `collision 700->2500`,
`success 3000->6000`, plus a new `ttc = -8.0*(0.6 - TTC)` (`TTC = clearance / closing speed`). Every direction was correct
(a timeout went from +3400 to -0.32 per step), **but behaviour did not change**: braking share 11.8% -> 11.4%, speed
3.81 -> 3.82. Conclusion: the reward cannot change what the policy cannot see.

> Evidence: `src/reward_v3.py` (three tables ORIGINAL / LEGACY / V3), `archive/legacy_pipeline/RL_train.py:190-240`
> (terms 1-6), `archive/legacy_pipeline/corner_penalty_train.py:167-215` (terms 7-8), `docs/REPORT.md` section 12.

---

## 4. Curriculum and training configuration

| Generation | Stages | Target speed | Obstacles | Capture radius | Steps per stage | Total |
|---|---|---|---|---|---|---|
| First | 9 | 0 -> 1.5 m/s | 0 -> 4 | 4.0 -> 1.0 m | 0.8-1.2 M | ~6.2 M |
| Second | 12 | 0 -> 1.5 m/s | 0 -> **16** | 4.0 -> 1.0 m | 0.8-3.0 M | **16.1 M** |
| Speed curriculum | 8 + polish | 1.5 -> **5.0 m/s** | 16 | 1.0 m | 0.15-0.4 M per level | 2.96 M |

Training configuration (12 stages): PPO + MLP 64x64, 16 parallel envs, `n_steps=2048`, `clip_range=0.15`, `ent_coef=0.01`,
learning rate decayed across stages `3e-4 -> 5e-5`, `VecNormalize(norm_obs, norm_reward, clip=10)`, best checkpoint saved at
success >= 70.4%. The speed curriculum adds one constraint: on a level change only the mean of normalisation dimension 30
(evader speed) is shifted, so **the policy input has zero drift**.

> Evidence: `src/pursuit_curriculum.py:26-40`, `:360-400`, `src/curriculum_speed_train.py`.

---

## 5. Nine variant branches (one checkpoint each, all archived)

| Checkpoint | Theme | Core change |
|---|---|---|
| `best_stage_12` | baseline | produced directly by the 12-stage curriculum |
| `_big` | large obstacles | thicker obstacles, forcing margin |
| `_improved_normal` | improved normal | detour + dynamic distance weighting |
| `_hard` | hard scenes | 60% corner / narrow-gap scenes |
| `_corner` | corner focus | 80% of hard scenes are corners |
| `_corner_continue` | reinforced corner focus | hard scenes at 50%, pushing corners further |
| `_penalty` | proximity + corner penalty | `prox_factor` + `corner_penalty` |
| `_safe` | safe detour | lateral penalty + safety margin + channel crossing |
| `_safe_v2` | reinforced safe detour | margin coefficient x4 |

---

## 6. Evaluation protocol (falsified twice before it settled)

| Level | Approach | Conclusion |
|---|---|---|
| L1 old protocol | 1000 episodes, random scenes, greedy policy | winner 82.4%; **not reproducible, void** |
| L2 fixed seeds | 250 episodes, one shared seed set, deterministic actions | winner 79.6% (ranking almost inverted versus L1) |
| L3 holdouts | decorrelated seeds (`--hash-seeds`, golden-ratio hashing), n >= 250, two independent holdout sets, paired McNemar | the only accepted standard today |

Attached discipline: any "improvement" must agree in direction on **two independent holdout sets**; the variance of a single
seed set is about **+/-6 pt**, enough to flip a ranking.

---

## 7. Results

| Metric | Value |
|---|---|
| Max evader speed | 5.0 m/s (pursuer ceiling, 3.3x the baseline) |
| Success | 1.5 m/s 73.5% / 2.5 72.5% / 3.8 71.5% / 5.0 **66-72.8%** (depending on seed set) |
| Mean capture | 2.99 / 3.38 / 3.93 / 4.10 s |
| Only reliably positive change | budget 800->1200: **+2.0 pt, timeouts 6.0% -> 0.8%** (weights unchanged) |
| Best of the nine-model benchmark | 79.6% (L2) / 82.4% (L1) |

---

## 8. Diagnostic conclusions (quantifying "why it crashes" down to milliseconds)

* The controller is **bang-bang**: median throttle is **1.00** in all three outcomes (success / collision / timeout), mean
  `|a1|` is 0.99.
* Failing episodes **never got close** to the target: collision episodes had a mean closest approach of 5.83 m, and only 2.1%
  ever entered 2 m.
* At the moment of impact: corner clearance 0.010 m, `|omega|` 1.95, speed 4.16 m/s, **centre lidar only 0.060 m ~ 14 ms**.
* Geometrically infeasible: `v/omega = 5/3 = 1.67 m` is the minimum turn radius, while clearing a 0.9 m half-width corner needs
  < 1.2 m.
* Reward-side structural flaws: `align` pays 3.4 per step (not closed-loop), a whole timeout episode is worth ~3400 (55% of a
  success), one crash costs only 1.9 s.
* Decisive negative result: layering a "cut throttle when lidar < 0.4 m" rule -> success 69.2% -> **44.0%**, collision rate
  **unchanged** (the impact is on corners the centre rays cannot see).

---

## 9. Engineering and reproducibility

* **Code structure**: `src/` is the import root (4 shared modules), subdivided into
  `training / evaluation / diagnostics / visualization / tools`; each script has a 6-line path bootstrap and runs from any cwd
  (27 scripts, all runnable with `--help`).
* **Environment adaptation**: `src/rl_boot.py` stubs `torch.utils.tensorboard`, bypassing the
  tensorboard -> tensorflow -> sklearn import crash; the in-repo `.venv_rl` pins numpy 2.0.2 (1.x cannot deserialize these
  checkpoints).
* **Four reproducibility checks**: environment determinism (trajectory hash), evaluation determinism (episode-by-episode
  comparison, 0 mismatches), training determinism (identical weight hash for the same seed, different for a new seed),
  artefact manifest (sha256).
* **Fixed settings**: `--seed 42`, single thread, `DummyVecEnv`, `use_deterministic_algorithms`.

---

## 10. Paste-ready copy

### 10.1 Repository description

```
MuJoCo + PPO pursuit-evasion: 12-stage curriculum (0->16 obstacles, 16.1M steps), evader pushed to the pursuer's 5.0 m/s ceiling (3.3x). Full 10-term reward evolution, 9 variant checkpoints, corner-collision negative results, bit-reproducible.
```

### 10.2 Topics

```
reinforcement-learning  ppo  mujoco  pursuit-evasion  stable-baselines3
curriculum-learning  reward-shaping  gymnasium  robotics-simulation
negative-results  reproducibility  python
```

### 10.3 Highlights (8 items, technical)

```
1. Environment: 20x20 m / 4-16 random obstacles / 1.0x0.6 m body / 16 rays, 10 m, from the car centre / 33-dim observation /
   100 Hz / direct kinematic control (v = a0*5 m/s, omega first-order filtered to 3 rad/s).
2. Reward: a 10-term backbone (progress / align / speed / warning / stall / step / turn / channel / success / collision) that
   evolved through five rounds into 8 additional terms (lateral penalty, safety margin, channel crossing, detour, dynamic
   distance weighting, amplified proximity, action-change penalty, corner danger).
3. Curriculum: 9 stages -> 12 stages (capture radius 4.0->1.0 m, obstacles 0->16, 16.1 M steps), plus an 8-level speed
   curriculum up to 5.0 m/s.
4. Nine variant branches, one checkpoint each (large obstacles, improved normal, hard scenes, corner focus, reinforced corner
   focus, proximity + corner penalty, safe detour, reinforced safe detour, plus the baseline), all archived and re-evaluable.
5. Evaluation protocol evolved in three steps: 1000 random-scene episodes -> 250 fixed-seed episodes -> decorrelated seeds with
   two holdout sets and paired McNemar; the old-protocol winner at 82.4% scores 76.8% under the new protocol and the ranking
   inverts.
6. The only reliably positive change: episode budget 800->1200 steps with weights unchanged, 5.0 m/s success 66.8%->68.8%,
   timeouts 6.0%->0.8%.
7. All four corner attempts (corner reward / clearance observation / TTC observation / re-weighting) landed inside the +/-6 pt
   noise; the diagnosed root cause is "corner sweep missing from the observation (14 ms reaction window) plus steering
   saturation (1.67 m versus the required <1.2 m)".
8. Engineering: 27 scripts split by purpose, runnable from any cwd; environment/evaluation/training determinism checks plus
   sha256 of the artefacts.
```

### 10.4 Short pitch (technical, three sentences)

```
A MuJoCo + PPO dual-car pursuit-evasion experiment: the pursuer is a pure policy (no teacher, no rule takeover), the evader is
scripted (away-from-pursuer plus obstacle/wall repulsion), the arena is 20x20 m with 4-16 obstacles, the observation is 33-dim
(including 16 rays of 10 m), and control is kinematic at 100 Hz.
Training runs a 9->12-stage curriculum (capture radius 4.0->1.0 m, obstacles 0->16, 16.1 M steps), then an 8-level speed
curriculum pushes the evader to 5.0 m/s (3.3x the baseline); the reward evolved from a 10-term backbone into 8 additional
terms, and nine branches each left a checkpoint.
Evaluation was upgraded from "1000 random-scene episodes" to "decorrelated seeds + two holdout sets + paired McNemar", which
is what measured out that most changes were noise (the only reliably positive one being the episode budget going from 800 to
1200 steps).
```

### 10.5 Long pitch (technical, one paragraph)

```
A MuJoCo + PPO dual-car pursuit-evasion project. The pursuer is a pure policy (no teacher, no rule takeover), the evader is an
in-environment script (away-from-pursuer plus obstacle/wall repulsion), the arena is 20x20 m with 4-16 randomly placed
obstacles, the body is 1.0x0.6 m, a 16-ray 10 m lidar is emitted from the car centre, the observation is 33-dim, control is
kinematic (v = a0*5 m/s, omega first-order filtered to 3 rad/s), and stepping is 100 Hz. Training has three parts: a 9->12-stage
curriculum (capture radius 4.0->1.0 m, obstacles 0->16, 16.1 M steps); nine variant branches on top of the 12-stage baseline
(one checkpoint each: large obstacles, improved normal, hard scenes, corner focus, reinforced corner focus, proximity + corner
penalty, safe detour, reinforced safe detour); and an 8-level speed curriculum that lifts the evader from 1.5 to 5.0 m/s
(2.96 M steps, shifting only normalisation dimension 30 on each level change so the policy input has zero drift). The reward
starts from a 10-term backbone (progress 40 / align 5 / speed 2.5 / warning 30 / stall / step -0.3 / turn 1.0 / channel /
success 3000 / collision 700) and gained 8 terms over five rounds: lateral penalty, safety margin, channel crossing,
procedural detour, dynamic distance weighting, action-change penalty, amplified proximity (prox_factor) and corner danger
penalty; a later full re-specification with a TTC penalty was a negative result. The evaluation protocol iterated three times:
1000 random-scene episodes -> 250 fixed-seed episodes -> decorrelated seeds with two independent holdout sets and paired
McNemar, which revealed that single-seed-set variance of +/-6 pt is enough to flip a ranking. Final conclusions: the only
reliably positive change is the episode budget going from 800 to 1200 steps (+2 pt, timeouts 6.0%->0.8%); all four corner
attempts sit inside the noise, with the root cause being that corner sweep is absent from the observation (centre lidar reads
0.060 m, about 14 ms, before impact) and steering is saturated (1.67 m minimum radius versus <1.2 m required).
```
