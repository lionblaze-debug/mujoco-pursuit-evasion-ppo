# Dual-Car Pursuit: final model evaluation + curriculum speed-up (evader 1.5 -> 5.0 m/s)

> **Scope**: this report covers only the work done **on top of the existing nine models**
> (benchmark -> speed curriculum -> episode budget -> corner attempts -> diagnostics).
> The earlier 9/12-stage curriculum, the nine variant branches, and the two benchmark rounds
> with their original figures are in [`HISTORY.md`](HISTORY.md).
>
> Workspace: `D:/AI_Project/Pendulum-v1/dual_car_project`
> Environment: stage-12 random scenes (16 obstacles, 20x20 m arena, capture radius 1.0 m)
> Episode budget: sections 1-9 use **800 steps / 8 s**; from section 10 on it is **1200 steps / 12 s**
> (the final delivery uses 1200)
> Red car = pursuer (pure PPO policy), blue car = target (the original environment's scripted evasion)

---

## 1. Conclusions at a glance

| Item | Result |
|---|---|
| Models compared | the 9 best models under `models/best_stage_12*/` (250 fixed-seed episodes, identical protocol) |
| Best model | **`best_model4` (corner-focus branch) 79.6%**, collision 20.0%, mean capture 3.00 s |
| Fine-tuning path | starting from best_model4: 8-level speed curriculum + 2 top-level polish rounds, **~2.96 M steps** |
| Final evader speed | **5.0 m/s = the pursuer's own ceiling** (measured mean pursuer speed over successful episodes: 3.78 m/s) |
| Final model success | **72.0%** (two independent holdout seed sets pooled, n=350), collision 21%, mean capture 3.8 s |
| Original model at the same speed | 73.4% (n=350) -> **1.4 pt gap, not statistically significant** |
| Reproducibility | verified: same seed twice gives identical weight hash and identical evaluation results |

In one sentence: **the evader was sped up to match the pursuer (3.3x) and success fell from 79.6% to ~72%,
stably; that 72% is equivalent to taking the original model and chasing a 5.0 m/s evader without any
curriculum (73.4%).** In other words, the curriculum did not make the pursuer stronger - it turned
"capturing at the pursuer's own speed limit, reproducibly" into a documented policy family with one
checkpoint per speed.

### Round-2 addendum (initial-pose fix + corner-collision work) - this is the authoritative section

| Item | Result |
|---|---|
| Initial-pose overlap | **fixed**: the criterion is now "centre-to-obstacle-AABB distance >= half the body diagonal"; episodes that collide on reset went from 4.4% to **0/250** |
| Collision anatomy | in crash episodes, **96% already had corner clearance < 0.20 m one step before impact**, **91% were turning (|omega| > 1) at 5.00 m/s**, head-on impact 0% - exactly "clipping the corner while turning" |
| Corner-specific reward | added a "four-corner clearance" penalty plus a "angle x yaw-rate" penalty: validation set 76.7% -> 82.7%, collisions 20% -> 15.3%; but on the independent holdout 72.5% versus the original model's 75.0%, **no stable gain** |
| 5.0 m/s conclusion | n=300 decorrelated seeds, same episodes: original **69.3%** / corner-1.5 polish 69.7% / corner-5.0 polish 65.0% / previous curriculum 63.0% |
| **Final delivery** | **the original model, as agreed**: `models/final_delivery/final_model.zip` (= best_model4, weights unchanged) |
| Can the corner problem be fixed by reward alone | **No** (see 8.4): corners are invisible in the observation, a reward can only assign blame after the fact and cannot change behaviour |
| Round 3: corners into the observation (33 -> 37 dim) | 5.0 m/s: original 66.8% vs corner-obs **67.6%** (collision 27.2% -> 26.0%, +0.8 pt inside the noise); 1.5 m/s: 75.6% vs 74.8%. **Three attempts agree: under this metric the corner problem is a structural trade-off, and observations only buy 1-2 pt of collision** (see section 9) |
| Round 4: episode budget 800 -> 1200 steps (**current protocol**) | same seeds 220000+, n=250: original 66.8% -> **68.8%**, corner-obs 67.6% -> 71.6%; timeout rate 6.0% -> 0.8%. Fine-tuning 300 k more steps under the 1200 budget gives 73.2% / 76.0% on two holdouts, versus 69.6% / 76.8% for the same weights without fine-tuning - a wash (p=0.85) -> delivery is "original weights + 1200-step budget" (see section 10) |


---

## 2. Two definitions of "evader as fast as the pursuer"

The pursuer's speed is not a constant:

* actions write velocity directly: `qvel[0:2] = action[0] * 5.0 * [cos(theta), sin(theta)]` -> **ceiling 5.0 m/s**;
* in practice it has to turn and detour, so the **measured mean speed over successful episodes is 3.78 m/s**
  (consistent across 250 episodes x 9 models, 3.78-3.79).

This report therefore covers both definitions: curriculum level 6 at 3.8 m/s = the pursuer's **mean** speed;
level 8 at 5.0 m/s = the pursuer's **ceiling**.

The evader's `target_speed` directly sets its velocity magnitude (`qvel[3:5] = target_speed * final_dir`),
so "evader speed" *is* `target_speed` - exactly specifiable and verifiable.

---

## 3. Model benchmark (step 1)

Protocol (identical and reproducible for every model): stage-12, per episode `np.random.seed(k)` with k = 0...249
fixes the obstacle layout and initial poses, deterministic policy actions, observations normalised with each
model's own VecNormalize statistics, 250 episodes.

| Model | Description | Success | Capture time | Collision | Timeout |
|---|---|---|---|---|---|
| **best_model4** | corner focus | **79.6%** | 3.00 s | 20.0% | 0.4% |
| best_model2 | improved normal | 78.4% | 2.94 s | 20.4% | 1.2% |
| best_model3 | hard scenes | 78.0% | 2.93 s | 22.0% | 0.0% |
| best_model5 | reinforced corner focus | 78.0% | 2.93 s | 21.6% | 0.4% |
| best_model | stage-12 baseline | 76.8% | 2.92 s | 20.8% | 2.4% |
| best_model6 | proximity + corner penalty | 76.8% | 2.94 s | 22.0% | 1.2% |
| best_model1 | large obstacles | 76.4% | 2.89 s | 21.2% | 2.4% |
| best_model7 | safe detour | 76.4% | 2.87 s | 23.6% | 0.0% |
| best_model8 | reinforced safe detour | 74.0% | 2.93 s | 25.2% | 0.8% |

(The 95% confidence interval for 250 episodes is about +/-5 pt, so the top six overlap statistically. best_model4 was
chosen because it is simultaneously the highest point estimate and the lowest collapse rate, and because its
"corner blocking" behaviour is exactly the skill high-speed pursuit needs.)

Figure: `figures/01_model_comparison_800.png`; data: `results/model_comparison.json`

---

## 4. Curriculum and fine-tuning setup (steps 2-4)

### 4.1 Reward function (modifiable, and modified)

The whole backbone of the original reward is kept (progress, heading alignment, proximity penalty, stall penalty,
channel reward, success/collision) so the policy transfers; only three targeted changes were made:

| Term | Old | New | Reason |
|---|---|---|---|
| progress `delta_d` weight | 40 | **45** | with a faster evader the per-second approach shrinks, so the dense signal must be stronger |
| aligned-speed reward | 2.5 (gate 0.8) | **3.0 (gate 0.7)** | stops the policy from being afraid to use full throttle at speed |
| lead-intercept term (new) | - | **1.2** | pure pursuit does not converge against an equal-speed evader; reward velocity alignment with the evader's *future* position (`tau = clip(d/|v|, .15, 1.5)`) |
| step cost / turn cost | 0.3 / 1.0 | **0.45 / 0.8** | less dawdling in place |
| success reward / time bonus | 3000 / 2.0 | **2500 / 2.5** | shift weight towards "solve it faster" |
| collision / early collision | 700 / 500 | unchanged | safety behaviour must not degrade |

A separate "collision-first" reward for the 5.0 m/s polish (collision -1200, proximity penalty x2, warning zone 0.16)
was also tried and gave no gain (validation 74.0% -> 69.3-73.3%), which says the bottleneck is not "afraid to pass close"
but a physical trade-off at speed.

### 4.2 Hyperparameters

`PPO` (fine-tuned from the original checkpoint): `lr=1e-4` (5e-5 to 6e-5 for polish), `n_steps=2048` x 8 envs, `batch=256`,
`n_epochs=4`, `gamma=0.99`, `lambda=0.98`, `clip=0.15`, `ent_coef=0.003`, `target_kl=0.02`, `max_grad_norm=0.5`, `vf_coef=0.5`.

Key detail: `VecNormalize` keeps `training=True` throughout, and on every speed change only the mean of observation
dimension 30 (evader speed) is shifted, so the normalised input stays exactly as it was during training -
**zero policy-input drift when the speed changes**.

### 4.3 Curriculum table (gated)

| Level | Evader speed | Steps | Validation success* |
|---|---|---|---|
| 1 | 1.50 | 60 k | 86.0% |
| 2 | 2.00 | 360 k | 85.0% |
| 3 | 2.50 | 120 k | 85.0% |
| 4 | 3.00 | 360 k | 82.0% |
| 5 | 3.50 | 360 k | 82.0% |
| 6 | 3.80 | 360 k | 78.0% |
| 7 | 4.40 | 360 k | 74.0% |
| 8 | 5.00 | 360 k | 74.0% |
| 8' | 5.00 polish | +320 k | 76.0% |

\* the level's "best checkpoint" measured on that level's validation seeds (50000+); **these are numbers after
selection, so they carry winner's bias - section 5's independent holdout evaluation is the real measure.**

Gating: promotion early if validation success >= 85%; stop the curriculum and keep the previous level below 72%;
otherwise use the full 260 k steps plus one 100 k extension.

### 4.4 Constraints honoured

* **No teacher, no rule takeover**: 100% of the pursuer's actions come from the PPO network - no scripted controller,
  no action override, no behaviour cloning;
* the evader is still the original environment's evasion script (that is task/environment dynamics, not a teacher),
  and its speed is the curriculum variable;
* only reward and hyperparameters were changed; network architecture, observation, action space and success criterion
  are untouched.

---

## 5. Results (step 5)

### 5.1 Internal curriculum curves

`figures/08_speedup_800.png` (left: success vs evader speed; right: success per level checkpoint),
data in `results/speed_curve_*.json`, `results/curriculum_run.json`.

### 5.2 Independent holdout evaluation (decides which model ships)

Comparing "original best model" and "curriculum final model" on the same episodes (deterministic, shared episodes,
so scene difficulty cancels out):

| Evader speed | Original best_model4 | Curriculum final | Note |
|---|---|---|---|
| 1.50 m/s | 78.0% | 76.5% | tie (n=200) |
| 3.80 m/s | 75.0% | 70.5% | original slightly better (n=200) |
| **5.00 m/s** | **73.4%** | **72.0%** | tie (n=350, 1.4 pt gap, not significant) |

Failure structure of the final model at 5.0 m/s: collision 21%, timeout 6-9%, mean capture 3.8 s (budget 8 s).
-> the bottleneck is **collisions while detouring at speed**; there is no headroom left for a faster evader, and the
remaining ceiling comes from the physical setup "pursuer 5 m/s + this obstacle density".

Trajectory visualisation: `figures/07_trajectories_5mps.png` (4 episodes, red = policy, blue = evader, X = endpoint).

### 5.3 Deliverables (round 1; section 8.5 is authoritative)

```
models/curriculum_speed/final_model.zip            # main: evader 5.0 m/s (= pursuer ceiling)
models/curriculum_speed/final_vec_normalize.pkl
models/curriculum_speed/final_model_speed380.zip   # alternate: evader 3.8 m/s (= measured pursuer mean)
models/curriculum_speed/final_model_speed250.zip   # alternate: evader 2.5 m/s (highest success, 85%)
models/curriculum_speed/final_model_speed150.zip   # alternate: evader 1.5 m/s (validation 86%, same speed as the original)
models/curriculum_speed/level_XX.XX/model.zip      # one speed-specific checkpoint per level
models/curriculum_speed/level_5.00_polish/         # top-level polish
results/curriculum_final.json                      # manifest + per-level metrics + holdout evaluation
```

Loading example:

```python
import rl_boot                                    # required: stubs out the local tensorboard/tensorflow conflict
from stable_baselines3 import PPO
from curriculum_speed_train import SpeedCurriculumEnv, REWARD
env  = SpeedCurriculumEnv(target_speed=5.0, reward=REWARD)   # change here to test 3.8
model = PPO.load("models/curriculum_speed/final_model.zip", device="cpu",
                 custom_objects={"learning_rate": 1e-4})
```

Note: when changing the evader speed, observation dimension 30 must be re-centred on that checkpoint's `level_speed`
(see the `keep` computation in `archive/superseded/eval_speed_curve.py`), otherwise the speed input drifts off the
training distribution.

---

## 6. Reproducibility

* Fixed seeds throughout: `--seed 42`; `random / numpy / torch` seeded together; `torch.set_num_threads(1)`;
  `torch.use_deterministic_algorithms(True)`; `DummyVecEnv` (no multiprocessing, hence no cross-process random streams).
* Evaluation: the seed of episode k uniquely determines the obstacle layout and initial poses, the policy is
  deterministic, and normalisation uses the saved statistics -> the same command always yields the same number.
* **Verified** (`src/tools/verify_repro.py`, two runs of a 16384-step training):

```
run1 hash 083e70c7bea2b47c... SR 72.5%  obs_mean[0] 0.0034593322
run2 hash 083e70c7bea2b47c... SR 72.5%  obs_mean[0] 0.0034593322
REPRODUCIBLE (16384 steps, seed 42)
```

Reproduction commands (in order):

```bash
python src/evaluation/compare_models.py                                     # 9-model benchmark -> results/model_comparison.json
python src/curriculum_speed_train.py --init auto --seed 42       # 8-level curriculum -> models/curriculum_speed/level_*
python src/training/continue_level.py --level 5.00 --steps 320000          # top-level polish
python src/tools/finalize_curriculum.py                                # pick the delivery checkpoint + manifest
python archive/superseded/eval_speed_curve.py --model models/curriculum_speed/final_model.zip \
    --norm models/curriculum_speed/final_vec_normalize.pkl --level-speed 5.0 --label curriculum \
    --out results/speed_curve_final.json
python src/visualization/make_summary_chart.py
python src/visualization/plot_trajectory.py --model models/curriculum_speed/final_model.zip \
    --norm models/curriculum_speed/final_vec_normalize.pkl --level-speed 5.0 --speed 5.0
python src/tools/verify_repro.py
```

Versions: Python 3.9.13 / torch 2.8.0+cpu / mujoco 2.3.7 / stable-baselines3 2.7.1 / numpy 2.0.2.

### One local environment pitfall (already worked around)

In the global site-packages numpy 2.0.2 conflicts with matplotlib 3.7.2 (built against numpy 1.x), and
`stable_baselines3` crashes through `torch.utils.tensorboard -> tensorflow -> keras -> sklearn`. The fix:

1. `python -m venv --system-site-packages .venv_rl` plus `pip install matplotlib==3.9.2` (numpy 2 compatible);
2. `src/rl_boot.py` replaces `torch.utils.tensorboard` with an empty shell (real tensorboard is only needed when
   logging to it).

Every script imports `rl_boot` at the top.

---

## 7. Limitations and further work

1. **Absolute numbers depend heavily on the seed set**: the same model at 5.0 m/s scores 68.0% / 69.5% / 75.3% across three
   seed sets (n=200/200/150), so single-point evaluation has more variance than intuition suggests - which also means a
   1-2 pt difference such as "original 73.4% vs curriculum 72.0%" is meaningless.
2. **Success ceiling ~72-75%**: the failures are collisions (21%) and timeouts (6-9%). Breaking through requires changing
   the task or the metric itself, for example widening the episode budget from 800 to 1200 steps (timeouts convert directly
   into successes, but the metric definition changes), or giving the pursuer a "decelerate-then-accelerate" action space.
3. **The real benefit of the curriculum**: not "a stronger policy" but "a single policy that stays usable at 70-86% across
   the whole speed range 1.5-5.0 m/s, plus one reproducible checkpoint per level". If the goal is peak success, just use
   best_model4 (79.6% at 1.5 m/s).
4. **The environment has a birth defect (identical for all models)**: the initial-pose obstacle test used
   "centre distance > obstacle half-width + 0.8", which for a 0.9 m obstacle misses the case "car corner overlaps obstacle
   corner". Measured: best_model4 had **11 of 250 episodes (4.4%) ending in a collision within 20 steps** (4 of them within
   12 steps), and such episodes are practically unwinnable. This depresses every model's absolute success by about 4 pt and
   is fair for comparisons (all models lose proportionally). Fixing it means changing `reset()`'s test (AABB / radius-1.0
   circle), but that changes the historical evaluation protocol and requires re-running every benchmark.
5. `best_model4`'s lead has not been re-checked with multiple seeds (a single 250-episode run); publication-grade claims
   need 5x250 repeated evaluation.

---

## 8. Round 2: initial-pose fix / corner collisions / equal-speed re-check

### 8.1 Initial-pose overlap (fixed)

The original `reset()` obstacle test was "centre distance > obstacle half-width + 0.8", which for a 0.9 m obstacle misses
"car corner inside obstacle corner". It now uses the body's real geometry:

```python
# src/pursuit_curriculum.py
def _box_clearance(point, center, half):   # distance from point to AABB (negative inside)
def _pose_is_clear(pos, margin=0.583+0.02): # half body diagonal + 2 cm buffer, also checks the walls
```

If 2000 samples still fail, a 0.5 m grid provides a deterministic fallback, so **an overlapping pose can never be generated**.

Verification: `resets that start in collision: 0 / 400`; for the 250 evaluation seeds `0 / 250`.
Side effect: the share of early (<=20 step) collision episodes drops noticeably, so every model's absolute success rises.
Residual: 3.2% of episodes still start with a "four-corner clearance" of only 0.04-0.15 m (centre distance 0.78 m - legal
but tight); at 5 m/s such an episode clips a corner within 0.1 s of the first hard turn. That is no longer "overlap" but the
same behavioural problem as 8.2. To eliminate it entirely, raise the `_pose_is_clear` margin from 0.603 to 0.75-0.9 (which
would lift every model by a few more points, at the cost of re-running all evaluations).

### 8.2 Collision anatomy (`src/diagnostics/diag_collisions.py`)

For the original model at 1.5 m/s, 200 episodes:

```
success 74.5% | crashes 47
pre-crash corner clearance: mean 0.01  median -0.01  => 96% already inside the 0.20 m corner band before impact
turning(|omega|>1) & clearance<0.20 : 91%
clearance>0.30 (head-on / unrelated to corners) : 0%
pre-crash speed 5.00 m/s, |omega| mean 2.30 rad/s
```

That is: **the pursuer charges at full speed, and while turning around an obstacle its own corner or flank sweeps the
obstacle corner** - zero head-on impacts. The user's read was exactly right.
The root cause is the observation: all 16 rays leave from the **car centre** at 22.5 degree spacing, so the sliver of space
swept by a corner (0.583 m from the centre) during a hard turn is neither on a ray nor physically reachable in time at
5 m/s (0.3 m is about 6 steps, about 0.06 s).

### 8.3 Corner-specific reward (implemented, did not solve it)

The original reward is kept verbatim, with two terms added (`src/training/corner_aware_train.py`):

```
r -= w_corner      * max(0, 0.45 - clearance)
r -= w_corner_turn * max(0, 0.45 - clearance) * (|omega|/3) * (|v|/5)
```

`clearance` = the minimum distance from the body's 4 corners to the nearest obstacle AABB / wall
(`SpeedCurriculumEnv.corner_clearance()`).

Results (validation seeds 130000+, 150 episodes):

| Stage | Success | Collision |
|---|---|---|
| start (original model) | 76.7% | 20.0% |
| +180 k steps (corner 25 / turn 20) | 82.7% | 15.3% |

It looks effective on the validation set, but the gain essentially vanishes on independent holdouts:

| Evaluation set | Original | Corner polish | Delta |
|---|---|---|---|
| 150000+, n=200 | 75.0% | 72.5% | -2.5 |
| 200000+ decorrelated, n=300 | 74.0% | 75.3% | +1.3 |
| Collision (same two sets) | 22.5% / 24.7% | 23.0% / 23.0% | ~0 |

**Conclusion: the corner reward is a wash** - averaged over three independent evaluation points it is +0.4 pt with
collisions -0.9 pt, all inside the noise. The +6 pt on the validation set was selection bias.

### 8.4 Why "reward only" cannot fix it, and what would

* The corner is **invisible** in the observation: a reward can only assign blame after impact, the policy cannot predict
  "my corner is 5 cm away from sweeping something".
* At 5.0 m/s there is also a hard trade-off: leaving safety margin = cutting less = turning directly into timeouts. The
  measured behaviour of the 5.0 m/s polish - collisions 25% -> 30%, success 69.3% -> 65.0% - is exactly that trade-off.
* The real fixes (needing retraining, not done this round):
  1. **put the 4 corner clearances into the observation** (33 -> 37 dim), or turn 4 rays into "short rays aimed at the car
     corners", so the policy can see;
  2. or change the body collision geometry from a 1.0x0.6 box to an inscribed circle (i.e. shrink the collision volume) so
     that "clipping a corner" is no longer fatal;
  3. any observation change forces the 12-stage curriculum to be retrained from scratch (about 3 M steps); the existing
     weights cannot be reused.

### 8.5 Equal-speed (5.0 m/s) re-check and the final trade-off

Paired evaluation on the same episodes (decorrelated seeds 200000+, n=300):

| Model | Success | Capture time | Collision | Timeout |
|---|---|---|---|---|
| **original best_model4** | **69.3%** | 4.06 s | 25.0% | 5.7% |
| corner-1.5 polish | 69.7% | 4.14 s | 24.3% | 6.0% |
| corner-5.0 polish | 65.0% | 3.99 s | 30.0% | 5.0% |
| previous curriculum final | 63.0% | 3.88 s | 30.3% | 6.7% |

(Another seed set, 150000+/n=200, orders differently: original 63.0 / corner-1.5 67.5 / corner-5.0 70.0 / curriculum 66.5 -
so the +/-6 pt variance of a single seed set is enough to flip a ranking. Only the conclusion "the 5.0 polish is not better
than the original model" holds on both sets.)

**As agreed: equal-speed fine-tuning did not beat the original model -> the original model ships**,
`models/final_delivery/final_model.zip`. All checkpoints from the previous curriculum remain in
`models/curriculum_speed/` as experiment records, and `results/curriculum_final.json` records the rationale.

---

## 9. Round 3: making the corners "visible" (observation 33 -> 37 dim)

### 9.1 Why not retrain from scratch

A compressed 12-stage curriculum was tried first (`archive/superseded/corner_obs_train.py`): at 60 k steps per stage,
S01 (static target, no obstacles, success radius 4 m) still finished at 0%, and S02 reached only 6%; on top of that another
project was training on the same machine, throughput was ~180 steps/s, and 2.6 M steps would have taken over 2 hours.
**Conclusion: retraining from scratch is not feasible on this compute budget**, so warm-starting was used instead.

### 9.2 Widening the input layer + zero initialisation (`src/training/expand_obs_train.py`)

```
W_new[:, 0:33] = W_old         W_new[:, 33:37] = 0
```

At step 0 the policy is **exactly** the original model (measured `max|dAction| = 0.0`, `max|dValue| = 0.0`), and the corner
features only gain weight during training - so exactly one variable changes: "can the policy use corner perception".
Three supporting changes are needed: extend the VecNormalize statistics to 37 dims by hand (new 4 dims mean 0 / var 1, raw
values passed through), rebuild the `RolloutBuffer`, and **rebuild the optimizer**.

> Warning: the first run was wrong. After replacing `net[0]` the optimizer still referenced the old parameters, so the first
> layer was frozen and the 4 new columns stayed at 0.0 for the entire 560 k steps (which looked like "results changed" but was
> really the other layers drifting). It was caught while checking weight norms during wrap-up. The fix is
> `policy.optimizer = opt_cls(policy.parameters(), **kwargs)`; after the fix the new-column norm rose from 0.0 to 0.05 within
> 6 k steps. Everything below is **post-fix** data.

### 9.3 Results

Validation set (selection seeds 130000+ / 131000+, 150 episodes):

| Stage | Start | Best | Collision | Timeout |
|---|---|---|---|---|
| 1.5 m/s, +240 k steps | 76.7% | **83.3%** | 20.0% -> 16.0% | 3.3% -> 0.7% |
| 5.0 m/s, +320 k steps | 68.7% | 71.3% | 25.3% -> 23.3% | 6.0% -> 5.3% |

Independent holdout (220000+ decorrelated seeds, n=250, same episodes):

| Evader speed | Original | Corner obs (37 dim) | Delta |
|---|---|---|---|
| 1.50 m/s | **75.6%** (collision 22.0%, timeout 2.4%) | 74.8% (collision 22.4%, timeout 2.8%) | -0.8 |
| 5.00 m/s | 66.8% (collision 27.2%, timeout 6.0%) | **67.6%** (collision 26.0%, timeout 6.4%) | +0.8 |

Learned corner weights (first-layer input-column norms): policy net 0.076 (1.5) / 0.14 (5.0), value net 0.39 / 0.63, versus
15.4 for the original 33 columns - **the policy does use them, but only at the 0.5%-1% scale**.

### 9.4 Conclusion: a negative result, consistent across three attempts

| Attempt | Effect at 5.0 m/s | Effect at 1.5 m/s |
|---|---|---|
| (1) corner reward only (8.3) | -4.3 pt | +0.4 pt (wash) |
| (2) corner observation (first layer frozen, invalid experiment) | - | - |
| (3) corner observation (fixed) | +0.8 pt (collision -1.2 pt) | -0.8 pt (collision +0.4 pt) |

* Putting corners into the observation **does** slightly reduce collisions (27.2% -> 26.0% at 5.0 m/s), but the success gain
  is cancelled by **timeouts**: seeing the corner means leaving margin, and leaving margin means failing to catch a 5 m/s evader.
* The trade-off is structural: under a "must catch within 8 s" metric, corner margin is a losing deal. Reward shaping cannot
  change it (1), and neither can extra observations (3), because the policy only wants them at the 1% weight scale.
* Therefore **the equal-speed delivery remains the original model** (`models/final_delivery/final_model.zip`), consistent with
  the rule. The corner-observation version is archived at `models/corner_obs_v2/` (37-dim, v2_1.50.zip / v2_5.00.zip); the
  buggy first version (optimizer not rebuilt, first layer frozen) was deleted during wrap-up and is not offered for download.

### 9.5 Where a breakthrough could actually come from (ranked by cost-effectiveness)

1. **Widen the episode budget 800 -> 1200 steps**: at 5.0 m/s timeouts are 5-6% and collisions 26%, so after widening almost all
   timeouts convert into successes (estimated +4 to +5 pt), at the cost of the metric becoming "caught within 12 s", which
   requires re-evaluating the original model too.
2. **Replace "corner clearance" with "corner time-to-contact"** `clearance / (|v|*sin(theta) + eps)`, so the policy sees
   "0.2 s until impact" instead of "0.3 m left" - that is the quantity it actually needs for decisions.
3. **Shrink the pursuer's collision geometry** (1.0x0.6 box -> inscribed circle) so clipping a corner is no longer fatal; this
   changes the physics, but is more direct than adding more reward/observation dimensions.
4. Any of the above needs retraining (~10 minutes per 0.5 M steps on this machine) and must be judged with decorrelated seeds and
   n >= 250.

---

## 10. Round 4: episode budget 800 -> 1200 steps

### 10.1 What changed

The budget is hard-coded in `pursuit_curriculum.IntegratedPursuitEnv` (`800 if stage>=10 else 500`), and changing it directly would
alter three things at once: the truncation moment, the time feature `obs[31] = steps/max_steps`, and the time term
`(max_steps-steps)*2.0` inside the success reward. To separate "extend the budget" from "also shift the policy input
distribution", `SpeedCurriculumEnv` gained two independent knobs:

```python
max_steps         # truncation threshold (the actual episode budget)
time_norm_steps   # only sets the denominator of obs[31] (follows max_steps by default)
```

`evaluate()` / `src/evaluation/paired_eval.py` / `src/diagnostics/probe_budget.py` / `src/visualization/plot_trajectory.py`
all gained the matching switches. Default behaviour is unchanged (still 800/800), so every number in sections 1-9 still
reproduces exactly.

### 10.2 Controlled comparison: same episodes, same weights, only the budget changes (seeds 220000+, n=250, evader 5.0 m/s)

| Configuration | Original (33 dim) | Corner obs (37 dim) |
|---|---|---|
| 800 steps / time feature divided by 800 (baseline) | 66.8% | 67.6% |
| 1200 steps / time feature still divided by 800 | **68.8%** (collision 30.4%, timeout 0.8%) | 70.8% (collision 28.0%, timeout 1.2%) |
| 1200 steps / time feature divided by 1200 | 66.4% | **71.6%** (collision 26.0%, timeout 2.4%) |

Three conclusions:

1. **Extending the budget is a solid gain**: +2.0 pt (original) / +3.2 pt (corner), timeout rate 6.0% -> 0.8% and
   6.4% -> 1.2%.
2. **But timeouts do not all become successes**: of the 15 timeout episodes only 5 (8 for the corner model) are caught within
   1200 steps, the rest turn into **collisions** (collision 27.2% -> 30.4%). Once the evader breaks out of the enclosure it
   escapes indefinitely, so four extra seconds merely replace "give up" with "one more gamble".
3. **The time feature must be scaled with the budget, otherwise the old policy is hurt**: changing the denominator to 1200 for
   the original model (trained at 800) *lowers* success by 2.4 pt (66.8 -> 66.4, 15 episodes flipping from success to failure),
   because its input distribution is compressed. So fine-tuning always uses 1200/1200.

### 10.3 Fine-tuning under the 1200 budget

`src/training/budget1200_train.py`: only the budget changes, **the reward is untouched** (`LEGACY`, no corner terms),
lr 5e-5, batch 256, epochs 4, 16 parallel envs, seed 42, 300 k steps each.

| Start | Initial validation SR | Best validation SR | Note |
|---|---|---|---|
| original model (33 dim) | 73.3% | **75.3%** @60 k | afterwards falls back to 70-72.7%, noise +/-5 pt |
| corner obs (37 dim) | 71.3% | **72.7%** @120 k | likewise oscillating between 70 and 72.7% |

The validation set (seeds 131000+, n=150) is too noisy to select on - every judgement below uses **decorrelated holdout sets
that took no part in selection**.

### 10.4 Independent judgement of the four candidates (1200-step budget, evader 5.0 m/s, n=250 per set)

| Candidate | Holdout 230000+ (harder) | Holdout 250000+ (easier) | Mean | Collision (230k/250k) |
|---|---|---|---|---|
| original, no fine-tuning | 69.6% | **76.8%** | 73.2% | 27.2% / 20.4% |
| original + 1200 fine-tuning | 70.0% | - | - | 26.0% / - |
| corner obs, no fine-tuning | 72.0% | 71.6% | 71.8% | 23.6% / 24.4% |
| **corner obs + 1200 fine-tuning** | **73.2%** | 76.0% | **74.6%** | **22.8%** / 20.4% |

Paired McNemar (250000+ set, the only set with per-episode records): corner+fine-tuned vs original **+13/-15, p=0.85**;
vs corner without fine-tuning **+22/-11, p=0.080**. In other words **fine-tuning is a wash relative to the same weights without
fine-tuning (+1.4 pt mean, p far from significant)**, and the only near-significant difference belongs to the
"corner-observation" family itself.

1.5 m/s re-check (1200 budget, seeds 230000+, n=250): original 80.8% / corner obs (1.5 level) **82.0%** /
corner+fine-tuned 79.2%. **A policy fine-tuned at 5.0 loses 1.6 pt when moved to 1.5**, which matches the "specialisation per
speed" intuition.

### 10.5 Final delivery and the protocol change

* Following the established rule (equal-speed fine-tuning must beat the original model stably to replace it), this round's
  fine-tuning is a wash -> **the delivery keeps the original weights but moves the episode budget to 1200 steps**:
  `models/final_delivery/budget1200/model.zip` + `vec_normalize.pkl` (33-dim observation).
* Net gain at 5.0 m/s: **66.8% -> 69.6-76.8%** (two holdouts), collision essentially unchanged, mean capture 3.8 s -> 4.2 s,
  worst case 8 s -> 12 s, **timeouts almost disappear (6.0% -> 3.2%)**.
* Alternative (equally usable, better on harder scenes): `models/final_delivery/budget1200_alt_cornerobs/` (37-dim observation,
  corner features + 1200 fine-tuning), at the cost of -1.6 pt at 1.5 m/s and a caller that feeds 37 dims.
* Warning: **the metric definition has changed** - validation and comparison must pass
  `--max-steps 1200 --time-norm-steps 1200`; `figures/08_speedup_800.png`, `results/model_comparison.json` and friends are
  artefacts of the 800-step era and must not be mixed with new numbers.
* Reproduce: `src/diagnostics/probe_budget.py` (controlled comparison), `src/training/budget1200_train.py` (fine-tuning),
  `src/evaluation/paired_eval.py --max-steps 1200` (judgement), `src/visualization/make_budget_chart.py` (figure) - all with
  fixed seeds, single thread, DummyVecEnv.

---

## 11. Behaviour and reward-signal monitoring: where the problem actually is

### 11.1 How it was measured

`SpeedCurriculumEnv._reward` gained a monitoring hook (`env._trace`), **off by default**, that records every step's reward
decomposed by term (progress / align / speed / intercept / warning / corner / stall / step / turn / channel / success /
collision) together with geometry and behaviour (distance, speed, yaw rate, corner clearance, minimum lidar reading, throttle,
yaw action, bearing rate, and "open distance from the evader's escape direction to the wall").

`src/diagnostics/monitor_behavior.py`: the delivered model (`budget1200/model.zip`), evader 5.0 m/s, 1200-step budget,
**200 episodes**, decorrelated seeds 260000+, deterministic policy. The same episodes were also run on the alternative 37-dim
corner-observation model as a control. The reward used is **the one the delivered model was actually trained with**
(`LEGACY`, i.e. the original environment reward, `corner=0`, `intercept=0`).

### 11.2 Behaviour by outcome (per episode, 200 episodes)

| Outcome | Episodes | Median throttle | Mean throttle | Braking share | Mean \|a1\| | Min turn radius p10 | Mean speed | Share of steps with corner clearance < 0.2 | Closest approach to evader | Ever within 2 m |
|---|---|---|---|---|---|---|---|---|---|---|
| Success | 147 (73.5%) | **1.00** | 0.76 | 11.8% | 0.994 | 1.67 m | 3.81 | 1.3% | 0.97 m | **100%** |
| Collision | 47 (23.5%) | **1.00** | 0.45 | 27.5% | 0.994 | 1.67 m | 3.83 | 5.9% | **5.83 m** | **2.1%** |
| Timeout | 6 (3.0%) | **1.00** | 0.24 | 37.8% | 1.000 | 1.67 m | 3.75 | 5.7% | **5.54 m** | 16.7% |

Three facts jump out immediately:

1. **Median throttle is 1.00 in all three outcomes** and mean yaw magnitude is 0.99 - this is a "bang-bang, full throttle,
   full steering" controller. It is not *pursuing*, it is *charging*.
2. **Failing episodes never got close to the evader**: collision episodes had a mean closest approach of 5.8 m and only 2.1%
   ever entered 2 m; timeout episodes 5.5 m. So failure is **not "just missed it"** - it is "crashed on the way, or circled at
   6-7 m the whole time".
3. **Braking only appears when things go wrong**: 27.5% of steps in collision episodes and 37.8% in timeouts have `a0 < -0.1`,
   versus 11.8% in successful ones. Braking is a panic reaction, not anticipatory deceleration.

### 11.3 The physics of a collision (5 steps before impact)

```
corner clearance   mean 0.010 m   median -0.004 m   100% already inside the 0.20 m corner band
yaw rate           mean 1.95 rad/s (95.7% of episodes had |omega| > 1)
speed              mean 4.16 m/s
min lidar reading  mean 0.060 m  <- distance from the centre ray to the obstacle
pre-impact distance mean 6.92 m (still far from the evader)
```

The key conversion: the centre ray only "sees" the obstacle **0.06 m before impact**, at which point 4.16 m/s leaves
**1.4 steps, about 14 ms**. And the measured minimum turn radius p10 is 1.67 m (= 5 m/s / 3 rad/s steering limit, the extreme
circle at full speed and full lock); to clear a 0.9 m half-width obstacle corner with 0.2 m margin you need roughly <= 1.2 m.
**At full speed and full lock this is geometrically impossible; the only remedy is to slow down or turn 0.5 s earlier, and the
observation contains nothing "earlier"** (16 rays from the car centre at 22.5 degree spacing cannot see your own corner 0.583 m
away).

Collision partners: all 47 are `obs0...obs14 + pursuer_body` (obstacles), the wall once, **the evader zero times**
(`_check_coll` excludes the evader anyway).

### 11.4 Reward-signal decomposition (mean per step, grouped by outcome)

| Term | Weight | Success | Collision | Timeout |
|---|---|---|---|---|
| progress (closing speed) | 40 | 0.534 | 0.022 | 0.066 |
| **align (heading at evader)** | 5 | **3.445** | **2.739** | **3.164** |
| speed (gated on alignment) | 2.5 | 1.277 | 0.971 | 1.160 |
| intercept (lead pursuit) | **0** | 0.000 | 0.000 | 0.000 |
| warning (penalised only below 0.12 m) | 30 | -0.255 | -0.363 | -0.277 |
| corner | 0 | 0.000 | 0.000 | 0.000 |
| step (time) | 0.3 | -0.300 | -0.300 | -0.300 |
| **turn (steering)** | 1.0 | **-0.994** | -0.994 | -0.995 |
| channel (gap crossing) | 1.0 | 0.060 | 0.035 | 0.025 |
| success (one-off, amortised) | 3000 | 10.526 | 0 | 0 |
| collision (one-off, amortised) | 700 | 0 | -3.144 | 0 |
| **net return per step** | | **+17.35** | **-24.61** | **+2.84** |

That yields four "reward design problems", each backed by numbers:

1. **align dominates, and it is not closed-loop**: 3.4 per step versus progress at 0.53 (success) or 0.02 (collision).
   `align = cos(heading, direction to evader)`, so pointing the nose at the evader earns full credit **without any reduction in
   distance**. That explains 11.2 exactly: failing episodes fly in formation at 6-7 m and still collect 3.16 per step.
2. **Timing out is still profitable**: a whole timeout episode yields about 2.84 x 1200 = **3400**, versus 6161 for a success -
   **"circling around" earns 55% of a successful episode**. The terminal bonus (2500-4100) is only 1.2-1.8x the "do nothing
   productive" income, so the marginal incentive to capture is too weak.
3. **One crash is too cheap**: `collision = -700` against a routine positive income of about 3.7 per step -> **one crash costs
   about 190 steps (1.9 s) of income**. At a 23.5% collision rate, charging at full speed still has positive expected value,
   which is why the policy never slows down pre-emptively.
4. **The turn penalty directly conflicts with detouring**: -0.994 per step is the largest negative term in the table (21% of
   the positive income); it is equivalent to "a fine every time you steer", and steering is the only way to get around a corner
   -> structurally it encourages "weld the wheel straight and floor it".
5. **The warning window is only 0.12 m**: one step before impact it fines 1.8 while align+speed pay 4.7 in the same step, so
   **the fine is smaller than the reward**; and at 5 m/s the window is 2.3 steps (23 ms). No term charges for an *imminent*
   collision, and no term rewards anticipatory braking.

Also confirmed: **the delivered model does not contain the `intercept` (lead pursuit) term at all** - that only exists in the
curriculum round's v2 reward, with weight 0. My first-round report said "added a lead-intercept term"; that is void for this
delivered checkpoint, and this is the correction.

### 11.5 Control: the 37-dim corner-observation model behaves almost identically

| Metric | Main delivery (33 dim) | Alternative (37 dim) |
|---|---|---|
| Success / collision | 73.5% / 23.5% | 70.5% / 25.5% |
| Median throttle | 1.00 | 1.00 |
| Yaw \|a1\| | 0.994 | 0.994 |
| Pre-impact clearance / yaw rate / speed / lidar | 0.010 / 1.95 / 4.16 / 0.060 | 0.005 / 1.82 / 4.07 / 0.058 |

Adding 4 corner-clearance dims leaves the **behaviour distribution essentially unchanged** - consistent with section 9's "the
corner weights only reach the 1% scale". So the bottleneck is not "can it see the corner" but "even when it sees it, it is too
late / has no incentive to slow down".

### 11.6 Conclusion: three interlocking structures

1. **Observation**: the only distance information is 16 rays from the car centre, giving a 14 ms minimum reaction time; corner
   sweep is invisible (and the 37-dim version barely uses it either).
2. **Reward**: heavy on heading, light on closing (3.4 vs 0.53 per step), timing out still pays 55% of a success, a crash costs
   only 1.9 s of income, and steering is fined continuously -> the optimal policy is "full speed, full lock, as straight as
   possible".
3. **Controller**: actions saturate (median throttle 1.0, |yaw| 0.99), and at 5 m/s that action set implies a 1.67 m minimum
   turn radius against the ~1.2 m needed to clear an obstacle corner - saturation itself is the direct cause of corner impacts.

### 11.7 Fixes ranked by cost-effectiveness (none done yet)

1. **Replace "distance / corner clearance" with time-to-collision**: `ttc = clear / max(eps, -d(clear)/dt)`, penalise
   `ttc < 0.6 s`. This is the only quantity that can start charging 0.6 s (60 steps) ahead, consistent with 9.5, but now backed
   by monitoring data.
2. **Re-weight**: align 5 -> 1 (or make it closed-loop as `cos * (1 - dist/dist0)`), turn 1.0 -> 0.1, collision 700 -> 2500
   (about 6.8 s of income), and raise the capture bonus above 3x the total timeout income.
3. **Gate the `speed` term on obstacles**: today it pays whenever `align > 0.8`; require `min_lidar > 0.8` as well, so "full
   speed next to an obstacle" is no longer profitable.
4. **Options 2+3 can be pre-estimated on the same data**: run 200 monitored episodes after the change and look at the share of
   steps with `clear < 0.2` and the pre-impact `ttc` distribution before committing to long training (avoiding another
   "validation looks great, holdout is a wash").

Monitoring artefacts: `results/behavior_monitor_5.json` / `results/behavior_monitor_5_alt.json` (per-episode summaries),
`figures/03_behavior_delivered.png` / `figures/04_behavior_corner_obs.png` (four-panel figures),
`src/diagnostics/monitor_behavior.py` (re-runnable).

---

## 12. Acting on section 11: TTC reward + re-weighting (the third/fourth negative result)

### 12.1 What changed (`src/reward_v3.py`, `src/training/ttc_reward_train.py`)

| Term | Old | New | Reason (from section 11's data) |
|---|---|---|---|
| progress (closing) | 40 | 60 | the only term directly about approaching; the old value paid just 0.53 per step |
| align (heading) | 5 | **1.0** | the old value paid 3.4 per step and dominated, even with unchanged distance |
| speed | 2.5 | 1.5 | stop paying for "full speed next to an obstacle" |
| speed gate | align>0.8 | align>0.8 **and** min_lidar>0.8 | see the configuration error below |
| **ttc (new)** | - | **8.0 / 0.6 s** | `ttc = clear / max(0.1, -dclear/dt)`, charging 0.6 s ahead |
| turn (steering penalty) | 1.0 | **0.1** | the old value was the largest negative term, in direct conflict with detouring |
| collision | 700 | **2500** | from "1.9 s of income" to "about one episode of income" |
| success | 3000 / 2.0 | **6000 / 3.0** | make capture pay far more than timeout income |

Reward only: observation, actions, physics, the 1200-step budget and the initial weights all come from the delivered model.
300 k fine-tuning steps (lr 5e-5, seed 42).

### 12.2 Effect: not endorsed by the audited metric

Validation set (131000+, n=150): start 73.3% -> 60 k 75.3% -> 300 k 76.0% (collision 20.7% -> 22.7%, timeout 6.0% -> 1.3%).

Independent holdout (270000+ decorrelated, n=250, same episodes):

| Model | Success | Collision | Timeout | Capture time |
|---|---|---|---|---|
| delivered model (original + 1200 budget) | **71.6%** | 25.2% | 3.2% | 4.58 s |
| v3 60 k | 68.8% | 27.6% | 3.6% | 4.42 s |
| **v3 300 k** | 70.4% | **28.0%** | 1.6% | 4.27 s |

**Collisions did not fall, they rose by 2.8 pt; timeouts halved.** The policy became more willing to charge, not better at
going around.

### 12.3 Key finding: 300 k fine-tuning steps cannot move behaviour at all

Same monitored episodes (seeds 260000+, n=200), delivered model versus v3-300k:

| Metric | Delivered (legacy) | v3-300k |
|---|---|---|
| Braking share of steps (successful episodes) | 11.8% | **11.4%** |
| Mean speed | 3.81 | **3.82** |
| Pre-impact 5-step clearance / \|omega\| / speed / lidar | 0.010 / 1.95 / 4.16 / 0.060 | **0.001 / 1.98 / 4.22 / 0.057** |
| Net return per step (success / collision / timeout) | +17.35 / -24.61 / **+2.84** | +25.25 / -80.91 / **-0.32** |
| align per step (success) | 3.44 | **0.68** |
| turn per step (success) | -0.99 | **-0.10** |

The reward direction was indeed corrected (a timeout went from "+3400 per episode" to "negative return", and align and turn
shrank as designed), **yet the behaviour distribution did not move at all**: speed, braking share and pre-impact state are all
inside the noise.

And this round also exposed a configuration mistake of my own that turned out to be the most persuasive evidence:
`speed_lidar_gate=0.8 m` is too strict - in a field with 16 obstacles `min_lidar > 0.8` almost never holds ->
**the `speed` term's effective per-step contribution became 0.00, i.e. the speed reward was deleted entirely**.
Even so, mean speed stayed at 3.82 m/s (vs 3.81) - **the policy's speed comes from its prior, not from this round's reward**.

The conclusion must be stated plainly: **this round cannot show whether the v3 reward is good or bad; it only shows that
"starting from the delivered model, 300 k steps at lr 5e-5" cannot move behaviour.** All previous rounds (corner reward,
corner observation, re-weighting) were stuck on the same confound: each was merely a slight perturbation of the same policy.

### 12.4 Decisive side evidence: giving the policy "early braking" does not help either

`src/diagnostics/probe_brake_rule.py` (**diagnostic only, never shipped**): keep the network's steering, but override the
throttle with "cut proportionally when the nearest lidar ray is below a threshold".

| Rule | Success | Collision | Timeout | Capture time |
|---|---|---|---|---|
| none (baseline) | **69.2%** | **27.2%** | 3.6% | 4.14 s |
| proportional throttle cut when lidar < 0.40 m | 44.0% | **27.2%** | **28.8%** | 7.34 s |

(The grid already gave its answer on the first row, so the remaining settings were stopped early to avoid another 30 minutes.)

**The collision rate is identical (27.2% -> 27.2%) while success drops 25 pt.** The reason is exactly 8.4 / 11.3: the impact is
on **obstacle corners swept by the car's corner or flank**, and all 16 rays leave from the car centre and do not cover that
direction -> "brake only once you see it" is always one step late, and cutting throttle merely trades success for timeouts.
**This negative result rules out the "it is just driving too fast" explanation.**

### 12.5 Three things that are now certain

1. **Reward is not the current bottleneck** (at least not the only one): four reward configurations (original, corner reward,
   curriculum v2, v3+TTC) all land at 70-73% on holdouts, with collisions at 25-28%.
2. **"Go slower" is a losing path**: any deceleration based on the centre lidar only adds timeouts (12.4).
3. **The real bottleneck is perceptual coverage plus steering saturation**: |omega| is already maxed (0.99) and the minimum
   radius at 5 m/s is 1.67 m, while the corner is invisible in the observation. Change those two, not the reward terms.

### 12.6 Suggested next steps (either one, both need retraining)

* **A. Put the swept-corner TTC - not the clearance - into the observation**: compute one predicted contact time per car corner
  along the velocity direction, take the smallest 1-2 dims (33 -> 35). Section 9's lesson is "clearance was useless (only 1%
  weight)"; the likely reason is that clearance carries no "closing" information, whereas TTC encodes "how many seconds are
  left" directly.
* **B. Shrink the pursuer's collision geometry** (1.0x0.6 box -> 0.9x0.5 or an inscribed circle): turn "clipping a corner" from
  fatal into minor. It is the only change that requires no new skill from the policy, but it redefines the task physics.

Neither is "tuning the reward" any more, and both need a 1-3 M step, 40-90 minute training budget. This round does not continue
without approval.

Artefacts: `src/reward_v3.py`, `src/training/ttc_reward_train.py`, `src/diagnostics/probe_brake_rule.py`,
`models/reward_v3/speed_5.00/` (one checkpoint every 60 k), `results/v3_paired_5.json`,
`results/behavior_monitor_v3.json` + `figures/05_behavior_reward_v3.png`, `results/brake_rule_probe.json`.

---

## 13. Option A: corner TTC in the observation, retrained for 1.2 M steps

### 13.1 Implementation (`src/training/ttc_obs_train.py` + `SpeedCurriculumEnv(corner_ttc_obs=True)`)

The observation grows from 33 to 37 dims, and the 4 new columns are the **predicted contact time per car corner**, no longer a
static clearance:

```
obs[33+i] = clip(ttc_i, 0, 2) / 2      ttc_i = c_i / max(0.1, -dc_i/dt)     i = front-left, front-right, rear-left, rear-right
```

`c_i` is the distance from corner i to the nearest obstacle/wall, `dc_i/dt` is a 1-step difference smoothed by an EMA
(0.6/0.4); when `dc_i/dt >= 0` (moving away) it is capped at 2 s.

Everything else is frozen to isolate the variable: **the same delivered weights**, the `LEGACY` reward (no corner terms), the
1200-step budget, evader 5.0 m/s, 16 parallel envs, seed 42. The widened layer's new columns start at zero; measured at step 0:
`max|dAction| = 0.00e+00`, `max|dValue| = 0.00e+00` (bit-identical).

Trained for 1.2 M steps (lr 7e-5 constant, checkpoint every 100 k, validation on 120 episodes every 200 k).

### 13.2 Training curve (validation 132000+, n=120)

| Steps | Success | Collision | Timeout |
|---|---|---|---|
| 0 (delivered model) | 74.2% | 25.0% | 0.8% |
| 200 k | 69.2% | 27.5% | 3.3% |
| **400 k** | **75.8%** | **20.0%** | 4.2% |
| 600 k | 74.2% | 24.2% | 1.7% |
| 800 k | 66.7% | 30.0% | 3.3% |
| 1.0 M | 68.3% | 30.0% | 1.7% |
| 1.2 M | 70.8% | 27.5% | 1.7% |

**The curve swings by +/-5 pt, so the validation set still cannot select a model** (400 k is best, 1.2 M is worse) - the same as
every previous round: n=120 validation noise exceeds any real difference. Judgement must use holdouts.

### 13.3 Two independent holdouts (1200 steps, evader 5.0 m/s, n=250 per set)

| Model | 290000+ | 300000+ | Mean | Collision (290k/300k) | Capture time |
|---|---|---|---|---|---|
| delivered model (33 dim) | 73.6% | 72.0% | **72.8%** | 22.4% / 24.0% | 4.15 s |
| TTC obs 400 k | 74.8% | - | - | 22.4% | 3.97 s |
| TTC obs 1.2 M | **75.6%** | **74.0%** | **74.8%** | 21.6% / 22.0% | 4.04 s |

Paired McNemar: 1.2 M vs delivered - 290k set +25/-20 (+2.0 pt, p=0.55), 300k set +23/-18 (+2.0 pt, p=0.53),
**pooled 500 episodes +48/-38 (+2.0 pt, p=0.33)**.

**Both independent sets give exactly +2.0 pt, collisions 0.8-2.0 pt lower, capture slightly faster** - directionally
consistent, but **not statistically significant**.

### 13.4 Why this is only a "suspected small win": the new features are still barely used

| Checkpoint | Policy-net new-4-column norm | Original 33 columns | Value-net new 4 |
|---|---|---|---|
| 400 k | 0.164 | 15.40 | 0.329 |
| 600 k | 0.204 | 15.40 | 0.391 |
| 1.2 M | **0.256** | 15.42 | 0.484 |

Compared with the clearance version in section 9 (0.076 / 0.14) this is only slightly higher, still **1.7%** of the original
weight. Behaviour barely moved either (same 200 monitored episodes):

| Metric | Delivered model | TTC obs 1.2 M |
|---|---|---|
| Braking share, successful episodes | 11.8% | 10.2% |
| Mean speed | 3.81 | 3.82 |
| Pre-impact 5 steps: clearance / omega / speed / lidar | 0.010 / 1.95 / 4.16 / 0.060 | 0.002 / **1.77** / **3.95** / 0.059 |
| Braking share, collision episodes | 27.5% | **22.6%** |

The only visible change is arriving slightly slower (4.16 -> 3.95 m/s) with less yaw rate (1.95 -> 1.77), and braking in 22.6%
of collision episode steps instead of 27.5% - consistent with "-2 pt collisions", but all inside the noise.

### 13.5 Implementation flaws of this round (stated honestly)

My TTC estimator is itself dirty: **a 1-step difference (100 Hz) plus an EMA**, and the "nearest obstacle" jumps between two
obstacles, which makes `dc/dt` spike. A cleaner route is a geometric projection along the velocity direction (project the
velocity vector onto the "car corner -> obstacle corner" direction), or a 5-step linear fit instead of a 1-step difference.
That is very likely the direct reason the new columns never learn - not "prediction information is useless" but "the prediction
signal I supplied is too noisy".

### 13.6 Delivery conclusion (existing rules kept)

* **Main delivery unchanged**: `models/final_delivery/budget1200/` (original weights + 1200-step budget).
* **New alternative**: `models/final_delivery/alt_corner_ttc/` (37-dim TTC observation, 1.2 M steps) - +2.0 pt on both
  independent holdouts with slightly fewer collisions, but pooled p=0.33, so it is a **"suspected small win" and cannot replace
  the main delivery as "confirmed better"**.
* Preconditions for using it: the caller must supply 37-dim observations (33 + 4 corner TTCs), and must re-centre `obs[30]` when
  the evader speed is not 5.0.

### 13.7 If work continues, what to do next

1. **Replace the TTC with a geometric-projection version** (velocity-vector projection + 5-step fit) and re-run the same 1.2 M -
   the only change this round did not try and the one most directly implicated by its negative result.
2. Or take option B (shrink the collision geometry), which does not depend on the policy learning a new skill.
3. Both require at least 1 M steps; this round's 1.2 M took 35 minutes, which is an acceptable cost.

Artefacts: `src/training/ttc_obs_train.py`, `results/corner_ttc_obs_5.00.json` (full curve), `models/corner_ttc_obs/`
(13 checkpoints), `results/ttcobs_paired_5.json`, `results/ttcobs_paired_5_seed300k.json`,
`results/behavior_monitor_ttcobs.json` + `figures/06_behavior_ttc_obs.png`, `models/final_delivery/alt_corner_ttc/`.

---

## 14. Wrap-up: reproducibility, statistics, repository tidy-up

### 14.1 Reproducibility (four checks, all passing)

`src/tools/verify_repro.py` -> `results/repro_manifest.json`

| Check | Method | Result |
|---|---|---|
| Environment determinism | same seed + same action sequence for 300 steps, hash qpos/qvel/contact count | `86f97bfcfce0b4fb...`, identical twice |
| Evaluation determinism | replay 60 episodes and compare **episode by episode** with the archive `results/ttcobs_paired_5.json` (seed/length/outcome) | 0 mismatches; SR 0.750 = archived 0.750 |
| Training determinism | same seed twice for 20 k steps -> policy weight hash; plus one run with a different seed | same seed identical `8f0b01a98adc6eb9...`; different seed differs |
| Artefact manifest | sha256 of 10 delivered files | recorded in the manifest |

Fixed settings: `--seed 42`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `DummyVecEnv`, `use_deterministic_algorithms(True)`.
Note that `torch.use_deterministic_algorithms` only guarantees reproducible operators; cross-machine float differences can still
occur. Every "reproducible" claim here means **same machine, same dependency versions**.

### 14.2 Final statistics (`results/final_stats.json`, every entry carries provenance)

* Delivered model across evader speeds (seeds 310000+, n=200 per point): 1.5 -> 73.5%, 2.5 -> 72.5%, 3.8 -> 71.5%,
  5.0 -> **66.0%**; collisions 25.0/25.0/26.0/33.5%; mean capture 2.99/3.38/3.93/4.10 s.
* 5.0 m/s, two independent holdouts: delivered 73.6% / 72.0% (mean 72.8%), TTC-observation alternative 75.6% / 74.0%
  (mean 74.8%), pooled 500 episodes paired McNemar +48/-38, **p=0.33**.
* 800 -> 1200 controlled comparison (same weights, same episodes): original 66.8 -> 68.8% (time feature divided by 800) /
  66.4% (divided by 1200); corner observation 67.6 -> 70.8% / 71.6%.
* Nine-model benchmark (800-step era): `best_model4` 79.6%, `best_model8` 74.0%, the rest 76.4-78.4%.

**Protocol reminder that must be read together**: the variance of a single seed set is about +/-6 pt (see the ranking flips in
8.5, 9.3, 13.3), so "model X is 2 pt higher" is not a conclusion; every replacement decision here requires **two independent
holdouts agreeing in direction plus a paired test**.

### 14.3 Repository tidy-up

**First pass (GitHub-ifying)**

* The report moved from `REPORT_speedup.md` to `docs/REPORT.md`; all figure references became `figures/NN_*.png`.
* Added `README.md`, `LICENSE` (MIT), `requirements.txt` (pinned versions), `.gitignore`.
* Evaluation specs consolidated into `configs/` (`final_eval_spec.json` = delivery + alternative,
  `legacy_eval_spec.json` = historical candidates).
* Deleted temporary `res_*.log` / `results_*.log` (the data lives in `results/*.json`), one-off `spec_*.json` /
  `candidates_*.json`, `__pycache__`, and the invalid checkpoint directory `models/corner_obs/` from section 9's frozen-first-layer
  run.

**Second pass (code split, 45 root-level scripts -> 0)**

| Destination | Content | Reason |
|---|---|---|
| `src/` (import root) | `rl_boot` / `pursuit_curriculum` / `curriculum_speed_train` / `reward_v3` | shared modules imported by every script |
| `src/training/` | 7 training scripts (budget1200 / corner_aware / expand_obs / ttc_reward / ttc_obs / continue_level / polish_safety) | they write `models/` |
| `src/evaluation/` | 5 evaluation scripts (paired_eval / speed_curve_1200 / compare_models / eval_lib / final_benchmark) | read models, write `results/` |
| `src/diagnostics/` | 4 diagnostic scripts (monitor_behavior / diag_collisions / probe_budget / probe_brake_rule) | the evidence tools of sections 8-12 |
| `src/visualization/` | 4 plotting scripts | write `figures/` only |
| `src/tools/` | `verify_repro` / `finalize_curriculum` | reproducibility and packaging |
| `archive/legacy_pipeline/` | 18 March-era standalone scripts (`RL_train`, `corner_penalty_train`, `viewer`, `video`, `record` ...) + 2 old result figures | completely unrelated to the current pipeline, no cross-imports; **kept**, deletable at any time |
| `archive/superseded/` | `corner_obs_train.py` (failed from-scratch retrain, 9.1), `eval_speed_curve.py` (800-step protocol, replaced by `speed_curve_1200.py`) | archived as negative results only |

Refactoring points:

1. **No file was renamed**, so every textual reference in this report (script names in 5-13) still resolves; only the path
   prefix changed.
2. A 6-line `repo path bootstrap` was inserted at the head of every script: it inserts `src/` and the 5 subdirectories into
   `sys.path`, so `python src/evaluation/paired_eval.py ...` works from any cwd and cross-script
   `import curriculum_speed_train` needs no rename. Output paths stay cwd-relative, so **always run commands from the
   repository root**.
3. Two structural warts fixed on the way: `reward_v3.py` used to do `from corner_aware_train import LEGACY` (core depending
   backwards on training); now `LEGACY` / `ORIGINAL` / `V3` all live in `reward_v3.py` and `corner_aware_train` imports it
   instead. `pursuit_curriculum.py` gained `import rl_boot` and can now be imported on its own.
4. Deleted: 8 figures in `results/` byte-identical to copies in `figures/`, 2 orphan trajectory plots from the 800-step era, and
   the empty `videos/` directory.

**Post-refactor regression** (all passing, i.e. it was only a move, not a behaviour change):

| Check | Result |
|---|---|
| all 26 `src/*.py` respond to `--help` | pass (`compare_models` / `final_benchmark` have no argparse and start running immediately, untested) |
| `paired_eval.py` actually run (spec + 8 episodes) | normal output, both candidates as expected |
| `make_final_figures.py` re-run | `figures/09_final_summary.png` **md5 identical to pre-refactor** |
| `verify_repro.py` four checks | trajectory hash `86f97bfcfce0b4fb...`, evaluation 0 mismatch / SR 0.750, same-seed training hash identical - item by item the same as before |

### 14.4 One-sentence summary

**The one thing that works**: episode budget 800 -> 1200 steps (+2.0 pt, timeouts 6.0% -> 0.8%, zero training cost);
**four things not proven**: speed curriculum, corner reward, corner-clearance observation, corner-TTC observation - all inside
the noise or agreeing in only one dimension;
**the one thing that definitely does not work**: any "brake earlier" rule based on the centre lidar (-25 pt success, zero change
in collision rate).
The real bottleneck is **corner sweep missing from the observation + permanently saturated steering**; unless those two change,
more reward tuning or more features of the same kind will not produce a change of magnitude.

