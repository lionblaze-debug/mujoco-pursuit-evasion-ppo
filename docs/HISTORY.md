# Project history (evidence edition)

This repository is not "the record of one experiment" but **the complete archive of a pursuit-evasion task re-engineered
more than a dozen times**. This document lays out, in time order, what each round did, what it left behind, and what it
concluded; every claim maps to a file in the repository rather than to memory (sources are listed at the end of each section).

---

## Timeline overview

| Stage | What was done | Artefact | Conclusion |
|---|---|---|---|
| 0 | Built the MuJoCo dual-car environment: 20x20 m arena, 16 random obstacles, 16-ray lidar, 2-dim action | `src/pursuit_curriculum.py` | the environment contract is fixed |
| 1 | **9-stage difficulty ladder**: static target -> 1.5 m/s, obstacles 0 -> 4 | `archive/legacy_pipeline/legacy_pursuit_train.py` | learned from zero to "chase a stationary point" |
| 2 | **Extended to 12 stages**: capture radius 4.0 -> 1.0 m, obstacles 4 -> 16, 0.8-3 M steps per stage | `src/pursuit_curriculum.py` (`STAGE_CONFIGS`) | **16.1 M steps** total, stage-12 baseline |
| 3 | **Nine independent variant branches**, one checkpoint each | `models/best_stage_12*/` (9 checkpoints) | every branch "improved on the validation set" |
| 4 | **Unified benchmark**: first 1000 random-scene episodes, then 250 fixed-seed episodes | `archive/legacy_pipeline/test_model7.py` / `src/evaluation/compare_models.py` | random-scene ranking is not reproducible; 79.6% under fixed seeds |
| 5 | **Speed curriculum**: evader 1.5 -> 5.0 m/s (3.3x), 8 levels + top-level polish | `src/curriculum_speed_train.py` | 2.96 M steps, 72% at 5.0 m/s |
| 6 | **Episode budget 800 -> 1200 steps** (weights unchanged) | `src/training/budget1200_train.py` | 5.0 m/s: 66.8 -> 68.8%, timeouts 6.0% -> 0.8% |
| 7 | **Four corner attempts**: reward / clearance obs / TTC obs / re-weighting | `docs/REPORT.md` sections 8-13 | all four inside the seed noise |
| 8 | **Behaviour + reward-signal monitoring**: all 12 reward terms decomposed | `src/diagnostics/monitor_behavior.py` | located "perceptual coverage + steering saturation" |
| 9 | **Engineering**: four reproducibility checks, code split, release | `src/tools/verify_repro.py`, `src/` | conclusions reproduce bit-for-bit |

---

## 0. The environment contract (premise of everything below)

* 20x20 m arena, 4-16 randomly placed obstacles (stage decides the count), capture radius 1.0 m.
* Pursuer actions are 2-dim: `a0` throttle in [-1, 1], `a1` yaw in [-1, 1]; **the policy is 100% PPO, no teacher, no rule
  takeover**.
* The evader is a script: move away from the pursuer, plus repulsion from walls and obstacles; its speed comes from the
  curriculum (0 -> 1.5 -> 5.0 m/s).
* Observation is 33-dim: own pose/velocity, heading components, target relative position and velocity, 16 rays emitted from
  the **car centre**, time progress, target speed.
* Episode budget: stage >= 10 was originally 800 steps (8 s at 100 Hz); the later part of this project uses 1200.

**Known defect (fixed only in 2026-12)**: the early `reset()` obstacle test only looked at "car centre to obstacle centre"
distance and ignored the 1.0x0.6 body geometry, so about **4.4% of episodes collided within <=20 steps**. The fix tests the
body half-diagonal (0.583 m + 2 cm buffer) with a 0.5 m grid as a deterministic fallback -> 0 collisions in 400 resets.

> Evidence: `STAGE_CONFIGS`, `_check_coll`, `_sample_start_poses` in `src/pursuit_curriculum.py`; `docs/REPORT.md` 8.1.

---

## 1. Two generations of difficulty ladder

| Generation | Stages | Target speed | Obstacles | Capture radius | Steps per stage | Total |
|---|---|---|---|---|---|---|
| First `archive/legacy_pipeline/legacy_pursuit_train.py` | 9 | 0 -> 1.5 m/s | 0 -> 4 | 4.0 -> 1.0 m | 0.8-1.2 M | ~6.2 M |
| Second `src/pursuit_curriculum.py` | 12 | 0 -> 1.5 m/s | 0 -> **16** | 4.0 -> 1.0 m | 0.8-3.0 M | **16.1 M** |

The second generation pushes obstacle density all the way from 4 to 16 (400 m2 arena, obstacle half-width 0.9 m -> roughly a
third of the area is covered). That is the main source of difficulty in this project: **you do not fail to catch it, you crash
on the way**.

> Evidence: `archive/legacy_pipeline/legacy_pursuit_train.py:18-40`, `src/pursuit_curriculum.py:26-40`.

---

## 2. Nine variant branches (one checkpoint each)

On top of the 12-stage baseline, nine mutually independent modifications were tried; each one trained a checkpoint that stayed in
the library (the labels are the ones originally hard-coded in the evaluation scripts):

| Checkpoint | Theme | What was changed |
|---|---|---|
| `best_stage_12/best_model` | normal-stage best | the baseline model of the 12-stage curriculum |
| `best_stage_12_big/best_model1` | large obstacles | thicker obstacles, forcing a larger safety margin |
| `best_stage_12_improved_normal/best_model2` | improved normal | procedural detour reward + dynamic distance weighting |
| `best_stage_12_hard/best_model3` | hard scenes | scene generation biased towards corners/narrow gaps (60% harder) |
| `best_stage_12_corner/best_model4` | corner focus | 80% of hard scenes are corners, 20% narrow gaps |
| `best_stage_12_corner_continue/best_model5` | reinforced corner focus | keeps pushing corners (50% hard scenes) |
| `best_stage_12_penalty/best_model6` | proximity penalty + corner penalty | `prox_factor = 1 + 0.5(1 - d/10)` amplifies the near-obstacle penalty; when three lidar sectors are all < 0.25 it fines `5.0*(0.25 - min)` |
| `best_stage_12_safe/best_model7` | safe detour | left/right lateral safety distance reward (margin) + channel-crossing reward |
| `best_stage_12_safe_v2/best_model8` | reinforced safe detour | margin coefficient multiplied by 4 |

Generational evolution of the reward terms (more seasoning on the same backbone):

```
base: progress 40 / align 5 / speed 2.5 / warning 30 (only below 0.12 m) / turn 1.0 / collision 700
  -> add "safety margin" (left/right openness), "channel crossing" (credit for squeezing through), "detour" (procedural)
  -> add "dynamic distance weighting" (heavier when close), "amplified near-obstacle penalty" (prox_factor)
  -> add "corner danger penalty" (three lidar sectors closing at once)
```

**The value of this stretch is not which branch won, but that it proved: every single-point modification can improve the
validation set, and they are not comparable with each other** - which is exactly why fixed seeds and holdout sets had to be
introduced later.

> For the reward table down to each individual weight (including the 8 added terms) see [`SHOWCASE.md`](SHOWCASE.md) section 3.
>
> Evidence: `archive/legacy_pipeline/corner_penalty_train.py:167-215` (complete implementation of prox_factor and the corner
> penalty), `archive/legacy_pipeline/RL_train.py:24-40` (margin and channel rewards),
> `archive/legacy_pipeline/improve_train.py` / `obstack.py` (detour + dynamic weighting),
> `archive/legacy_pipeline/viewer1.py:45-60` and `archive/legacy_pipeline/test_model7.py:18-26` (the official labels of the
> nine checkpoints).

---

## 3. Benchmark: the two rounds disagree, and that is the point

**First round (old protocol)**: 1000 episodes, random scenes, 7 models - `archive/legacy_pipeline/all_models_comparison_20260318_123056.png`

| Model | Success | Mean capture |
|---|---|---|
| proximity + corner penalty | **82.4%** | 2.28 s |
| corner focus | 81.4% | 2.33 s |
| safety margin | 81.4% | 2.29 s |
| reinforced corner focus | 80.9% | 2.31 s |
| improved normal | 79.1% | 2.31 s |
| reinforced safety margin | 77.7% | 2.32 s |
| large policy-gradient variant | 76.8% | 2.33 s |

**Second round (fixed seeds)**: 250 episodes, one shared seed set, 9 models - `results/model_comparison.json`

| Model | Success | Capture time | Collision |
|---|---|---|---|
| **corner focus best_model4** | **79.6%** | 3.00 s | 20.0% |
| improved normal best_model2 | 78.4% | 2.94 s | 20.4% |
| hard scenes / reinforced corner | 78.0% | 2.93 s | 22.0% |
| baseline / corner penalty | 76.8% | 2.92 s | 20.8% |
| large obstacles / safe detour | 76.4% | 2.88 s | 21-24% |
| reinforced safe detour | 74.0% | 2.93 s | 25.2% |

The two rankings **nearly invert** (the old-protocol winner at 82.4%, "corner penalty", scores only 76.8% under the new
protocol). Two reasons: the old protocol used random scenes and was not reproducible; and the seed variance of a single
250-episode set is about +/-6 pt, enough to flip a ranking. Since then the project has enforced three evaluation rules:
**`--hash-seeds` decorrelation, n >= 250, two independent holdout sets plus a paired McNemar test**.

> Evidence: `results/model_comparison.json`, `docs/REPORT.md` section 1.

---

## 4. Afterwards: pushing the evader to the pursuer's ceiling (the most engineering-heavy stretch)

| Round | Approach | Result | Detail |
|---|---|---|---|
| Speed curriculum | 8 levels (1.5 -> 2.0 -> 2.5 -> 3.0 -> 3.5 -> 3.8 -> 4.4 -> 5.0) + top-level polish, 2.96 M steps | 72% at 5.0 m/s, 3.3x | 5 |
| Budget | 800 -> 1200 steps, weights untouched | **66.8 -> 68.8%, timeouts 6.0 -> 0.8%** | 10 |
| Corner reward | keep the original reward, add "four-corner clearance + yaw-weighted" terms | validation +6 pt, holdout wash | 8.3 |
| Corner clearance observation | 33 -> 37 dim, warm start with zero-initialised widened layer | the new 4 columns only reach 1% weight | 9 |
| Corner TTC observation | replace "clearance" with "predicted contact time" | +2.0 pt, both sets agree in direction but p=0.33 | 13 |
| Reward re-weighting | align 5->1, turn 1->0.1, collision 700->2500, add a TTC penalty | behaviour did not move at all (300 k steps cannot move the prior) | 12 |
| Early-braking rule | diagnostic only: cut throttle when lidar < 0.4 m | success -25 pt, collision change 0 | 12.4 |

**The only reliably positive change is the budget**; everything else sits inside the noise. That is not "nothing was achieved" -
it quantifies what noise is: the report explains, item by item, why the validation set looked good and why the holdout washed it
out.

---

## 5. Diagnostics: where the problem actually is

`src/diagnostics/monitor_behavior.py` decomposes all 12 reward terms per step while recording geometry, 200 episodes at
5.0 m/s:

* the controller is **bang-bang**: median throttle is 1.00 in all three outcomes (success / collision / timeout), mean `|a1|`
  is 0.99.
* failing episodes **never got close** to the evader: collision episodes had a mean closest approach of **5.83 m**, and only 2.1%
  ever entered 2 m.
* at the moment of a corner impact: corner clearance **0.010 m**, `|omega|` 1.95, speed 4.16 m/s, **centre lidar only 0.060 m
  ~ 14 ms**.
* the full-speed full-lock minimum turn radius is `v/omega = 5/3 = 1.67 m`, while clearing a 0.9 m half-width corner needs
  <= 1.2 m -> **geometrically impossible**.
* reward structure: `align` pays 3.4 per step (success) / 3.2 (timeout), while `progress` pays only 0.53 / 0.07; a whole timeout
  episode yields ~3400, which is **55%** of a successful episode's 6161 -> "circling around" is profitable.

Conclusion: the bottleneck is **corner sweep missing from the observation + permanently saturated steering**, not badly tuned
reward weights.

---

## Key numbers

| Metric | Value | Source |
|---|---|---|
| 12-stage curriculum, total steps | 16.1 M | sum over `STAGE_CONFIGS` |
| Training added in this project's later phase | ~6 M | curriculum 2.96 M + specials ~3 M |
| Max evader speed | 5.0 m/s (pursuer ceiling, 3.3x the baseline) | `results/speed_curve_1200.json` |
| Delivered model success | 71-73.5% (1.5-3.8 m/s) / 66% at 5.0 | same, n=200 per point |
| Strongest single-point gain | budget 800->1200: +2.0 pt, timeouts 6.0->0.8% | 10.2 |
| Best of the nine-checkpoint benchmark | 79.6% (fixed seeds) / 82.4% (old random protocol) | 1, 3 |
| Corner-impact reaction time | 0.060 m at 4.16 m/s, ~14 ms | 11.3 |

---

## Evidence index

| Claim to verify | Where to look |
|---|---|
| Difficulty ladder and total steps | `src/pursuit_curriculum.py:26-40` |
| Nine variant branches | `models/best_stage_12*/` + `archive/legacy_pipeline/viewer1.py:45-60` |
| Original old-protocol benchmark figure | `archive/legacy_pipeline/all_models_comparison_20260318_123056.png` |
| Fixed-seed benchmark | `results/model_comparison.json` + `figures/01_model_comparison_800.png` |
| Full narrative of every round | `docs/REPORT.md` sections 1-14 |
| Reproducibility | `results/repro_manifest.json` + `src/tools/verify_repro.py` |
