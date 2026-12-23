# Dual-Car Pursuit (MuJoCo + PPO)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9-3776ab.svg)
![stable-baselines3](https://img.shields.io/badge/stable--baselines3-2.7.1-3c8dbc.svg)
![MuJoCo](https://img.shields.io/badge/MuJoCo-2.3.7-ef6c00.svg)
![obs](https://img.shields.io/badge/observation-33--dim%20%2F%2037--dim-6a1b9a.svg)

**Project page:** <https://lionblaze-debug.github.io/mujoco-pursuit-evasion-ppo/> &nbsp;|&nbsp;
**Release:** [v1.0](https://github.com/lionblaze-debug/mujoco-pursuit-evasion-ppo/releases/tag/v1.0)


A red pursuer car (pure PPO policy, no teacher, no rule override) hunts a blue target car
(scripted evasion) in a 20x20 m arena with 4-16 randomized obstacles.
This repository is the **complete archive** of a project that was re-engineered more than a dozen times:

- **Difficulty ladder**: 9-stage then 12-stage curriculum (capture radius 4.0 -> 1.0 m, obstacles 0 -> 16, **16.1 M** environment steps in total)
- **Nine variant branches**: safety margin / channel crossing / detour / dynamic weights / proximity penalty / corner penalty / corner focus ... one checkpoint each, all kept
- **3.3x speed-up**: evader 1.5 -> 5.0 m/s (the pursuer's physical ceiling, 8-level curriculum, 2.96 M steps)
- **Four corner-specific attempts**: reward / clearance observation / TTC observation / weight rebalancing (all negative results)
- **Diagnostics and reproducibility**: all 12 reward terms traced step by step, four deterministic checks reproduce bit-for-bit

> Every number below comes from **fixed seeds and independent holdout sets**. The most valuable
> output of this project may not be the model itself, but the record of *which changes looked
> effective and turned out to be noise* (full narrative in [`docs/HISTORY.md`](docs/HISTORY.md),
> round-by-round details and negative results in [`docs/REPORT.md`](docs/REPORT.md), complete
> environment/reward parameters in [`docs/SHOWCASE.md`](docs/SHOWCASE.md)).

## Highlights (TL;DR)

**Environment and reward**

- **Environment**: 20x20 m arena, 4-16 random obstacles (half-width 0.4-0.9 m), 1.0x0.6 m car body,
  16-ray 10 m lidar emitted from the car centre, 33-dim observation, **100 Hz**, direct kinematic
  control (`v = a0 * 5 m/s`, `omega` first-order filtered to 3 rad/s); the blue car evades by script
  (away-from-pursuer direction + obstacle/wall repulsion).
- **Reward construction**: a 10-term backbone (progress 40 / align 5 / speed 2.5 / warning 30 / stall /
  step -0.3 / turn 1.0 / channel / success 3000 / collision 700), extended by five rounds of shaping
  into 8 additional terms (lateral penalty, safety margin, channel crossing, procedural detour,
  dynamic distance weighting, action-change penalty, proximity factor `prox_factor`, corner danger penalty).
  A late full re-spec plus a TTC penalty was directionally correct but **did not move behaviour** ->
  the reward was not the bottleneck.

**Training and curriculum**

- **The difficulty ladder has two generations**: 9 stages (target 0 -> 1.5 m/s, obstacles 0 -> 4) then
  12 stages (capture radius 4.0 -> 1.0 m, obstacles 0 -> 16, 0.8-3 M steps per stage), **16.1 M** steps
  in the second generation.
- **Speed pushed to the pursuer's ceiling**: evader 1.5 -> **5.0 m/s (3.3x)**, 8-level curriculum plus a
  top-level polish, 2.96 M steps; success stays at **71-73.5%** for 1.5-3.8 m/s and 66-72.8% at 5.0 m/s,
  mean capture 4.1 s.

**Evaluation and conclusions**

- **Nine variant branches, one checkpoint each** (large obstacles, improved-normal, hard scenes, corner
  focus, reinforced corner focus, proximity + corner penalty, safe detour, reinforced safe detour), all
  archived and re-evaluable - not "keep only the winner".
- **The old evaluation protocol was falsified**: 1000 random-scene episodes gave a top score of 82.4%,
  the same models on 250 fixed-seed episodes dropped to 76.8% and the ranking nearly inverted -> the
  protocol is now "decorrelated seeds + n >= 250 + two holdout sets + paired McNemar".
- **The only reliably positive change**: episode budget 800 -> 1200 steps, **weights untouched**,
  5.0 m/s success **66.8% -> 68.8%**, timeout rate **6.0% -> 0.8%**.
- **All four corner attempts landed inside the noise band** (corner reward / clearance observation /
  TTC observation / weight rebalancing). The physics-level diagnosis: bang-bang controller, only
  **0.060 m (about 14 ms)** of centre-ray warning before hitting a corner, and a full-speed full-steer
  turning radius of 1.67 m against a required < 1.2 m -> the bottleneck is **perceptual coverage plus
  steering saturation**. Decisive counter-test: layering a "lift throttle when lidar < 0.4 m" rule
  dropped success from **69.2% to 44.0%** with **zero** change in collision rate.
- **Reproducible**: environment / evaluation / training determinism checks all pass (trajectory hash,
  per-episode replay comparison, weight hash); bit-identical before and after the refactor.

---

## Results at a glance

**Delivered model**: `models/final_delivery/budget1200/` (33-dim observation, 1200-step / 12 s episode budget)

| Evader speed | 1.5 m/s | 2.5 m/s | 3.8 m/s | 5.0 m/s (= pursuer ceiling) |
|---|---|---|---|---|
| Success rate | 73.5% | 72.5% | 71.5% | **66.0%** |
| Collision rate | 25.0% | 25.0% | 26.0% | 33.5% |
| Mean capture time | 2.99 s | 3.38 s | 3.93 s | 4.10 s |

<sub>seeds from 310000 upward, n = 200 per point, `results/speed_curve_1200.json`. Mean speed of the pursuer over successful episodes: **3.78 m/s**.</sub>

![final](figures/09_final_summary.png)

**Key single-variable result**: raising only the episode budget from 800 to 1200 steps (identical
weights, same 250 episodes): at 5.0 m/s success goes **66.8% -> 68.8%** and timeout rate **6.0% -> 0.8%**.

![budget](figures/02_budget_800_to_1200.png)

**Alternative**: `models/final_delivery/alt_corner_ttc/` (37-dim observation: 33 + 4 car-corner TTCs,
1.2 M fine-tuning steps) gains **+2.0 pt** on both independent holdout sets (72.8% -> 74.8%), but the
combined 500-episode paired McNemar gives **p = 0.33**, so it is classified as a "suspected small win"
and did not replace the main delivery.

---

## Project timeline

In one sentence: environment contract -> 9-stage curriculum -> 12-stage curriculum (0 -> 16 obstacles,
16.1 M steps) -> nine variant branches with one checkpoint each -> two cross-model benchmarks (random
versus fixed seeds, conclusions inverted) -> speed curriculum 1.5 -> 5.0 m/s (3.3x) -> episode budget
800 -> 1200 -> four corner attempts (all negative) -> behaviour and reward monitoring (14 ms perception
window plus steering saturation) -> reproducibility verification and engineering clean-up.

| Stage | What was done | Main artefact | Conclusion |
|---|---|---|---|
| 0-2 | Environment contract + two generations of difficulty ladder (9 / 12 stages) | `src/pursuit_curriculum.py` | 16.1 M steps, stage-12 baseline |
| 3 | Nine independent variant branches, one checkpoint each | `models/best_stage_12*/` | each one "improved on the validation set" |
| 4 | Unified benchmark (1000 random-scene episodes -> 250 fixed-seed episodes) | `results/model_comparison.json` | old protocol not reproducible; 79.6% under fixed seeds |
| 5 | Speed curriculum 1.5 -> 5.0 m/s (8 levels + polish) | `src/curriculum_speed_train.py` | 3.3x, 72% at 5.0 m/s |
| 6 | Episode budget 800 -> 1200 steps (weights unchanged) | `src/training/budget1200_train.py` | only reliably positive change: +2 pt, timeouts 6.0 -> 0.8% |
| 7 | Four corner attempts (reward / clearance obs / TTC obs / reweighting) | `docs/REPORT.md` sections 8-13 | all inside the +/-6 pt seed noise band |
| 8-9 | Behaviour + reward monitoring, reproducibility, engineering | `src/diagnostics/`, `src/tools/verify_repro.py` | bottleneck located; conclusions reproduce bit-for-bit |

For the long version (per-term reward formulas, original benchmark figures, evidence index) see
[`docs/HISTORY.md`](docs/HISTORY.md).

---

## Quick start

```bash
# 1) Environment (the least painful route verified on this machine:
#    python 3.9 + system site-packages + two overriding installs)
python -m venv --system-site-packages .venv_rl
.venv_rl/Scripts/python.exe -m pip install -r requirements.txt
#   numpy 1.x cannot deserialize these checkpoints; sb3 crashes via tensorboard -> tensorflow,
#   so every script imports rl_boot first (it stubs out torch.utils.tensorboard).

# 2) Evaluate the delivered model (evader 5.0 m/s, 1200 steps, decorrelated seeds)
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/evaluation/paired_eval.py \
    --spec configs/final_eval_spec.json --speed 5.0 \
    --max-steps 1200 --time-norm-steps 1200 \
    --episodes 250 --seed0 290000 --hash-seeds --out results/my_eval.json

# 3) Performance across evader speeds
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/evaluation/speed_curve_1200.py --episodes 200

# 4) Behaviour / reward diagnostics (all 12 reward terms decomposed + geometry, 4-6 panel figure)
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/diagnostics/monitor_behavior.py \
    --model models/final_delivery/budget1200/model.zip \
    --norm models/final_delivery/budget1200/vec_normalize.pkl \
    --level-speed 1.5 --speed 5.0 --episodes 200

# 5) Reproducibility check (4 checks, all must pass)
OMP_NUM_THREADS=1 .venv_rl/Scripts/python.exe src/tools/verify_repro.py
```

Minimal code to load the model:

```python
import sys; sys.path.insert(0, "src")   # core modules live in src/
import rl_boot, pickle, numpy as np
from stable_baselines3 import PPO
from curriculum_speed_train import SpeedCurriculumEnv, normalise
from reward_v3 import REWARDS

model = PPO.load("models/final_delivery/budget1200/model.zip", device="cpu",
                 custom_objects={"learning_rate": 1e-4})
rms = pickle.load(open("models/final_delivery/budget1200/vec_normalize.pkl", "rb")).obs_rms
mean, var = rms.mean.astype(np.float64).copy(), rms.var.astype(np.float64)

speed = 5.0
keep = (1.5 - mean[30]) / np.sqrt(var[30] + 1e-8)   # obs[30] is evader speed; re-centre it on the target speed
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

## Reproducibility (verified, not merely claimed)

`src/tools/verify_repro.py` passes all four checks and writes `results/repro_manifest.json`:

| Check | Content | Result |
|---|---|---|
| Environment determinism | same seed + same action sequence, 300 steps -> state trajectory hash | `86f97bfcfce0b4fb...` identical twice |
| Evaluation determinism | replay 60 episodes and compare with the archive episode by episode (length + outcome) | **0 mismatches**, SR 0.750 = archived 0.750 |
| Training determinism | same seed twice for 20 k steps -> policy weight hash; a different seed must differ | `8f0b01a98adc6eb9...` identical; different seed differs |
| Artefact manifest | sha256 of 10 delivered checkpoints / statistics files | see the manifest |

Fixed settings: `--seed 42`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `DummyVecEnv` (no
multiprocess random streams), `use_deterministic_algorithms`. Aggregated metrics live in
`results/final_stats.json` (every entry carries its provenance).

---

## Repository layout

```
.
├── src/                            # all code; every script runs from any cwd
│   ├── rl_boot.py                  # stubs the tensorboard dependency of sb3 (must be the first import)
│   ├── pursuit_curriculum.py             # original stage-1..12 curriculum env (incl. initial-pose sampling fix)
│   ├── curriculum_speed_train.py   # core env: configurable evader speed / episode budget / obs mode + reward + eval
│   ├── reward_v3.py                # reward tables: ORIGINAL (used by the delivered model) / v3 (TTC + reweighting)
│   │
│   ├── training/
│   │   ├── budget1200_train.py     # fine-tuning under a 1200-step budget
│   │   ├── corner_aware_train.py   # corner-clearance reward branch
│   │   ├── expand_obs_train.py     # 33 -> 37 dim input-layer widening with warm start (tool + CLI)
│   │   ├── ttc_reward_train.py     # v3 reward fine-tuning
│   │   ├── ttc_obs_train.py        # 33 -> 37 dim corner TTC observation
│   │   ├── continue_level.py       # extended fine-tuning of a single curriculum level
│   │   └── polish_safety.py        # top-level safety polish
│   ├── evaluation/
│   │   ├── paired_eval.py          # paired episodic evaluation (--max-steps / --hash-seeds / obs mode)
│   │   ├── speed_curve_1200.py     # success-rate curve across evader speeds
│   │   ├── compare_models.py       # nine-model benchmark
│   │   ├── eval_lib.py             # lightweight env + normalizer used by the benchmark
│   │   └── final_benchmark.py      # early headline benchmark
│   ├── diagnostics/
│   │   ├── monitor_behavior.py     # behaviour + reward-signal monitoring (12 reward terms decomposed)
│   │   ├── diag_collisions.py      # collision anatomy (geometry over the 5 steps before impact)
│   │   ├── probe_budget.py         # controlled 800 -> 1200 comparison (with time-feature decoupling)
│   │   └── probe_brake_rule.py     # diagnostic: how much an "early braking" rule would rescue
│   ├── visualization/
│   │   ├── plot_trajectory.py      # single-episode trajectory plot
│   │   ├── make_final_figures.py   # figures/09 + results/final_stats.json
│   │   ├── make_budget_chart.py    # figures/02
│   │   ├── make_summary_chart.py   # figures/08
│   │   └── make_social_preview.py  # docs/social_preview.png (1280x640 repo card)
│   └── tools/
│       ├── verify_repro.py         # four reproducibility checks
│       └── finalize_curriculum.py  # curriculum checkpoint aggregation
│
├── archive/                        # kept, but outside the main pipeline
│   ├── legacy_pipeline/            # March-era standalone scripts (RL_train / corner_penalty_train / viewer /
│   │                               #   video / record ...), superseded by src/, no cross-imports
│   └── superseded/                 # dropped this round: corner_obs_train.py (failed from-scratch retrain),
│                                   #   eval_speed_curve.py (800-step protocol, replaced by speed_curve_1200.py)
│
├── configs/                        # evaluation specs (model + normalizer + observation mode)
├── figures/                        # figures for the README / report (numbered chronologically)
├── results/                        # every experiment json (training curves, paired evals, diagnostics, manifest)
├── docs/
│   ├── REPORT.md                   # full experiment report (all negative results and pitfalls)
│   ├── HISTORY.md                  # project timeline: two curriculum generations / nine branches / two benchmarks
│   ├── SHOWCASE.md                 # repository intro / topics / showcase copy (paste-ready)
│   └── social_preview.png          # 1280x640 card for the GitHub "Social preview" setting
└── models/
    ├── final_delivery/             # delivery: budget1200/ (main), alt_corner_ttc/ (alternative), final_* (800-step era)
    ├── best_stage_12*/             # original checkpoints of the early nine-model benchmark
    ├── curriculum_speed/           # one checkpoint per level of the speed curriculum
    ├── corner_obs_v2/             # corner-clearance observation (37-dim, report section 9)
    ├── reward_v3/                  # v3 reward fine-tuning (one checkpoint every 60k)
    └── corner_ttc_obs/             # corner TTC observation (one checkpoint every 100k)
```

**Why this is not a standard package**: these are one-off experiment scripts, and the commands in the
documentation must be copy-pasteable. `src/` is therefore treated as the **import root** - shared
modules at the top, subdirectories grouped by purpose, and a 6-line `repo path bootstrap` at the head
of every script that inserts `src/` and its subdirectories into `sys.path`. Consequently

* `python src/evaluation/paired_eval.py ...` works from any working directory;
* the scripts' internal `import curriculum_speed_train` / `from reward_v3 import REWARDS` need no edits;
* interactive use (notebook / REPL) only requires `sys.path.insert(0, "src")`.

Output paths (`models/`, `results/`, `figures/`) are relative to the cwd, so **run from the repository root**.

---

## Key findings (including negative results)

1. **Episode budget is the cleanest positive change**: 800 -> 1200 steps, weights untouched, 5.0 m/s
   success 66.8% -> 68.8%, timeouts 6.0% -> 0.8%. But the time feature `obs[31] = steps/max_steps` must be
   changed to divide by 1200 as well, otherwise the old policy loses 2.4 pt.
2. **Only one third of timeouts convert into successes**: the rest become collisions. Once the evader
   breaks out of the enclosure it escapes indefinitely; four extra seconds merely buy "one more gamble".
3. **Corner collisions are a perception plus steering-saturation problem, not a reward problem**:
   - 5 steps before impact: car-corner clearance 0.010 m, `|omega|` 1.95, speed 4.16 m/s, and **centre lidar
     only 0.060 m (about 14 ms)**;
   - the controller is bang-bang: median throttle is **1.00** in all three outcomes (success / collision /
     timeout), mean `|a1|` is 0.99;
   - the full-speed full-steer turning radius is 5/3 = 1.67 m, while clearing a 0.9 m half-width corner needs
     < 1.2 m -> **geometrically impossible**.
4. **Reward re-specification cannot change behaviour**: `align 5 -> 1`, `turn 1.0 -> 0.1`, `collision 700 -> 2500`,
   plus a TTC penalty left the behavioural metrics almost untouched (braking share 11.8% -> 11.4%, speed
   3.81 -> 3.82, pre-impact state); deleting the speed reward entirely (a configuration slip) did not change
   speed either -> behaviour comes from the prior, and 300 k fine-tuning steps cannot push it.
5. **"Braking early" is a net loss**: cutting throttle when the nearest lidar ray is < 0.40 m takes success from
   69.2% to **44.0%** with **no** reduction in collisions (27.2% -> 27.2%). The impact happens on car corners
   that the 16 centre rays never cover - if you have to see it to brake, you are always one step late.
6. **Extra observations only buy noise-level gains**: for the corner-clearance (37-dim) and corner-TTC (37-dim)
   versions the new 4 columns reach weight norms of 0.08-0.14 / 0.16-0.26, against 15.4 (about 1%) for the
   original 33. The TTC version gains +2.0 pt on both independent holdout sets, but p = 0.33.
7. **Seed-set variance (+/-6 pt) is enough to flip a ranking**: this is why the early "1000 random-scene episodes"
   benchmark and the fixed-seed benchmark disagreed. Three rules now govern every judgement: `--hash-seeds`
   decorrelation, n >= 250, two independent holdout sets plus a paired McNemar test.

---

## Known issues and next steps

- **The TTC estimator is too noisy**: this round used a 1-step difference (60 Hz) plus an EMA, and the "nearest
  obstacle" jumps between obstacles, so `dc/dt` spikes. The next step is a geometric projection (project the
  velocity vector onto the "car corner -> obstacle corner" direction) or a 5-step linear fit, followed by the
  same 1.2 M steps.
- **Steering saturation**: `|a1|` sits at 0.99 almost permanently, leaving the policy no steering margin. Worth
  trying a higher `target_omega` than 3.0, or an unsaturated steering action.
- **Collision geometry**: shrinking the pursuer collision box from 1.0x0.6 to 0.9x0.5 / an inscribed circle is
  the only fix that requires no new skill from the policy (but it changes task physics).
- **Validation-set model selection is unreliable**: with n = 120-150 the validation curve is noisier than the
  real difference, so always select on a holdout set.

---

## License

MIT, see [`LICENSE`](LICENSE).

Environment and dependency versions: Python 3.9.13 / numpy 2.0.2 / torch 2.8.0 /
stable-baselines3 2.7.1 / mujoco 2.3.7 / gymnasium 0.29.1.
