"""Reward v3: the fixes dictated by the behaviour monitor (see REPORT §11).

Diagnosis that drives every number below (200 episodes, 5.0 m/s, delivered model):
  * align collected 3.4/step while closing speed (progress) collected 0.53 -> the policy learned
    "point at the blue car" (satisfiable at a constant 6 m gap), not "close the gap".
  * a timeout still returned 3400 vs 6161 for a capture (55%): orbiting pays.
  * a crash cost 700 ~ 190 steps of income, i.e. 1.9 s of chasing: full-speed chasing is +EV.
  * the turn penalty was the largest negative term (-0.99/step) although turning is the only way
    to avoid a corner.
  * obstacle proximity was only "felt" below 0.12 m (14 ms at 5 m/s), so the policy could not
    charge itself for an imminent crash.

Changes:
  progress  40  -> 60      closing speed is the task
  align      5  -> 1.0     no longer dominates
  speed      2.5 -> 1.5    and now gated on BOTH alignment and lidar clearance (>0.8 m)
  ttc        -   -> 8.0    NEW: -w*(0.6 - ttc) when ttc < 0.6 s, ttc = clearance / closing speed
  turn       1.0 -> 0.1    turning must not be punished 10x more than it is worth
  collision  700 -> 2500   ~1 episode of income instead of 1.9 s
  success   3000 -> 6000   and 3.0/step remaining, so a capture is worth ~4.8x a timeout

Nothing else changes: same observation, same action space, same env physics, no teacher, no
rule-based takeover.
"""

V3 = {
    "progress": 60.0,
    "align": 1.0,
    "speed": 1.5,
    "speed_gate": 0.80,
    "speed_lidar_gate": 0.80,     # do not pay for speed while hugging an obstacle
    "intercept": 0.0,
    "ttc": 8.0,                   # penalty per second of missing time-to-collision
    "ttc_warn": 0.6,              #     starts charging 0.6 s before impact
    "warning": 30.0,
    "warning_zone": 0.12,
    "stall": 2.0,
    "step": 0.30,
    "turn": 0.10,
    "channel": 1.0,
    "success": 6000.0,
    "success_time": 3.0,
    "collision": 2500.0,
    "early_collision": 1500.0,
    "corner": 0.0,
    "corner_turn": 0.0,
    "corner_warn": 0.45,
}

# legacy reward, kept for A/B and for loading old runs
from corner_aware_train import LEGACY  # noqa: E402

REWARDS = {"legacy": dict(LEGACY, corner=0.0, corner_turn=0.0), "v3": V3}
