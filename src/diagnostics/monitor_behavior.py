"""Behaviour + reward-signal monitor for the delivered policy.

Records, for every step of every episode:
  geometry     distance, red speed, yaw rate, corner clearance, min lidar, blue's open escape space
  behaviour    action[0] (throttle), action[1] (yaw), bearing rate (orbiting detector)
  reward       every term of the env reward, separately

Then it answers four questions:
  1. Where do failures come from? (crash taxonomy: what was hit, from what state)
  2. Is capture even possible? (does the blue car have open space to run into?)
  3. Is the reward aligned with the task? (return of failures vs successes, which term dominates)
  4. Does the policy exploit the reward? (orbiting / standing still / channel farming)

Usage:
    python monitor_behavior.py --model models/final_delivery/budget1200/model.zip \
        --norm models/final_delivery/budget1200/vec_normalize.pkl \
        --level-speed 1.5 --speed 5.0 --episodes 200 --seed0 260000
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import argparse
import json
import os
import pickle
import time

import numpy as np

import rl_boot  # noqa: F401
from stable_baselines3 import PPO

from curriculum_speed_train import SpeedCurriculumEnv, normalise
from reward_v3 import REWARDS

DT = 0.01
WALL = 9.5
TERMS = ["progress", "align", "speed", "intercept", "warning", "corner", "stall",
         "step", "turn", "channel", "success", "collision"]


def geom_name(model, gid):
    import mujoco
    n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    return n if n else f"geom{gid}"


def contacts(env):
    """Only the contacts that make `_check_coll()` fire: pursuer vs something that is
    neither the blue car nor the floor."""
    data, model = env.data, env.model
    bad = [env.t_geom_id, env.f_geom_id]
    names = []
    for k in range(data.ncon):
        c = data.contact[k]
        if (c.geom1 == env.p_geom_id or c.geom2 == env.p_geom_id) and \
           c.geom1 not in bad and c.geom2 not in bad:
            names.append("+".join(sorted([geom_name(model, c.geom1), geom_name(model, c.geom2)])))
    return names


def wall_distance_along(pos, direction):
    """How far you can travel from `pos` along `direction` before reaching the arena wall."""
    best = 1e9
    for k in range(2):
        d = direction[k]
        if abs(d) < 1e-6:
            continue
        bound = WALL if d > 0 else -WALL
        best = min(best, (bound - pos[k]) / d)
    return float(max(best, 0.0))


def collect(args):
    with open(args.norm, "rb") as f:
        rms = pickle.load(f).obs_rms
    mean = rms.mean.astype(np.float64).copy()
    var = rms.var.astype(np.float64)
    keep = (args.level_speed - mean[30]) / np.sqrt(var[30] + 1e-8)
    mean[30] = args.speed - keep * np.sqrt(var[30] + 1e-8)

    model = PPO.load(args.model, device="cpu", custom_objects={"learning_rate": 1e-4})
    reward = dict(REWARDS[args.reward])                  # the reward the policy was trained on
    env = SpeedCurriculumEnv(target_speed=args.speed, reward=reward, hash_seeds=True,
                             corner_obs=bool(args.corner_obs),
                             corner_ttc_obs=bool(args.corner_ttc_obs), max_steps=args.max_steps)

    episodes = []
    t0 = time.time()
    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.seed0 + i)
        env._trace = []
        n_obs = normalise(obs, mean, var)
        prev_bearing = None
        steps, done = 0, False
        while not done and steps < env.max_steps:
            a, _ = model.predict(n_obs, deterministic=True)
            obs, _, done, trunc, info = env.step(np.asarray(a, dtype=np.float64))
            n_obs = normalise(obs, mean, var)
            steps += 1
            done = done or trunc
            red = np.array(env.data.qpos[0:2])
            blue = np.array(env.data.qpos[3:5])
            rel = blue - red
            bearing = float(np.arctan2(rel[1], rel[0]))
            brate = 0.0 if prev_bearing is None else float(
                ((bearing - prev_bearing + np.pi) % (2 * np.pi) - np.pi) / DT)
            prev_bearing = bearing
            flee = np.array(env.data.qvel[3:5])
            fn = float(np.linalg.norm(flee))
            row = env._trace[-1]
            row.update({
                "dist": float(info["distance"]),
                "red_speed": float(np.linalg.norm(env.data.qvel[0:2])),
                "bearing_rate": brate,
                "blue_open": wall_distance_along(blue, flee / fn) if fn > 1e-6 else 0.0,
                "a0": float(a[0]),
                "a1": float(a[1]),
            })
        hit = contacts(env) if not info["is_success"] else []
        rows = [dict(r) for r in env._trace]
        env._trace = None
        episodes.append({
            "seed": args.seed0 + i, "steps": steps,
            "outcome": ("success" if info["is_success"] else
                        ("timeout" if steps >= env.max_steps else "collision")),
            "final_dist": float(info["distance"]),
            "contacts": hit,
            "return": float(sum(r["_total"] for r in rows)),
            "rows": rows,
        })
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{args.episodes} episodes, {time.time()-t0:.0f}s", flush=True)
    print(f"ran {len(episodes)} episodes in {time.time()-t0:.0f}s", flush=True)
    return episodes


def summarise(episodes, terms=TERMS):
    n = len(episodes)
    out = {"episodes": n}
    by = {}
    for ep in episodes:
        by.setdefault(ep["outcome"], []).append(ep)
    out["counts"] = {k: len(v) for k, v in by.items()}
    out["rates"] = {k: len(v) / n for k, v in by.items()}

    # ---- reward decomposition: mean per-episode total and mean per-step value, by outcome
    rew = {}
    for k, eps in by.items():
        agg = {}
        for t in terms:
            tot = sum(sum(r.get(t, 0.0) for r in ep["rows"]) for ep in eps) / len(eps)
            agg[t] = {"episode_total": tot,
                      "per_step": tot / max(1e-9, np.mean([len(ep["rows"]) for ep in eps]))}
        agg["_return"] = {"episode_total": float(np.mean([ep["return"] for ep in eps])),
                          "per_step": float(np.mean([ep["return"] / max(1, len(ep["rows"])) for ep in eps]))}
        agg["_steps"] = float(np.mean([ep["steps"] for ep in eps]))
        rew[k] = agg
    out["reward"] = rew

    # ---- behaviour: action saturation, speed, yaw
    beh = {}
    for k, eps in by.items():
        a0 = np.concatenate([[r["a0"] for r in ep["rows"]] for ep in eps]) if eps else np.array([])
        a1 = np.concatenate([[r["a1"] for r in ep["rows"]] for ep in eps])
        sp = np.concatenate([[r["red_speed"] for r in ep["rows"]] for ep in eps])
        om = np.concatenate([[r["_omega"] for r in ep["rows"]] for ep in eps])
        cl = np.concatenate([[r["_clear"] for r in ep["rows"]] for ep in eps])
        turning = om > 0.5
        radius = sp[turning] / np.maximum(om[turning], 1e-6)
        beh[k] = {"full_throttle_frac": float(np.mean(np.abs(a0) > 0.95)),
                  "full_yaw_frac": float(np.mean(np.abs(a1) > 0.95)),
                  "a0_mean": float(np.mean(a0)),
                  "a0_brake_frac": float(np.mean(a0 < -0.1)),
                  "a0_p05": float(np.percentile(a0, 5)),
                  "a0_p50": float(np.percentile(a0, 50)),
                  "a0_p95": float(np.percentile(a0, 95)),
                  "a1_abs_mean": float(np.mean(np.abs(a1))),
                  "turn_radius_p10": float(np.percentile(radius, 10)) if radius.size else float("nan"),
                  "turn_radius_median": float(np.median(radius)) if radius.size else float("nan"),
                  "speed_mean": float(np.mean(sp)), "speed_p95": float(np.percentile(sp, 95)),
                  "yaw_mean": float(np.mean(om)),
                  "clear_lt_02_frac": float(np.mean(cl < 0.2)),
                  "clear_min": float(np.min(cl))}
    out["behaviour"] = beh

    # ---- time-to-collision: is the policy charging itself before impact?
    ttc = {}
    for k, eps in by.items():
        vals = np.concatenate([[min(r.get("_ttc", 99.0), 99.0) for r in ep["rows"]] for ep in eps])
        near = np.concatenate([[min(r.get("_ttc", 99.0), 99.0) for r in ep["rows"][-6:]] for ep in eps])
        ttc[k] = {"frac_steps_ttc_lt_0p6": float(np.mean(vals < 0.6)),
                  "frac_steps_ttc_lt_0p3": float(np.mean(vals < 0.3)),
                  "ttc_p05": float(np.percentile(vals, 5)),
                  "last5_steps_min_ttc_mean": float(np.mean(near))}
    out["ttc"] = ttc

    # ---- approach: how close did the red car ever get, per outcome
    appr = {}
    for k, eps in by.items():
        best = np.array([min(r["dist"] for r in ep["rows"]) for ep in eps])
        appr[k] = {"best_dist_mean": float(best.mean()),
                   "best_dist_median": float(np.median(best)),
                   "frac_ever_within_2m": float(np.mean(best <= 2.0)),
                   "frac_ever_within_3m": float(np.mean(best <= 3.0))}
    out["approach"] = appr

    # ---- crash taxonomy
    crashes = [ep for ep in episodes if ep["outcome"] == "collision"]
    tax = {}
    for ep in crashes:
        kinds = ep["contacts"] or ["none"]
        key = "obstacle" if any("obstacle" in k for k in kinds) else (
            "wall" if any("wall" in k for k in kinds) else kinds[0])
        if "obstacle" in key and "wall" in str(kinds):
            key = "obstacle+wall"
        tax[key] = tax.get(key, 0) + 1
    out["crash_contact"] = tax
    pre = []
    for ep in crashes:
        w = ep["rows"][-6:-1] or ep["rows"][-1:]
        pre.append({"clear": min(r["_clear"] for r in w),
                    "omega": float(np.mean([r["_omega"] for r in w])),
                    "speed": float(np.mean([r["red_speed"] for r in w])),
                    "dist": float(np.mean([r["dist"] for r in w])),
                    "align_weight": float(np.mean([r["_align_weight"] for r in w])),
                    "min_lidar": float(np.mean([r["_min_lidar"] for r in w])),
                    "steps": ep["steps"]})
    if pre:
        out["pre_crash"] = {k: {"mean": float(np.mean([p[k] for p in pre])),
                                "median": float(np.median([p[k] for p in pre])),
                                "p10": float(np.percentile([p[k] for p in pre], 10)),
                                "p90": float(np.percentile([p[k] for p in pre], 90))}
                            for k in pre[0]}
        out["pre_crash"]["clear_lt_02_frac"] = float(np.mean([p["clear"] < 0.2 for p in pre]))
        out["pre_crash"]["omega_gt_1_frac"] = float(np.mean([p["omega"] > 1.0 for p in pre]))
        out["pre_crash"]["barely_moved_frac"] = float(np.mean([p["speed"] < 1.0 for p in pre]))

    # ---- timeout analysis: was it ever close? was it orbiting?
    to = [ep for ep in episodes if ep["outcome"] == "timeout"]
    if to:
        out["timeout"] = {
            "final_dist_mean": float(np.mean([ep["final_dist"] for ep in to])),
            "best_dist_mean": float(np.mean([min(r["dist"] for r in ep["rows"]) for ep in to])),
            "frac_ever_within_3m": float(np.mean([min(r["dist"] for r in ep["rows"]) < 3.0 for ep in to])),
            "bearing_rate_abs_mean": float(np.mean([np.mean([abs(r["bearing_rate"]) for r in ep["rows"]])
                                                    for ep in to])),
            "speed_mean": float(np.mean([np.mean([r["red_speed"] for r in ep["rows"]]) for ep in to])),
            "blue_open_mean": float(np.mean([np.mean([r["blue_open"] for r in ep["rows"]]) for ep in to])),
        }

    # ---- winnability: success rate vs how much open space the blue car has
    open_mean = np.array([float(np.mean([r["blue_open"] for r in ep["rows"]])) for ep in episodes])
    edges = np.unique(np.round(np.percentile(open_mean, [0, 25, 50, 75, 100]), 2))
    if len(edges) < 3:
        edges = np.array([open_mean.min(), open_mean.mean(), open_mean.max() + 1e-6])
    win = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [ep for ep, v in zip(episodes, open_mean) if lo <= v <= hi]
        if not sel:
            continue
        win.append({"bin": [float(lo), float(hi)], "n": len(sel),
                    "success": float(np.mean([ep["outcome"] == "success" for ep in sel])),
                    "collision": float(np.mean([ep["outcome"] == "collision" for ep in sel])),
                    "timeout": float(np.mean([ep["outcome"] == "timeout" for ep in sel])),
                    "clear_min_mean": float(np.mean([np.mean([r["_clear"] for r in ep["rows"]])
                                                     for ep in sel]))})
    out["winnability"] = win
    out["blue_open_dist"] = {"mean": float(open_mean.mean()),
                             "p10": float(np.percentile(open_mean, 10)),
                             "median": float(np.percentile(open_mean, 50)),
                             "p90": float(np.percentile(open_mean, 90))}

    # ---- reward alignment: does return separate successes from failures?
    ret_s = [ep["return"] for ep in episodes if ep["outcome"] == "success"]
    ret_f = [ep["return"] for ep in episodes if ep["outcome"] != "success"]
    out["return_split"] = {"success_mean": float(np.mean(ret_s)) if ret_s else None,
                           "failure_mean": float(np.mean(ret_f)) if ret_f else None}
    return out


def figure(episodes, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(21.0, 9.6))

    # A: success rate vs blue's open escape space
    ax = axes[0][0]
    win = summary["winnability"]
    xs = [f"{w['bin'][0]:.1f}–{w['bin'][1]:.1f}" for w in win]
    ax.bar(range(len(win)), [w["success"] * 100 for w in win], color="#2471a3")
    for i, w in enumerate(win):
        ax.text(i, w["success"] * 100 + 1.5, f"{w['success']*100:.0f}%\nn={w['n']}", ha="center", fontsize=9)
    ax.set_xticks(range(len(win)))
    ax.set_xticklabels(xs, fontsize=9)
    ax.set_xlabel("蓝车逃跑方向到墙的空旷距离（每回合均值, m，四分位分组）")
    ax.set_ylabel("成功率 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("A. 成功率 vs 蓝车逃跑开阔度：无单调关系\n=> 失败主因不是\"追不上\"，而是\"路上撞了\"", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)

    # B: pre-crash state
    ax = axes[0][1]
    crashes = [ep for ep in episodes if ep["outcome"] == "collision"]
    for ep in crashes:
        w = ep["rows"][-6:-1] or ep["rows"][-1:]
        ax.scatter(min(r["_clear"] for r in w), float(np.mean([r["_omega"] for r in w])),
                   s=26, alpha=0.7, color="#c0392b")
    succ = [ep for ep in episodes if ep["outcome"] == "success"]
    for ep in succ[:150]:
        ax.scatter(min(r["_clear"] for r in ep["rows"]), float(np.mean([r["_omega"] for r in ep["rows"]])),
                   s=12, alpha=0.35, color="#27ae60")
    ax.axvline(0.2, ls="--", color="#7f8c8d", lw=1.2)
    ax.text(0.205, ax.get_ylim()[1] * 0.92, "0.20 m 角点带", fontsize=8.5, color="#7f8c8d")
    ax.set_xlabel("撞前 5 步的最小车角间隙 (m)")
    ax.set_ylabel("撞前 5 步的平均角速度 |ω| (rad/s)")
    ax.set_title(f"B. 撞击状态分布：红=碰撞({len(crashes)})，绿=成功", fontsize=11)
    ax.grid(alpha=0.25)

    # C: reward decomposition
    ax = axes[1][0]
    terms = [t for t in ["progress", "align", "speed", "intercept", "step", "turn", "warning",
                         "stall", "channel", "collision", "success"]]
    outs = [k for k in ["success", "collision", "timeout"] if k in summary["reward"]]
    vals = {k: [summary["reward"][k][t]["per_step"] for t in terms] for k in outs}
    w = 0.8 / max(1, len(outs))
    for j, k in enumerate(outs):
        ax.bar(np.arange(len(terms)) + j * w, vals[k], w, label=k)
    ax.set_xticks(np.arange(len(terms)) + w * (len(outs) - 1) / 2)
    ax.set_xticklabels(terms, rotation=35, ha="right", fontsize=9)
    ax.axhline(0, color="#34495e", lw=0.9)
    ax.set_yscale("symlog", linthresh=1.0)     # terminal terms are ~1e3, shaping terms ~1e-1
    ax.set_ylabel("每步平均奖励（symlog 轴；末端项为一次性大额）")
    ax.set_title("C. 奖励信号分解（每步均值，按结果分组）", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # D: representative trajectories (distance & speed over time)
    ax = axes[1][1]
    picks = []
    for oc, colour in (("collision", "#c0392b"), ("timeout", "#e67e22")):
        cand = [ep for ep in episodes if ep["outcome"] == oc]
        cand.sort(key=lambda e: -e["steps"])
        picks += [(cand[0], colour, f"{oc} #{cand[0]['seed']}")] if cand else []
    ok = [ep for ep in episodes if ep["outcome"] == "success"]
    if ok:
        ok.sort(key=lambda e: e["steps"])
        picks.append((ok[0], "#27ae60", f"success #{ok[0]['seed']} (fastest)"))
    for ep, colour, label in picks:
        t = np.arange(len(ep["rows"])) * DT
        ax.plot(t, [r["dist"] for r in ep["rows"]], color=colour, lw=1.7, label=f"{label} 距离")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("红-蓝距离 (m)")
    ax.set_title("D. 典型回合距离曲线：失败回合常年停在 7 m 附近，从未逼近", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # E: time-to-collision CDF by outcome
    ax = axes[0][2]
    grid = np.linspace(0, 2.0, 60)
    for oc, colour in (("success", "#27ae60"), ("collision", "#c0392b"), ("timeout", "#e67e22")):
        eps = [ep for ep in episodes if ep["outcome"] == oc]
        if not eps:
            continue
        vals = np.concatenate([[min(r.get("_ttc", 99.0), 99.0) for r in ep["rows"]] for ep in eps])
        cdf = [np.mean(vals <= g) * 100 for g in grid]
        ax.plot(grid, cdf, color=colour, lw=1.8, label=f"{oc} (n={len(eps)})")
    ax.axvline(0.6, ls="--", color="#7f8c8d", lw=1.2)
    ax.text(0.62, 5, "0.6 s 收费线", fontsize=8.5, color="#7f8c8d")
    ax.set_xlabel("碰撞时间 TTC (s)  —— 越小越危险")
    ax.set_ylabel("步数占比 (%)")
    ax.set_title("E. TTC 累积分布：绿=成功 红=碰撞", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # F: throttle histogram by outcome (does the policy ever brake?)
    ax = axes[1][2]
    bins = np.linspace(-1, 1, 33)
    for oc, colour in (("success", "#27ae60"), ("collision", "#c0392b"), ("timeout", "#e67e22")):
        eps = [ep for ep in episodes if ep["outcome"] == oc]
        if not eps:
            continue
        vals = np.concatenate([[r["a0"] for r in ep["rows"]] for ep in eps])
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.8, color=colour,
                label=f"{oc} 刹车 {np.mean(vals < -0.1)*100:.0f}%")
    ax.set_xlabel("油门动作 a0（+1 全速, -1 全倒车）")
    ax.set_ylabel("密度")
    ax.set_title("F. 油门使用分布：是否会用刹车", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--level-speed", type=float, default=1.5)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=260000)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--corner-obs", type=int, default=0)
    ap.add_argument("--corner-ttc-obs", type=int, default=0)
    ap.add_argument("--reward", default="legacy", choices=sorted(REWARDS),
                    help="reward the model was trained on (changes the decomposition, not behaviour)")
    ap.add_argument("--out", default="results/behavior_monitor.json")
    ap.add_argument("--fig", default="results/behavior_monitor.png")
    args = ap.parse_args()

    episodes = collect(args)
    summary = summarise(episodes)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": summary,
                   "episodes": [{k: v for k, v in ep.items() if k != "rows"} for ep in episodes]},
                  f, ensure_ascii=False, indent=2)
    print("saved", args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:4000])
    figure(episodes, summary, args.fig)


if __name__ == "__main__":
    main()
