"""Pick the deliverable checkpoint and write a manifest.

Selection rule (matches the task: the blue car must end up as fast as the red one):
  * primary deliverable = highest curriculum level (blue speed == red speed cap 5.0 m/s),
    using the polished checkpoint of that level when it is better;
  * two cheaper alternatives are copied alongside, because they are strictly better on
    success rate:
        final_model_speed38.zip  -> blue 3.80 m/s (= red's measured mean speed), highest SR
        final_model_speed25.zip  -> blue 2.50 m/s, maximum SR
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import json
import os
import shutil

RUN = "results/curriculum_run.json"
POLISH = "results/polish_level_5.00.json"
OUT = "models/curriculum_speed"


def sr_of(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    with open(RUN, encoding="utf-8") as f:
        run = json.load(f)
    levels = run["stages"]
    polish = sr_of(POLISH)

    # --- primary: highest speed level, polished if better -------------------
    top = levels[-1]
    top_speed = top["target_speed"]
    top_sr = top["best"]["success_rate"]
    src_dir = f"{OUT}/level_{top_speed:.2f}"
    if polish and polish["level"] == top_speed and polish["best"]["success_rate"] >= top_sr:
        src_dir = f"{OUT}/level_{top_speed:.2f}_polish"
        top_sr = polish["best"]["success_rate"]
        top_time = polish["best"]["mean_capture_time"]
        top_coll = polish["best"]["collision_rate"]
        top_to = polish["best"]["timeout_rate"]
        top_steps = polish["best"]["steps"]
    else:
        top_time = top["best"]["mean_capture_time"]
        top_coll = top["best"]["collision_rate"]
        top_to = top["best"]["timeout_rate"]
        top_steps = top["best"]["steps"]

    shutil.copyfile(f"{src_dir}/model.zip", f"{OUT}/final_model.zip")
    shutil.copyfile(f"{src_dir}/vec_normalize.pkl", f"{OUT}/final_vec_normalize.pkl")

    # --- alternatives -------------------------------------------------------
    best_sr = max(levels, key=lambda s: s["best"]["success_rate"])
    if abs(best_sr["target_speed"] - top_speed) > 1e-6:
        tag = f"{best_sr['target_speed']:.2f}".replace(".", "")
        shutil.copyfile(f"{OUT}/level_{best_sr['target_speed']:.2f}/model.zip",
                        f"{OUT}/final_model_speed{tag}.zip")
        shutil.copyfile(f"{OUT}/level_{best_sr['target_speed']:.2f}/vec_normalize.pkl",
                        f"{OUT}/final_vec_normalize_speed{tag}.pkl")
    if len(levels) >= 2:
        alt = levels[2] if len(levels) > 2 else levels[0]
        tag = f"{alt['target_speed']:.2f}".replace(".", "")
        shutil.copyfile(f"{OUT}/level_{alt['target_speed']:.2f}/model.zip",
                        f"{OUT}/final_model_speed{tag}.zip")
        shutil.copyfile(f"{OUT}/level_{alt['target_speed']:.2f}/vec_normalize.pkl",
                        f"{OUT}/final_vec_normalize_speed{tag}.pkl")

    manifest = {
        "primary": {
            "blue_speed": top_speed,
            "red_speed_cap": 5.0,
            "success_rate": top_sr,
            "mean_capture_time": top_time,
            "collision_rate": top_coll,
            "timeout_rate": top_to,
            "checkpoint_steps": top_steps,
            "model": f"{OUT}/final_model.zip",
            "vec_normalize": f"{OUT}/final_vec_normalize.pkl",
        },
        "levels": [{
            "blue_speed": s["target_speed"],
            "success_rate": s["best"]["success_rate"],
            "mean_capture_time": s["best"]["mean_capture_time"],
            "collision_rate": s["best"]["collision_rate"],
            "timeout_rate": s["best"]["timeout_rate"],
            "trained_steps": s["trained_steps"],
        } for s in levels],
        "config": run["config"],
    }
    with open("results/curriculum_final.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"primary: blue {top_speed:.2f} m/s  SR {top_sr*100:.1f}%  t {top_time:.2f}s")
    for lv in manifest["levels"]:
        print(f"  {lv['blue_speed']:4.2f} m/s -> SR {lv['success_rate']*100:5.1f}%  "
              f"t {lv['mean_capture_time']:.2f}s  coll {lv['collision_rate']*100:4.1f}%  "
              f"to {lv['timeout_rate']*100:4.1f}%")


if __name__ == "__main__":
    main()
