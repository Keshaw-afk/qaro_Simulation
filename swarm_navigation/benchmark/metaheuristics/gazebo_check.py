"""Run the rule controller with chosen settings in Gazebo (full camera / lidar pipeline, safety layer on; PROTOCOL.md step 4).

    source /opt/ros/jazzy/setup.bash
    GZ_PARTITION=mh_a VENV/bin/python benchmark/metaheuristics/gazebo_check.py NAME FIRST N_END [OUT_DIR]
NAME: a run in results/validation.json, e.g. hba_s2, or author. Layouts FIRST..N_END-1; one JSON per layout, so several
processes (each with its own GZ_PARTITION) can share the work. OUT_DIR defaults to results/gazebo/NAME.
VENV: python3 -m venv --system-site-packages, with gymnasium and stable-baselines3 (the harness imports them)."""
import json
import os
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NAME, FIRST, N_END = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OUT = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else HERE / "results" / "gazebo" / NAME
os.environ.setdefault("SNR_OUT_DIR", tempfile.mkdtemp())
os.environ["TMPDIR"] = tempfile.mkdtemp()  # eval_gazebo writes eval_{seed}.sdf there: parallel runs must not share it
sys.path[:0] = [str(ROOT / "benchmark"), str(ROOT / "rl"), str(ROOT / "tools")]
import eval_gazebo as G  # noqa: E402
import rule  # noqa: E402

if NAME == "author":
    P = json.loads((ROOT / "benchmark/results/rule_best_params.json").read_text())["params"]
else:
    P = json.loads((HERE / "results/validation.json").read_text())["params"][NAME]
ctrl = rule.make(P)


class Policy:
    """Interface expected by eval_gazebo.run_layout."""
    def index(self, obs):
        return ctrl(np.atleast_2d(obs))


OUT.mkdir(parents=True, exist_ok=True)
for k in range(FIRST, N_END):
    for attempt in (1, 2):
        try:
            r = G.run_layout(Policy(), k)
            break
        except (RuntimeError, KeyError, AssertionError) as e:  # start-up hiccup (no odometry yet, first camera frame incomplete): retry once
            print(f"seed {k}: simulator failed ({e!r}), attempt {attempt}", flush=True)
            r = {"seed": k, "status": ["error"] * 4, "time": [None] * 4, "steps": 0}
    (OUT / f"{k}.json").write_text(json.dumps({**r, "attempt": attempt, "params": P}))
    print(f"{NAME} seed {k}: {r['status']} ({r['steps']} steps)", flush=True)
sys.stdout.flush()
os._exit(0)  # gz-transport threads can crash during interpreter teardown (rl/eval_gazebo.py)
