"""Run many 2D missions in parallel, resumable (one JSON line per mission).

    python search_rescue/run2d.py SET WORKERS [METHOD,METHOD...] [N]     SET: dev | val | test   -> results/2d_SET.jsonl (2d_SET_random.jsonl with SR_START=random)"""
import json
import os
import pathlib
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from multiprocessing import Pool

import scenario
import planners
import sim2d

SETS = {"dev": range(5000, 5016), "val": range(5500, 5530), "test": range(6000, 6100)}
REPS = {m: 3 if m in planners.SEARCHERS else 1 for m in planners.NAMES}
OUT = pathlib.Path(__file__).resolve().parent / "results"


def job(a):
    seed, method, rep = a
    return sim2d.run(seed, method, rep)


if __name__ == "__main__":
    which, workers = sys.argv[1], int(sys.argv[2])
    methods = sys.argv[3].split(",") if len(sys.argv) > 3 else planners.NAMES
    seeds = list(SETS[which])[: int(sys.argv[4]) if len(sys.argv) > 4 else None]
    OUT.mkdir(exist_ok=True)
    f = OUT / f"2d_{which}{scenario.TAG}{os.environ.get('SR_TAG', '')}.jsonl"
    done = {(r["seed"], r["method"], r["rep"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    todo = [(s, m, k) for s in seeds for m in methods for k in range(1 if which == "dev" else REPS[m]) if (s, m, k) not in done]
    t0 = time.time()
    with Pool(workers) as pool, open(f, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(job, todo), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for m in planners.NAMES:
        r = [x for x in rows if x["method"] == m and x["seed"] in seeds]
        if r:
            n, mean = len(r), lambda g: sum(map(g, r)) / len(r)
            print(f"{m:14s} n={n:3d} time {mean(lambda x: x['time']):6.1f}  all found {mean(lambda x: x['all_found']):.2f}  score {mean(lambda x: x['score']):.3f}  "
                  f"collided robots {sum(c is not None for x in r for c in x['cause'])}  stuck {mean(lambda x: x['stuck']):.2f}  "
                  f"travel {mean(lambda x: x['travel_m']):5.1f}  decide {mean(lambda x: x['choose_ms']):5.1f} ms", flush=True)
