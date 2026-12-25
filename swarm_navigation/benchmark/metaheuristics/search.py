"""Tune the rule controller with RSA, HBA, SSA and random search (PROTOCOL.md). Resumable: every evaluation is cached.

    python benchmark/metaheuristics/search.py search [WORKERS=8]     # about 1.5 h; writes results/evals.jsonl, results/runs.json
    python benchmark/metaheuristics/search.py validate [WORKERS]     # 20 winners + author on validation -> validation.json
    python benchmark/metaheuristics/search.py test [WORKERS]         # test layouts, safety layer on and off -> test.json"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # one thread per worker; must be set before numpy loads
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fast_eval as F
from fast_eval import C, rule
from optimizers import METHODS

OUT = HERE / "results"
EVALS = OUT / "evals.jsonl"
BOUNDS = dict(horizon=(0.3, 2.0), margin=(0.0, 0.08), w_clear=(0.0, 5.0), w_head=(0.0, 1.0), w_speed=(0.0, 1.0))
N_POP, T, SEEDS = 8, 8, range(5)
FIT_IDX = C.TRAIN_IDX[::38]
AUTHOR = json.loads((C.OUT / "rule_best_params.json").read_text())["params"]
_pool = None


def params(x):
    return {k: round(lo + float(v) * (hi - lo), 6) for v, (k, (lo, hi)) in zip(x, BOUNDS.items())}


def key(p):
    return json.dumps(p, sort_keys=True)


def cache():
    if not EVALS.exists():
        return {}
    out = {}
    for line in EVALS.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # half-written last line of an interrupted run
        out[key(r["params"])] = r["fitness"]
    return out


def evaluate(p):
    global _pool
    if _pool is None:
        _pool = C.train_pool()
    return F.fitness(F.outcomes(_pool, p, FIT_IDX))


def start(seed):
    return np.random.default_rng([seed, 0]).random((N_POP, len(BOUNDS)))


def log(p, fit, **kw):
    with open(EVALS, "a", newline="\n") as f:
        f.write(json.dumps({"params": p, "fitness": fit, **kw}) + "\n")


def init_job(a):
    seed, i = a
    p = params(start(seed)[i])
    return p, evaluate(p), seed


def run_job(a):
    """One (method, seed) run. Replays cached evaluations, so an interrupted search continues where it stopped."""
    name, seed, known = a
    trace = []

    def f(x):
        p = params(x)
        k = key(p)
        if k not in known:
            known[k] = evaluate(p)
            log(p, known[k], method=name, seed=seed, n=len(trace))
        trace.append({"params": p, "fitness": known[k]})
        return known[k]
    t0 = time.time()
    best, fb = METHODS[name](f, start(seed), T, np.random.default_rng([seed, 1]))
    print(f"{name:6s} seed {seed}: fitness {fb:.4f} after {len(trace)} evaluations, {params(best)} ({time.time() - t0:.0f}s)", flush=True)
    return {"method": name, "seed": seed, "best": params(best), "fitness": fb, "trace": trace}


def search(workers):
    OUT.mkdir(exist_ok=True)
    known = cache()
    with Pool(workers) as pool:
        todo = [(s, i) for s in SEEDS for i in range(N_POP) if key(params(start(s)[i])) not in known]
        for p, fit, seed in pool.imap_unordered(init_job, todo):
            log(p, fit, method="init", seed=seed)
        known = cache()
        print(f"{len(known)} evaluations cached, starting the runs", flush=True)
        runs = pool.map(run_job, [(m, s, known) for s in SEEDS for m in METHODS], chunksize=1)
    (OUT / "runs.json").write_text(json.dumps(runs, indent=1), newline="\n")


def _final(a):
    """Final numbers use the unmodified benchmark harness and controller (common.run_protocol, rule.make)."""
    name, p, set_name, shield, part = a
    pool = C.train_pool() if set_name == "val" else C.eval_pool()
    raw = C.run_protocol(pool, rule.make(p), part, shield=shield)
    return name, set_name, shield, {k: raw[k] for k in ("layouts", "outcome", "cause", "finish_t")}


def evaluate_final(conditions, out, workers):
    runs = json.loads((OUT / "runs.json").read_text())
    todo = {f"{r['method']}_s{r['seed']}": r["best"] for r in runs} | {"author": {k: AUTHOR[k] for k in BOUNDS}}
    jobs = [(n, p, s, sh, part) for n, p in todo.items() for s, idx, sh in conditions for part in np.array_split(idx, 10)]
    res = {}
    with Pool(workers) as pool:
        for n, s, sh, raw in pool.imap(_final, jobs, chunksize=1):  # in order, so the layout parts join up
            d = res.setdefault(f"{s}_shield{int(sh)}", {}).setdefault(n, {k: [] for k in raw})
            for k in raw:
                d[k] += raw[k]
    summ = {}
    for cond, by in res.items():
        summ[cond] = {n: C.summarize(raw, ref=None if n == "author" else by["author"]) for n, raw in by.items()}
        for n, s in summ[cond].items():
            print(f"{cond} {n:10s} score {C.score(s):.4f} success {s['success']:.4f} collision {s['collision']:.4f} timeout {s['timeout']:.4f} "
                  f"dSuccess vs author {s.get('d_success_vs_ref', 0):+.4f} {np.round(s.get('d_success_vs_ref_ci', [0, 0]), 4).tolist()}", flush=True)
    (OUT / out).write_text(json.dumps({"params": todo, "summary": summ, "raw": res}), newline="\n")


if __name__ == "__main__":
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if sys.argv[1] == "search":
        search(w)
    elif sys.argv[1] == "validate":
        evaluate_final([("val", C.VAL_IDX, True)], "validation.json", w)
    elif sys.argv[1] == "test":
        assert (OUT / "validation.json").exists(), "select on validation first (PROTOCOL.md)"
        evaluate_final([("test", C.TEST, True), ("test", C.TEST, False)], "test.json", w)
