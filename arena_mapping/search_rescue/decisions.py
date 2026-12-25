"""How good is each method's team plan? All methods answer the same saved decisions (from greedy missions on arenas 5500-5509).

    python search_rescue/decisions.py WORKERS   -> results/decisions.json
Reference = best plan known: the best of all methods' plans, each improved by changing one robot's spot at a time until nothing helps."""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import planners as P
import sim2d
from run2d import OUT

REPS = 5


def improve(pb, plan):
    plan, best = list(plan), pb.score(plan)
    while True:
        old = best
        for i in range(len(plan)):
            have = np.zeros(len(pb.area), np.float32)
            for j, s in enumerate(plan):
                if j != i and s >= 0:
                    have = np.maximum(have, pb.vis[s] * pb.disc[j, s])
            tot = np.maximum(pb.vis * pb.disc[i][:, None], have) @ pb.area
            s = int(tot.argmax())
            if np.isfinite(pb.dist[i, s]) and tot[s] > best + 1e-6:
                plan[i], best = s, float(tot[s])
        if best <= old + 1e-6:
            return best


def arena(seed):
    saved, choose = [], P.choose
    P.choose = lambda m, pb, rng: (saved.append(pb), choose(m, pb, rng))[1]
    sim2d.run(seed, "greedy")
    P.choose = choose
    out = []
    for k, pb in enumerate(saved):
        row, plans = {"seed": seed, "k": k, "spots": len(pb.spots)}, []
        for m in P.NAMES:
            sc, t0 = [], time.perf_counter()
            for rep in range(REPS if m in P.SEARCHERS else 1):
                p = choose(m, pb, np.random.default_rng([seed, k, rep]))
                sc.append(pb.score(p)); plans.append(p)
            row[m], row[m + "_ms"] = float(np.mean(sc)), 1000 * (time.perf_counter() - t0) / len(sc)
        row["best"] = max(improve(pb, p) for p in plans)
        out.append(row)
    return out


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as pool:
        rows = [r for a in pool.imap(arena, range(5500, 5510)) for r in a]
    (OUT / "decisions.json").write_text(json.dumps(rows))
    print(f"{len(rows)} decisions, score relative to the best known plan (mean, worst), time per decision")
    for m in P.NAMES:
        q = np.array([r[m] / r["best"] for r in rows])
        print(f"{m:14s} {q.mean():.3f}  {q.min():.3f}  {np.median([r[m + '_ms'] for r in rows]):6.1f} ms")
