"""Fast tests of the optimisers (numpy only): evaluation budget, bounds, determinism, shared start, convergence.
    python tests/test_metaheuristics.py"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "benchmark/metaheuristics"))
from optimizers import METHODS

DIM = 5
sphere = lambda x: -((x - 0.3) ** 2).sum()
rastrigin = lambda x: -(10 * DIM + ((8 * (x - 0.3)) ** 2 - 10 * np.cos(2 * np.pi * 8 * (x - 0.3))).sum())


def run(name, f, n, T, seed):
    seen = []
    x0 = np.random.default_rng([seed, 0]).random((n, DIM))
    best, fb = METHODS[name](lambda x: (seen.append(np.array(x)), f(x))[1], x0, T, np.random.default_rng([seed, 1]))
    return best, fb, np.array(seen), x0


for name in METHODS:
    best, fb, seen, x0 = run(name, sphere, 8, 8, 0)
    expect = 8 + 8 * (7 if name == "ssa" else 8)
    assert len(seen) == expect, f"{name}: {len(seen)} evaluations, expected {expect}"
    assert (seen >= 0).all() and (seen <= 1).all(), f"{name}: left the bounds"
    assert np.isfinite(seen).all() and np.allclose(seen[:8], x0), f"{name}: does not start from the shared population"
    assert fb == max(sphere(x) for x in seen) and sphere(best) == fb, f"{name}: does not return the best point it saw"
    assert np.array_equal(seen, run(name, sphere, 8, 8, 0)[2]), f"{name}: not deterministic"
res = {}
for fname, f in (("sphere", sphere), ("rastrigin", rastrigin)):
    for T in (8, 100):
        for name in METHODS:
            r = [run(name, f, 8, T, s) for s in range(20)]
            res[fname, T, name] = np.median([-x[1] for x in r])
            if T == 100:
                start = np.median([-max(f(x) for x in x[3]) for x in r])
                assert res[fname, T, name] < 0.8 * start, f"{name} does not improve on {fname}"
        print(f"{fname:9s} median error after T={T:3d}: " + "  ".join(f"{m} {res[fname, T, m]:.4f}" for m in METHODS))
for m in ("hba", "ssa"):
    assert res["sphere", 100, m] < res["sphere", 100, "random"], f"{m} should beat random search on a sphere"
# RSA is drawn toward zero by its equations: it must solve a sphere centred at 0 almost exactly, unlike the shifted one
zero = {m: np.median([-run(m, lambda x: -(x ** 2).sum(), 8, 100, s)[1] for s in range(20)]) for m in ("random", "rsa")}
print(f"sphere centred at 0, T=100: random {zero['random']:.4f}  rsa {zero['rsa']:.2e}")
assert zero["rsa"] < 1e-6, "RSA should converge when the optimum is at zero"
print("metaheuristics tests passed")
