"""Reptile Search (RSA), Honey Badger (HBA) and Squirrel Search (SSA) algorithms, plus random search. Numpy only.

All maximise f over the unit cube [0, 1]^dim, start from the same given population and use exactly n_pop * (T + 1)
evaluations (SSA fewer: it does not re-evaluate its unchanged best squirrel). Out-of-range positions are clipped.
    best_x, best_f = METHODS[name](f, x0, T, rng)          # x0: (n_pop, dim) starting population

Sources, and the places where a source left a choice open:
- RSA: Abualigah et al., Expert Systems with Applications 191 (2022) 116158, Eq. 3-9 and Algorithm 1; alpha = beta = 0.1.
  Eq. 6 prints ES = 2 r3 (1 - 1/T), a constant, while the text says ES decreases over the iterations: (1 - t/T) is used.
  Algorithm 1 replaces every position without a better-than-before test; that is kept (the best solution is remembered).
- HBA: Hashim et al., Mathematics and Computers in Simulation 192 (2022) 84-110, as implemented in mealpy (OriginalHBA);
  beta = 6, C = 2, a new position is kept only if it is better.
- SSA (squirrel, not salp or sparrow): Jain et al., Swarm and Evolutionary Computation 44 (2019) 148-175, as implemented in
  mealpy (OriginalSquirrelSA); gliding constant 1.9, predator probability 0.1, 1 hickory + 3 acorn trees, scaling 18. The
  seasonal threshold follows mealpy (the paper was not available to check); it only acts once the population has collapsed.
RSA and HBA multiply by the best position itself, so they are drawn toward the lower bounds (a known bias toward zero)."""
import math

import numpy as np

EPS = 1e-10


def random_search(f, x0, T, rng):
    X = np.vstack([x0, rng.random((len(x0) * T, x0.shape[1]))])
    y = np.array([f(x) for x in X])
    return X[y.argmax()], y.max()


def rsa(f, x0, T, rng, alpha=0.1, beta=0.1):
    X = x0.copy()
    n, d = X.shape
    y = np.array([f(x) for x in X])
    best, fb = X[y.argmax()].copy(), y.max()
    for t in range(1, T + 1):
        es = 2 * rng.integers(-1, 2) * (1 - t / T)
        P = alpha + (X - X.mean(1, keepdims=True)) / (best * 1.0 + EPS)      # Eq. 7; upper - lower bound = 1
        eta = best * P                                                       # Eq. 4
        cols = np.arange(d)
        R = (best - X[rng.integers(0, n, (n, d)), cols]) / (best + EPS)      # Eq. 5
        r = rng.random((n, d))
        if t <= T / 4:
            new = best * -eta * beta - R * r                                 # high walking
        elif t <= T / 2:
            new = best * X[rng.integers(0, n, (n, d)), cols] * es * r        # belly walking
        elif t <= 3 * T / 4:
            new = best * P * r                                               # hunting coordination
        else:
            new = best - eta * EPS - R * r                                   # hunting cooperation
        X = np.clip(new, 0, 1)
        y = np.array([f(x) for x in X])
        if y.max() > fb:
            best, fb = X[y.argmax()].copy(), y.max()
    return best, fb


def hba(f, x0, T, rng, beta=6.0, C=2.0):
    X = x0.copy()
    n, d = X.shape
    y = np.array([f(x) for x in X])
    best, fb = X[y.argmax()].copy(), y.max()
    for t in range(1, T + 1):
        dens = C * math.exp(-t / T)                                          # density factor
        S = ((X - np.roll(X, -1, 0)) ** 2).sum(1) + EPS                      # source strength: distance to the next badger
        D = ((X - best) ** 2).sum(1) + EPS
        inten = rng.random(n) * S / (4 * math.pi * D)
        for i in range(n):
            F = rng.choice([1, -1])
            di = best - X[i]
            r3, r4, r5, r6, r7 = rng.random((5, d))
            dig = best + F * beta * inten[i] * best + F * r3 * dens * di * np.abs(np.cos(2 * np.pi * r4) * (1 - np.cos(2 * np.pi * r5)))
            honey = best + F * r7 * dens * di
            new = np.clip(np.where(r6 < 0.5, dig, honey), 0, 1)
            fn = f(new)
            if fn > y[i]:
                X[i], y[i] = new, fn
        if y.max() > fb:
            best, fb = X[y.argmax()].copy(), y.max()
    return best, fb


def _levy(rng, d, b=1.5):
    s = (math.gamma(1 + b) * math.sin(math.pi * b / 2) / (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)
    return 0.01 * rng.normal(0, s, d) / np.abs(rng.normal(0, 1, d)) ** (1 / b)


def ssa(f, x0, T, rng, Gc=1.9, p_pred=0.1, n_acorn=3):
    X = x0.copy()
    n, d = X.shape
    y = np.array([f(x) for x in X])

    def glide(x, target):
        if rng.random() < p_pred:
            return rng.random(d)                                             # predator: random relocation
        dg = 8.0 / (0.60 / rng.uniform(0.675, 1.5)) / 18                     # height loss / tan(glide angle) / scaling
        return np.clip(x + dg * Gc * (target - x), 0, 1)

    for t in range(1, T + 1):
        o = np.argsort(-y, kind="stable")
        X, y = X[o], y[o]                                                    # 0: hickory, 1..3: acorn, rest: normal trees
        new = X.copy()
        for i in range(1, n_acorn + 1):
            new[i] = glide(X[i], X[0])
        normal = rng.permutation(np.arange(n_acorn + 1, n))
        cut = rng.integers(1, len(normal)) if len(normal) > 1 else 1
        for k, i in enumerate(normal):
            new[i] = glide(X[i], X[0] if k < cut else X[rng.integers(1, n_acorn + 1)])
        season = np.sqrt(((X[1:n_acorn + 1] - X[0]) ** 2).sum(1)).mean()
        if season < (10e-6 / 365) * (t / (T / 2.5)):                         # winter is over: relocate some squirrels
            for i in normal[: max(1, len(normal) // 4)]:
                new[i] = np.clip(_levy(rng, d), 0, 1)
        X = new
        y = np.concatenate([y[:1], [f(x) for x in X[1:]]])
    return X[y.argmax()], y.max()


METHODS = {"random": random_search, "rsa": rsa, "hba": hba, "ssa": ssa}
