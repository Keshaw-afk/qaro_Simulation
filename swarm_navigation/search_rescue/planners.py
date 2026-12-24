"""Who searches where: choose one target per robot. Every method sees the same Problem.

Problem: C candidate spots (reachable, with unsearched floor in view), travel distance dist[robot, spot], and for every spot the
patches of unsearched floor visible from it. A team plan is scored once per patch, so two robots gain nothing by searching the
same place, and discounted by the travel distance of the robot that searches it:
    score = sum over patches of area x max over robots of (visible x exp(-distance / D))
Methods:
    nearest        each robot goes to its own nearest spot (no teamwork)
    nearest_coord  the same, but robots choose in turn and skip floor already claimed
    greedy         repeatedly add the (robot, spot) pair that raises the score most
    random, rsa, hba, ssa   search over 8 numbers, a wanted (x, y) per robot, snapped to the closest spot; equal budgets, same
                   starting guesses (the current plan and random points). RSA and HBA are drawn toward zero by their equations,
                   which here would be a corner of the arena, so every decision mirrors the axes at random, for all four alike."""
import os

import numpy as np
from scipy.spatial import cKDTree

import scenario  # noqa: F401  (sets the import paths)
from optimizers import METHODS

D = float(os.environ.get("SR_D", 3.0))             # metres: how strongly nearby floor is preferred
NEAR_FRAC = float(os.environ.get("SR_NEAR", 0.45))  # nearest: only spots showing at least this share of what the best spot shows
N_POP, N_ITER = 12, 12  # 156 score evaluations per decision (ssa 144)
SEARCHERS = ("random", "rsa", "hba", "ssa")
NAMES = ("nearest", "nearest_coord", "greedy") + SEARCHERS


class Problem:
    def __init__(self, spots, dist, vis, area, arena, previous=None):
        self.spots, self.dist, self.arena, self.previous = spots, dist, np.array(arena), previous
        self.vis, self.area = vis.astype(np.float32), area.astype(np.float32)   # (C, P), (P,)
        self.disc = np.exp(-dist / D).astype(np.float32)                        # 0 where unreachable
        self.evals = 0

    def score(self, plan):
        """plan: spot index per robot, -1 = stay."""
        self.evals += 1
        r = [i for i, s in enumerate(plan) if s >= 0]
        if not r:
            return 0.0
        s = np.asarray(plan)[r]
        return float((self.vis[s] * self.disc[r, s][:, None]).max(0) @ self.area)


def nearest(pb, rng, coord=False):
    left, plan = pb.area.copy(), []
    need = NEAR_FRAC * (pb.vis @ pb.area).max()
    for i in range(len(pb.dist)):
        d = np.where(pb.vis @ left >= need, pb.dist[i], np.inf)
        s = int(d.argmin())
        plan.append(s if np.isfinite(d[s]) else -1)
        if coord and plan[-1] >= 0:
            left = left * (1 - pb.vis[s])
    return plan


def greedy(pb, rng):
    n = len(pb.dist)
    plan, have = [-1] * n, np.zeros(len(pb.area), np.float32)
    for _ in range(n):
        best = (1e-9, None, None)
        for i in range(n):
            if plan[i] >= 0:
                continue
            gain = np.maximum(pb.vis * pb.disc[i][:, None] - have, 0) @ pb.area
            s = int(gain.argmax())
            if gain[s] > best[0]:
                best = (gain[s], i, s)
        if best[1] is None:
            break
        plan[best[1]] = best[2]
        have = np.maximum(have, pb.vis[best[2]] * pb.disc[best[1], best[2]])
    return plan


def search(pb, rng, method):
    n = len(pb.dist)
    flip = rng.random((n, 2)) < 0.5
    trees = []
    for i in range(n):
        ok = np.flatnonzero(np.isfinite(pb.dist[i]))
        trees.append((ok, cKDTree(pb.spots[ok])) if len(ok) else None)

    def decode(x):
        u = x.reshape(n, 2)
        p = (np.where(flip, 1 - u, u) - 0.5) * pb.arena
        return [int(trees[i][0][trees[i][1].query(p[i])[1]]) if trees[i] else -1 for i in range(n)]

    x0 = rng.random((N_POP, 2 * n))
    if pb.previous is not None:
        u = np.clip(np.asarray(pb.previous) / pb.arena + 0.5, 0, 1)
        x0[0] = np.where(flip, 1 - u, u).ravel()
    best, _ = METHODS[method](lambda x: pb.score(decode(x)), x0, N_ITER, rng)
    return decode(best)


def choose(method, pb, rng):
    if method == "nearest":
        return nearest(pb, rng)
    if method == "nearest_coord":
        return nearest(pb, rng, coord=True)
    if method == "greedy":
        return greedy(pb, rng)
    return search(pb, rng, method)
