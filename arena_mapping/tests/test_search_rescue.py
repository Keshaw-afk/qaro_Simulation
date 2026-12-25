"""Fast tests of the search-and-rescue code (no simulator):  python tests/test_search_rescue.py"""
import inspect
import itertools
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "search_rescue"))
import scenario as S
import brain as B
import planners as P
import sim2d

# scenarios: deterministic, robots apart and clear, victims reachable, away from the entrance, not inside obstacles
corners = set()
for seed in range(7000, 7030):
    a, b = S.make(seed), S.make(seed)
    assert a == b, "scenario is not deterministic"
    st, vi, bx = np.array(a.starts)[:, :2], np.array(a.victims), np.array(a.obstacles).reshape(-1, 5)
    assert len(vi) == S.N_VICTIMS and sim2d.reachable_floor(a).mean() > 0.3
    assert S.box_dist(st[:, 0], st[:, 1], bx).min(initial=9) > 0.3 and S.box_dist(vi[:, 0], vi[:, 1], bx).min(initial=9) >= 0.179
    assert np.hypot(*(vi - st.mean(0)).T).min() >= S.VICTIM_MIN_DIST - 0.02
    p = np.random.default_rng(seed).uniform(-3, 3, (50, 2))
    assert np.allclose(S.box_dist(p[:, 0], p[:, 1], bx), np.stack([S.L._box_dist(p[:, 0], p[:, 1], o) for o in a.obstacles], -1))
    corners.add(tuple(np.sign(st[0])))
assert len(corners) == 4, "entrance corner should vary"

# random starts: same arena and victims, robots apart, clear of everything, able to reach all victims, and nobody is found at time 0
for seed in range(7000, 7015):   # also passed once on the test arenas 6000-6099
    a, b, c = S.make(seed, "random"), S.make(seed, "random"), S.make(seed, "corner")
    assert a == b and a.obstacles == c.obstacles and a.victims == c.victims and a.starts != c.starts
    st, bx = np.array(a.starts)[:, :2], np.array(a.obstacles).reshape(-1, 5)
    assert min(math.dist(p, q) for p, q in itertools.combinations(st, 2)) >= S.RANDOM_SEP and S.box_dist(st[:, 0], st[:, 1], bx).min(initial=9) >= S.RANDOM_OBST
    assert S.found_now(st, a.victims, a.obstacles) == [] and (sim2d.reachable_floor(a) == sim2d.reachable_floor(c)).all()

# detection: range and line of sight
wall = [(0.5, 0.0, 0.1, 1.0, 0.0)]
assert S.found_now([(0, 0)], [(0.9, 0.0)], []) == [0] and S.found_now([(0, 0)], [(1.1, 0.0)], []) == []
assert S.found_now([(0, 0)], [(0.9, 0.0)], wall) == [], "victims must not be found through a wall"

# map: a box is seen as occupied, floor before it as free, floor behind it stays unknown; other robots leave no ghost obstacle
box = np.array([[1.0, 0.0, 0.2, 0.6, 0.0]])
pose = np.array([[0.0, 0.0, 0.3], [-0.8, 0.0, 0.0], [3.5, 2.5, 0.0], [3.5, -2.5, 0.0]])
scan = sim2d.scan_all(pose, box)
m = B.Map()
for _ in range(3):
    m.update(pose[0], scan[0], np.delete(pose[:, :2], 0, 0))
at = lambda g, x, y: bool(g[B.cell(np.array([x]), np.array([y]))][0])
assert at(m.occ, 0.91, 0.0) and at(m.free, 0.6, 0.0) and not at(m.free, 1.4, 0.0) and not at(m.occ, 1.4, 0.0)
assert at(m.searched, 0.7, 0.0) and at(m.free, 0.0, 1.5) and not at(m.searched, 0.0, 1.5), "searched must stop at the detection range"
assert not m.occ[:, : B.cell(np.array([-0.3]), np.array([0.0]))[1][0]].any(), "another robot was mapped as an obstacle"
ghost = B.Map(); ghost.update(pose[0], scan[0], np.empty((0, 2)))
assert at(ghost.lo > 0, -0.8, 0.0) or (ghost.lo > 0)[:, : B.cell(np.array([-0.3]), np.array([0.0]))[1][0]].any(), "test should see the robot when it is not masked"

# planners: on small two-robot problems compare with the exact optimum (all pairs)
rng, ratio = np.random.default_rng(0), {k: [] for k in P.NAMES}
for _ in range(20):
    spots = rng.uniform((-4, -3), (4, 3), (60, 2))
    patches = rng.uniform((-4, -3), (4, 3), (400, 2))
    robots = rng.uniform((-4, -3), (4, 3), (2, 2))
    vis = np.hypot(*(spots[:, None] - patches[None]).transpose(2, 0, 1)) < 1.0
    pb = P.Problem(spots, np.hypot(*(robots[:, None] - spots[None]).transpose(2, 0, 1)), vis, np.full(400, 0.01), (8, 6))
    exact = max(pb.score(p) for p in itertools.product(range(60), repeat=2))
    for k in P.NAMES:
        pb.evals = 0
        plan = P.choose(k, pb, np.random.default_rng(1))
        if k in P.SEARCHERS:
            assert pb.evals == (144 if k == "ssa" else 156), (k, pb.evals)
        ratio[k].append(pb.score(plan) / exact)
        assert ratio[k][-1] <= 1 + 1e-6 and len(plan) == 2
print("score relative to the exact optimum (2 robots, 60 spots): " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in ratio.items()))
assert np.mean(ratio["greedy"]) > 0.95 and min(ratio["greedy"]) >= 0.5
assert np.mean(ratio["nearest"]) < np.mean(ratio["greedy"])
pb = P.Problem(spots, np.where(np.arange(2)[:, None] == 0, np.inf, pb.dist), vis, np.full(400, 0.01), (8, 6))
for k in P.NAMES:   # a robot that cannot reach anything stays
    assert P.choose(k, pb, np.random.default_rng(2))[0] == -1, k

# the brain is never told where victims are
assert "victim" not in inspect.signature(B.Brain.step).parameters and "victims" not in inspect.getsource(B.Brain)

# four separate drivers (the ROS 2 version: each knows its path, the map and its own scan) command exactly what the single program does
alone, same = [B.Brain("nearest") for _ in range(4)], []


class Split(B.Brain):
    def drive(self, poses, scans, vels, odom, active):
        cmd = super().drive(poses, scans, vels, odom, active)
        for i, d in enumerate(alone):
            if active[i] and hasattr(self, "_clear"):
                d.paths[i], d.targets[i], d._clear = self.paths[i], self.targets[i], self._clear
                same.append(d.drive(poses, {i: scans[i]}, vels, odom, np.arange(4) == i)[i] == cmd[i])
        return cmd


original, B.Brain = B.Brain, Split
sim2d.run(7001, "greedy", 0)
B.Brain = original
assert len(same) > 500 and all(same), f"{same.count(False)} of {len(same)} commands differ"

# a whole mission: deterministic, finds everybody
r = [sim2d.run(7000, "ssa", 0) for _ in range(2)]
for x in r:
    x.pop("wall_s"), x.pop("choose_ms")
assert r[0] == r[1], "mission is not deterministic"
assert r[0]["all_found"] and 0 < r[0]["time"] < sim2d.T_MAX and math.isclose(max(r[0]["found_t"]), r[0]["time"])
print("search-and-rescue tests passed")
