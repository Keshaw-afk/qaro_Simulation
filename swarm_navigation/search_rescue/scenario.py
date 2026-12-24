"""Search-and-rescue scenarios: the project's big 8 x 6 m arena, four robots entering together at one corner, hidden victims.

    sc = make(seed)     # Scenario: obstacles, starts, victims (deterministic for a seed)
Obstacles come from tools/layout.py (big arena, unchanged generator). The entrance corner is random and kept clear. Every victim
lies on floor that a robot can reach (the generator's clearance rule), at least VICTIM_MIN_DIST from the entrance."""
import math
import os
import pathlib
import sys
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

os.environ["SNR_ARENA"] = "big"  # read by tools/layout.py when it is imported
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "benchmark/metaheuristics"), str(ROOT / "benchmark"), str(ROOT / "rl"), str(ROOT / "tools")]
import layout as L  # noqa: E402

assert L.BIG, "tools/layout.py was imported before search_rescue/scenario.py: import scenario first"
W, H = L.ARENA_W, L.ARENA_H
N_ROBOTS, N_VICTIMS = 4, 6
DETECT_R = 1.0          # a victim is found by a robot within this distance that has a clear line of sight to it
VICTIM_MIN_DIST, VICTIM_SEP = 2.0, 0.8
START_IN, START_GAP = 0.40, 0.55   # 2 x 2 start block: distance of the outer robots from the walls, spacing


@dataclass
class Scenario:
    seed: int
    obstacles: list
    starts: list
    victims: list
    arena: tuple = (W, H)

    @property
    def goals(self):   # so tools/gen_world.py can draw the arena; victims get their own markers
        return []


def make(seed):
    for attempt in range(100):
        rng = np.random.default_rng([seed, 77, attempt])
        lay = L.generate_layout(seed if attempt == 0 else 10_000_000 + 100 * seed + attempt)
        cx, cy = rng.choice([-1, 1], 2)
        starts = [(cx * (W / 2 - START_IN - i * START_GAP), cy * (H / 2 - START_IN - j * START_GAP)) for i in (0, 1) for j in (0, 1)]
        sx, sy = np.array(starts).T
        lay.obstacles = [o for o in lay.obstacles if L._box_dist(sx, sy, o).min() > 0.35]
        blocked = L.blocked_map(lay, L.ROBOT_RADIUS + L.CLEARANCE_MARGIN)
        labels, _ = ndimage.label(~blocked)
        home = labels[L._cell(lay, *starts[0])]
        if home == 0 or any(labels[L._cell(lay, *s)] != home for s in starts):
            continue
        if (labels == home).sum() < 0.8 * (~blocked).sum():   # entrance walled off from most of the arena
            continue
        ctr = np.mean(starts, 0)
        gx, gy = L._grid_points(lay.arena)
        ok = np.argwhere((labels == home) & (np.hypot(gx - ctr[0], gy - ctr[1]) >= VICTIM_MIN_DIST))
        victims = []
        for r, c in rng.permutation(ok):
            p = (float(gx[r, c]), float(gy[r, c]))
            if all(math.dist(p, q) >= VICTIM_SEP for q in victims):
                victims.append(p)
                if len(victims) == N_VICTIMS:
                    break
        if len(victims) < N_VICTIMS:
            continue
        yaw = math.atan2(-cy, -cx)
        return Scenario(seed, lay.obstacles, [(float(x), float(y), yaw) for x, y in starts], victims)
    raise RuntimeError(f"no valid scenario for seed {seed}")


def box_dist(x, y, boxes):
    """Distance from points x, y (any shape) to every box (K, 5): shape (..., K). Same formula as layout._box_dist."""
    c, s = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
    dx, dy = np.asarray(x)[..., None] - boxes[:, 0], np.asarray(y)[..., None] - boxes[:, 1]
    return np.hypot(np.maximum(np.abs(c * dx + s * dy) - boxes[:, 2] / 2, 0), np.maximum(np.abs(c * dy - s * dx) - boxes[:, 3] / 2, 0))


def sees(p, q, obstacles):
    """Clear straight line from p to q (ground truth, used only for scoring)."""
    t = np.linspace(0, 1, 41)
    x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
    return len(obstacles) == 0 or bool(box_dist(x, y, np.asarray(obstacles, float)).min() > 0)


def found_now(robots_xy, victims, obstacles):
    """Indices of victims that some robot at robots_xy finds."""
    return [k for k, v in enumerate(victims)
            if any(math.dist(p, v) <= DETECT_R and sees(p, v, obstacles) for p in robots_xy)]
