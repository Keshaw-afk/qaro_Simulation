"""Fast 2D search-and-rescue mission (same motion model, robot size and lidar as swarm_navigation/rl/arena_env.py, in the 8 x 6 m arena).

    r = run(seed, method, rep)      # dict of results;  python search_rescue/sim2d.py METHOD SEED [REP]
Sensor noise: 1 cm on lidar ranges; 3 mm and 0.5 degrees on camera poses (borrowed/vision.py's measured accuracy is about 3 mm)."""
import math
import sys
import time

import numpy as np

import scenario as S
import brain as B
from actions import CV, CW

DT, T_MAX, R_ROBOT, HEAD_R = 0.1, 240.0, 0.095, 0.035


def scan_all(poses, boxes, rng=None):
    """360 ranges per robot (inf = nothing within 2 m, -inf = closer than 0.15 m), like Gazebo's gpu_lidar."""
    n = len(poses)
    x, y, yaw = poses.T
    ox, oy = x + B.LIDAR_X * np.cos(yaw), y + B.LIDAR_X * np.sin(yaw)
    ang = yaw[:, None] + B.BEAM
    dx, dy = np.cos(ang), np.sin(ang)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.minimum(np.where(dx > 0, (S.W / 2 - ox[:, None]) / dx, (-S.W / 2 - ox[:, None]) / dx),
                       np.where(dy > 0, (S.H / 2 - oy[:, None]) / dy, (-S.H / 2 - oy[:, None]) / dy))
        for i in range(n):
            b = boxes[np.hypot(boxes[:, 0] - ox[i], boxes[:, 1] - oy[i]) < B.R_MAX + 0.45]
            if len(b):
                c, s = np.cos(b[:, 4]), np.sin(b[:, 4])
                px, py = ox[i] - b[:, 0], oy[i] - b[:, 1]
                lx, ly = c * px + s * py, -s * px + c * py
                ux, uy = c * dx[i][:, None] + s * dy[i][:, None], -s * dx[i][:, None] + c * dy[i][:, None]
                ax, bx = (-b[:, 2] / 2 - lx) / ux, (b[:, 2] / 2 - lx) / ux
                ay, by = (-b[:, 3] / 2 - ly) / uy, (b[:, 3] / 2 - ly) / uy
                tn = np.fmax(np.fmin(ax, bx), np.fmin(ay, by))
                tf = np.fmin(np.fmax(ax, bx), np.fmax(ay, by))
                r[i] = np.minimum(r[i], np.where((tf >= tn) & (tf > 0), np.maximum(tn, 0), np.inf).min(1))
            for j in range(n):
                if j != i:
                    px, py = ox[i] - ox[j], oy[i] - oy[j]
                    q = dx[i] * px + dy[i] * py
                    disc = q * q - (px * px + py * py - HEAD_R ** 2)
                    t = -q - np.sqrt(np.maximum(disc, 0))
                    r[i] = np.minimum(r[i], np.where((disc >= 0) & (t > 0), t, np.inf))
    if rng is not None:
        r = r + rng.normal(0, 0.01, r.shape)
    return np.where(r < B.R_MIN, -np.inf, np.where(r > B.R_MAX, np.inf, r))


def run(seed, method, rep=0, t_max=T_MAX, on_step=None, localizer=None):
    """localizer: optional object with step(odom, scans, map, others) -> poses, used instead of the camera (slam.py)."""
    sc, b = S.make(seed), B.Brain(method, seed * 100 + rep)
    rng = np.random.default_rng([seed, rep, 9])
    boxes = np.array(sc.obstacles, float).reshape(-1, 5)
    pose = np.array(sc.starts, float)
    n = len(pose)
    v, w, active = np.zeros(n), np.zeros(n), np.ones(n, bool)
    cause, found_t, travelled = [None] * n, [None] * len(sc.victims), np.zeros(n)
    free_cells = reachable_floor(sc)
    cover, wall0 = [], time.perf_counter()
    cam, k = pose.copy(), 0
    for k in range(int(round(t_max / DT)) + 1):
        t = k * DT
        left = [f for f in range(len(found_t)) if found_t[f] is None]
        for f in S.found_now(pose[active, :2], [sc.victims[f] for f in left], sc.obstacles):
            found_t[left[f]] = round(t, 1)
        if k % 50 == 0:
            cover.append(round(float((b.map.searched & free_cells).sum() / free_cells.sum()), 4))
        if all(f is not None for f in found_t) or not active.any():
            break
        scans = scan_all(pose, boxes, rng)
        if localizer is None:
            cam = pose + rng.normal(0, 1, pose.shape) * (0.003, 0.003, math.radians(0.5))
        else:
            cam = localizer.step(k, v, w, scans, b.map, active)
        vels = np.stack([v * np.cos(pose[:, 2]), v * np.sin(pose[:, 2])], -1)
        cmd = b.step(t, [tuple(p) for p in cam], scans, vels, list(zip(v, w)), active)
        if on_step:
            on_step(k, sc, b, pose, cam, found_t, active)
        v, w = np.where(cmd >= 0, CV[cmd], 0.0) * active, np.where(cmd >= 0, CW[cmd], 0.0) * active
        mid = pose[:, 2] + w * DT / 2
        pose[:, 0] += np.cos(mid) * v * DT
        pose[:, 1] += np.sin(mid) * v * DT
        pose[:, 2] = (pose[:, 2] + w * DT + math.pi) % (2 * math.pi) - math.pi
        travelled += v * DT
        d_ob = S.box_dist(pose[:, 0], pose[:, 1], boxes).min(-1, initial=9.0)
        for i in np.flatnonzero(active):
            gap = {"wall": min(S.W / 2 - abs(pose[i, 0]), S.H / 2 - abs(pose[i, 1])) - R_ROBOT,
                   "obstacle": d_ob[i] - R_ROBOT,
                   "robot": min(math.hypot(*(pose[i, :2] - pose[j, :2])) for j in range(n) if j != i) - 2 * R_ROBOT}
            c = min(gap, key=gap.get)
            if gap[c] < 0:
                cause[i] = c
        active = np.array([c is None for c in cause])
    done = all(f is not None for f in found_t)
    st = b.stats
    return {"seed": seed, "method": method, "rep": rep, "time": max(found_t) if done else t_max, "all_found": done, "found_t": found_t, "cause": cause,
            "cover_5s": cover, "travel_m": round(float(travelled.sum()), 2), "decisions": st["decisions"], "stuck": st["stuck"],
            "choose_ms": round(1000 * st["choose_s"] / max(1, st["decisions"]), 2), "evals": st["evals"],
            "score": round(float(np.mean(st["scores"])) if st["scores"] else 0.0, 4), "end_t": round(k * DT, 1), "wall_s": round(time.perf_counter() - wall0, 1)}


def reachable_floor(sc):
    """Brain-grid mask of floor a robot centre can reach (ground truth, for the coverage figure only)."""
    lay = S.L.Layout(seed=sc.seed, obstacles=sc.obstacles, starts=sc.starts)
    labels, _ = S.ndimage.label(~S.L.blocked_map(lay, S.L.ROBOT_RADIUS + S.L.CLEARANCE_MARGIN))
    m = labels == labels[S.L._cell(lay, *sc.starts[0][:2])]
    gx, gy = np.meshgrid(B._cx, B._cy)
    r, c = np.clip(((gy + S.H / 2) / 0.02).astype(int), 0, m.shape[0] - 1), np.clip(((gx + S.W / 2) / 0.02).astype(int), 0, m.shape[1] - 1)
    return m[r, c]


if __name__ == "__main__":
    print(run(int(sys.argv[2]), sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 0))
