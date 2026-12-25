"""SLAM for the search-and-rescue team: no overhead camera. Each robot tracks its own position from noisy wheel odometry, corrected by
matching its lidar scan to the map all four are building together (brain.Map). Only the poses at the entrance are given.

Scan matching: the scan's end points should land on mapped obstacles. A smooth field (1 on an occupied cell, falling off with distance)
is climbed with a few Gauss-Newton steps from the odometry guess, held back by a prior so that empty surroundings change nothing.
No loop closure: errors that get into the map stay there. The robots' own frames are tied together by the shared map and entrance.

    python search_rescue/slam.py MODE FIRST N [WORKERS]     MODE: slam | odom (no matching) | camera; 2D missions with the ssa planner"""
import json
import math
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy import ndimage

import scenario as S
import brain as B

DT = 0.1
# odometry errors added on purpose (Gazebo's and the 2D simulator's wheels are nearly perfect): fixed scale error per robot + random part
SCALE_V, SCALE_W, NOISE_V, NOISE_W = 0.03, 0.05, 0.05, 0.08
SIGMA = 0.07                      # metres: width of the matching field
PRIOR = (0.02, 0.02, 0.03)        # trust in the odometry guess per step: metres, metres, radians
MIN_POINTS = 25


class Localizer:
    def __init__(self, starts, seed, match=True):
        self.pose, self.rng, self.match = np.array(starts, float), np.random.default_rng([seed, 31]), match
        n = len(self.pose)
        self.sv, self.sw = 1 + self.rng.normal(0, SCALE_V, n), 1 + self.rng.normal(0, SCALE_W, n)
        self.field = None

    def _field(self, m):
        occ = m.lo > 0.6
        if occ.sum() < 20:
            return None
        d = ndimage.distance_transform_edt(~np.pad(occ, 4)) * B.RES
        return np.exp(-d * d / (2 * SIGMA * SIGMA))

    def _match(self, guess, scan, others):
        r = np.asarray(scan, float)
        k = np.isfinite(r) & (r >= B.R_MIN) & (r <= B.R_MAX)
        bx, by = B.LIDAR_X + r[k] * np.cos(B.BEAM[k]), r[k] * np.sin(B.BEAM[k])
        p = guess.copy()
        c, s = math.cos(p[2]), math.sin(p[2])
        x, y = p[0] + c * bx - s * by, p[1] + s * bx + c * by
        keep = np.ones(len(x), bool)
        for o in others:                                        # beams that hit another robot say nothing about the map
            keep &= np.hypot(x - o[0], y - o[1]) > 0.25
        bx, by = bx[keep], by[keep]
        info = np.diag(1 / np.square(PRIOR))
        for _ in range(6):
            c, s = math.cos(p[2]), math.sin(p[2])
            x, y = p[0] + c * bx - s * by, p[1] + s * bx + c * by
            u, v = (x + S.W / 2) / B.RES - 0.5 + 4, (y + S.H / 2) / B.RES - 0.5 + 4
            i, j = np.floor(u).astype(int), np.floor(v).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < B.NX + 7) & (j < B.NY + 7)
            i, j, fu, fv = i[ok], j[ok], (u - np.floor(u))[ok], (v - np.floor(v))[ok]
            F = self.field
            a, b_, d, e = F[j, i], F[j, i + 1], F[j + 1, i], F[j + 1, i + 1]
            f = (1 - fv) * ((1 - fu) * a + fu * b_) + fv * ((1 - fu) * d + fu * e)
            near = f > 0.05                                     # points on floor nobody has mapped yet have nothing to match
            if near.sum() < MIN_POINTS:
                return guess
            gx = ((1 - fv) * (b_ - a) + fv * (e - d)) / B.RES
            gy = ((1 - fu) * (d - a) + fu * (e - b_)) / B.RES
            bxo, byo = bx[ok], by[ok]
            J = np.stack([gx, gy, gx * (-s * bxo - c * byo) + gy * (c * bxo - s * byo)], -1)[near]
            res = (1 - f)[near]
            Hm = J.T @ J / 0.15 ** 2 + info
            g = J.T @ res / 0.15 ** 2 + info @ (guess - p)
            step = np.linalg.solve(Hm, g)
            p = p + np.clip(step, -0.05, 0.05)
            if np.abs(step).max() < 1e-4:
                break
        return p if np.hypot(*(p - guess)[:2]) < 0.15 and abs(p[2] - guess[2]) < 0.2 else guess

    def step(self, k, v, w, scans, m, active):
        n = len(self.pose)
        v = np.asarray(v) * self.sv * (1 + self.rng.normal(0, NOISE_V, n))
        w = np.asarray(w) * self.sw * (1 + self.rng.normal(0, NOISE_W, n))
        mid = self.pose[:, 2] + w * DT / 2
        self.pose += np.stack([np.cos(mid) * v * DT, np.sin(mid) * v * DT, w * DT], -1)
        if self.match:
            if k % B.MAP_EVERY == 1 or self.field is None:      # the map changed in the previous step
                self.field = self._field(m)
            if self.field is not None:
                for i in range(n):
                    if active[i]:
                        self.pose[i] = self._match(self.pose[i], scans[i], np.delete(self.pose, i, 0))
        self.pose[:, 2] = (self.pose[:, 2] + math.pi) % (2 * math.pi) - math.pi
        return self.pose.copy()


def trial(a):
    import sim2d
    mode, seed = a
    err, yaw = [], []

    def note(k, sc, b, pose, cam, found, active):
        e = np.hypot(*(cam - pose)[:, :2].T)
        err.append(e[active]); yaw.append(np.abs((cam - pose)[active, 2] + math.pi) % (2 * math.pi) - math.pi)
        note.final = float(e.mean())
    loc = None if mode == "camera" else Localizer(S.make(seed).starts, seed, match=mode == "slam")
    r = sim2d.run(seed, "ssa", 0, on_step=note, localizer=loc)
    e = np.concatenate(err)
    r.update(mode=mode, err_mean_cm=round(100 * e.mean(), 2), err_max_cm=round(100 * e.max(), 2), err_final_cm=round(100 * note.final, 2),
             yaw_mean_deg=round(float(np.degrees(np.abs(np.concatenate(yaw)).mean())), 2))
    return r


if __name__ == "__main__":
    from multiprocessing import Pool
    mode, first, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as pool:
        rows = pool.map(trial, [(mode, s) for s in range(first, first + n)], chunksize=1)
    if first >= 6000:
        f = S.ROOT / f"search_rescue/results/slam2d_{mode}{S.TAG}.json"
        f.write_text(json.dumps(rows))
    mean = lambda k: np.mean([r[k] for r in rows])
    print(f"{mode:6s} n={n} all found {mean('all_found'):.2f}  time {mean('time'):5.1f} s  position error mean {mean('err_mean_cm'):.1f} cm, final {mean('err_final_cm'):.1f} cm, "
          f"worst {max(r['err_max_cm'] for r in rows):.1f} cm  heading {mean('yaw_mean_deg'):.1f} deg  collided robots {sum(c is not None for r in rows for c in r['cause'])}/{4 * n}")
