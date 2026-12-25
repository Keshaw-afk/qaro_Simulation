"""Deterministic reactive controller (no learning) that uses ONLY the 59-number observation of deploy.py: a dynamic-window
search over the 45 commands of actions.py, with obstacles taken from the 36 lidar sectors and other robots from the camera slots.

For every command, the robot's arc over HORIZON s is predicted (robot frame, start at the origin). Obstacles = one point per
lidar sector at its measured range (sectors reading >= 2 m are free; the 0.15 m blind zone counts as 0.15 m); other robots
move at their camera-measured velocity. Commands whose predicted chassis gap falls below MARGIN are vetoed; the rest are
scored by progress toward the goal, final heading to the goal, clearance and speed. If nothing is safe, the command with
the largest gap is taken."""
from types import SimpleNamespace

import numpy as np

import actions as A
import deploy as D

E = SimpleNamespace(N_POOL=D.N_POOL, RANGE_MIN=D.RANGE_MIN, RANGE_MAX=D.RANGE_MAX, VMAX=D.VMAX, WMAX=D.WMAX, R_ROBOT=0.095, LIDAR_X=-0.03275)
CV, CW = A.CV.astype(np.float64), A.CW.astype(np.float64)
SECTOR_ANG = np.radians(-180 + 10 * np.arange(E.N_POOL) + 5)
DEFAULT = dict(horizon=1.5, margin=0.03, w_clear=1.0, w_head=0.3, w_prog=2.0, w_speed=0.2, steps=8)


def make(params=None):
    p = {**DEFAULT, **(params or {})}
    T = (np.arange(p["steps"]) + 1) * p["horizon"] / p["steps"]
    w_eff = np.where(np.abs(CW) < 1e-3, 1e-3, CW)[:, None]
    th = w_eff * T                                                       # (45, S) heading along the arc
    ax, ay = CV[:, None] / w_eff * np.sin(th), -CV[:, None] / w_eff * (np.cos(th) - 1)  # arc points, robot frame

    def ctrl(obs, env=None):
        o = np.asarray(obs, np.float64)
        n = len(o)
        r = np.maximum(o[:, :E.N_POOL] * E.RANGE_MAX, E.RANGE_MIN)              # (n, 36) metres
        valid = o[:, :E.N_POOL] < 0.999
        px = E.LIDAR_X + r * np.cos(SECTOR_ANG)                                # obstacle points in the robot frame (lidar sits behind the axle)
        py = r * np.sin(SECTOR_ANG)
        dx = ax[None, :, :, None] - px[:, None, None, :]
        dy = ay[None, :, :, None] - py[:, None, None, :]
        d_obs = np.where(valid[:, None, None, :], np.hypot(dx, dy), np.inf).min(-1) - E.R_ROBOT   # (n, 45, S)
        rel = o[:, 41:53].reshape(n, 3, 4)
        rp, rv = rel[..., :2] * 3.0, rel[..., 2:] * 0.4
        ov = rv + np.stack([o[:, 39] * E.VMAX, np.zeros(n)], -1)[:, None, :]  # other robot's own velocity, robot frame
        far = (np.abs(rel[..., :2]) >= 0.999).any(-1)                         # clipped slot: robot >= 3 m away, ignore
        ox = rp[:, None, None, :, 0] + ov[:, None, None, :, 0] * T[None, None, :, None]
        oy = rp[:, None, None, :, 1] + ov[:, None, None, :, 1] * T[None, None, :, None]
        d_rob = np.where(far[:, None, None, :], np.inf, np.hypot(ax[None, :, :, None] - ox, ay[None, :, :, None] - oy)).min(-1) - 2 * E.R_ROBOT
        clear = np.minimum(d_obs, d_rob).min(-1)                               # (n, 45)
        gd = o[:, 36] * 4.0
        gx, gy = gd * o[:, 37], gd * o[:, 38]
        d_end = np.hypot(gx[:, None] - ax[None, :, -1], gy[:, None] - ay[None, :, -1])
        head = np.cos(np.arctan2(gy[:, None] - ay[None, :, -1], gx[:, None] - ax[None, :, -1]) - th[None, :, -1])
        score = (p["w_prog"] * (gd[:, None] - d_end) / (E.VMAX * p["horizon"]) + p["w_head"] * head
                 + p["w_clear"] * np.minimum(clear, 0.4) / 0.4 + p["w_speed"] * CV[None] / E.VMAX)
        score = np.where(clear > p["margin"], score, -1e6 + clear)
        return score.argmax(1)
    return ctrl
