"""The team's brain: shared map, choice of search targets, paths, and driving. The 2D simulator and Gazebo both call it.

    b = Brain(method, seed); cmds = b.step(t, poses, scans, vels, odom, active)     # every 0.1 s
Inputs are what the robots have: poses (x, y, yaw), 360-beam lidar scans, speeds. It knows the arena's outer size and the entrance,
not the obstacles, and never sees where victims are.
Two layers are kept on a 5 cm grid: the map (free / occupied / unknown, from lidar up to 2 m) and `searched` (floor that was within
the 1 m victim-detection range with a clear line of sight). Targets are chosen to search floor, not only to map it."""
import math
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import scenario as S   # first: selects the big arena
import deploy as D
import planners
import rule
import shield as SH
from actions import CV, CW

RES = 0.05
NX, NY = round(S.W / RES), round(S.H / RES)
BEAM = -math.pi + np.arange(360) * 2 * math.pi / 359
LIDAR_X, R_MIN, R_MAX = -0.03275, 0.15, 2.0
STEPS = np.arange(0.0, R_MAX, 0.04)
INFLATE = 0.15               # planned paths keep the robot centre this far from mapped obstacles (chassis radius 0.095)
MAP_EVERY, REPLAN_S = 2, 5.0  # map update every 2nd step; new team plan at least this often
ARRIVE, MIN_AREA = 0.20, 0.06
STUCK_S, STUCK_M, BAN_S = 6.0, 0.10, 20.0
# settings `rsa_s3` of swarm_navigation/benchmark/metaheuristics (results/validation.json): the rule controller tuned with RSA, tested in Gazebo
PARAMS = {"horizon": 2.0, "margin": 0.027049, "w_clear": 1.556251, "w_head": 0.0, "w_speed": 0.531775}
_cx, _cy = (np.arange(NX) + 0.5) * RES - S.W / 2, (np.arange(NY) + 0.5) * RES - S.H / 2
_RAY = np.linspace(0, 2 * math.pi, 72, endpoint=False)
_RR = np.arange(1, 20) * RES
_ROX = np.rint(np.cos(_RAY)[:, None] * _RR / RES).astype(int)      # (72, 19) cell offsets of the sight lines
_ROY = np.rint(np.sin(_RAY)[:, None] * _RR / RES).astype(int)


def cell(x, y):
    return (np.clip(((np.asarray(y) + S.H / 2) / RES).astype(int), 0, NY - 1),
            np.clip(((np.asarray(x) + S.W / 2) / RES).astype(int), 0, NX - 1))


class Map:
    def __init__(self):
        self.lo = np.zeros((NY, NX), np.float32)   # log-odds of occupied
        self.searched = np.zeros((NY, NX), bool)

    free = property(lambda s: s.lo < -0.3)
    occ = property(lambda s: s.lo > 0.6)

    def update(self, pose, scan, others_xy):
        x, y, yaw = pose
        r = np.asarray(scan, np.float64)
        ok = ~np.isnan(r) & (r >= R_MIN)                              # closer than the blind zone (-inf): unknown distance
        hit = ok & (r <= R_MAX)
        lx, ly = x + LIDAR_X * math.cos(yaw), y + LIDAR_X * math.sin(yaw)
        ca, sa = np.cos(yaw + BEAM), np.sin(yaw + BEAM)
        rr = np.where(hit, r, R_MAX)
        hx, hy = lx + rr * ca, ly + rr * sa
        robot = np.zeros(360, bool)                                   # returns from other robots are not obstacles
        for ox, oy in others_xy:
            robot |= np.hypot(hx - ox, hy - oy) < 0.18
        px, py = lx + STEPS * ca[:, None], ly + STEPS * sa[:, None]
        inside = (np.abs(px) < S.W / 2) & (np.abs(py) < S.H / 2)
        clear = ok[:, None] & (STEPS < rr[:, None] - 0.03) & inside
        free, seen = np.zeros((NY, NX), bool), np.zeros((NY, NX), bool)
        free[cell(px[clear], py[clear])] = True
        near = clear & (STEPS <= S.DETECT_R)
        seen[cell(px[near], py[near])] = True
        o = hit & ~robot & (np.abs(hx) < S.W / 2 + 0.1) & (np.abs(hy) < S.H / 2 + 0.1)
        occ = np.zeros((NY, NX), bool)
        occ[cell(hx[o], hy[o])] = True
        self.lo[free & ~occ] -= 0.4
        self.lo[occ] += 0.9
        np.clip(self.lo, -2.0, 3.5, out=self.lo)
        self.searched |= seen


def _graph(ok, clear):
    """8-connected graph over the drivable cells; steps close to obstacles cost more."""
    idx = np.arange(NX * NY).reshape(NY, NX)
    cost = 1 + 2 * np.clip((0.28 - clear) / 0.13, 0, 1)
    rows, cols, w = [], [], []
    for dy, dx, d in ((0, 1, 1), (1, 0, 1), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
        a = (slice(0, NY - dy), slice(max(0, -dx), NX - max(0, dx)))
        b = (slice(dy, NY), slice(max(0, dx), NX - max(0, -dx)))
        m = ok[a] & ok[b]
        rows.append(idx[a][m]); cols.append(idx[b][m]); w.append((d * RES * (cost[a] + cost[b]) / 2)[m])
    return csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), (NX * NY, NX * NY))


class Brain:
    def __init__(self, method, seed=0, params=None):
        assert method in planners.NAMES, method
        self.method, self.rng = method, np.random.default_rng([seed, planners.NAMES.index(method), 5])
        self.map, self.ctrl = Map(), rule.make(params or PARAMS)
        n = S.N_ROBOTS
        self.targets, self.paths = [None] * n, [None] * n
        self.gain0 = np.zeros(n)
        self.prev = np.zeros((n, 2), np.float32)
        self.t_plan, self.k = -1e9, 0
        self.giveup = np.zeros((NY, NX), bool)      # floor that stayed out of sight although a robot went to look
        self.bans = []                              # (x, y, until): targets a robot got stuck on
        self.anchor = [(0.0, None)] * n
        self.stats = {"decisions": 0, "choose_s": 0.0, "evals": 0, "scores": [], "stuck": 0}

    # ------------------------------------------------------------------ planning
    def _wanted(self):
        return ~self.map.searched & ~self.map.occ & ~self.giveup

    def _view(self, r, c, occ):
        """Cells in view from cells (r, c): arrays (len, 72, 19) of row, column, visible."""
        rr, cc = r[:, None, None] + _ROY, c[:, None, None] + _ROX
        inside = (rr >= 0) & (rr < NY) & (cc >= 0) & (cc < NX)
        rr, cc = np.clip(rr, 0, NY - 1), np.clip(cc, 0, NX - 1)
        return rr, cc, ~np.logical_or.accumulate(occ[rr, cc] | ~inside, axis=-1)

    def _gain(self, xy):
        r, c = cell(np.array([xy[0]]), np.array([xy[1]]))
        rr, cc, v = self._view(r, c, self.map.occ)
        m = np.zeros((NY, NX), bool)
        m[rr[v], cc[v]] = True
        return float((m & self._wanted()).sum() * RES * RES), m

    def plan(self, t, poses, active):
        occ, want = self.map.occ, self._wanted()
        wall = np.pad(occ, 1, constant_values=True)
        clear = ndimage.distance_transform_edt(~wall)[1:-1, 1:-1] * RES
        ok = self.map.free & (clear > INFLATE)
        n = S.N_ROBOTS
        src = []
        for x, y, _ in poses:                                        # a robot may stand in the inflated zone: start from the closest drivable cell
            d2 = np.where(ok, (_cx[None] - x) ** 2 + (_cy[:, None] - y) ** 2, np.inf)
            src.append(int(d2.argmin()) if np.isfinite(d2.min()) else 0)
        dist, pred = dijkstra(_graph(ok, clear), directed=False, indices=src, return_predecessors=True)
        dist[~np.asarray(active)] = np.inf
        self.paths, self.targets = [None] * n, [None] * n if not any(active) else self.targets
        self.bans = [b for b in self.bans if b[2] > t]
        lattice = np.zeros((NY, NX), bool)
        lattice[1::4, 1::4] = True
        r, c = np.nonzero(lattice & ok)
        cand = np.isfinite(dist[:, r * NX + c]).any(0)
        for bx, by, _ in self.bans:
            cand &= np.hypot(_cx[c] - bx, _cy[r] - by) > 0.4
        r, c = r[cand], c[cand]
        old = self.targets
        self.targets, self.t_plan = [None] * n, t
        if not len(r):
            return
        rr, cc, v = self._view(r, c, occ)
        patch = (rr // 2) * (NX // 2) + cc // 2                      # 10 cm patches
        vis = np.zeros((len(r), (NY // 2) * (NX // 2)), bool)
        k = np.broadcast_to(np.arange(len(r))[:, None, None], rr.shape)
        vis[k[v], patch[v]] = True
        area = want.reshape(NY // 2, 2, NX // 2, 2).sum((1, 3)).ravel() * RES * RES
        use = area > 0
        vis, area = vis[:, use], area[use]
        gain = vis @ area
        keep = gain > MIN_AREA
        if not keep.any():
            keep = gain > 0
        if not keep.any():
            return
        r, c, vis = r[keep], c[keep], vis[keep]
        previous = [o if o is not None else p[:2] for o, p in zip(old, poses)]
        pb = planners.Problem(np.stack([_cx[c], _cy[r]], -1), dist[:, r * NX + c], vis, area, (S.W, S.H), previous)
        t0 = time.perf_counter()
        choice = planners.choose(self.method, pb, self.rng)
        self.stats["choose_s"] += time.perf_counter() - t0
        self.stats["evals"] += pb.evals
        self.stats["decisions"] += 1
        self.stats["scores"].append(pb.score(choice))
        for i, s in enumerate(choice):
            if s < 0 or not active[i] or not np.isfinite(pb.dist[i, s]):
                continue
            node, path = r[s] * NX + c[s], []
            while node >= 0:
                path.append(node)
                node = pred[i, node]
            q = np.array(path[::-1])
            self.targets[i] = (float(_cx[c[s]]), float(_cy[r[s]]))
            self.paths[i] = np.stack([_cx[q % NX], _cy[q // NX]], -1)
            self.gain0[i] = self._gain(self.targets[i])[0]
        self._clear = clear

    def _need_plan(self, t, poses, active):
        if t - self.t_plan >= REPLAN_S:
            return True
        if t - self.t_plan < 0.5 or self.k % 3:                      # look at the plan again about 3 times a second
            return False
        for i in range(S.N_ROBOTS):
            if not active[i]:
                continue
            if self.targets[i] is None:
                if t - self.t_plan >= 1.0:
                    return True
                continue
            g, view = self._gain(self.targets[i])
            x, y, _ = poses[i]
            if math.hypot(x - self.targets[i][0], y - self.targets[i][1]) < ARRIVE:
                self.giveup |= view & self._wanted()                 # went there, still not visible: do not come back for it
                return True
            if g < 0.3 * self.gain0[i]:
                return True
            t0, p0 = self.anchor[i]
            if p0 is None or math.hypot(x - p0[0], y - p0[1]) > STUCK_M:
                self.anchor[i] = (t, (x, y))
            elif t - t0 > STUCK_S:
                self.bans.append((*self.targets[i], t + BAN_S))
                self.anchor[i] = (t, (x, y))
                self.stats["stuck"] += 1
                return True
        return False

    def _waypoint(self, i, x, y):
        """Farthest point within 0.8 m along the path that is in a clear straight line."""
        p = self.paths[i]
        k = int(np.hypot(p[:, 0] - x, p[:, 1] - y).argmin())
        best = p[min(k + 2, len(p) - 1)]
        for q in p[k + 2:k + 22:2]:
            if math.hypot(q[0] - x, q[1] - y) > 0.8:
                break
            m = np.linspace(0, 1, 12)
            if self._clear[cell(x + m * (q[0] - x), y + m * (q[1] - y))][2:].min() < INFLATE:
                break
            best = q
        return best if len(p) - k > 3 else p[-1]

    # ------------------------------------------------------------------ one control step
    def step(self, t, poses, scans, vels, odom, active, fresh=None):
        """vels: world-frame (vx, vy) per robot; odom: (v, w) per robot; fresh[i] False = pose i is stale, do not map with it.
        Returns the index into actions.CV/CW per robot, or -1 for stop."""
        n = S.N_ROBOTS
        xy = np.array([p[:2] for p in poses], float)
        if self.k % MAP_EVERY == 0:
            for i in range(n):
                if active[i] and (fresh is None or fresh[i]):
                    self.map.update(poses[i], scans[i], np.delete(xy, i, 0))
        self.decide(t, poses, active)
        return self.drive(poses, scans, vels, odom, active)

    def decide(self, t, poses, active):
        """Make a new team plan if one is due; True if it did."""
        self.k += 1
        due = self._need_plan(t, poses, active)
        if due:
            self.plan(t, poses, active)
        return due

    def drive(self, poses, scans, vels, odom, active):
        """Motion commands along the current paths. The ROS 2 driver nodes call this with only their own robot active."""
        n, xy = S.N_ROBOTS, np.array([p[:2] for p in poses], float)
        cmd = np.full(n, -1)
        run = [i for i in range(n) if active[i] and self.targets[i] is not None]
        if run:
            oth = [[j for j in range(n) if j != i] for i in run]
            obs = np.stack([D.obs_from_sensors(scans[i], xy[i], poses[i][2], self._waypoint(i, *xy[i]), xy[o], vels[i], np.asarray(vels)[o],
                                               odom[i][0], odom[i][1], self.prev[i], i) for i, o in zip(run, oth)])
            a = self.ctrl(obs)
            a = SH.apply(xy[run], np.array([poses[i][2] for i in run]), xy[np.array(oth)], np.asarray(vels)[np.array(oth)], a)
            cmd[run] = a
        for i in range(n):
            self.prev[i] = (CV[cmd[i]] / D.VMAX * 2 - 1, CW[cmd[i]] / D.WMAX) if cmd[i] >= 0 else (-1.0, 0.0)
        return cmd
