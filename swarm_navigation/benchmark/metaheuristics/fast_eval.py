"""Fast fitness evaluation for tuning the rule controller (benchmark/rule.py): same outcomes as common.run_protocol, less work.

Three savings that keep the outcomes: sensing, control and safety layer are computed only for robots that are still driving (the
environment ignores commands of finished robots), layouts run in small batches that stop once their own robots are done, and the controller compares squared distances and takes
the root once. The last one can differ from rule.make in the 16th digit, so final results always use rule.make itself.
`python fast_eval.py` checks the outcomes against common.run_protocol robot by robot."""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
import rule  # noqa: E402
from common import E  # noqa: E402

BATCH = 10       # layouts simulated together
MAX_STEPS = 900  # 90 s, the benchmark protocol


class ActiveObsEnv(E.ArenaVecEnv):
    """Evaluation environment that senses, and applies the safety layer, only for robots still driving (rest: 0)."""
    def step_async(self, actions):
        a = np.zeros(self.W * E.N_AG, int)
        run = np.flatnonzero(self.active)
        a[run] = np.asarray(actions)[run]
        if self.shield:
            wi, ai = run // E.N_AG, run % E.N_AG
            oth = E.OTHERS[ai]
            v, yaw = self.v[wi[:, None], oth], self.yaw[wi[:, None], oth]
            a[run] = E.SH.apply(self.pos[wi, ai], self.yaw[wi, ai], self.pos[wi[:, None], oth], np.stack([v * np.cos(yaw), v * np.sin(yaw)], -1), a[run])
        self.actions = a.reshape(self.W, E.N_AG)

    def _all_obs(self):
        wi, ai = np.nonzero(self.active)
        obs = np.zeros((self.W * E.N_AG, E.OBS_DIM), np.float32)
        if len(wi):
            obs[wi * E.N_AG + ai] = self._obs(wi, ai)
        return obs


def fast_ctrl(params):
    """rule.make(params) with the 36-sector distance search done on squared distances (np.hypot is the slow part)."""
    p = {**rule.DEFAULT, **params}
    T = (np.arange(p["steps"]) + 1) * p["horizon"] / p["steps"]
    CV, CW = rule.CV, rule.CW
    w = np.where(np.abs(CW) < 1e-3, 1e-3, CW)[:, None]
    th = w * T
    ax, ay = CV[:, None] / w * np.sin(th), -CV[:, None] / w * (np.cos(th) - 1)
    fx, fy = ax.reshape(-1), ay.reshape(-1)                                  # (45 * steps,)
    f2 = fx ** 2 + fy ** 2
    cs, sn = np.cos(rule.SECTOR_ANG), np.sin(rule.SECTOR_ANG)

    def ctrl(o):
        o = np.asarray(o, np.float64)
        n = len(o)
        r = np.maximum(o[:, :E.N_POOL] * E.RANGE_MAX, E.RANGE_MIN)
        px, py = E.LIDAR_X + r * cs, r * sn
        px = np.where(o[:, :E.N_POOL] < 0.999, px, 1e6)                      # free sector: a point far away
        d2 = (px ** 2 + py ** 2)[:, None, :] + f2[None, :, None] - 2 * (fx[None, :, None] * px[:, None, :] + fy[None, :, None] * py[:, None, :])
        d_obs = np.sqrt(np.maximum(d2.min(-1), 0)).reshape(n, len(CV), -1) - E.R_ROBOT
        rel = o[:, 41:53].reshape(n, 3, 4)
        rp = rel[..., :2] * 3.0
        ov = rel[..., 2:] * 0.4 + np.stack([o[:, 39] * E.VMAX, np.zeros(n)], -1)[:, None, :]
        far = (np.abs(rel[..., :2]) >= 0.999).any(-1)
        ox = ax[None, :, :, None] - rp[:, None, None, :, 0] - ov[:, None, None, :, 0] * T[None, None, :, None]
        oy = ay[None, :, :, None] - rp[:, None, None, :, 1] - ov[:, None, None, :, 1] * T[None, None, :, None]
        d_rob = np.sqrt(np.where(far[:, None, None, :], 1e12, ox * ox + oy * oy).min(-1)) - 2 * E.R_ROBOT
        clear = np.minimum(d_obs, d_rob).min(-1)
        gd = o[:, 36] * 4.0
        ex, ey = (gd * o[:, 37])[:, None] - ax[None, :, -1], (gd * o[:, 38])[:, None] - ay[None, :, -1]
        score = (p["w_prog"] * (gd[:, None] - np.hypot(ex, ey)) / (E.VMAX * p["horizon"]) + p["w_head"] * np.cos(np.arctan2(ey, ex) - th[None, :, -1])
                 + p["w_clear"] * np.minimum(clear, 0.4) / 0.4 + p["w_speed"] * CV[None] / E.VMAX)
        return np.where(clear > p["margin"], score, -1e6 + clear).argmax(1)
    return ctrl


def outcomes(pool, params, layouts, shield=True, batch=BATCH):
    """Raw per-robot result (the keys common.summarize needs) of the rule controller with `params`."""
    ctrl = fast_ctrl(params)
    out = {"outcome": [], "cause": [], "finish_t": []}
    layouts = np.asarray(layouts)
    for i in range(0, len(layouts), batch):
        env = ActiveObsEnv(pool, mode="eval", eval_idx=layouts[i:i + batch], max_steps=MAX_STEPS, seed=0, randomize=False, shield=shield)
        obs = env.reset()
        for _ in range(MAX_STEPS):
            run = env.active.reshape(-1)
            a = np.zeros(len(run), int)
            a[run] = ctrl(obs[run])
            env.step_async(a)
            obs, _, _, _ = env.step_wait()
            if not env.active.any():
                break
        for k in out:
            out[k] += getattr(env, k).tolist()
    return {"layouts": [int(x) for x in layouts], "shield": shield, **out}


def fitness(raw):
    """Selection score of the benchmark: success - 0.5 x collision."""
    return float(C.score(C.rates(raw["outcome"], raw["cause"], raw["finish_t"])))


if __name__ == "__main__":
    which, first, n, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else BATCH
    P = {"author": dict(horizon=0.7, margin=0.02, w_clear=2.0, w_head=0.1), "other": dict(horizon=2.0, margin=0.05, w_clear=0.5, w_head=1.0),
         "odd": dict(horizon=1.13, margin=0.037, w_clear=3.3, w_head=0.47, w_speed=0.61)}[which]
    tp, idx = C.train_pool(), C.VAL_IDX[first:first + n]
    t0 = time.perf_counter(); a = outcomes(tp, P, idx, batch=batch); t1 = time.perf_counter()
    b = C.run_protocol(tp, rule.make(P), idx); t2 = time.perf_counter()
    same = all(np.array_equal(a[k], b[k]) for k in a if k not in ("layouts", "shield"))
    o = np.array(a["outcome"])
    print(f"{which} {first}+{n} batch {batch}: identical={same} ok={(o == 1).sum()} coll={(o == 2).sum()} of {o.size} fast {t1 - t0:.1f}s slow {t2 - t1:.1f}s", flush=True)
    sys.exit(0 if same else 1)
