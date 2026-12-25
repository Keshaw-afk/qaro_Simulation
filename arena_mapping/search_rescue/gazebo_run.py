"""Search-and-rescue missions in Gazebo: same brain as the 2D simulator, real pipeline (overhead camera, lidar, odometry, physics).

    source /opt/ros/jazzy/setup.bash
    GZ_PARTITION=sr_a .venv/bin/python search_rescue/gazebo_run.py METHOD[,METHOD...] FIRST N_END
One JSON per mission in results/gazebo/METHOD/SEED.json (existing ones are skipped). Environment variables:
    SR_LIVE=1     open the Gazebo window and a window with the team's live map, in real time
    SR_RECORD=1   save a video: angled Gazebo view next to the live map (runs/search_rescue/METHOD_SEED.avi)
    SR_START=random  robots start at random places instead of together in a corner (results/gazebo_random)
    SR_POSE=slam  no overhead camera: poses from wheel odometry and lidar matching (slam.py)
    SR_OUT=DIR    results folder other than results/gazebo
Ground truth is used only to score: which victims were found, collisions, and position error."""
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

os.environ["TMPDIR"] = tempfile.mkdtemp()          # parallel runs must not share world files
import numpy as np

import scenario as S
import brain as B
import cv2
import gen_world
import sim2d
import vision
import viz
from actions import CV, CW
from gzsim import GzSim

NAMES = [f"r{i}" for i in range(1, 5)]
TMP = pathlib.Path(os.environ["TMPDIR"])
HERE = pathlib.Path(__file__).resolve().parent
LIVE, RECORD, SLAM = bool(os.environ.get("SR_LIVE")), bool(os.environ.get("SR_RECORD")), os.environ.get("SR_POSE") == "slam"
OUT = pathlib.Path(os.environ.get("SR_OUT", HERE / "results" / (("gazebo_slam" if SLAM else "gazebo") + S.TAG)))
T_MAX, DT, R_ROBOT, CONTACT = sim2d.T_MAX, 0.1, 0.095, 0.01   # contact margin as in swarm_navigation/rl/eval_gazebo.py


def victim_marker(k, x, y):
    """A flat figure lying on the floor: visual only, below the lidar plane, invisible to the robots."""
    def part(n, geom, px, py):
        return (f'<visual name="{n}"><pose>{px} {py} 0.012 0 0 0</pose><geometry>{geom}</geometry><material><ambient>1 0.25 0 1</ambient>'
                f'<diffuse>1 0.25 0 1</diffuse><emissive>0.6 0.12 0 1</emissive></material></visual>')
    body = part("body", "<box><size>0.20 0.09 0.02</size></box>", 0, 0) + part("head", "<cylinder><radius>0.05</radius><length>0.02</length></cylinder>", 0.16, 0)
    legs = part("l1", "<box><size>0.14 0.03 0.02</size></box>", -0.16, 0.03) + part("l2", "<box><size>0.14 0.03 0.02</size></box>", -0.16, -0.03)
    return f'\n  <model name="victim_{k}"><static>true</static><pose>{x} {y} 0 0 0 {0.7 * k}</pose><link name="l">{body}{legs}</link></model>'


def world(sc, real_time=LIVE, demo=LIVE or RECORD):
    sdf = gen_world.world_sdf(sc, real_time=real_time, demo_cam="se" if demo else None)
    extra = "".join(victim_marker(k, *v) for k, v in enumerate(sc.victims))
    head, tail = sdf.rsplit("</world>", 1)
    return head + extra + "\n</world>" + tail


def aim_gui(sim, pose, timeout=20.0):
    """Move the Gazebo window's camera to pose (x, y, z, pitch, yaw), retrying until the GUI's service is up."""
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.gui_camera_pb2 import GUICamera
    x, y, z, pitch, yaw = pose
    req = GUICamera()
    req.pose.position.x, req.pose.position.y, req.pose.position.z = x, y, z
    cp, sp, cy, sy = math.cos(pitch / 2), math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2)
    req.pose.orientation.w, req.pose.orientation.x, req.pose.orientation.y, req.pose.orientation.z = cp * cy, -sp * sy, sp * cy, cp * sy
    t0 = time.time()
    while time.time() - t0 < timeout:
        ok, rep = sim.node.request("/gui/move_to/pose", req, GUICamera, Boolean, 1000)
        if ok and rep.data:
            return True
        time.sleep(0.5)
    print("could not aim the Gazebo window (no /gui/move_to/pose service); the default view is used", flush=True)
    return False   # from swarm_navigation/rl/eval_gazebo.py


class Recorder:
    """Angled Gazebo view and live map side by side, placed by simulation time (so it plays at real speed)."""
    def __init__(self, sim, path):
        from gz.msgs10.image_pb2 import Image
        self.fps, self.map, self.t0, self.n, self.lock, self.open = gen_world.DEMO_FPS, None, None, 0, threading.Lock(), True
        path.parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (gen_world.DEMO_W + 846, gen_world.DEMO_H))
        assert sim.node.subscribe(Image, gen_world.DEMO_TOPIC, self.on_image)

    def on_image(self, m):
        t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
        f = cv2.cvtColor(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3), cv2.COLOR_RGB2BGR)
        side = np.full((gen_world.DEMO_H, 846, 3), 25, np.uint8)
        with self.lock:
            if not self.open or self.map is None:
                return
            im = cv2.resize(self.map, (846, round(846 * self.map.shape[0] / self.map.shape[1])))
            side[20:20 + im.shape[0]] = im
            if self.t0 is None:
                self.t0 = t
            while self.n <= round((t - self.t0) * self.fps):
                self.w.write(np.hstack([f, side]))
                self.n += 1

    def close(self):
        with self.lock:
            self.open = False
            self.w.release()


def mission(seed, method):
    sc = S.make(seed)
    boxes, n = np.array(sc.obstacles, float).reshape(-1, 5), S.N_ROBOTS
    sdf = TMP / f"sr_{method}_{seed}.sdf"
    sdf.write_text(world(sc))
    log = open(TMP / f"sr_{method}_{seed}.simlog", "w")
    proc = subprocess.Popen(["gz", "sim", "-s", "--headless-rendering", str(sdf)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    gui = rec = None
    try:
        sim = GzSim(NAMES, camera=True)
        if LIVE:
            gui = subprocess.Popen(["gz", "sim", "-g"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            time.sleep(8)
            aim_gui(sim, gen_world.demo_camera_pose(*sc.arena, "se"))
        sim.step(40)
        sim.wait_for(lambda: sim._image is not None, 30, "camera")
        sim.wait_for(lambda: all(r in sim._odoms for r in NAMES), 10, "odometry")
        first = vision.detect(sim.image())["robots"]
        assert len(first) == n, f"only {len(first)} robot tags seen at the start"
        b = B.Brain(method, seed * 100)
        loc = None
        if SLAM:
            import slam
            loc = slam.Localizer(sc.starts, seed)
            odo = np.array([sim.odom(r)[:3] for r in NAMES])
        if RECORD:
            rec = Recorder(sim, S.ROOT / "runs/search_rescue" / f"{method}_{seed}{'_slam' if SLAM else ''}{S.TAG}.avi")
        if LIVE:
            sim.play()
        cam = [first[i] for i in range(n)]
        last = np.array([c[:2] for c in cam])
        cause, found_t, hidden, err = [None] * n, [None] * len(sc.victims), 0, []
        t, clock0 = 0.0, sim.sim_time()
        floor, cover, wall0 = sim2d.reachable_floor(sc), [], time.time()
        for k in range(int(T_MAX / DT) + 1):
            now = sim.sim_time() - clock0 if LIVE else k * DT       # live: the world keeps moving while the team thinks
            dt, t = max(now - t, 0.02) if k and LIVE else DT, now
            if t > T_MAX:
                break
            gt = np.array([sim.pose(r)[:3] for r in NAMES])
            for i in range(n):
                if cause[i] is None:
                    gap = {"wall": min(S.W / 2 - abs(gt[i, 0]), S.H / 2 - abs(gt[i, 1])) - R_ROBOT,
                           "obstacle": float(S.box_dist(gt[i, 0], gt[i, 1], boxes).min(-1, initial=9.0)) - R_ROBOT,
                           "robot": min(math.dist(gt[i, :2], gt[j, :2]) for j in range(n) if j != i) - 2 * R_ROBOT}
                    c = min(gap, key=gap.get)
                    if gap[c] < CONTACT:
                        cause[i] = c
            active = np.array([c is None for c in cause])
            left = [f for f in range(len(found_t)) if found_t[f] is None]
            for f in S.found_now(gt[active, :2], [sc.victims[f] for f in left], sc.obstacles):
                found_t[left[f]] = round(t, 1)
            if k % 50 == 0:
                cover.append(round(float((b.map.searched & floor).sum() / floor.sum()), 4))
            over = all(f is not None for f in found_t) or not active.any()
            scans, od = [np.array(sim.scan(r)) for r in NAMES], np.array([sim.odom(r)[3:5] for r in NAMES])
            if loc is None:
                seen = vision.detect(sim.image())["robots"]
                fresh = [i in seen for i in range(n)]
                hidden += n - sum(fresh)
                cam = [seen.get(i, cam[i]) for i in range(n)]
                xy = np.array([c[:2] for c in cam])
                vel, last = (xy - last) / dt, xy
            else:   # wheel odometry: how far each robot thinks it moved since the last step
                o = np.array([sim.odom(r)[:3] for r in NAMES])
                d, dyaw = o[:, :2] - odo[:, :2], (o[:, 2] - odo[:, 2] + math.pi) % (2 * math.pi) - math.pi
                mid, odo = odo[:, 2] + dyaw / 2, o
                moved = d[:, 0] * np.cos(mid) + d[:, 1] * np.sin(mid)
                cam, fresh = [tuple(p) for p in loc.step(k, moved / DT, dyaw / DT, scans, b.map, active)], None
                yaw = np.array([c[2] for c in cam])
                vel = np.stack([od[:, 0] * np.cos(yaw), od[:, 0] * np.sin(yaw)], -1)
            err.append([math.dist(c[:2], g[:2]) for c, g, a in zip(cam, gt, active) if a])
            if not over:
                cmd = b.step(t, cam, scans, vel, od, active, fresh)
            if (LIVE or RECORD) and (k % 2 == 0 or over):
                im = viz.draw(b, cam, active, sc.victims, found_t, t, method.upper(), show_hidden=False)
                if rec:
                    rec.map = im
                if LIVE:
                    cv2.imshow("Team map", im)
                    cv2.waitKey(1)
            if over:
                break
            for i, r in enumerate(NAMES):
                sim.cmd_vel(r, *((CV[cmd[i]], CW[cmd[i]]) if cmd[i] >= 0 and active[i] else (0.0, 0.0)))
            sim.step(20)
        for r in NAMES:
            sim.cmd_vel(r, 0, 0)
        if rec:
            sim.step(20 * 20)
            time.sleep(0.5)
            rec.close()
        if LIVE:
            time.sleep(4)
        done, e = all(f is not None for f in found_t), np.concatenate([np.array(x) for x in err if x])
        return {"seed": seed, "method": method, "time": max(found_t) if done else T_MAX, "all_found": done, "found_t": found_t, "cause": cause,
                "cover_5s": cover, "decisions": b.stats["decisions"], "stuck": b.stats["stuck"], "end_t": round(t, 1),
                "hidden_tag_share": round(hidden / (n * (k + 1)), 4), "pose_err_mean_cm": round(100 * float(e.mean()), 2),
                "pose_err_max_cm": round(100 * float(e.max()), 2), "wall_s": round(time.time() - wall0, 1)}
    finally:
        if gui is not None:
            try:
                os.killpg(gui.pid, 15)   # the launcher and the window it opened
            except ProcessLookupError:
                pass
        try:
            os.killpg(proc.pid, 9)      # only this run's simulator
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    for seed in range(int(sys.argv[2]), int(sys.argv[3])):
        for method in sys.argv[1].split(","):
            f = OUT / method / f"{seed}.json"
            if f.exists() and not (LIVE or RECORD):
                continue
            for attempt in (1, 2, 3):
                try:
                    r = mission(seed, method)
                    break
                except (TimeoutError, RuntimeError, KeyError, AssertionError) as e:   # the simulator failed to start or stopped answering
                    print(f"{method} {seed}: attempt {attempt} failed ({e!r})", flush=True)
                    r = {"seed": seed, "method": method, "error": repr(e)}
            if not (LIVE or RECORD) or not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({**r, "attempt": attempt}))
            print({k: v for k, v in r.items() if k != "cover_5s"}, flush=True)
    sys.stdout.flush()
    os._exit(0)   # gz-transport threads can crash during interpreter teardown (swarm_navigation/rl/eval_gazebo.py)
