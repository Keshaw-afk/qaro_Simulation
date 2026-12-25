"""Simulation only: starts the mission, judges it from the true positions, and writes the result. It reads the true positions straight from
Gazebo (they are not on any ROS topic), and the team never gets anything from it except /rN/enabled: true = go, false = this robot hit
something or the mission is over. Found victims are published as markers for RViz."""
import json
import math
import os
import pathlib
import threading
import time

import numpy as np
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray

from . import common as C
from .common import S
import gzsim  # noqa: F401  (network settings for gz-transport)
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GzNode

T_MAX, R_ROBOT, CONTACT = 240.0, 0.095, 0.01     # as in search_rescue/gazebo_run.py


class Referee(Node):
    def __init__(self):
        super().__init__("referee")
        self.seed, self.out = self.declare_parameter("seed", 0).value, self.declare_parameter("out", "").value
        self.info = {k: self.declare_parameter(k, "").value for k in ("method", "poses")}
        self.sc = S.make(self.seed)
        self.boxes = np.array(self.sc.obstacles, float).reshape(-1, 5)
        self.poses, self.truth, self.lock = C.Poses(self), [], threading.Lock()
        self.gz = GzNode()
        assert self.gz.subscribe(Pose_V, "/world/arena/pose/info", self.on_truth)
        self.cause, self.found = [None] * C.N, [None] * S.N_VICTIMS
        self.t0, self.err, self.yaw_err, self.fix_age, self.cmds, self.done = None, [], [], [], [0] * C.N, False
        self.pub = [self.create_publisher(Bool, f"/{r}/enabled", C.LATCHED) for r in C.NAMES]
        self.pub_v = self.create_publisher(MarkerArray, "/victims_found", C.LATCHED)
        for i, r in enumerate(C.NAMES):
            self.create_subscription(Twist, f"/{r}/cmd_vel", lambda m, i=i: self.cmds.__setitem__(i, self.cmds[i] + 1), 10)
        self.created = time.time()
        self.create_timer(0.1, self.tick)

    def on_truth(self, m):
        p = {}
        for q in m.pose:                            # models, links and sensors share one stream: keep the first entry per name
            if q.name in C.NAMES and q.name not in p:
                p[q.name] = (q.position.x, q.position.y, C.yaw_of(q.orientation))
        if len(p) == C.N:
            with self.lock:
                self.truth = self.truth[-99:] + [(m.header.stamp.sec + m.header.stamp.nsec * 1e-9, np.array([p[r] for r in C.NAMES]))]

    def true_at(self, i, t):
        with self.lock:
            ts, p = [a for a, _ in self.truth], np.array([b[i] for _, b in self.truth])
        return np.interp(t, ts, p[:, 0]), np.interp(t, ts, p[:, 1]), np.interp(t, ts, np.unwrap(p[:, 2]))

    def enable(self, i, on):
        self.pub[i].publish(Bool(data=on))

    def tick(self):
        if self.done or not self.truth:
            return
        now, where = self.get_clock().now().nanoseconds * 1e-9, [self.poses.get(i) for i in range(C.N)]
        if self.t0 is None:                         # wait until every robot has a position, a driver and the coordinator
            if any(p is None for p in where) or any(self.count_subscribers(f"/{r}/enabled") < 2 for r in C.NAMES):
                if time.time() - self.created > 90:
                    self.finish(0.0, error="the team did not get ready")
                return
            self.t0, self.wall0 = now, time.time()
            self.cmds = [0] * C.N
            for i in range(C.N):
                self.enable(i, True)
            self.get_logger().info("mission started")
        t = now - self.t0
        with self.lock:
            gt = self.truth[-1][1][:, :2]
        for i in range(C.N):
            if self.cause[i] is None:
                gap = {"wall": min(S.W / 2 - abs(gt[i, 0]), S.H / 2 - abs(gt[i, 1])) - R_ROBOT,
                       "obstacle": float(S.box_dist(gt[i, 0], gt[i, 1], self.boxes).min(-1, initial=9.0)) - R_ROBOT,
                       "robot": min(math.dist(gt[i], gt[j]) for j in range(C.N) if j != i) - 2 * R_ROBOT}
                c = min(gap, key=gap.get)
                if gap[c] < CONTACT:
                    self.cause[i] = c
                    self.enable(i, False)
                    self.get_logger().warning(f"{C.NAMES[i]} hit: {c}")
        active = [i for i in range(C.N) if self.cause[i] is None]
        left = [f for f in range(S.N_VICTIMS) if self.found[f] is None]
        for f in S.found_now(gt[active], [self.sc.victims[f] for f in left], self.sc.obstacles):
            self.found[left[f]] = round(t, 1)
            self.get_logger().info(f"t={t:5.1f} s  victim {sum(x is not None for x in self.found)} of {S.N_VICTIMS} found")
            self.show()
        for i in active:
            (x, y, yaw), stamp, fix = where[i]
            true = self.true_at(i, stamp)
            self.err.append(math.dist((x, y), true[:2]))
            self.yaw_err.append(abs(C.wrap(yaw - true[2])))
            self.fix_age.append(now - fix)
        if all(f is not None for f in self.found) or not active or t > T_MAX:
            self.finish(t)

    def show(self):
        out = MarkerArray()
        for k, f in enumerate(self.found):
            if f is not None:
                m = Marker(id=k, type=Marker.CYLINDER)
                m.header.frame_id = "map"
                m.pose.position.x, m.pose.position.y, m.pose.position.z, m.pose.orientation.w = *self.sc.victims[k], 0.02, 1.0
                m.scale.x, m.scale.y, m.scale.z = 0.25, 0.25, 0.04
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.8, 0.2, 1.0
                out.markers.append(m)
        self.pub_v.publish(out)

    def finish(self, t, error=None):
        self.done = True
        for i in range(C.N):
            self.enable(i, False)
        r = {"seed": self.seed, **self.info}
        if error:
            r["error"] = error
        else:
            ok = all(f is not None for f in self.found)
            r.update(time=max(self.found) if ok else T_MAX, all_found=ok, found_t=self.found, cause=self.cause, end_t=round(t, 1),
                     pose_err_mean_cm=round(100 * float(np.mean(self.err)), 2), pose_err_max_cm=round(100 * float(np.max(self.err)), 2),
                     yaw_err_mean_deg=round(math.degrees(np.mean(self.yaw_err)), 2), yaw_err_max_deg=round(math.degrees(np.max(self.yaw_err)), 1),
                     fix_age_mean_s=round(float(np.mean(self.fix_age)), 3), fix_age_max_s=round(float(np.max(self.fix_age)), 2),
                     cmd_hz=[round(c / max(t, 0.1), 1) for c in self.cmds], real_time_factor=round(t / max(time.time() - self.wall0, 0.1), 3))
        self.get_logger().info("RESULT " + json.dumps(r))
        if self.out:
            f = pathlib.Path(self.out)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(r))
        linger = self.declare_parameter("linger", 1.0).value      # time to look at the result, and for the stop commands to arrive
        threading.Timer(linger, lambda: os._exit(0)).start()      # gz-transport can crash during a normal interpreter exit


def main():
    C.spin(Referee)
