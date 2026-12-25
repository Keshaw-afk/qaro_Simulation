"""The team's planner: merges all lidar scans into one map and decides who searches where (search_rescue/brain.py, method = hba, ssa, rsa,
greedy, nearest, nearest_coord or random). Publishes /map, /searched and one /rN/path per robot; the drivers follow them, so robots keep
moving while a plan is being computed. Works only for robots whose /rN/enabled is true."""
import time

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray

from . import common as C
from .common import B, S

MAX_FIX_AGE = 0.5     # do not map with a robot whose position was last corrected longer ago than this (seconds): turning makes odometry drift


class Coordinator(Node):
    def __init__(self):
        super().__init__("coordinator")
        self.b = B.Brain(self.declare_parameter("method", "hba").value, self.declare_parameter("seed", 0).value * 100)
        self.poses, self.pending, self.count = C.Poses(self), [], [0] * C.N
        self.enabled, self.t0, self.sent = np.zeros(C.N, bool), None, 0.0
        self.pub_map, self.pub_searched = (self.create_publisher(OccupancyGrid, t, C.LATCHED) for t in ("/map", "/searched"))
        self.pub_path = [self.create_publisher(Path, f"/{r}/path", C.LATCHED) for r in C.NAMES]
        self.pub_bodies = self.create_publisher(MarkerArray, "/robots", C.LATCHED)
        for i, r in enumerate(C.NAMES):
            self.create_subscription(LaserScan, f"/{r}/scan", lambda m, i=i: self.on_scan(i, m), C.SENSOR)
            self.create_subscription(Bool, f"/{r}/enabled", lambda m, i=i: self.enabled.__setitem__(i, m.data), C.LATCHED)
        self.create_timer(0.1, self.tick)
        self.create_timer(0.2, self.publish_map)
        self.create_timer(1.0, self.show_robots)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_scan(self, i, m):
        self.count[i] += 1
        if self.enabled[i] and self.count[i] % B.MAP_EVERY == 0:
            self.pending.append((i, m))

    def tick(self):
        now = self.now()
        keep = []
        for i, m in self.pending:
            p = self.poses.get(i, m.header.stamp)
            if p is None:
                if now - C.seconds(m.header.stamp) < 1.0:
                    keep.append((i, m))
            elif abs(C.seconds(m.header.stamp) - p[2]) < MAX_FIX_AGE:
                others = [q[0][:2] for q in (self.poses.get(j, m.header.stamp) or self.poses.get(j) for j in range(C.N) if j != i) if q]
                self.b.map.update(p[0], m.ranges, others)
        self.pending = keep
        where = [self.poses.get(i) for i in range(C.N)]
        if not self.enabled.any() or any(p is None for p in where):
            return
        if self.t0 is None:
            self.t0 = now
        if not self.b.map.free.any():                       # the first scans have not been merged yet
            return
        w0 = time.perf_counter()
        planned = self.b.decide(now - self.t0, [p[0] for p in where], self.enabled.copy())
        if planned:
            self.get_logger().info(f"t={now - self.t0:5.1f} s  plan {self.b.stats['decisions']} in {1000 * (time.perf_counter() - w0):.0f} ms")
            self.publish_map()
        if planned or now - self.sent > 0.5:                # repeated so that drivers can tell the planner is alive
            self.publish_paths()
            self.sent = now

    def publish_paths(self):
        stamp = self.get_clock().now().to_msg()
        for i in range(C.N):
            m = Path()
            m.header.frame_id, m.header.stamp = "map", stamp
            for x, y in (self.b.paths[i] if self.b.paths[i] is not None and self.b.targets[i] is not None else ()):
                p = PoseStamped(header=m.header)
                p.pose.position.x, p.pose.position.y, p.pose.orientation.w = float(x), float(y), 1.0
                m.poses.append(p)
            self.pub_path[i].publish(m)

    def publish_map(self):
        g = np.full((B.NY, B.NX), -1, np.int8)
        g[self.b.map.free], g[self.b.map.occ] = 0, 100
        for pub, data in ((self.pub_map, g), (self.pub_searched, np.where(self.b.map.searched, 100, -1).astype(np.int8))):
            m = OccupancyGrid()
            m.header.frame_id, m.header.stamp = "map", self.get_clock().now().to_msg()
            m.info.resolution, m.info.width, m.info.height = B.RES, B.NX, B.NY
            m.info.origin.position.x, m.info.origin.position.y, m.info.origin.orientation.w = -S.W / 2, -S.H / 2, 1.0
            m.data = data.ravel().tolist()
            pub.publish(m)

    def show_robots(self):
        out = MarkerArray()
        for i, r in enumerate(C.NAMES):
            m = Marker(id=i, type=Marker.CYLINDER, frame_locked=True)
            m.header.frame_id, m.pose.position.z, m.pose.orientation.w = f"{r}/base_link", 0.08, 1.0
            m.scale.x, m.scale.y, m.scale.z = 0.19, 0.19, 0.13
            m.color.r, m.color.g, m.color.b, m.color.a = *C.COLORS[i], 1.0
            out.markers.append(m)
        self.pub_bodies.publish(out)


def main():
    C.spin(Coordinator)
