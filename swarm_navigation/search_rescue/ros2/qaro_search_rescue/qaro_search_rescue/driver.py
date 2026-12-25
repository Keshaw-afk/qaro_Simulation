"""Drives one robot (parameter `robot`: 0-3) along its /rN/path: tuned rule controller plus the robot-robot safety layer, from its own
lidar and everyone's positions. One command per scan (10 Hz). It stops when it is not enabled, has no path, or its data is old."""
import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from scipy import ndimage
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from . import common as C
from .common import B
from actions import CV, CW

SCAN_OLD, PATH_OLD, ODOM_OLD, FIX_OLD = 0.5, 3.0, 0.5, 10.0   # seconds; FIX_OLD is long because a robot can be hidden from the camera
FAR = (50.0, 50.0, 0.0)


class Driver(Node):
    def __init__(self):
        super().__init__("driver")
        self.i = i = self.declare_parameter("robot", 0).value
        self.b, self.poses = B.Brain("nearest"), C.Poses(self)      # only drive() of the brain is used here
        self.enabled, self.t_scan, self.t_path, self.moving = False, -1e9, -1e9, False
        self.twist = [(0.0, 0.0)] * C.N
        self.me = np.arange(C.N) == i
        r = f"/{C.NAMES[i]}"
        self.pub = self.create_publisher(Twist, r + "/cmd_vel", 1)
        self.create_subscription(Bool, r + "/enabled", self.on_enabled, C.LATCHED)
        self.create_subscription(Path, r + "/path", self.on_path, C.LATCHED)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, C.LATCHED)
        self.create_subscription(LaserScan, r + "/scan", self.on_scan, C.QoSProfile(depth=1, reliability=C.SENSOR.reliability))
        for j, q in enumerate(C.NAMES):
            self.create_subscription(Odometry, f"/{q}/odom", lambda m, j=j: self.on_odom(j, m), C.SENSOR)
        self.create_timer(0.1, self.watchdog)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_enabled(self, m):
        self.enabled = m.data
        if not m.data:
            self.stop()

    def on_odom(self, j, m):
        self.twist[j] = (m.twist.twist.linear.x, m.twist.twist.angular.z)

    def on_map(self, m):
        occ = np.array(m.data, np.int8).reshape(m.info.height, m.info.width) == 100
        self.b._clear = ndimage.distance_transform_edt(~np.pad(occ, 1, constant_values=True))[1:-1, 1:-1] * B.RES

    def on_path(self, m):
        self.t_path = self.now()
        self.b.paths[self.i] = np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses]) if m.poses else None
        self.b.targets[self.i] = tuple(self.b.paths[self.i][-1]) if m.poses else None

    def on_scan(self, m):
        now = self.t_scan = self.now()
        where = [self.poses.get(j) for j in range(C.N)]
        own = where[self.i]
        if (not self.enabled or own is None or now - own[1] > ODOM_OLD or now - own[2] > FIX_OLD or now - self.t_path > PATH_OLD
                or self.b.targets[self.i] is None or not hasattr(self.b, "_clear")):
            return self.stop()
        pose = [p[0] if p else FAR for p in where]
        vel = [(v * np.cos(p[2]), v * np.sin(p[2])) for (v, _), p in zip(self.twist, pose)]
        k = self.b.drive(pose, {self.i: np.array(m.ranges)}, vel, self.twist, self.me)[self.i]
        self.send(float(CV[k]), float(CW[k])) if k >= 0 else self.stop()

    def watchdog(self):
        if self.moving and self.now() - self.t_scan > SCAN_OLD:
            self.get_logger().warning("no lidar scans: stopping")
            self.stop()

    def send(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = v, w
        self.pub.publish(m)
        self.moving = v != 0 or w != 0

    def stop(self):
        try:
            self.send(0.0, 0.0)
        except Exception:      # already shutting down
            pass


def main():
    C.spin(Driver)
