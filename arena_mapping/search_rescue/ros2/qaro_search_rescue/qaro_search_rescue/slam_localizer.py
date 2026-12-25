"""Robot positions without a camera: each lidar scan is matched to the team's shared /map (search_rescue/slam.py) to correct wheel
odometry. Publishes TF map -> rN/odom. Needs only the poses at the entrance (parameter `starts`: x, y, yaw for each robot)."""
from types import SimpleNamespace

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

from . import common as C
import slam


class SlamLocalizer(Node):
    def __init__(self):
        super().__init__("slam_localizer")
        starts = np.array(self.declare_parameter("starts", [0.0] * (3 * C.N)).value).reshape(C.N, 3)
        self.fix = [tuple(p) for p in starts]                # map -> odom; odometry starts at zero, so at first this is the start pose
        self.loc = slam.Localizer(starts, 0)                 # used for its matcher only
        self.poses, self.tf, self.pending = C.Poses(self), TransformBroadcaster(self), []
        self.create_subscription(OccupancyGrid, "/map", self.on_map, C.LATCHED)
        for i, r in enumerate(C.NAMES):
            self.create_subscription(LaserScan, f"/{r}/scan", lambda m, i=i: self.pending.append((i, m)), C.SENSOR)
        self.create_timer(0.02, self.resolve)

    def on_map(self, m):
        occupied = np.array(m.data, np.int8).reshape(m.info.height, m.info.width) == 100
        self.loc.field = self.loc._field(SimpleNamespace(lo=occupied.astype(float)))

    def resolve(self):
        keep, now = [], self.get_clock().now().nanoseconds * 1e-9
        for i, m in self.pending:
            o = self.poses.odom(i, m.header.stamp)
            if o is None:
                if now - C.seconds(m.header.stamp) < 1.0:
                    keep.append((i, m))
                continue
            if self.loc.field is not None:
                others = [p[0] for p in (self.poses.get(j) for j in range(C.N) if j != i) if p]
                pose = self.loc._match(np.array(C.compose(self.fix[i], o[0])), m.ranges, others)
                self.fix[i] = C.compose(pose, C.inverse(o[0]))
            self.tf.sendTransform(C.transform("map", f"{C.NAMES[i]}/odom", m.header.stamp, self.fix[i]))
        self.pending = keep


def main():
    C.spin(SlamLocalizer)
