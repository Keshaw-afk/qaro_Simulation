"""Simulation only: stands in for the robots' wheel encoders. Gazebo's odometry is nearly perfect, so errors are added (the sizes of
search_rescue/slam.py: a fixed scale error per robot plus random noise). Publishes /rN/odom and TF rN/odom -> rN/base_link.
On real robots the base driver publishes both."""
import math

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from . import common as C
import slam

PER_STEP = 5   # slam.py's noise is per 0.1 s; odometry comes 5 times as often, so sqrt(5) times larger per message


class SimOdometry(Node):
    def __init__(self):
        super().__init__("sim_odometry")
        rng = np.random.default_rng([self.declare_parameter("seed", 0).value, 31])
        k = self.declare_parameter("noise", 1.0).value
        self.rng, self.k = rng, k * math.sqrt(PER_STEP)
        self.sv, self.sw = 1 + k * rng.normal(0, slam.SCALE_V, C.N), 1 + k * rng.normal(0, slam.SCALE_W, C.N)
        self.last, self.pose = [None] * C.N, [(0.0, 0.0, 0.0)] * C.N
        self.tf = TransformBroadcaster(self)
        self.pub = [self.create_publisher(Odometry, f"/{r}/odom", C.SENSOR) for r in C.NAMES]
        for i, r in enumerate(C.NAMES):
            self.create_subscription(Odometry, f"/{r}/odom_sim", lambda m, i=i: self.on_odom(i, m), 50)

    def on_odom(self, i, m):
        p = m.pose.pose
        now = (p.position.x, p.position.y, C.yaw_of(p.orientation))
        if self.last[i] is not None:
            dx, dy, dyaw = C.compose(C.inverse(self.last[i]), now)
            ev = self.sv[i] * (1 + self.k * self.rng.normal(0, slam.NOISE_V))
            ew = self.sw[i] * (1 + self.k * self.rng.normal(0, slam.NOISE_W))
            self.pose[i] = C.compose(self.pose[i], (dx * ev, dy * ev, dyaw * ew))
        self.last[i] = now
        t = C.transform(f"{C.NAMES[i]}/odom", f"{C.NAMES[i]}/base_link", m.header.stamp, self.pose[i])
        self.tf.sendTransform(t)
        o = Odometry(header=t.header, child_frame_id=t.child_frame_id)
        o.pose.pose.position.x, o.pose.pose.position.y = self.pose[i][:2]
        o.pose.pose.orientation = t.transform.rotation
        o.twist.twist.linear.x, o.twist.twist.angular.z = m.twist.twist.linear.x * self.sv[i], m.twist.twist.angular.z * self.sw[i]
        self.pub[i].publish(o)


def main():
    C.spin(SimOdometry)
