"""Robot positions from the overhead camera's AprilTags: /overhead/image -> TF map -> rN/odom.
While a robot is hidden from the camera its last correction stays valid and wheel odometry carries it on."""
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster

from . import common as C
import vision


class TagLocalizer(Node):
    def __init__(self):
        super().__init__("tag_localizer")
        self.poses, self.tf, self.pending = C.Poses(self), TransformBroadcaster(self), []
        self.create_subscription(Image, "/overhead/image", self.on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_timer(0.02, self.resolve)

    def on_image(self, m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        self.pending += [(m.header.stamp, i, p) for i, p in vision.detect(img)["robots"].items()]

    def resolve(self):
        """Compare each sighting with odometry at the moment the picture was taken (which may arrive a little later)."""
        keep, now = [], self.get_clock().now().nanoseconds * 1e-9
        for stamp, i, seen in self.pending:
            o = self.poses.odom(i, stamp)
            if o is not None:
                self.tf.sendTransform(C.transform("map", f"{C.NAMES[i]}/odom", stamp, C.compose(seen, C.inverse(o[0]))))
            elif now - C.seconds(stamp) < 1.0:
                keep.append((stamp, i, seen))
        self.pending = keep


def main():
    C.spin(TagLocalizer)
