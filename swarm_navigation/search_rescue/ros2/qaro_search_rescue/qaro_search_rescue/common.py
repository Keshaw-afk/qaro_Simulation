"""Shared by all nodes: access to the search-and-rescue code, 2D poses, and robot positions from TF.

TF tree: map -> rN/odom (from a localizer) -> rN/base_link (wheel odometry). A position is the newest localizer correction combined
with odometry at the time asked for, so slow camera or matching work does not make positions old."""
import math
import os
import pathlib
import signal
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
REPO = pathlib.Path(os.environ.get("QARO_DIR", "."))              # the swarm_navigation folder
if not (REPO / "search_rescue/brain.py").exists():
    raise RuntimeError(f"set QARO_DIR to the swarm_navigation folder (now {REPO.resolve()})")
sys.path.insert(0, str(REPO / "search_rescue"))
import scenario as S  # noqa: E402  (first: selects the big arena)
import brain as B  # noqa: E402

import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data as SENSOR  # noqa: E402,F401
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from rclpy.time import Time  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402

N = S.N_ROBOTS
NAMES = [f"r{i + 1}" for i in range(N)]
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
COLORS = [(0.85, 0.05, 0.05), (1.0, 0.5, 0.0), (0.05, 0.2, 0.9), (0.95, 0.85, 0.05)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a, b):
    """Pose b, given in frame a, in a's parent frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return -c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def transform(parent, child, stamp, pose):
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    t.transform.translation.x, t.transform.translation.y = float(pose[0]), float(pose[1])
    t.transform.rotation.z, t.transform.rotation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
    return t


class Poses:
    def __init__(self, node):
        self.node, self.buf = node, Buffer()
        self.listener = TransformListener(self.buf, node)

    def _look(self, parent, child, stamp):
        try:
            t = self.buf.lookup_transform(parent, child, Time() if stamp is None else Time.from_msg(stamp))
        except TransformException:
            return None
        return (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)), seconds(t.header.stamp)

    def odom(self, i, stamp=None):
        """((x, y, yaw), time) of robot i in its own odometry frame; None if not known (yet) for that time."""
        return self._look(f"{NAMES[i]}/odom", f"{NAMES[i]}/base_link", stamp)

    def get(self, i, stamp=None):
        """((x, y, yaw) on the map, odometry time, time of the localizer correction used) or None."""
        c, o = self._look("map", f"{NAMES[i]}/odom", None), self.odom(i, stamp)
        return None if c is None or o is None else (compose(c[0], o[0]), o[1], c[1])


def spin(make):
    """Run one node until Ctrl-C or the launch file stops it. ROS's own signal handling is off: it closes the connection first, and a driver
    could then no longer tell its robot to stop."""
    ending = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: ending.append(True))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node, ex = make(), SingleThreadedExecutor()
    ex.add_node(node)
    while not ending:
        ex.spin_once(timeout_sec=0.2)
    if hasattr(node, "stop"):
        node.stop()
        time.sleep(0.2)                # let the stop command leave
    node.destroy_node()
    rclpy.try_shutdown()
