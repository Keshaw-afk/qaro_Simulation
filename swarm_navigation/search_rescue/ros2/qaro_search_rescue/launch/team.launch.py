"""The robots' software only: localizer, coordinator and one driver per robot. gazebo.launch.py includes it. With real robots, each must provide
/rN/scan, /rN/odom and TF rN/odom -> rN/base_link and listen to /rN/cmd_vel; nothing moves until /rN/enabled is true. Not tried on hardware."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

PKG = "qaro_search_rescue"


def nodes(ctx):
    a = ctx.launch_configurations
    py = os.environ.get("SR_PY", os.path.expanduser("~/.venvs/qaro/bin/python"))     # the project's Python environment
    sim = {"use_sim_time": a["use_sim_time"].lower() == "true"}

    def node(exe, name=None, **params):
        return Node(package=PKG, executable=exe, name=name or exe, prefix=py, output="screen", parameters=[{**sim, **params}])
    seed = int(a["seed"])
    if a["pose"] == "slam":
        loc = node("slam_localizer", starts=[float(v) for v in a["starts"].split(",")])
    else:
        loc = node("tag_localizer")
    lidar = [Node(package="tf2_ros", executable="static_transform_publisher", name=f"lidar_r{k}", output="log",
                  arguments=["--x", "-0.03275", "--z", "0.17", "--frame-id", f"r{k}/base_link", "--child-frame-id", f"r{k}/base_link/lidar"]) for k in range(1, 5)]
    return [loc, node("coordinator", method=a["method"], seed=seed), *(node("driver", f"driver_r{i + 1}", robot=i) for i in range(4)), *lidar]


def generate_launch_description():
    args = {"method": "hba", "seed": "0", "pose": "camera", "starts": ",".join(["0.0"] * 12), "use_sim_time": "false"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()] + [OpaqueFunction(function=nodes)])
