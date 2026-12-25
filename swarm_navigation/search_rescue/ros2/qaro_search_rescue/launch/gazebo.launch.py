"""One search-and-rescue mission in Gazebo, in real time:  ros2 launch qaro_search_rescue gazebo.launch.py method:=hba seed:=6000
Options: pose:=camera|slam  rviz:=true (map window)  gui:=true (Gazebo window)  out:=FILE.json  noise:=0 (perfect wheel odometry)"""
import json
import os
import subprocess
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

PKG = "qaro_search_rescue"
WORLD = ("import sys, json; sys.path.insert(0, 'search_rescue'); import scenario as S, gazebo_run as G; sc = S.make(int(sys.argv[1])); "
         "open(sys.argv[2], 'w').write(G.world(sc, True, sys.argv[3] == 'true')); print(json.dumps([v for p in sc.starts for v in p]), flush=True); "
         "import os; os._exit(0)")


def setup(ctx):
    a = ctx.launch_configurations
    share, py = get_package_share_directory(PKG), os.environ.get("SR_PY", os.path.expanduser("~/.venvs/qaro/bin/python"))
    sdf, windows = os.path.join(tempfile.mkdtemp(prefix="qaro_"), "world.sdf"), a["gui"] == "true" or a["rviz"] == "true"
    starts = json.loads(subprocess.run([py, "-c", WORLD, a["seed"], sdf, a["gui"]], cwd=os.environ["QARO_DIR"], check=True, capture_output=True, text=True).stdout.splitlines()[-1])
    sim = {"use_sim_time": True}
    own = lambda exe, **p: Node(package=PKG, executable=exe, name=exe, prefix=py, output="screen", parameters=[{**sim, "seed": int(a["seed"]), **p}])
    referee = own("referee", out=a["out"], method=a["method"], poses=a["pose"], linger=8.0 if windows else 1.0)
    # `exec` + ruby's own child handling: gz sim -s runs in this one process, so launch can stop it
    out = [ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", sdf], output="log", sigterm_timeout="3", sigkill_timeout="3"),
           Node(package="ros_gz_bridge", executable="parameter_bridge", name="gz_bridge", output="log",
                parameters=[{"config_file": os.path.join(share, "config", "bridge.yaml"), **sim}]),
           own("sim_odometry", noise=float(a["noise"])), referee,
           IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(share, "launch", "team.launch.py")),
                                    launch_arguments={"method": a["method"], "seed": a["seed"], "pose": a["pose"], "use_sim_time": "true",
                                                      "starts": ",".join(map(str, starts))}.items()),
           RegisterEventHandler(OnProcessExit(target_action=referee, on_exit=[EmitEvent(event=Shutdown(reason="mission over"))]))]
    if a["gui"] == "true":
        out.append(ExecuteProcess(cmd=["gz", "sim", "-g"], output="log", sigterm_timeout="3", sigkill_timeout="3"))
    if a["rviz"] == "true":
        out.append(Node(package="rviz2", executable="rviz2", name="rviz2", output="log", parameters=[sim],
                        arguments=["-d", os.path.join(share, "config", "team.rviz")]))
    return out


def generate_launch_description():
    args = {"method": "hba", "seed": "6000", "pose": "camera", "rviz": "false", "gui": "false", "out": "", "noise": "1.0"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()] + [OpaqueFunction(function=setup)])
