# Search and rescue as ROS 2 nodes

The same map, planners, controller and SLAM as the rest of `search_rescue/` (the nodes import that code, they do not copy it), split into
ROS 2 Jazzy nodes that talk over topics and run in real time with Gazebo. Results: `../RESULTS.md`, section "ROS 2 version".

## Run (Ubuntu 24.04 with ROS 2 Jazzy, from `arena_mapping/`)
```
bash search_rescue/ros2/run.sh hba 6000 6001                          # one mission, no windows
bash search_rescue/ros2/run.sh hba 6000 6001 rviz:=true gui:=true     # watch: map in RViz, robots in Gazebo
bash search_rescue/ros2/run.sh hba 6000 6001 pose:=slam rviz:=true    # no overhead camera
```
Methods: `hba`, `rsa`, `ssa`, `greedy`, `nearest`, `nearest_coord`, `random`. The script builds the package with colcon in
`~/.cache/arena_mapping_ros2` (outside the repository) and uses the project's `.venv`, or the system Python if there is none (`SR_PY` for another one). `SR_VERBOSE=1` shows
all output, `PART=1` lets a second run live beside the first. While a mission runs, `ROS_DOMAIN_ID=40 ros2 topic list` in another terminal
(after `source /opt/ros/jazzy/setup.bash; export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`) shows the topics.

## Nodes
| Node | Reads | Publishes | On a real robot team |
|---|---|---|---|
| `coordinator` | all `/rN/scan`, TF, `/rN/enabled` | `/map`, `/searched`, `/rN/path`, `/robots` | same, on one computer |
| `driver` (one per robot) | own `/rN/scan`, `/rN/path`, `/map`, all `/rN/odom`, TF | `/rN/cmd_vel`, 10 per second | same, on each robot |
| `tag_localizer` (`pose:=camera`) | `/overhead/image`, TF | TF `map` -> `rN/odom` | same, with a calibrated camera |
| `slam_localizer` (`pose:=slam`) | `/rN/scan`, `/map`, TF | TF `map` -> `rN/odom` | same; needs the start poses |
| `sim_odometry` | `/rN/odom_sim` | `/rN/odom`, TF `rN/odom` -> `rN/base_link` | replaced by the robot's base driver |
| `referee` | true positions, straight from Gazebo | `/rN/enabled`, `/victims_found` | replaced by an operator's start/stop |
| `ros_gz_bridge` | | simulator topics <-> ROS 2 (`config/bridge.yaml`) | not needed |

- **Driving does not wait for planning.** The coordinator needs about 0.1 s per plan; the drivers keep following the last path meanwhile.
- **Positions are not delayed by the camera.** A localizer publishes a correction for the moment the picture or scan was taken; wheel odometry
  carries it forward to now.
- **Nobody is told where victims are.** The referee scores from true positions, which are not on any ROS topic.
- **Stopping.** A driver stops its robot when it is not enabled, has no path, gets no scan for 0.5 s, hears nothing from the coordinator for 3 s, or
  has had no position correction for 10 s (long, because a robot can be hidden from the camera).

## Towards real robots (not tried)
`team.launch.py` starts only the robots' software: `ros2 launch qaro_search_rescue team.launch.py method:=hba pose:=slam starts:=x1,y1,yaw1,...`.
Each robot must provide `/rN/scan` (360 beams over the full circle, starting at the back, `inf` = nothing within range), `/rN/odom` and TF
`rN/odom` -> `rN/base_link`, and accept `/rN/cmd_vel` (`Twist`). Nothing moves until `/rN/enabled` is true:
`ros2 topic pub -1 -w 2 --qos-durability transient_local /r1/enabled std_msgs/msg/Bool "{data: true}"`, and `{data: false}` stops it.
Still missing: a check of the real lidar's beam layout and position, wheel calibration, the arena size (8 x 6 m is built in), a victim sensor, and an emergency stop that does
not depend on Wi-Fi.
