# arena_mapping

Four TortoiseBot-style robots enter an unknown 8 x 6 m arena, build one shared lidar map and look for six hidden victims, in a fast 2D simulator, in
Gazebo Harmonic and as ROS 2 Jazzy nodes. The Reptile Search (RSA), Honey Badger (HBA) and Squirrel Search (SSA) algorithms decide who searches where,
compared with simple rules and random search. Positions come from an overhead camera or from SLAM.

![A Gazebo mission and the team's map](search_rescue/figures/gazebo_mission.jpg)

## Results in short
Every scored mission found all six victims, so only speed differs. Mean time to find all six, team starting in one corner:

| Method | 2D, 100 arenas | Gazebo, 10 arenas |
|---|---|---|
| Greedy rule | **39.1 s** | 47.2 s |
| HBA | 41.9 s | **37.1 s** |
| SSA | 44.4 s | 44.5 s |
| RSA | 53.3 s | 48.3 s |
| Random search | 51.5 s | 57.5 s |

Starting every robot at a random place instead is easier (6-9 s faster in 2D for every method); the 2D order of the methods in this table stays the same except that RSA and random search tie.

HBA is the best of the three algorithms, but is not shown to beat the greedy rule overall. All methods, intervals, random starts, SLAM, ROS 2 and limits:
[`search_rescue/RESULTS.md`](search_rescue/RESULTS.md). Nothing has been tested on real robots, and there is no victim sensor.

## Set up
| To run | You need |
|---|---|
| Tests, 2D missions | Python 3.12 with `requirements.txt` (any operating system) |
| Gazebo, ROS 2 | Ubuntu 24.04 (also in WSL2) with ROS 2 Jazzy and Gazebo Harmonic; install steps in `../swarm_navigation/docs/SETUP.md` |

```
python3 -m venv --system-site-packages .venv      # --system-site-packages lets it see ROS and Gazebo
.venv/bin/pip install -r requirements.txt
```
On Ubuntu with ROS 2 the system Python already has everything (`python3-numpy python3-scipy python3-yaml python3-opencv`); without a `.venv` the scripts use it.
`SR_PY=/path/to/python` selects another one.

## Run (from this folder)
```
make test                                                      # fast tests, no simulator
.venv/bin/python search_rescue/sim2d.py hba 6000               # one 2D mission
bash search_rescue/gz.sh hba 6000 6001                         # one Gazebo mission (SR_LIVE=1 in front: watch it)
bash search_rescue/ros2/run.sh hba 6000 6001 rviz:=true        # ROS 2 version with the live map (pose:=slam: no camera)
```
`SR_START=random` in front of any of them starts every robot at its own random place.

## Where things are
| Path | What |
|---|---|
| `search_rescue/brain.py` | Shared map, planning, driving; used by all three versions |
| `search_rescue/planners.py` | RSA, HBA, SSA, greedy, nearest, random: who searches where |
| `search_rescue/scenario.py`, `sim2d.py`, `run2d.py` | Arenas and victims, the 2D simulator, batches |
| `search_rescue/gazebo_run.py`, `gz.sh`, `gz_batch.sh` | Gazebo missions |
| `search_rescue/slam.py` | Positions from odometry and lidar matching |
| `search_rescue/ros2/` | ROS 2 nodes, launch files, RViz view; own `README.md` |
| `search_rescue/PROTOCOL.md`, `RESULTS.md`, `results/`, `figures/` | Test plan, write-up, raw results, graphs |
| `borrowed/`, `config/` | Code and robot settings copied from `swarm_navigation`; list in `borrowed/README.md` |
| `tests/` | Fast tests |
