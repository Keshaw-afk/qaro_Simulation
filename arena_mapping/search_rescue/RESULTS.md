# Search and rescue: results

Four robots enter an unknown 8 x 6 m arena together, build one shared lidar map and look for six hidden victims. The question
(`PROTOCOL.md`, committed before the test runs): does choosing who searches where with the Reptile Search (RSA), Honey Badger (HBA) or
Squirrel Search (SSA) algorithm find the victims sooner than simple rules?

**Answer.** All methods found all victims in all 1,500 2D and 70 Gazebo missions, so only speed differs. In 2D (100 arenas) a simple
greedy rule is fastest (39.1 s); HBA (41.9 s) and SSA (44.4 s) clearly beat random search and are level with the better nearest-spot
rule; RSA (53.3 s) is no better than random search. In Gazebo (10 arenas, one run each) HBA was fastest (37.1 s), ahead of greedy
(47.2 s). The two disagree on HBA against greedy; the 2D test is far larger, so HBA is not shown to be better than greedy overall.

![A Gazebo mission and the team's map](figures/gazebo_mission.jpg)
*Development arena 5001. Right: dark = unknown, grey = mapped, green = searched, crosses = chosen targets, green dots = found victims.*

## Time until all victims are found
Mean and 95% bootstrap interval over arenas, seconds. 2D: arenas 6000-6099; the four searchers ran three seeds each. Gazebo: arenas 6000-6009.

| Method | 2D | Robots that hit something | Gazebo | Robots that hit something |
|---|---|---|---|---|
| Nearest spot | 51.0 [47.3, 55.2] | 3 / 400 | 57.9 [41.6, 74.9] | 1 / 40 |
| Nearest, taking turns | 43.0 [40.3, 45.8] | 1 / 400 | 51.5 [41.3, 61.6] | 0 / 40 |
| Greedy on the team score | **39.1** [37.6, 40.7] | 3 / 400 | 47.2 [41.5, 54.7] | 1 / 40 |
| Random search | 51.5 [49.2, 53.7] | 12 / 1200 | 57.5 [44.8, 70.3] | 0 / 40 |
| RSA | 53.3 [51.2, 55.4] | 9 / 1200 | 48.3 [39.1, 57.3] | 1 / 40 |
| HBA | 41.9 [40.5, 43.3] | 10 / 1200 | **37.1** [32.2, 42.0] | 0 / 40 |
| SSA | 44.4 [42.9, 46.0] | 9 / 1200 | 44.5 [36.3, 53.3] | 1 / 40 |

![Mission time](figures/mission_time.png)

Paired differences, seconds (negative = the algorithm is faster); bold = interval excludes zero. Nine planned comparisons per column, no correction.

| | 2D | Gazebo |
|---|---|---|
| RSA - nearest, taking turns | **+10.2 [7.4, 13.1]** | -3.1 [-14.4, 8.7] |
| RSA - greedy | **+14.2 [12.2, 16.3]** | +1.1 [-14.0, 14.6] |
| RSA - random | +1.8 [-0.5, 4.2] | -9.2 [-22.2, 3.9] |
| HBA - nearest, taking turns | -1.1 [-3.7, 1.4] | **-14.4 [-27.2, -2.5]** |
| HBA - greedy | **+2.8 [1.3, 4.4]** | **-10.2 [-17.5, -3.3]** |
| HBA - random | **-9.6 [-11.4, -7.7]** | **-20.4 [-31.9, -8.8]** |
| SSA - nearest, taking turns | +1.4 [-1.3, 3.9] | -7.0 [-18.8, 3.6] |
| SSA - greedy | **+5.3 [3.8, 6.8]** | -2.8 [-10.5, 5.1] |
| SSA - random | **-7.1 [-8.9, -5.2]** | -13.0 [-26.6, 0.3] |

Other measures (floor searched after 20 s, mean time per victim, distance, decision time) are in `results/summary.json`.

## How good are the plans themselves?
All methods answered the same 137 saved decisions (arenas 5500-5509). Score relative to the best plan known: greedy 97%, HBA 92%, SSA 90%,
random 85%, RSA 83%, nearest taking turns 71%, nearest 63%.

![Decision quality](figures/decision_quality.png)

The team score barely rewards a second robot for searching the same floor. For scores of this kind, adding the best robot-spot pair one at
a time is known to work well, and greedy looks at every spot while the algorithms get 156 guesses at eight numbers. RSA's equations pull
toward zero, which helped when tuning the controller (some best settings were zero) and is no help for positions in an arena.
The nearest rules score low yet do well in missions, so the score is only a partial guide to mission time.

## Random starts
The corner start was questioned as convenient. With `SR_START=random` every robot starts at its own random place and heading (rules in `PROTOCOL.md`, written before
these runs); arenas, victims and settings are the same. All victims were found in all 1,500 2D and 40 Gazebo missions.

| Method | 2D, 100 arenas | Random minus corner | Hit something | Gazebo, 10 arenas | Random minus corner | Hit something |
|---|---|---|---|---|---|---|
| Nearest spot | 42.3 [36.9, 48.5] | **-8.7 [-14.9, -2.2]** | 1 / 400 | not run | | |
| Nearest, taking turns | 36.8 [33.2, 40.9] | **-6.2 [-10.3, -1.7]** | 0 / 400 | not run | | |
| Greedy on the team score | **31.3** [28.8, 34.1] | **-7.8 [-10.4, -4.8]** | 0 / 400 | 39.0 [31.9, 46.2] | -8.3 [-18.8, 2.4] | 0 / 40 |
| Random search | 43.7 [41.7, 45.8] | **-7.7 [-10.2, -5.2]** | 0 / 1200 | not run | | |
| RSA | 43.8 [41.8, 45.7] | **-9.5 [-11.9, -7.1]** | 1 / 1200 | 40.1 [29.2, 52.4] | -8.2 [-22.8, 5.1] | 0 / 40 |
| HBA | 34.3 [32.5, 36.0] | **-7.6 [-9.5, -5.8]** | 0 / 1200 | 38.7 [28.4, 48.9] | +1.6 [-8.3, 12.8] | 0 / 40 |
| SSA | 37.6 [35.6, 39.7] | **-6.8 [-9.1, -4.5]** | 0 / 1200 | 35.5 [27.3, 43.6] | -9.0 [-18.0, 1.0] | 0 / 40 |

- **The corner start is the harder one.** In 2D every method is 6-9 s faster from random places. The robots begin spread out, and victims are closer: on average 2.2 m from the
  nearest robot instead of 4.6 m (they had to be 2 m from the entrance, but only 1.2 m from a random start), so part of the gain is simply distance.
- **The 2D conclusions hold.** Greedy is fastest, HBA next (HBA - greedy +2.9 [0.1, 5.4]), HBA and SSA beat random search (-9.5 [-11.4, -7.5] and -6.1 [-8.8, -3.6]), RSA does not
  (+0.0 [-2.4, 2.4]).
- **Gazebo does not separate the four methods here** (every difference from greedy includes zero; 10 arenas, one run each). HBA's lead over greedy from the corner does not
  reappear (-0.3 [-11.2, 10.6]), one more reason not to call it better than greedy.

Numbers: `results/summary_random.json` (`report_random.py`).

## SLAM: no overhead camera (exploratory)
`slam.py`: wheel odometry corrected by matching each lidar scan to the shared map; only the entrance poses are given. Odometry errors are
added on purpose (a fixed scale error per robot, standard deviation 3% in distance and 5% in turning, plus random noise). SSA planner.

| Poses from | Missions | All found | Time | Mean position error | Error at the end | Worst | Robots that hit something |
|---|---|---|---|---|---|---|---|
| 2D: overhead camera | 20 | 20 | 43.1 s | 0.4 cm | 0.4 cm | 1.4 cm | 1 / 80 |
| 2D: odometry alone | 20 | 20 | 39.6 s | 15.6 cm | 32.5 cm | 212 cm | 2 / 80 |
| 2D: SLAM | 20 | 20 | 39.7 s | 4.7 cm | 7.4 cm | 19.6 cm | 0 / 80 |
| Gazebo: SLAM | 10 | 10 | 40.2 s | 4.1 cm | not recorded | 24.2 cm | 0 / 40 |

Missions succeed even with poor positions because driving uses the live lidar and victims are scored from true positions. A rescue team
sent to a reported victim would be off by the position error, which is what SLAM improves. There is no loop closure, and missions are
short (about 40 s), so drift over longer missions is untested.

## ROS 2 version
`ros2/` runs the same map, planners, controller and SLAM matching as ROS 2 Jazzy nodes: one coordinator, one driver per robot, a camera or SLAM localizer
(node list and use: `ros2/README.md`). The simulator does not wait for the software. HBA, arenas 6000-6009, one run each; the code was committed first.

| HBA, 10 arenas | All found | Time | Mean position error | Worst | Robots that hit something |
|---|---|---|---|---|---|
| Stepped, camera (table above) | 10 | 37.1 [32.2, 42.0] s | 0.4 cm | 23.1 cm | 0 / 40 |
| ROS 2, camera | 10 | 38.7 [32.0, 45.8] s | 0.5 cm | 6.0 cm | 0 / 40 |
| ROS 2, SLAM | 10 | 42.9 [36.8, 49.2] s | 5.0 cm | 19.0 cm | 0 / 40 |

ROS 2 minus stepped, camera: +1.6 s [-5.3, 8.9], no clear difference. SLAM minus camera, both ROS 2: +4.2 s [0.2, 8.3]. On arena 6000 the ROS 2 camera mission took
38 s. Drivers kept 10 commands per second in every mission: they follow the last path while a new plan is computed (about 0.1 s), and positions are carried
forward with wheel odometry instead of waiting for the camera.

![RViz during a ROS 2 mission](figures/ros2_rviz.png)
*Development arena 5003 in RViz: pale = mapped, pink = searched, black = obstacles, lines = planned paths, dots = lidar, green = found victims.*

- Checks: with the coordinator killed, all robots stopped after 3.0 s; with the localizer killed, after 11 s; a driver ended with Ctrl-C stops its robot at once, and the other
  three finished that mission. All seven methods completed at least one development mission. Four separate drivers give exactly the commands of the single program (fast test).
- "Real time" is approximate: with everything on one laptop the simulator ran at 0.81-0.95 of real time (about 0.7 with the RViz and Gazebo windows open), which gives
  the software slightly more time than real robots would.
- The laptop slept during two SLAM missions (6004, 6007). Simulator and nodes froze together and both finished normally; they are counted. Repeats took 53 s (was 37 s) and
  55 s (was 61 s). Runs in real time differ that much from one to the next, so single-arena times mean little.
- After the scored missions only the nodes' shutdown changed (so that the stop command is always sent). Wheel odometry errors were added in both ROS 2 rows, not in the stepped row.

## After the move to `arena_mapping/`
All results above except the random starts were produced while the code was in `swarm_navigation/`. Rerun from this folder:

- 2D: one arena per method (7 missions), identical to the committed results. Stepped Gazebo, HBA, arena 6000: 48.6 s, as before.
- ROS 2, HBA, arena 6000, all six found and no collisions every time. SLAM 53.0 s (scored: 49.1 s), SLAM with random starts 55.8 s.
- ROS 2 with the camera varies a lot on the same arena, so old and new code were compared. Same disk, mixed order, four runs each: new 44.9 s (39.8-53.7), old 45.7 s (37.9-57.7).
  Earlier runs, with the old code on a faster disk: new 60.5, 39.1, 47.6, 41.5 s, old 37.1, 38.3, 39.5 s. No sign that the move changed anything; the full tests were not repeated.

## Limits
- Gazebo is 10 arenas with one run per method: wide intervals, one unusual arena can move a mean by seconds.
- "Found" means within 1 m with a clear line of sight, scored from ground truth. The robots have no victim sensor.
- The robots know the arena's size and where they entered. Outside the SLAM section, the overhead camera gives them their positions.
- One arena size, one team size, six victims. The simulator waits for each decision, so decision time (about 0.06-0.1 s for the scored methods in 2D) costs nothing here.
- In live mode of `gazebo_run.py` (`SR_LIVE=1`) the world does not wait: one HBA mission on arena 6000 took 61 s live, against 49 s (scored) and 39 s (while
  recording a video) stepped. Camera processing and planning delay the commands there. The ROS 2 version above avoids this.
- Distance scale D = 3 m was the best compromise on development arenas; greedy alone did better with 6 m, so greedy may be understated.
- The overhead camera sometimes loses a robot behind an obstacle (up to 19% of robot-frames in one Gazebo mission); its last seen position is then used, up to 34 cm off.
- The method comparison drives Gazebo through its own messaging (`borrowed/gzsim.py`); only the ROS 2 section uses ROS 2 nodes. Nothing was tested on real robots.

Run notes: all 80 Gazebo missions started on the first attempt. An early version of the nearest rules was two to three times slower because it
kept visiting scraps of floor; it was strengthened on development arenas before the protocol was fixed. `slam.py`, `gazebo_run.py`'s SLAM option
and a live-mode clock fix came after the protocol commit; the map, planners, 2D simulator and scenarios did not change, and a stepped mission rerun
after the last fix (nearest, 6002) gave the identical result.

## Reproduce (from `arena_mapping/`)
```
make test                                                           # fast tests
.venv/bin/python search_rescue/run2d.py test 11                      # 2D comparison, about 30 min; resumable
.venv/bin/python search_rescue/decisions.py 8
.venv/bin/python search_rescue/slam.py slam 6000 20 4                # also: odom, camera
bash search_rescue/gz_batch.sh 4 nearest,nearest_coord,greedy,random,rsa,hba,ssa 6000 6010   # Gazebo, about 1 h
SR_POSE=slam bash search_rescue/gz_batch.sh 4 ssa 6000 6010
.venv/bin/python search_rescue/report.py                             # tables and graphs (matplotlib)
SR_START=random .venv/bin/python search_rescue/run2d.py test 11     # random starts; then report_random.py
SR_START=random bash search_rescue/gz_batch.sh 4 hba,greedy,rsa,ssa 6000 6010
SR_LIVE=1 bash search_rescue/gz.sh hba 6000 6001                     # watch one live, with the map window
SR_RECORD=1 bash search_rescue/gz.sh hba 6000 6001                   # video in runs/search_rescue/
bash search_rescue/ros2/run.sh hba 6000 6010                         # ROS 2 version, about 10 min; pose:=slam for SLAM
bash search_rescue/ros2/run.sh hba 6000 6001 rviz:=true gui:=true    # watch it
```
The scripts use the project's `.venv`, or the system Python if there is none; `SR_PY` selects another one (set-up: `../README.md`).
