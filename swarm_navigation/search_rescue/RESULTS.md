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

## Limits
- Gazebo is 10 arenas with one run per method: wide intervals, one unusual arena can move a mean by seconds.
- "Found" means within 1 m with a clear line of sight, scored from ground truth. The robots have no victim sensor.
- The robots know the arena's size and where they entered. Outside the SLAM section, the overhead camera gives them their positions.
- One arena size, one team size, six victims. The simulator waits for each decision, so decision time (about 0.06-0.1 s for the scored methods in 2D) costs nothing here.
- In live mode (`SR_LIVE=1`) the world does not wait: one HBA mission on arena 6000 took 61 s live against 39 s stepped (single run, with another simulator
  running). Camera processing and planning delay the commands, and real robots would face the same; speed this up before using it on hardware.
- Distance scale D = 3 m was the best compromise on development arenas; greedy alone did better with 6 m, so greedy may be understated.
- The overhead camera sometimes loses a robot behind an obstacle (up to 19% of robot-frames in one Gazebo mission); its last seen position is then used, up to 34 cm off.
- Gazebo is driven through its own messaging (`tools/gzsim.py`), not through ROS 2 nodes. Nothing was tested on real robots.

Run notes: all 80 Gazebo missions started on the first attempt. An early version of the nearest rules was two to three times slower because it
kept visiting scraps of floor; it was strengthened on development arenas before the protocol was fixed. `slam.py`, `gazebo_run.py`'s SLAM option
and a live-mode clock fix came after the protocol commit; the map, planners, 2D simulator and scenarios did not change, and a stepped mission rerun
after the last fix (nearest, 6002) gave the identical result.

## Reproduce (from `swarm_navigation/`)
```
.venv/bin/python search_rescue/test_search_rescue.py                 # fast tests
.venv/bin/python search_rescue/run2d.py test 11                      # 2D comparison, about 30 min; resumable
.venv/bin/python search_rescue/decisions.py 8
.venv/bin/python search_rescue/slam.py slam 6000 20 4                # also: odom, camera
bash search_rescue/gz_batch.sh 4 nearest,nearest_coord,greedy,random,rsa,hba,ssa 6000 6010   # Gazebo, about 1 h
SR_POSE=slam bash search_rescue/gz_batch.sh 4 ssa 6000 6010
.venv/bin/python search_rescue/report.py                             # tables and graphs (matplotlib)
SR_LIVE=1 bash search_rescue/gz.sh hba 6000 6001                     # watch one live, with the map window
SR_RECORD=1 bash search_rescue/gz.sh hba 6000 6001                   # video in runs/search_rescue/
```
`gz.sh` uses the Python environment `~/.venvs/qaro` (created with `--system-site-packages`, with gymnasium and stable-baselines3); set `SR_PY` for another one.
