# Changelog

Milestones, newest first. Tags: `v0.1-one-robot`, `v0.2-four-robots`, `v0.3-rl-policy`, `v0.4-gui`, `v1.0-navigation-demo`, `v1.1-goal-navigation-mk1`.

## Unreleased
- `search_rescue/ros2/`: the search-and-rescue team as ROS 2 nodes (coordinator, one driver per robot, camera or SLAM localizer, RViz view), running in
  real time. HBA found all victims in 10 of 10 Gazebo missions with the camera (38.7 s; 37.1 s stepped) and 10 of 10 with SLAM (42.9 s). Not tried on real robots.
  `brain.py` is split into `decide()` and `drive()`; 2D results are unchanged (4 missions rerun, identical).
- `search_rescue/`: four robots explore an unknown big arena, build one lidar map and find six hidden victims, in 2D and Gazebo.
  RSA, HBA and SSA choose who searches where, against greedy, nearest-spot and random search. Every mission found all victims;
  greedy was fastest in 2D (39.1 s, HBA 41.9 s), HBA in Gazebo (37.1 s, 10 arenas). SLAM option without the overhead camera (4-5 cm mean
  error). Results: `search_rescue/RESULTS.md`. Existing code is unchanged.
- `benchmark/metaheuristics/`: the rule controller's settings tuned with the Reptile Search, Honey Badger and Squirrel Search
  algorithms against random search and the existing grid search. 2D test success 93.0-95.0% (before 84.0%), Gazebo 76/80 robots (before
  63/80 on the same machine). Results: `benchmark/metaheuristics/RESULTS.md`. Existing controllers and results are unchanged.
- Moved into `swarm_navigation/` when the repository became a home for several projects (root `README.md` lists them).
  Run commands from this folder; repository-wide rules are in `../AGENTS.md` and `../CONTRIBUTING.md`; new release tags
  start with `swarm-`. No code behaviour changed.
- Robot look `SNR_LOOK=tortoisebot` (`tools/robot_sdf.py`), modelled on the RigBetel Labs TortoiseBot: plates in the robot's
  colour, brass standoffs, Pi and camera module, gear motors, battery, ball caster, spoked rims (own primitives, no meshes
  copied). Used by `make_demo.sh` (watch, demos, comparison videos) and the desktop app. Evaluations keep the default
  `simple` look, byte-identical to v1.1, because the overhead camera's detections shift slightly with the new look (lidar
  scans are identical). `tests/test_robot_visuals.py` (in `make test` and CI) and `tools/check_robot_visuals.py` (Gazebo).

## v1.1-goal-navigation-mk1: Multi-Robot Goal Navigation Simulation, Mark 1
Adds a pre-registered benchmark of PPO against other controllers, designed crossing layouts, demos for every controller, and
everything needed to reproduce the published numbers on another machine. The navigation policy (`weights/final_policy.npz`)
and the safety layer are unchanged from v1.0, so all v1.0 results still hold.
- Workflow: every change now reaches `main` through a pull request (`CONTRIBUTING.md` step 7, `AGENTS.md`); the merged
  `benchmark-policies` branch is deleted, the benchmark stays frozen as tag `benchmark-v1`.
- Portability for other people's machines and agents: `docs/SETUP.md` section 0 (route per OS: Ubuntu, other Linux via
  distrobox, Windows via WSL2, macOS via a VM; the 2D half needs only Python), `AGENTS.md` "what can I run on this machine";
  `make_demo.sh` and `make_comparison_videos.sh` fail with a clear message when neither ROS nor distrobox is present.
- `tools/make_comparison_videos.sh` + `tools/edit_comparison_video.py`: remake the controller comparison videos.
- Reproducibility: both layout pools and the benchmark's final models + training logs are now tracked (`rl/pool_*.npz`,
  `runs/benchmark/{dqn,tabq}/*/{best.npz,best.json,log.csv}`, `runs/benchmark/rule_tuning.json`); `benchmark/RESULTS.md`
  Reproduce section in three levels; AGENTS.md benchmark section; `make_report.py` also finds Chromium.
- Benchmark (`benchmark/`, branch `benchmark-policies`): PPO vs tabular Q-learning, DQN, a sensor-only rule controller,
  the privileged DWA planner and go-to-goal, with a pre-registered protocol, held-out test layouts 100-199, bootstrap
  intervals, safety layer on/off, Gazebo confirmation, full time/energy logging. Results: `benchmark/RESULTS.md`.
- Designed crossing layouts 9001-9005 (`tools/designed_layouts.py`, `docs/DESIGNED_LAYOUTS.md`): crossroads, roundabout,
  single door, pillar forest, corridor swap; every robot must meet the others. `layout.get_layout(seed)` returns them
  (random layouts unchanged); `benchmark/eval_designed.py` runs all controllers on them in 2D. Without the safety layer
  80% of PPO's robots crash into each other there; with it, 2 robot-robot collisions in 120 robot runs.
- `instructor_artifacts/` reorganised into dated folders (`YYYY-MM-DD_topic`, index in its README.md); `2026-11-11_controller_videos/`: PPO, DQN and rule controller on the five designed arenas 9001-9005.
- `instructor_artifacts/2026-11-11_model_comparison/model_comparison.{pdf,md,html}`: one-page summary of training cost, decision time and driving
  metrics per model, with a verdict for normal and adversarial arenas (no accuracy figures).
- `make_demo.sh SEED se watch`: live Gazebo window with the angled demo view and coloured goal discs, nothing recorded
  (`SNR_RECORD=0` in `rl/eval_gazebo.py`).
- Demos for any benchmark controller: `SNR_SPEC=... SNR_NAME=... bash tools/make_demo.sh SEED se live` (via
  `benchmark/demo_bench.py`, writes nothing into the benchmark results); `SNR_CAPTION` sets the video overlay title and
  the overlay box grows to fit it. PPO, DQN seed 2 and the rule controller all 4/4 on test layout 103.
- Finding: `rl/pool_train.npz` predates the goal-visibility rule (6bae2a8); PPO trained on the older layouts (`benchmark/LOGBOOK.md`).

## v1.0-navigation-demo: Robots Navigation and Collision Avoidance Demonstration
First complete version: four robots reach their goals in Gazebo with the PPO policy and safety layer (standard arena, layouts 1-50: 89.8% success, 6.1% collision, 4.1% timeout; see `docs/results/SUMMARY.md`).
- Instructor demo kit (`instructor_artifacts/`): demo scripts, checked layouts, ROS/Gazebo info, training curve.
- Run log (`SNR_LOG=1`, `rl/run_log.py`): once per simulated second prints each robot's ground-truth position, heading, speed, distance to goal and collision signals (smallest clearance, near misses, safety-layer interventions); every step goes to `log_seed{k}.csv`. Read-only, the policy path is unchanged.
- `eval_gazebo.py` exits without interpreter teardown after writing results: a late gz-transport message during shutdown segfaulted it once (live demo, layout 8), after all work was done.
- `tools/make_demo.sh SEED [se|sw] [live]` (record + convert + optional live run, re-runs itself in the distrobox from the host) and `tools/demo_layouts.py` (ranks layouts for demos by camera visibility; `--hard` by obstacles in the robots' straight paths and path crossings). Live mode with `SNR_DEMO` opens the Gazebo window on the demo view.
- Demo videos from an angled 3/4 camera (`SNR_DEMO=se|sw`, `rl/demo_video.py`): real-time video by simulation timestamps, status overlay, coloured goal discs; all visual only, normal evaluation worlds are unchanged. Layout 45 is a good demo (8 obstacles, every start and goal visible, all four succeed).
- Fix for a clean apt Gazebo + ROS install with a VPN: pin `GZ_IP`, restore `GZ_CONFIG_PATH`, keep the simulator log and show its tail on a startup timeout (found by debugging a friend's laptop over SSH).
- Big arena profile (`SNR_ARENA=big`, 8 x 6 m); evaluation of the final policy on layouts 1-50 (standard) and 51-100 (big) in `docs/results/`.
- Isolated Gazebo partitions so several runs coexist; safer desktop app (confirmations, own-run Stop, no kill-all).
- Live mode plays Gazebo in real time (previously lockstep-paused stepping looked jittery in the GUI).
- Repository preparation: `AGENTS.md`, `CONTRIBUTING.md`, `Makefile`, CI for the fast tests, setup and troubleshooting guides, shield test.

## v0.4-gui
- Native Tk desktop app (`swarm_gui.py`), 2D evaluation CLI, safety-layer toggle, code guide.

## v0.3-rl-policy
- Final policy: discrete 45-action PPO trained with a rule-based inter-robot safety layer. Gazebo, 20 held-out layouts: 91.2% success, 6.2% collision, 2.5% timeout.
- DWA expert and DAgger experiments (not used by the final policy); env bug fix (robot-robot clearance used one radius instead of two).

## v0.2-four-robots
- Four-robot arena, no-softlock layout generator, lockstep Gazebo interface, overhead camera and AprilTag vision (0.3 cm mean error), 2D training environment.

## v0.1-one-robot
- TortoiseBot-style robot model, headless gpu_lidar, drive checks (odometry matches ground truth).
