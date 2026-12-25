# AGENTS.md: swarm_navigation instructions for AI coding agents (and a fast orientation for humans)

This project is one folder of the `qaro_Simulation` repository; the repository-wide rules (pull requests, tags, project
independence) are in `../AGENTS.md`. Read this next, then `docs/DOCUMENTATION.md` (what the system is and why) and
`docs/CODE_GUIDE.md` (how the code is organised). Claude Code reads `../CLAUDE.md`, which points to both.

## What this project is
Four differential-drive robots (TortoiseBot-style) drive to per-robot goals in a random-obstacle arena in Gazebo Harmonic + ROS 2 Jazzy.
One shared RL policy (PPO, 45 discrete actions) controls all four from each robot's own sensors; a rule-based safety layer (`rl/shield.py`)
vetoes robot-robot collision courses. State: finished and evaluated (about 91% success in Gazebo, see `docs/DOCUMENTATION.md`).

## First: what can I run on this machine?
Check, from this folder (`swarm_navigation/`):
```
test -f /opt/ros/jazzy/setup.bash && echo "ROS Jazzy: yes" || echo "ROS Jazzy: no"
command -v distrobox >/dev/null && echo "distrobox: yes" || echo "distrobox: no"
ls .venv/bin/python 2>/dev/null || echo "no .venv yet (docs/SETUP.md section 0)"
```
| You have | You can run | You cannot run |
|---|---|---|
| Only Python 3.12 + `pip install -r requirements.txt` (any OS) | tests, 2D evaluation, training, the whole benchmark except Gazebo (`benchmark/RESULTS.md` Reproduce levels 1-3 without the Gazebo lines), designed-layout checks | anything Gazebo: `rl/eval_gazebo.py`, `tools/make_demo.sh`, `tools/make_comparison_videos.sh`, the desktop app |
| Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic (native, VM, WSL2, or a distrobox the scripts can enter) | everything | live windows need a display (headless Gazebo runs do not) |
Install routes per operating system (Linux, Windows, macOS): `docs/SETUP.md` section 0. If a command fails because a component is
missing, say which one and point to that section instead of installing system packages yourself. Commands are written for a POSIX
shell; on Windows run them inside WSL2 (the 2D half also works in PowerShell with `.venv\Scripts\python`).

## Environment you need
Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (gz sim 8.x) for the Gazebo half; the 2D half needs only Python. Setup recipe: `docs/SETUP.md`. Verify with:
```
source /opt/ros/jazzy/setup.bash && python3 tools/check_env.py
```
Two Python environments exist on purpose:
- **System `python3` + ROS sourced**: Gazebo evaluation, the desktop app, tools, layout tests (needs the Gazebo Python bindings).
- **`.venv` (created with `--system-site-packages`, `pip install -r requirements.txt`)**: training, 2D evaluation, observation-parity test (needs torch, stable-baselines3, gymnasium).
If `.venv` does not exist, only the second group is unavailable; do not install heavy packages into the system Python.

## Before you run anything
- **Run commands from this folder (`swarm_navigation/`).** Scripts locate files relative to themselves, but the documented commands, `make` and the app assume it.
- **Display:** the Gazebo evaluation runs headless (no display needed). Only `swarm_gui.py` and live mode (`SNR_LIVE=1`) need a desktop session.
- **Verified environment:** Ubuntu 24.04 in a container, ROS 2 Jazzy, gz sim 8.15, Python 3.12, Intel integrated GPU. Anything else is untested; if something differs, say so rather than assuming.
- **Time budget:** `make test` about 1 min; a Gazebo layout about 1 min (big arena 2-3 min); 2D evaluation of 100 layouts about 1 min; first 2D/training run builds layout pools (several minutes); training about 2 h.

## Common commands (also available as `make <target>`, see `make help`)
| Task | Command |
|---|---|
| Fast tests (no simulator) | `make test` |
| Desktop app | `python3 swarm_gui.py` |
| Gazebo evaluation, standard arena, layouts 1-3 | `source /opt/ros/jazzy/setup.bash; SNR_FIRST=1 python3 rl/eval_gazebo.py weights/final_policy.npz 4 0` |
| Same in the big 8 x 6 m arena | prefix `SNR_ARENA=big` (layout seeds 51-100 were used for the reported big-arena results) |
| Watch a layout live in the Gazebo window | prefix `SNR_LIVE=1` |
| Demo: video + live window on one layout | `bash tools/make_demo.sh 45 se live` (choose layouts with `python3 tools/demo_layouts.py`) |
| Record a demo video from an angled camera | prefix `SNR_DEMO=se` (or `sw`); e.g. layout 45: `SNR_DEMO=se SNR_FIRST=45 ... 46 0`; see `docs/DOCUMENTATION.md` 8.1 |
| 2D evaluation (seconds) | `.venv/bin/python rl/eval2d.py weights/final_policy.npz 100` |
| Train | `.venv/bin/python rl/train.py RUN 8e6` (about 2 h on the development machine; writes `runs/RUN/`) |
| Search and rescue as ROS 2 nodes, in real time (WSL/Ubuntu) | `bash search_rescue/ros2/run.sh hba 6000 6001 rviz:=true` (see `search_rescue/ros2/README.md`) |
Argument conventions: `eval_gazebo.py WEIGHTS N_END [N_VIDEO_END]` runs layouts `SNR_FIRST .. N_END-1`. Full variable list in its docstring.

## Benchmark and stress tests (`benchmark/`, tag `benchmark-v1`)
PPO against DQN, a rule controller, tabular Q, DWA and go-to-goal: write-up `benchmark/RESULTS.md` (its **Reproduce** section has three
levels: recompute tables from committed raw files in a minute; re-evaluate the committed models; retrain, hours, DQN on a GPU), protocol
`benchmark/PROTOCOL.md`, logbook `benchmark/LOGBOOK.md`, PDF `benchmark/REPORT.pdf`. Hand-designed crossing layouts 9001-9005:
`docs/DESIGNED_LAYOUTS.md`. Controller specs (`npz:PATH`, `tabq:PATH`, `rule`, `dwa`, `goto`) are documented in `benchmark/evaluate_all.py`.
Never tune or select anything on the test layouts 100-199 or on the designed layouts 9001-9005.

Watching runs: `bash tools/make_demo.sh SEED se watch` opens the Gazebo window from the angled demo view with coloured goal discs and
records nothing (`live` / `live-only` also record videos to `runs/demo/`). Environment variables it passes on: `SNR_SPEC=SPEC` (another
controller, e.g. `npz:runs/benchmark/dqn/final_s2/best.npz` or `rule`), `SNR_NAME` (output subfolder), `SNR_CAPTION` (overlay title),
`SNR_SHIELD=0` (safety layer off), `SNR_RECORD=0` (set by `watch`). Without ROS on the host it re-runs itself in a distrobox
(`SNR_CONTAINER`, default `ubuntu`).

Comparison videos (PPO, DQN, rule controller on the same arenas; how `instructor_artifacts/2026-11-11_controller_videos/` was made):
`bash tools/make_comparison_videos.sh` (designed arenas 9001-9005, about 10 minutes; the three controllers record in parallel in
separate `GZ_PARTITION`s) -> `runs/demo/compare/final/{ppo,dqn,rule}_arenas.mp4`. Needs ffmpeg. Gazebo runs vary a little between
runs, so per-robot results can differ from the committed README by a robot or two.

## What success looks like
- `make test` ends with `robot visual tests passed` (and `PARITY OK (observations + action table)` if `.venv` exists).
- A Gazebo evaluation prints one line per layout, e.g. `seed   4: ['success', 'success', 'success', 'success']  (165 policy steps, 93s elapsed)`
  (one entry per robot r1-r4: `success`, `collision` or `timeout`), then `GAZEBO RESULT over N layouts x 4 robots: success 0.9..., collision ..., timeout ..., mean time-to-goal ...s, all-four-success ...`.
  With `weights/final_policy.npz` expect roughly 90% success, about 5% collisions and few timeouts on standard-arena layouts (20 layouts gave 91.2%; individual layouts vary a lot, so judge on 20+).
- A 2D evaluation prints metric lines and a final `RESULT2D {...}` JSON line.

## Rules that prevent the known failure modes
1. **Run one simulator per `GZ_PARTITION`.** Simulators in the same partition share topics and silently corrupt each other's results. Use a different `GZ_PARTITION` for concurrent runs (the app does this automatically). Check with `pgrep -af "[g]z sim"`.
2. **Never put `pkill -f 'gz sim'` (or any `pkill -f PATTERN`) in a command whose own text contains PATTERN**: it kills your own shell. Use `tools/killsim.sh` (kills ALL simulators, including other people's runs: avoid when others are running) or kill by PID.
3. **Headless evaluation is lockstep**: the world is paused and stepped (`GzSim.step`); do not press play or call unpause. Live mode (`SNR_LIVE=1`) is the exception: it plays in real time (`GzSim.play`).
4. **Observation, action table and layout generator are shared contracts** between the 2D env, deployment and Gazebo: change them in one place only (`rl/actions.py`, `OBS` code in `rl/arena_env.py` + `rl/deploy.py`, `tools/layout.py`) and run `tests/test_obs_parity.py`. Changing them invalidates trained weights.
5. **Evaluation layouts are seeds 0-199; training uses seeds >= 1000.** Never train on, or tune against, evaluation seeds without saying so.
6. **Do not commit** `runs/`, `.venv/`, videos or screenshots (see `.gitignore`). Tracked on purpose: `weights/final_policy.npz`, both layout pools
   `rl/pool_{train,eval}.npz`, and the benchmark's final models and logs under `runs/benchmark/` (force-added). **Never delete or rebuild
   `rl/pool_train.npz`:** it comes from an older generator and cannot be regenerated identically (`benchmark/LOGBOOK.md`).
7. Report results honestly: quote counts (e.g. 73/80 robots) and what was not diagnosed; do not round up. `runs/gazebo_results.json` is overwritten by every run, so copy results you want to keep (the app writes to `runs/gui/`).
8. Gazebo runs are slow (about 1 minute per layout, 2-3 minutes in the big arena): run long jobs in the background and poll sparingly.

## Definition of done for a change
1. `make test` passes (layout, safety layer, robot visuals; plus observation parity if `.venv` exists).
2. If behaviour of the policy path changed: `make eval-2d` (100 held-out layouts) before and after, and a Gazebo run on several
   layouts (`make eval-small FIRST=1 N=5`; for anything that could depend on scale also `make eval-big FIRST=51 N=3`).
3. Docs updated (`docs/DOCUMENTATION.md` for behaviour, `docs/CODE_GUIDE.md` for structure, `CHANGELOG.md`), docstrings kept current.
4. Retraining (observation, action or reward changes): see "Common changes" in `docs/CODE_GUIDE.md`; keep seeds 0-199
   evaluation-only; save the new curve as `docs/<run>_eval.csv` and the evaluation logs under `docs/results/`; only replace
   `weights/final_policy.npz` if the new policy beats the current numbers on the same layouts.
5. Commits, branches and the pull request as in `../AGENTS.md` and `../CONTRIBUTING.md` (never push to `main` directly).

## Where things are
`swarm_gui.py` desktop app | `rl/` env, training, deployment, safety layer, evaluators | `tools/` world/robot generators, Gazebo wrapper, vision, checks |
`config/robot.yaml` robot parameters (SOURCED / DERIVED / ESTIMATED) | `weights/` final policy | `docs/` documentation and recorded results | `tests/` tests.
