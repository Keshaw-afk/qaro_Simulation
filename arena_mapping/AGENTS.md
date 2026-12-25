# AGENTS.md: arena_mapping instructions for AI coding agents (and a fast orientation for humans)

Repository-wide rules: `../AGENTS.md`. Then read `README.md` (what this is, set-up, file map) and `search_rescue/RESULTS.md`.

## Commands (run from this folder, `arena_mapping/`)
| Task | Command |
|---|---|
| Fast tests (no simulator) | `make test` |
| One 2D mission | `.venv/bin/python search_rescue/sim2d.py METHOD SEED` |
| 2D comparison (about 30 min, resumable) | `.venv/bin/python search_rescue/run2d.py test 11` |
| Gazebo missions, arenas FIRST .. END-1 | `bash search_rescue/gz.sh METHOD FIRST END`; several at a time: `gz_batch.sh JOBS METHODS FIRST END` |
| ROS 2 missions, in real time | `bash search_rescue/ros2/run.sh METHOD FIRST END [pose:=slam] [rviz:=true] [gui:=true]` |
| Tables and graphs (needs matplotlib) | `.venv/bin/python search_rescue/report.py` |

Methods: `nearest`, `nearest_coord`, `greedy`, `random`, `rsa`, `hba`, `ssa`. Environment variables: `SR_START=random`, `SR_POSE=slam`, `SR_LIVE=1`, `SR_RECORD=1`, `SR_OUT=DIR`,
`SR_PY=PYTHON`; described in `scenario.py`, `gazebo_run.py` and `ros2/run.sh`.

## Rules that prevent the known failure modes
1. **Arenas:** 5000-5015 for development, 5500-5509 for plan quality, 6000-6099 for scored tests only. Never tune on 6000-6099. Write the plan in `PROTOCOL.md` before a scored run.
2. **No imports from other projects.** Copies live in `borrowed/`; list every copy and change in `borrowed/README.md`. `tests/test_independent.py` checks this.
3. **Import `scenario` first:** it selects the big arena before `layout.py` is loaded.
4. **The team must never learn where victims are.** Only scoring code may read `Scenario.victims` or true positions.
5. **One simulator per `GZ_PARTITION`** (and per `ROS_DOMAIN_ID`). The scripts set both. Stop only simulators you started, by process id.
6. **ROS 2 missions run in real time:** one at a time, nothing else running, laptop awake. Stepped Gazebo missions (`gz.sh`) wait for the software and can run four at a time.
7. Do not commit `runs/`, `.venv/`, `worlds/` or videos.

## Definition of done for a change
1. `make test` passes.
2. If the map, planners, driving, scenarios or `borrowed/` changed: rerun some committed 2D missions. A change meant to have no effect must give identical results; otherwise
   repeat the affected tests and say so.
3. If Gazebo or ROS 2 code changed: at least one mission each with `gz.sh`, `run.sh` (camera) and `run.sh ... pose:=slam`.
4. `RESULTS.md`, the READMEs and `CHANGELOG.md` updated, with counts and what was not checked.
