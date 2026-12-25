# Code copied from `swarm_navigation/`

Projects in this repository do not import each other (rule 2 in the root `AGENTS.md`), so these files are copies, taken from `swarm_navigation/` as
of its `v1.1-goal-navigation-mk1` code (main `07cb8d7`; `optimizers.py` and the tuned settings from the controller-tuning work, commit `a9a68be`).

| File | Source in `swarm_navigation/` | Changed |
|---|---|---|
| `actions.py` | `rl/actions.py` | no |
| `deploy.py` | `rl/deploy.py` | no |
| `shield.py` | `rl/shield.py` | no |
| `robot_sdf.py`, `tags.py`, `vision.py`, `gzsim.py` | `tools/` | no |
| `../config/robot.yaml` | `config/robot.yaml` | no |
| `optimizers.py` | `benchmark/metaheuristics/optimizers.py` | no |
| `layout.py` | `tools/layout.py` | `get_layout` (hand-designed layouts) and the command line removed |
| `gen_world.py` | `tools/gen_world.py` | command line removed |
| `rule.py` | `benchmark/rule.py` | only `make()` kept; constants come from `deploy.py` instead of the training environment, so gymnasium and torch are not needed |

Also copied: `aim_gui` in `search_rescue/gazebo_run.py` (from `rl/eval_gazebo.py`), and the controller settings `rsa_s3` in `search_rescue/brain.py` (values from
`benchmark/metaheuristics/results/validation.json`).

Later changes in `swarm_navigation` do not arrive here by themselves. Changing `layout.py`, `rule.py`, `deploy.py` or `shield.py` invalidates the committed results.
