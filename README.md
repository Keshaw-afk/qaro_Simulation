# qaro_Simulation

Simulation software of QuadurtleRobotics: TortoiseBot-style differential-drive robots in Gazebo Harmonic + ROS 2 Jazzy.
The repository holds independent projects, each in its own folder with its own README, documentation, tests and changelog.

## Projects
| Folder | What it is | State |
|---|---|---|
| [`swarm_navigation/`](swarm_navigation/README.md) | Four robots reach their own goals in a random-obstacle arena with one shared reinforcement-learning policy and a rule-based robot-robot safety layer; benchmark against other controllers. | Released: `v1.1-goal-navigation-mk1` (about 91% success in Gazebo) |
| [`arena_mapping/`](arena_mapping/README.md) | Four robots explore an unknown arena, build one shared lidar map and find hidden victims; RSA, HBA and SSA against simple rules for choosing who searches where; SLAM option; ROS 2 version. | In development: all victims found in every scored simulated mission, not tried on real robots |

## Working in this repository
- Run a project's commands from inside its folder (e.g. `cd swarm_navigation && make test`).
- A new topic gets its own project folder, agreed with the owner first; work on an existing project's system stays in that project.
- Projects do not import each other's code; anything a project borrows is copied into it, with a note of where it came from.
- Workflow (branches, pull requests, tags) for everyone, humans and AI agents: [`CONTRIBUTING.md`](CONTRIBUTING.md); agent rules: [`AGENTS.md`](AGENTS.md).

## License
MIT License, Copyright (c) 2026 Keshaw Tiwari (`LICENSE`).
