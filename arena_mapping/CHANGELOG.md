# Changelog

Newest first. Release tags of this project start with `arena_mapping-`.

## Unreleased
- Project created: search and rescue moved here from its development branch in `swarm_navigation/`, with copies of the code it uses (`borrowed/README.md`). It no longer needs
  gymnasium or torch. Results are unchanged (what was rerun: `search_rescue/RESULTS.md`).
- `SR_START=random`: every robot starts at its own random place instead of together in a corner.
- ROS 2 version (`search_rescue/ros2/`): coordinator, one driver per robot, camera or SLAM localizer, RViz view.
- Search and rescue in 2D and Gazebo with RSA, HBA, SSA, greedy, nearest-spot and random target choice; SLAM option.
