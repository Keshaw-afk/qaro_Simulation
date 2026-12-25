# Convenience targets; `make help` lists them. Uses this project's .venv if there is one, else the system Python (SR_PY=... overrides).
SHELL := bash
SR_PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
FIRST ?= 5000
N ?= 1

.PHONY: help test gazebo ros2 ros2-slam

help:            ## list targets
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

test:            ## fast tests, no simulator
	$(SR_PY) tests/test_independent.py
	$(SR_PY) tests/test_search_rescue.py

gazebo:          ## HBA in Gazebo: make gazebo FIRST=5000 N=1
	bash search_rescue/gz.sh hba $(FIRST) $$(( $(FIRST) + $(N) ))

ros2:            ## HBA as ROS 2 nodes, camera positions
	bash search_rescue/ros2/run.sh hba $(FIRST) $$(( $(FIRST) + $(N) ))

ros2-slam:       ## HBA as ROS 2 nodes, SLAM positions
	bash search_rescue/ros2/run.sh hba $(FIRST) $$(( $(FIRST) + $(N) )) pose:=slam
