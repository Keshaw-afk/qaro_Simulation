#!/usr/bin/env bash
# Wrapper: ROS + GPU rendering under WSL + the Python environment, then gazebo_run.py. Usage: PART=a bash search_rescue/gz.sh ARGS
source /opt/ros/jazzy/setup.bash
if [ -e /dev/dxg ]; then export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}" MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"; fi
export GZ_PARTITION="sr_${PART:-main}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.." || exit 1
exec "${SR_PY:-$HOME/.venvs/qaro/bin/python}" search_rescue/gazebo_run.py "$@"
