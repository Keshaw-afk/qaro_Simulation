#!/usr/bin/env bash
# Build (first time or after changes) and run ROS 2 missions. Usage, from arena_mapping/ in Ubuntu:
#   bash search_rescue/ros2/run.sh METHOD FIRST N_END [pose:=slam] [rviz:=true] [gui:=true] [noise:=0]
# Results: search_rescue/results/ros2/METHOD/SEED.json (ros2_slam with pose:=slam); finished missions are skipped unless a window is
# opened. SR_START=random in front: robots start at random places. Missions run in real time, so run one at a time and leave the computer alone. SR_OUT=DIR writes the results elsewhere.
here="$(cd "$(dirname "$0")" && pwd)"
export QARO_DIR="$(cd "$here/../.." && pwd)" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -n "$SR_PY" ] || { SR_PY="$QARO_DIR/.venv/bin/python"; [ -x "$SR_PY" ] || SR_PY=python3; }   # the project's .venv, else the system Python
export SR_PY
source /opt/ros/jazzy/setup.bash
if [ -e /dev/dxg ]; then export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}" MESA_D3D12_DEFAULT_ADAPTER_NAME="${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}"; fi
[ -d /usr/share/gz ] && export GZ_CONFIG_PATH="/usr/share/gz:$GZ_CONFIG_PATH"
export GZ_IP=127.0.0.1 GZ_PARTITION="sr_ros_${PART:-0}" ROS_DOMAIN_ID="$((40 + ${PART:-0}))" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ws="${SR_WS:-$HOME/.cache/arena_mapping_ros2}"
mkdir -p "$ws" && cd "$ws" && colcon --log-base "$ws/log" build --base-paths "$here" --build-base "$ws/build" --install-base "$ws/install" > "$ws/build.txt" 2>&1 ||
  { cat "$ws/build.txt"; exit 1; }
source "$ws/install/setup.bash"
cd "$QARO_DIR" || exit 1
method=$1 first=$2 end=$3; shift 3
dir=ros2; [[ " $* " == *" pose:=slam "* ]] && dir=ros2_slam
[ "$SR_START" = random ] && dir="${dir}_random"
show=0; [[ "$*" == *":=true"* ]] && show=1
for seed in $(seq "$first" $((end - 1))); do
  out="${SR_OUT:-$here/../results/$dir}/$method/$seed.json"
  if [ $show = 1 ]; then out=""; elif [ -e "$out" ]; then continue; fi
  ros2 launch qaro_search_rescue gazebo.launch.py "method:=$method" "seed:=$seed" ${out:+"out:=$out"} "$@" 2>&1 |
    if [ -n "$SR_VERBOSE" ]; then cat; else grep --line-buffered -E "RESULT|mission started|victim|hit:|Traceback|Error|error|stopping"; fi
done
