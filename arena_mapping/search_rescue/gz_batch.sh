#!/usr/bin/env bash
# Several Gazebo missions at a time, each in its own partition. Usage: bash search_rescue/gz_batch.sh JOBS METHODS FIRST N_END
# (finished missions are skipped, so an interrupted batch can simply be started again)
here="$(cd "$(dirname "$0")" && pwd)"
for m in ${2//,/ }; do for s in $(seq "$3" $(($4 - 1))); do echo "$m $s"; done; done |
  xargs -P "$1" -L 1 bash -c 'PART="$1_$2_$$" bash "$0/gz.sh" "$1" "$2" "$(($2 + 1))" 2>&1 | grep -v "^$"' "$here"
