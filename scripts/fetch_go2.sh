#!/usr/bin/env bash
# Download the Unitree Go2 robot description (URDF + meshes, BSD-3-Clause, from
# github.com/unitreerobotics/unitree_ros) into assets/robots/go2_description/.
# The URDF is in the repo already; this fetches the ~26 MB of meshes.
set -euo pipefail
cd "$(dirname "$0")/../assets/robots/go2_description"
base=https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master
mkdir -p dae urdf
[ -f urdf/go2_description.urdf ] || curl -fsSL -o urdf/go2_description.urdf "$base/robots/go2_description/urdf/go2_description.urdf"
[ -f LICENSE ] || curl -fsSL -o LICENSE "$base/LICENSE"
for m in base calf calf_mirror foot hip thigh thigh_mirror; do
  if [ ! -f "dae/$m.dae" ]; then
    echo "fetching $m.dae"
    curl -fsSL -o "dae/$m.dae" "$base/robots/go2_description/dae/$m.dae"
  fi
done
echo "Go2 ready in $(pwd)"
