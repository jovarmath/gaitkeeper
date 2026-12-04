#!/usr/bin/env bash
# Download one robot from MuJoCo Menagerie (github.com/google-deepmind/mujoco_menagerie)
# into assets/menagerie/<robot>/, meshes included. Each robot has its own LICENSE there.
#
#   ./scripts/fetch_menagerie.sh unitree_go2
#   cargo run --release --example robot --features viz -- --mjcf assets/menagerie/unitree_go2/scene.xml
#
# Other robots to try: unitree_a1, anybotics_anymal_c, boston_dynamics_spot, unitree_h1,
# franka_emika_panda (see the Menagerie README for the full list).
set -euo pipefail
robot=${1:?usage: $0 <robot folder, e.g. unitree_go2>}
dest="$(dirname "$0")/../assets/menagerie/$robot"
api=https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents
raw=https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main

# List a folder through the GitHub API: one "type path" line per entry.
list() {
  curl -fsSL "$api/$1" | python3 -c 'import json,sys
for e in json.load(sys.stdin): print(e["type"], e["path"])'
}

fetch_dir() {
  list "$1" | while read -r type path; do
    case "$type" in
      dir) fetch_dir "$path" ;;
      file)
        case "$path" in *.png|*.jpg|*.md) continue ;; esac  # pictures and docs: not needed
        out="$dest/${path#"$robot"/}"
        if [ ! -f "$out" ]; then
          mkdir -p "$(dirname "$out")"
          echo "fetching ${path#"$robot"/}"
          curl -fsSL -o "$out" "$raw/$path"
        fi ;;
    esac
  done
}

fetch_dir "$robot"
echo "$robot ready in $(cd "$dest" && pwd)"
