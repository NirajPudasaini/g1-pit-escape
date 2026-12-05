#!/bin/bash
# Renders the film from the recorded runs: exports each run for Blender (exports/), renders the climb, one failed
# leap, the nine panels of the training grid and the hero shot with Cycles (renders/), encodes them and cuts the film
# with g1b.film. Usage: scripts/render.sh [samples]. Result: renders/pit_escape_graded.mp4.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD

# ---- parameters
PY=${PY:-$HOME/miniforge3/envs/supermimic/bin/python}
BLENDER=${BLENDER:-$HOME/opt/blender-4.5.17-linux-x64/blender}   # Blender 4.5
export FFMPEG=${FFMPEG:-$HOME/miniforge3/envs/pin/bin/ffmpeg}
export FFPROBE=${FFPROBE:-${FFMPEG%ffmpeg}ffprobe}   # ffprobe next to ffmpeg (or on the PATH)
SAMPLES=${1:-32}            # Cycles samples (OptiX denoised; 32 is clean at 1080p, about 10 s per frame)
RES=1920x1080               # climb, fall and hero
GRID_RES=960x540            # each grid panel
CLIMB_FRAMES=0:216          # frames at 24 fps, with the slow motion of each shot file
FALL_FRAMES=0:129           # crouch, leap and the drop
GRID_FRAMES=0:72            # 3 s per panel
HERO_FRAMES=0:435
ITERS="0 500 1000 1500 2000 2500 3000 3500 4000"   # the grid panels: one attempt per saved checkpoint
FALL_IT=1000                # the failed attempt shown on its own
HERO_SET='{"gap":0.55,"lip_z":1.45,"f1_z":0.50,"f2_z":0.80,"f3_z":1.10}'   # set of the hero run
FALLS_SET='{"gap":0.55,"lip_z":1.45,"f1_z":0.50,"f2_z":0.80,"f3_z":1.10,"floor_z":-11.9,"shaft_ring":true}'
GRADE="vignette=PI/6"       # the colour grade is in the render (blender/realism/integrate.py); only a light vignette here
set -e
mkdir -p logs renders

# ---- export the runs for Blender (robot meshes and per-frame geom poses; the set comes from G1B_HERO_SET)
G1B_HERO_SET="$HERO_SET" $PY -m g1b.export_blender --qpos motions/hero_run.npz --task hero --out exports/hero
$PY -m g1b.export_blender --qpos motions/climb_run.npz --task climb --out exports/climb
for N in $ITERS; do
  G1B_HERO_SET="$FALLS_SET" $PY -m g1b.export_blender --qpos motions/falls/it$N.npz --task hero --out exports/falls/it$N
done

# ---- render, one Blender job at a time (name, export, shots, resolution, frames)
render () {
  $BLENDER -b -P blender/build_scene.py -- --export $2 --shots $3 --out renders/$1 --engine cycles --res $4 \
    --samples $SAMPLES --frames $5 > logs/render_${1//\//_}.log 2>&1
  echo "[render] $1: $(ls renders/$1 | wc -l) frames $(date)"
}
render climb exports/climb blender/shots/climb.json $RES $CLIMB_FRAMES
render fall exports/falls/it$FALL_IT blender/shots/fall.json $RES $FALL_FRAMES
for N in $ITERS; do render grid/it$N exports/falls/it$N blender/shots/grid.json $GRID_RES $GRID_FRAMES; done
render hero exports/hero blender/shots/hero.json $RES $HERO_FRAMES

# ---- encode and cut
encode () { $FFMPEG -v error -y -framerate 24 -i renders/$1/f_%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p renders/$1.mp4; }
encode climb; encode fall; encode hero
$PY -m g1b.film grid renders/grid renders/grid.mp4
$PY -m g1b.film film renders/climb.mp4 renders/fall.mp4 renders/grid.mp4 renders/hero.mp4 renders/pit_escape.mp4
$FFMPEG -v error -y -i renders/pit_escape.mp4 -vf "$GRADE" -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p \
  renders/pit_escape_graded.mp4
echo "[render] done: renders/pit_escape_graded.mp4 $(date)"
