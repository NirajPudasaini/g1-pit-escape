"""Assemble the training grid and the film (climb, a failed attempt, the training grid, the hero run).

python -m g1b.film grid  <panel_dir> <out.mp4>      # 3x3 grid from <panel_dir>/it<N>/f_*.png
python -m g1b.film film  <climb.mp4> <fall.mp4> <grid.mp4> <hero.mp4> <out.mp4>
Uses ffmpeg and ffprobe from FFMPEG and FFPROBE (default: on the PATH).
"""
from __future__ import annotations

import os
import subprocess
import sys

FF = os.environ.get("FFMPEG", "ffmpeg")
FP = os.environ.get("FFPROBE", "ffprobe")
ITERS = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
FONT = "fontcolor=white:shadowcolor=black@0.7:shadowx=2:shadowy=2"
BOLD = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def dur(p):
  return float(subprocess.run([FP, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                              capture_output=True, text=True).stdout.strip())


def grid(panels, out, outcomes=None):
  ins, fc = [], []
  for k, it in enumerate(ITERS):
    ins += ["-framerate", "24", "-i", f"{panels}/it{it}/f_%04d.png"]
    lab = f"iteration {it:,}".replace(",", "\\,")
    fc.append(f"[{k}:v]scale=640:360,tpad=stop_mode=clone:stop_duration=1.2,"
              f"drawbox=x=0:y=ih-48:w=iw:h=48:color=black@0.55:t=fill,"
              f"drawtext={BOLD}:text='{lab}':{FONT}:fontsize=30:x=14:y=h-39[p{k}]")
  layout = "|".join(f"{(k % 3) * 640}_{(k // 3) * 360}" for k in range(9))
  fc.append("".join(f"[p{k}]" for k in range(9)) + f"xstack=inputs=9:layout={layout},"
            f"drawtext={BOLD}:text='The same leap as training goes on':" + FONT +
            ":fontsize=44:x=(w-text_w)/2:y=24:enable='lt(t,2.6)',format=yuv420p[out]")
  subprocess.run([FF, "-v", "error", "-y", *ins, "-filter_complex", ";".join(fc), "-map", "[out]",
                  "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out], check=True)
  print("wrote", out, f"{dur(out):.1f} s")


def film(climb, fall, grid_mp4, hero, out, fade=0.6):
  clips = [climb, fall, grid_mp4, hero]
  caps = [None, "early in training", None, "after training"]
  ins, fc = [], []
  for k, (c, cap) in enumerate(zip(clips, caps)):
    ins += ["-i", c]
    txt = (f",drawtext=text='{cap}':{FONT}:fontsize=30:x=40:y=h-70:enable='lt(t,2.5)'" if cap else "")
    fc.append(f"[{k}:v]fps=24,scale=1920:1080,setsar=1,format=yuv420p{txt}[v{k}]")
  cur, off = "v0", dur(clips[0])
  for k in range(1, len(clips)):
    off -= fade
    fc.append(f"[{cur}][v{k}]xfade=transition=fade:duration={fade}:offset={off:.3f}[x{k}]")
    cur = f"x{k}"
    off += dur(clips[k])
  subprocess.run([FF, "-v", "error", "-y", *ins, "-filter_complex", ";".join(fc), "-map", f"[{cur}]",
                  "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p", out], check=True)
  print("wrote", out, f"{dur(out):.1f} s")


if __name__ == "__main__":
  if sys.argv[1] == "grid":
    grid(sys.argv[2], sys.argv[3])
  else:
    film(*sys.argv[2:7])
