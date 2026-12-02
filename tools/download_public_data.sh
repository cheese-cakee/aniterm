#!/bin/bash
# Download and decode public CC-BY Blender Open Movies to 960x540 rgb24 memmaps alongside Sol Levante.
# Commercial clips are NEVER downloaded or uploaded here; 100% public CC-BY material only.
set -euo pipefail

FRAMES_DIR="${1:-$HOME/datasets/aniterm/frames}"
RAW_DIR="${2:-$HOME/datasets/aniterm/raw_ccby}"
mkdir -p "$FRAMES_DIR" "$RAW_DIR"

fetch_and_decode() {
  local name="$1"
  local url="$2"
  local out_rgb="$FRAMES_DIR/${name}_960x540.rgb"
  local raw_mp4="$RAW_DIR/${name}.mp4"
  if [ -s "$out_rgb" ]; then
    echo "[skip] $out_rgb already exists ($(du -h "$out_rgb" | cut -f1))"
    return 0
  fi
  echo "[dl]   $name <- $url"
  curl -fsSL --retry 3 -C - -o "$raw_mp4" "$url"
  echo "[dec]  $name -> $out_rgb (960x540 @ 24fps rgb24)"
  ffmpeg -nostdin -hide_banner -loglevel error -y -i "$raw_mp4" \
    -vf "fps=24,scale=960:540:flags=lanczos:force_original_aspect_ratio=increase,crop=960:540" \
    -pix_fmt rgb24 -f rawvideo "$out_rgb.tmp"
  mv "$out_rgb.tmp" "$out_rgb"
  rm -f "$raw_mp4"
  echo "[ok]   $out_rgb ($(du -h "$out_rgb" | cut -f1))"
}

# Verified CC-BY Blender Studio Open Movies via official Blender PeerTube (video.blender.org)
fetch_and_decode hero          "https://video.blender.org/download/web-videos/3eb93cab-79a2-4fd5-a636-d42e5c59ddea-536.mp4"
fetch_and_decode wing_it       "https://video.blender.org/download/web-videos/bd0084a5-1d26-4816-ab5e-1bad9e2fb990-1080.mp4"
fetch_and_decode charge        "https://video.blender.org/download/web-videos/04da454b-9893-4184-98f3-248d00625efe-1080.mp4"
fetch_and_decode sprite_fright "https://video.blender.org/download/web-videos/a69d68a5-a0e0-4a80-9d66-49f093c97aaf-720.mp4"
fetch_and_decode spring        "https://video.blender.org/download/web-videos/3d95fb3d-c866-42c8-9db1-fe82f48ccb95-720.mp4"
fetch_and_decode sintel        "https://video.blender.org/download/web-videos/0eb052d0-fd51-43e6-aa33-ecdbf77a5d40-720.mp4"

echo "Done! Public CC-BY corpus in $FRAMES_DIR:"
ls -lh "$FRAMES_DIR"/*_960x540.rgb
