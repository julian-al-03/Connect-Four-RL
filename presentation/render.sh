#!/usr/bin/env bash
# Render all slides.
#   ./render.sh      medium quality (720p) into slides/
#   ./render.sh h    high quality (1080p) into slides_high/
#   ./render.sh l    quick preview (480p) into slides_low/
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
QUALITY="${1:-m}"
case "$QUALITY" in
  m) export SLIDES_FOLDER=slides ;;
  h) export SLIDES_FOLDER=slides_high ;;
  l) export SLIDES_FOLDER=slides_low ;;
  *) echo "unknown quality: $QUALITY (use l, m or h)"; exit 1 ;;
esac
SCENES=$(python -c "import presentation; print(' '.join(presentation.SCENES))")
manim-slides render --quality "$QUALITY" presentation.py $SCENES
