#!/usr/bin/env bash
# Present the rendered slides.
#   ./present.sh            medium quality (rendered with ./render.sh)
#   ./present.sh high       high quality (rendered with ./render.sh h)
# Further options are passed on, e.g. ./present.sh high -F for full screen.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
FOLDER=slides
if [ "$1" = "high" ]; then FOLDER=slides_high; shift; elif [ "$1" = "medium" ]; then shift; fi
SCENES=$(python -c "import presentation; print(' '.join(presentation.SCENES))")
manim-slides present --folder "$FOLDER" $SCENES "$@"
