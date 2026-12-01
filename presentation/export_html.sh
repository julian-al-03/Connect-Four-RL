#!/usr/bin/env bash
# Export the rendered slides to a single HTML file (a backup that runs in any browser).
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
SCENES=$(python -c "import presentation; print(' '.join(presentation.SCENES))")
manim-slides convert --to html $SCENES slides.html
