# Presentation

Slides for the 15-minute talk on this project, made with [Manim](https://www.manim.community/)
and [manim-slides](https://manim-slides.eertmans.be/).

| File | Content |
|---|---|
| `presentation.py` | All slides. Each class is one section of the talk; `SCENES` lists them in order |
| `speaker_notes.md` | The speaker notes of every slide, numbered like the slides |
| `render.sh`, `present.sh` | Render the slides and present them |
| `export_html.sh` | Export the rendered slides to a single HTML file |
| `draft_v1.py`, `figures/` | The first draft of the talk and the report figures it used, kept for reference |

The tree search and self-play examples import the project's own code from `../connect4` and run
the real MCTS and self-play, with a made-up network or random playouts instead of a trained
network. The numbers on those slides are what this code computes.

## Setup

Requires Python 3.10, LaTeX (for the formulas) and Cairo/Pango (on macOS via Homebrew).

```bash
cd presentation
python3.10 -m venv .venv
source .venv/bin/activate
pip install "manim==0.19.1" "manim-slides[pyside6]==5.7.0"
```

## Render and present

```bash
./render.sh             # medium quality (720p) into slides/
./render.sh h           # high quality (1080p) into slides_high/
./present.sh            # present the medium-quality slides
./present.sh high       # present the high-quality slides
./present.sh high -F    # the same in full screen
```

While presenting: right arrow or space goes to the next slide, left arrow goes back, and `q`
quits. The speaker notes are written in `presentation.py` (`next_slide(notes=...)`).

Slide numbers run through the whole talk. They rely on `slide_counts.json`, which a full
`./render.sh` writes, so render all scenes after adding or removing slides.

As a backup without Python, `./export_html.sh` exports the rendered slides to `slides.html`,
which runs in any browser.

The rendered output (`media/`, `slides*/`) is not tracked by git; recreate it with `./render.sh`.
