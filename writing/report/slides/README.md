# Slides of the final presentation

The slides of the PHYS 240 / NEURO 240 final presentation of 7 December 2026, kept as presented.
Numbers as of the presentation, 7 December 2026; the final report (`../`) supersedes them.

The deck is `deck/deck.typ`: the ten slides that were shown, typeset with typst in the report's
fonts. Its PDF is `slides.pdf`. `slides.md` is how they were shown:
[presenterm](https://mfontanini.github.io/presenterm/) shows each typeset page as a picture, in
order, and runs the two live slides (6 and 8), where a code block loads a trained run of the report
and replays its descent on unseen digits or objects.

## Build the PDF

```sh
./export-pdf.sh [out.pdf]     # default slides.pdf
```

It runs `build.sh` (which runs `sync-figures.sh` and the scripts of `demo/` that make `figures/`),
runs each live block once to keep its last frame as that slide's page, then sets the PDF with typst.
Run it from anywhere; the repository root is found three levels up (or set `ENERGEN_DIR`).

To present: `./present.sh` opens the deck full screen in Kitty (`→` next, `Ctrl+E` runs a live
slide).

## What it needs

- Tools: `typst`, `pdftoppm` (poppler), `pdflatex`; to present, `presenterm` and Kitty (or iTerm2,
  WezTerm). Python is the repository's own environment (`uv sync` at the root, used through
  `demo/python.sh`).
- From the report: two of its figures (`fig_landscape`, `fig_annealed`), the TikZ sources of its
  architecture diagrams, and the report's analysis code (`analysis/`) for the roadmap and the 3D
  panels.
- Not in the repository: the trained runs under `experiments/cluster` (live slides, the examples
  of slide 2, the 3D panels of slide 7), the latents in `experiments/heading_loops` (slide 10,
  collected by a scratch script) and the datasets under `data/`. Slide 9 reads the report's
  measurements, which are tracked (`analysis/inputs/measurements/geometry.npz`). `figures/` and `pages/` are made from
  these and are not tracked, so a fresh clone cannot rebuild the deck; `slides.pdf` is the record.

A figure in `figures/` is remade whenever its source is newer, so a build today takes the final
report's figures and runs, while the numbers typed on the slides stay those of 7 December.

## Files

| | |
|:--|:--|
| `deck/deck.typ` | the slides; `deck/theme.typ` their look; `deck/loops*.typ` the heading-loops slide and its animation |
| `slides.md`, `config.yaml` | the order of the slides and the two live blocks, for presenterm |
| `build.sh` | typst → `pages/<id>.png`, one picture per slide, when a source is newer |
| `export-pdf.sh` | the PDF, as above |
| `present.sh` | shows the deck in Kitty, with the animations of `demo/flow.py` |
| `sync-figures.sh` | the report's figures and diagrams → `figures/*.png` |
| `roadmap_slide.py` | the report's Figure 1 with its landscapes as 3D plots |
| `demo/live.py`, `demo/live3d.py`, `demo/page.py`, `demo/term.py` | the live slides (`page.py` draws in Kitty, `term.py` in any other terminal) |
| `demo/flow.py` | plays the sphere and the heading loops over their slides while presenting |
| `demo/*.py` (others) | each makes one set of pictures in `figures/` from the runs or measurements |
