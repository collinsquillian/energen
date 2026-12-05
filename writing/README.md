# writing — all written deliverables for energen

One folder per document, one shared bibliography. Every document builds on its
own with `latexmk` from inside its folder; output goes to that folder's `build/`
(gitignored).

```
writing/
├── shared/
│   └── references.bib     # the single bib for every document — add entries here
├── report/                # final report, format of the midterm and interim reports in two columns (set in main.tex)
│   ├── main.tex           # edit sections/*.tex, not this
│   ├── sections/          # 00_abstract … 07_ai_reflection (the file numbers are older than the section order; see main.tex)
│   ├── figures/           # hand-drawn TikZ figures (fig*.tikz) with PNG previews (fig1_png.sh), and the results
│   │                      # figures fig_*.png written by make_report_assets.py (their .pdf twins are gitignored)
│   ├── tables/            # tab_*.tex, written by figures/make_report_assets.py
│   │                      # (`energen report --paper writing/report` also writes figures and tables here)
│   └── latexmkrc
├── intention/             # 3–5 sentence project intention (course submission)
│   ├── intention.tex
│   └── latexmkrc
├── midterm/               # informal ~2-page mid-term report (course submission)
│   ├── midterm.tex
│   └── latexmkrc
└── interim/               # interim report, same layout as the mid-term report (course submission)
    ├── interim.tex
    ├── fig_architecture.tikz
    ├── measure.py         # measures the saved linear runs into results/interim/ (once, before results.py)
    ├── results.py         # writes fig_landscape.pdf, fig_annealed.pdf (each with a .png preview), numbers.tex
    │                      # (the numbers in the text), numbers.txt (a longer list to check them) and tab_datasets.tex
    └── latexmkrc
```

Shared pieces: the final report reads `../interim/numbers.tex` and the interim figures
`fig_landscape` and `fig_annealed` (the tracked `.png` previews stand in for the `.pdf`s, which are
gitignored); the mid-term and interim reports input TikZ files of `report/figures/` (through `\input@path`).
`references.bib` in `report/`, `midterm/` and `interim/` is a symlink to `shared/references.bib`.

## Build

```bash
(cd writing/report    && latexmk -pdf main.tex)        # -> writing/report/build/main.pdf
(cd writing/intention && latexmk -pdf intention.tex)   # -> writing/intention/build/intention.pdf
(cd writing/midterm   && latexmk -pdf midterm.tex)     # -> writing/midterm/build/midterm.pdf
(cd writing/interim   && latexmk -pdf interim.tex)     # -> writing/interim/build/interim.pdf
uv run python writing/interim/measure.py             # from energen/, once: plain descent and the energy landscapes of the linear runs
uv run python writing/interim/results.py             # from energen/: the interim report's figures and numbers, from the run records
uv run python writing/report/figures/make_report_assets.py   # from energen/: the final report's results figures and tables
```

All four build from a clean checkout. `measure.py`, `results.py` and `make_report_assets.py` need the run
folders they read, which are not in the repository (paths at the top of each script; `experiments/cluster` for
the latter two); they are not needed to build. `numbers.tex` is shared: since 2026-12-05 `results.py` reads the latest cluster runs, so
a rebuilt interim report shows those numbers, not the ones of the version handed in.

Each `latexmkrc` adds `../shared/` to `BIBINPUTS`, so a document cites the shared
bib with a plain `\bibliography{references}`.

## Adding a document

Copy `intention/` as a template (`cp -r intention progress-1`), rename the `.tex`,
update `@default_files` in its `latexmkrc`, and add a line to the tree above.
Planned: `proposal/` (≤500-word scope), `progress-*/` (check-ins), `slides/`
(final presentation).
