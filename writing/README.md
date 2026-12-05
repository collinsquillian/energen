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
│   ├── sections/          # 00_abstract … 06_conclusion
│   ├── figures/           # generated from ../../results/, never hand-edited
│   └── latexmkrc
├── intention/             # 3–5 sentence project intention (course submission)
│   ├── intention.tex
│   └── latexmkrc
├── midterm/               # informal ~2-page mid-term report (course submission)
│   ├── midterm.tex
│   └── latexmkrc
└── interim/               # interim report, same layout as the mid-term report (course submission)
    ├── interim.tex
    ├── measure.py         # measures the saved linear runs into results/interim/ (once, before results.py)
    ├── results.py         # writes fig_landscape.pdf, fig_annealed.pdf, numbers.tex (the numbers in the text) and tab_datasets.tex
    └── latexmkrc
```

## Build

```bash
cd writing/report    && latexmk -pdf main.tex        # -> writing/report/build/main.pdf
cd writing/intention && latexmk -pdf intention.tex   # -> writing/intention/build/intention.pdf
cd writing/midterm   && latexmk -pdf midterm.tex     # -> writing/midterm/build/midterm.pdf
cd writing/interim   && latexmk -pdf interim.tex     # -> writing/interim/build/interim.pdf
uv run python writing/interim/results.py             # from energen/: the interim report's figures and numbers, from the run records
uv run python writing/interim/measure.py             # once, before results.py: plain descent and the energy landscapes of the linear runs
```

Each `latexmkrc` adds `../shared/` to `BIBINPUTS`, so a document cites the shared
bib with a plain `\bibliography{references}`.

## Adding a document

Copy `intention/` as a template (`cp -r intention progress-1`), rename the `.tex`,
update `@default_files` in its `latexmkrc`, and add a line to the tree above.
Planned: `proposal/` (≤500-word scope), `progress-*/` (check-ins), `slides/`
(final presentation).
