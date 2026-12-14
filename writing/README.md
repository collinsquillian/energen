# writing

The written deliverables of the project, one folder per document, and one bibliography for all of
them (`shared/references.bib`; the `references.bib` in `report/`, `interim/` and `midterm/` are
symlinks to it, for builds without latexmk). Each document builds on its own from inside its folder
with `latexmk -pdf <name>.tex`; the PDF lands in that folder's `build/`. Two PDFs are tracked: the final
report (`report/main.pdf`) and its slides (`report/slides/slides.pdf`). Other PDFs and `build/` are not, so
the tracked PNG of every data figure stands in for its PDF in a fresh checkout.

```
writing/
├── proposal/    proposal.md: the project proposal
├── intention/   intention.tex: the project intention statement
├── midterm/     midterm.tex: the mid-term report
├── interim/     interim.tex: the interim report, with its own figures (fig_*.png, fig_architecture.tikz),
│                numbers (numbers.tex), kept as generated on 5 December 2026
├── report/      the final report: main.tex, sections/, figures/, tables/; demo/ holds the demo video;
│                slides/ holds the presentation
└── shared/      references.bib
```

**Proposal** (`proposal/proposal.md`, 16 October 2026). The scope as first proposed (adversarial viewpoints as a
probe); the project took another course, and nothing of the proposal's plan is a claim of the final report.

**Intention statement** (`intention/`, 16 October 2026). The three paragraphs that stated what the
project set out to do. `latexmk -pdf intention.tex` → `intention/build/intention.pdf`.

**Mid-term report** (`midterm/`, 13 November 2026). The question, the plan, and an excerpt of the
method as it was drafted then. Its three drawings are kept in its folder as they were then (the final
report has redrawn them), so it builds as it was handed in. `latexmk -pdf midterm.tex` →
`midterm/build/midterm.pdf`.

**Interim report** (`interim/`, 5 December 2026). Smoothed descent for the linear model and the first
learned landscapes. Its numbers and two data figures were generated from the cluster runs of that day and
are kept as they were; a few differ by a few tenths from the final report's, which supersede them. `latexmk -pdf interim.tex` → `interim/build/interim.pdf`.

**Final report** (`report/`, December 2026). `main.tex` sets the layout and inputs `sections/*.tex`;
edit the sections. Its tables, number macros (`figures/numbers*.tex`) and data figures are generated
from the records of the runs; the generated files are tracked, so the report builds on its own.
`latexmk -pdf main.tex` → `report/build/main.pdf`. To regenerate them, run `bash analysis/rebuild.sh` from the repository root (see [`analysis/README.md`](../analysis/README.md)).

**Demo video** (`report/demo/demo_video.mp4`, 100 seconds, no sound). Three demonstrations: digits far outside
the training range turned back by the descent and then classified, the same for objects in 3D, and the loop
the embedding of a spinning object traces.

**Slides** (`report/slides/`, presentation of 7 December 2026). How to show or export the deck is
described in that folder; its numbers are those of the day of the presentation.

The earlier documents are kept as they were at their dates, which their title blocks print; where they
differ from the final report, the final report holds.
