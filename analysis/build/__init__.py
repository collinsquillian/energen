"""The build stage: the report's data figures, tables and number macros, from analysis/inputs/ alone.

    uv run python -m analysis.build                      # everything
    uv run python -m analysis.build fig_geometry         # one or several outputs, by file name
    uv run python -m analysis.build.fig_geometry         # the same, the module run by itself

One module per output file, each with `build(report)` that writes into <report>/figures or <report>/tables
(default writing/report). `records` loads the inputs and forms the statistics, `style` holds the shared look.
"""
import matplotlib

matplotlib.use("Agg")
