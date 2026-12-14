"""The measure stage: what the report shows beyond the runs' own evaluation records. Each step is a module run by
itself, one after the other (the Mac's memory allows one model evaluation at a time); `bash analysis/rebuild.sh --full`
runs them all, `bash analysis/rebuild.sh <step>` one.

    uv run python -m analysis.measure.image_runs       -> analysis/inputs/measurements/image_runs/
    uv run python -m analysis.measure.psychophysics    -> .../psychophysics.npz
    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m analysis.measure.geometry    -> .../geometry.npz
    uv run python -m analysis.measure.loops            -> .../loops.npz
    uv run python -m analysis.measure.cards            -> .../cards.npz (after loops)

They read the checkpoints and configs of the runs under experiments/ and the datasets under data/, and always measure
anew. Every draw is seeded; on the same machine a step writes the same bytes again.
"""
