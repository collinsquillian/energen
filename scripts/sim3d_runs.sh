# Joint 3D Rotation, Zoom, and 2D Viewport Translation (`Sim(3)`) at 128 x 128 pixels
# (family: rot3d, rot3d.model: sim3 / flat, ModelNet10):
#   Volumetric 3D EBMs (128 px):
#     - sim3d_vol_nodistill_128:    paired without upright logit distillation (matches sim3d_cnn_pairs_128)
#     - sim3d_vol_extrap_128:       flagship strict OOD zoom/shift extrapolation (pose_zoom: 1.3, pose_shift: 3.0)
#     - sim3d_vol_fullpose_128:     unlabelled poses/pairs cover full test range (180 deg / 1.5x / +-6px)
#     - sim3d_vol_wide_128:         32-channel voxel grid (2x voxel capacity, strict OOD extrapolation)
#     - sim3d_vol_nce_only_128:     fast ablation (nce: 1.0, rank: 0.0)
#     - sim3d_vol_extrap_128_long:  72,000-step convergence run
#   Varied & Fair Flat CNN Baselines (128 px, 6-D pose regression head):
#     - sim3d_cnn_usual_128:        ERM on labelled canonical in-span views only (128 labelled views/step)
#     - sim3d_cnn_pairs_128:        + SimCLR contrastive pairs + 6-D pose regression (no distillation)
#     - sim3d_cnn_spans_128:        + upright-pair logit distillation on in-span zoom/shift (matches extrap_128)
#     - sim3d_cnn_fullpose_128:     + upright-pair logit distillation on full 1.5x / +-6px poses (matches fullpose_128)
#     - sim3d_cnn_every_pose_128:   oracle upper bar labelled across full 180 deg / 1.5x / +-6px range
# scripts/launch_all.sh launches the same eleven runs and the four CLIP jobs from its own list (scripts/paper_suite.py,
# SIM3D_TRAINS and SIM3D_CLIPS; `--sim3d` for this block alone). This file is read by tests/test_sim3d.py and, by hand,
# by submit_paper.sh and slurm_test.sh like scripts/rot3d_runs.sh: RUNS_FILE=scripts/sim3d_runs.sh bash scripts/submit_paper.sh
RUNS=(sim3d_vol_nodistill_128
      sim3d_vol_extrap_128
      sim3d_vol_fullpose_128
      sim3d_vol_wide_128
      sim3d_vol_nce_only_128
      sim3d_vol_extrap_128_long
      sim3d_cnn_usual_128
      sim3d_cnn_pairs_128
      sim3d_cnn_spans_128
      sim3d_cnn_fullpose_128
      sim3d_cnn_every_pose_128)

# CLIP baselines on the same 128 px Sim(3) test views. Not read by submit_paper.sh (it trains RUNS only); launch_all.sh
# runs them as array tasks, and by hand: sbatch scripts/slurm_clip.sh configs/<name>.yaml [seed]
CLIP_RUNS=(clip_b32_sim3d_128
           clip_b32_sim3d_128_probe
           clip_l14_sim3d_128
           clip_l14_sim3d_128_probe)

EVALS=()

TIME="${TIME:-2-00:00:00}"

CHECK_STEPS=10

REPORT=(--results results/sim3d)
