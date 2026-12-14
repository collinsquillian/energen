# Objects under 3D rotation, zoom and shift (Sim(3)) on views of 128 x 128 pixels (family: rot3d, ModelNet10):
# the volumetric model warped by Sim(3) (rot3d.model: sim3) against feed-forward CNNs (rot3d.model: flat).
# Labels up to 30 degrees of tilt, zoom 1.3 and shift 3 (pixels at the 32-pixel scale); the test reaches 180
# degrees, zoom 1.5 and shift 6.
#   Volumetric model:
#     - sim3d_vol_nodistill_128:    without self-training on upright pairs (counterpart of sim3d_cnn_pairs_128)
#     - sim3d_vol_extrap_128:       the base run: unlabelled pairs only within the labelled zoom and shift
#     - sim3d_vol_fullpose_128:     unlabelled pairs over the whole test range of zoom and shift (1.5, 6 pixels)
#     - sim3d_vol_wide_128:         32 feature channels in the grid instead of 16
#     - sim3d_vol_nce_only_128:     without the ranking of resting poses (rank: 0)
#     - sim3d_vol_extrap_128_long:  sim3d_vol_extrap_128 at three times the length (72,000 steps)
#   Feed-forward CNNs (pose regression head where pairs are used):
#     - sim3d_cnn_usual_128:        labelled views only
#     - sim3d_cnn_pairs_128:        + contrastive pairs and pose regression, no self-training
#     - sim3d_cnn_spans_128:        + self-training on upright pairs within the labelled zoom and shift (as extrap_128)
#     - sim3d_cnn_fullpose_128:     the same over the whole test range of zoom and shift (as fullpose_128)
#     - sim3d_cnn_every_pose_128:   labels at every pose of the test: the upper bar
# scripts/launch_all.sh launches the same eleven runs and the four CLIP configs clip_{b32,l14}_sim3d_128{,_probe}
# from its own list (scripts/paper_suite.py, SIM3D_TRAINS and SIM3D_CLIPS; `--sim3d` for this block alone). This
# file is read by tests/test_sim3d.py and by submit_paper.sh and slurm_test.sh like scripts/rot3d_runs.sh:
#   RUNS_FILE=scripts/sim3d_runs.sh bash scripts/submit_paper.sh
# submit_paper.sh trains RUNS only; a CLIP config by hand: sbatch scripts/slurm_clip.sh configs/<name>.yaml [seed]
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

EVALS=()

TIME="${TIME:-2-00:00:00}"

CHECK_STEPS=10

REPORT=(--results results/sim3d)
