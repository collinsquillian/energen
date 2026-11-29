# Objects under 3D rotation (family: rot3d, ModelNet10): the latent model with and without
# self-training and its four feed-forward baselines, each on views of 32 and of 128 pixels;
# and the latent model with the ranking of resting poses (rot3d.rank), on views of 128 pixels.
# The same at ten times the length: scripts/rot3d_long_runs.sh.
# Sourced by submit_paper.sh and slurm_test.sh like scripts/paper_runs.sh; a run is configs/<name>.yaml.
RUNS=(rot3d_latent rot3d_latent_distill                           # the model; with self-training on pairs
      rot3d_cnn_usual rot3d_cnn_pairs rot3d_cnn_pairs_distill     # baselines: labels only; the model's pairs and poses; and its self-training
      rot3d_cnn_every_pose                                        # labels on every pose: the upper bar
      rot3d_latent_128 rot3d_latent_distill_128                   # the same six on views of 128 pixels
      rot3d_cnn_usual_128 rot3d_cnn_pairs_128 rot3d_cnn_pairs_distill_128
      rot3d_cnn_every_pose_128
      rot3d_latent_rank_128 rot3d_latent_distill_rank_128)        # the model with the ranking of resting poses, six starts from the fourth level

# A rot3d run is evaluated at the end of its training (held-out objects of the training split;
# the official test objects are not touched yet), so there is no separate evaluation.
EVALS=()

# steps of a run in the short check (scripts/slurm_test.sh): fourteen runs, eight of them on large views
CHECK_STEPS=200

# where `energen report` writes: results/rot3d/tables/rot3d_val.{tex,txt}
REPORT=(--results results/rot3d)
