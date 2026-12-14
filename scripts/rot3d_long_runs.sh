# Objects under 3D rotation at ten times the length (240,000 steps, views of 128 pixels), to see where
# the comparison converges: the latent model without and with the ranking of resting poses, each without
# and with self-training, and the four feed-forward baselines, all equally long. Every run writes the test
# on held-out objects every 10,000 steps into its metrics.jsonl (val_*). Not in the paper.
# Sourced by submit_paper.sh and slurm_test.sh like scripts/rot3d_runs.sh; a run is configs/<name>.yaml.
RUNS=(rot3d_latent_128_long rot3d_latent_rank_128_long                    # the model; with the ranking
      rot3d_latent_distill_128_long rot3d_latent_distill_rank_128_long    # the same two with self-training on pairs
      rot3d_cnn_usual_128_long rot3d_cnn_pairs_128_long                   # baselines: labels only; the model's pairs and poses
      rot3d_cnn_pairs_distill_128_long rot3d_cnn_every_pose_128_long)     # with its self-training; labels on every pose

# evaluated at the end of training, as every rot3d run
EVALS=()

# The time limit of a training job (scripts/slurm_job.sh alone asks for 2 days). On an L4 a step of the latent
# model at this size takes about a third of a second and the ranking nearly doubles it: about a day without
# and a day and a half with it. submit_paper.sh holds the limit to what the partition allows; a training that
# runs out of time resumes from its last checkpoint when the list is launched again.
#   TIME=1-00:00:00 RUNS_FILE=scripts/rot3d_long_runs.sh bash scripts/submit_paper.sh     # another limit
TIME="${TIME:-3-00:00:00}"

# steps of a run in the short check (scripts/slurm_test.sh, 10 min max)
CHECK_STEPS=10

# where `energen report` writes: results/rot3d_long/tables/rot3d_val.{tex,txt}
REPORT=(--results results/rot3d_long)
