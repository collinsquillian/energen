# Objects under 3D rotation with the volumetric latent (family: rot3d, rot3d.model: vol, ModelNet10): the view
# lifted into an 8 x 8 x 8 grid of features, turned by trilinear resampling, read by an energy head that does not
# depend on the heading about the vertical, and decoded back to views. Against the latent model of rot3d_runs.sh.
# Not in the paper.
#   - vol3d_128, vol3d_distill_128:      counterparts of rot3d_latent_rank_128 and rot3d_latent_distill_rank_128
#   - vol3d_distill_32:                  the same on views of 32 pixels
#   - vol3d_distill_nce_only_128:        pose InfoNCE without the ranking (rank: 0)
#   - vol3d_distill_rank_only_128:       the ranking without the pose InfoNCE (nce: 0), the objective of the latent model
#   - vol3d_distill_decode64_128:        views decoded at 64 x 64 (per_area: true)
#   - vol3d_distill_wide_128:            32 feature channels in the grid instead of 16
#   - vol3d_distill_128_long:            three times the length (72,000 steps, evaluated every 6,000 steps)
# Sourced by submit_paper.sh and slurm_test.sh like scripts/rot3d_runs.sh; a run is configs/<name>.yaml.
RUNS=(vol3d_128 vol3d_distill_128
      vol3d_distill_32
      vol3d_distill_nce_only_128 vol3d_distill_rank_only_128
      vol3d_distill_decode64_128 vol3d_distill_wide_128
      vol3d_distill_128_long)

# evaluated at the end of training (and every eval_every steps along the way into metrics.jsonl), as every rot3d run
EVALS=()

# The time limit of a training: a day (held to what the partition allows by submit_paper.sh; a run that reaches
# the limit resumes from checkpoints/last.pt when the list is launched again).
TIME="${TIME:-1-00:00:00}"

# steps of a run in the short smoke check (scripts/slurm_test.sh, 10 min max)
CHECK_STEPS=10

# where `energen report` writes: results/vol3d/tables/rot3d_val.{tex,txt}
REPORT=(--results results/vol3d)
