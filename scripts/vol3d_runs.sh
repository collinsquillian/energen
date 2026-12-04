# Volumetric 3D latent warp (family: rot3d, rot3d.model: vol, ModelNet10): overnight experiment suite
# testing the 8 x 8 x 8 spherical voxel grid + trilinear SO(3) resampling + C12 cylindrical TOP-aligned
# heading-invariant energy head + orthographic view decoder against the algebraic (l=0,1,2) baseline:
#   - vol3d_128, vol3d_distill_128:      direct counterparts of rot3d_latent_rank_128 and rot3d_latent_distill_rank_128
#   - vol3d_distill_32:                  32 x 32 coarse-resolution anchor
#   - vol3d_distill_nce_only_128:        ablation: S^2 pose InfoNCE only (rank: 0.0)
#   - vol3d_distill_rank_only_128:       ablation: pure architecture swap under exact baseline objective (nce: 0.0, rank: 1.0)
#   - vol3d_distill_decode64_128:        ablation: 64 x 64 orthographic reconstruction target (per_area: true)
#   - vol3d_distill_wide_128:            ablation: 32-channel voxel grid (2x voxel capacity, 4.14M params)
#   - vol3d_distill_128_long:            3x overnight convergence run (72,000 steps, evaluated every 6,000 steps)
# Sourced by submit_paper.sh and slurm_test.sh like scripts/rot3d_runs.sh; a run is configs/<name>.yaml.
RUNS=(vol3d_128 vol3d_distill_128
      vol3d_distill_32
      vol3d_distill_nce_only_128 vol3d_distill_rank_only_128
      vol3d_distill_decode64_128 vol3d_distill_wide_128
      vol3d_distill_128_long)

# evaluated at the end of training (and every eval_every steps along the way into metrics.jsonl), as every rot3d run
EVALS=()

# 24h wall-clock limit so the 72,000-step convergence run finishes comfortably overnight (clamped to partition max by submit_paper.sh;
# any run that hits a shorter partition limit resumes cleanly from checkpoints/last.pt when launched again).
TIME="${TIME:-1-00:00:00}"

# steps of a run in the short smoke check (scripts/slurm_test.sh): ~12 minutes total on one GPU
CHECK_STEPS=100

# where `energen report` writes: results/vol3d/tables/rot3d_val.{tex,txt}
REPORT=(--results results/vol3d)
