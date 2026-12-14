#!/bin/bash
# ModelNet10 meshes -> clouds of surface points (65,536 per object: enough for views of 128 pixels),
# once, for the rot3d runs. Numpy only, eight processes, a few minutes. scripts/launch_all.sh submits
# it when the clouds are missing, after downloading the meshes on the login node:
#   python -I ebm/fetch.py --root ./data modelnet10
#   sbatch scripts/slurm_rot3d_data.sh
#SBATCH --job-name=energen-rot3d-data
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"    # uv

.venv/bin/python -m ebm.rot3d.prep --root ./data --points "${POINTS:-65536}" --workers 8
