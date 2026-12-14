#!/bin/bash
# The report job of scripts/launch_all.sh: `scripts/paper_suite.py report`, the overview figures and tables
# (`energen report`) of every block of the suite whose runs are evaluated, into results/ (MNIST) and
# results/<block>/. The paper's own numbers, tables and figures come from analysis/rebuild.sh (scripts/README.md).
#SBATCH --job-name=energen-report
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:45:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
echo "node=$(hostname)"
.venv/bin/python scripts/paper_suite.py report "$@"
