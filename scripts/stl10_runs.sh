# The models and baselines that were run on CIFAR-10, on photos that exist at a higher resolution:
# STL-10 (96 x 96, nine of CIFAR-10's ten kinds of object, 5,000 labelled training images) read at 32, 64
# and 96 pixels. Does a model read photos better when they have more pixels?
#   annealed model, supervised and less supervised, and its two plain CNN baselines (same views; every pose),
#     each with the annealed model's own network (plain) and with a residual network (resnet): 4 x 2 x 3 runs
#   linear latent model, supervised and less supervised, and its plain CNN baseline: 3 x 3 runs
# configs/<run>_<net><size>_stl10.yaml and configs/<run>_<size>_stl10.yaml: each its CIFAR-10 config with the
# lines marked "STL-10" changed. Left out: the CNN baselines on the annealed network's inputs.
# The paper reads only runs among the 18 of these that scripts/launch_all.sh launches (scripts/paper_suite.py):
# the annealed runs with the residual network, and with the plain one annealed_supervised and cnn_annealed_views;
# no linear run.
# For submit_paper.sh, on the login node, inside energen/:
#   uv sync
#   uv run --no-sync python -I ebm/fetch.py --root ./data stl10     # once: 2.6 GB, of which 360 MB are unpacked
#   PLAN=1 RUNS_FILE=scripts/stl10_runs.sh bash scripts/submit_paper.sh    # what would be submitted
#   RUNS_FILE=scripts/stl10_runs.sh bash scripts/submit_paper.sh           # 99 trainings (seeds 0 1 2), 48 evaluations, 1 report
#   RUNS_FILE=scripts/stl10_runs.sh bash scripts/submit_paper.sh 0         # one seed first: 33 trainings
# The report goes to results/stl10/ only. Read its tables along a run: the same photos and the same network
# at three sizes. Not to be read against CIFAR-10, which has ten times the labelled images.
#
# Time and memory: the annealed model with the residual network at 96 pixels takes 18 GB at its batch of
# 128 (measured on a workstation; an L4 has 24) and took 1.35 s a step on the cluster, about 4.5 hours for
# its 12,000 steps; its evaluation from four starts may need more than the 4 hours of scripts/slurm_eval.sh.
# Both limits are set here: a day for a training (scripts/slurm_job.sh alone asks for 2 days) and 8 hours
# for an evaluation; a training that still runs out of time resumes from its checkpoint when
# this is launched again. Should that run not fit the GPU, halve its batch and hard
# (annealed.batch: 64, annealed.hard: 16) in the two configs *_resnet96_stl10 of the annealed model and in
# their two baselines, which read the same batch.
TIME="${TIME:-1-00:00:00}"            # of a training
EVAL_TIME="${EVAL_TIME:-08:00:00}"    # of an evaluation
RUNS=(annealed_supervised_plain32_stl10 annealed_supervised_plain64_stl10 annealed_supervised_plain96_stl10 annealed_supervised_resnet32_stl10 annealed_supervised_resnet64_stl10 annealed_supervised_resnet96_stl10
      annealed_less_supervised_plain32_stl10 annealed_less_supervised_plain64_stl10 annealed_less_supervised_plain96_stl10 annealed_less_supervised_resnet32_stl10 annealed_less_supervised_resnet64_stl10 annealed_less_supervised_resnet96_stl10
      cnn_annealed_views_plain32_stl10 cnn_annealed_views_plain64_stl10 cnn_annealed_views_plain96_stl10 cnn_annealed_views_resnet32_stl10 cnn_annealed_views_resnet64_stl10 cnn_annealed_views_resnet96_stl10   # plain CNN baselines: the same views
      cnn_annealed_views_every_pose_plain32_stl10 cnn_annealed_views_every_pose_plain64_stl10 cnn_annealed_views_every_pose_plain96_stl10 cnn_annealed_views_every_pose_resnet32_stl10 cnn_annealed_views_every_pose_resnet64_stl10 cnn_annealed_views_every_pose_resnet96_stl10   # every tested pose
      linear_supervised_32_stl10 linear_supervised_64_stl10 linear_supervised_96_stl10
      linear_less_supervised_32_stl10 linear_less_supervised_64_stl10 linear_less_supervised_96_stl10
      cnn_linear_views_32_stl10 cnn_linear_views_64_stl10 cnn_linear_views_96_stl10)

# "<run>|<arguments of energen eval>": one evaluation of every seed of the run
EVALS=(
  "annealed_supervised_plain32_stl10|"
  "annealed_supervised_plain32_stl10|--starts 4 --pick sum"
  "annealed_supervised_plain64_stl10|"
  "annealed_supervised_plain64_stl10|--starts 4 --pick sum"
  "annealed_supervised_plain96_stl10|"
  "annealed_supervised_plain96_stl10|--starts 4 --pick sum"
  "annealed_supervised_resnet32_stl10|"
  "annealed_supervised_resnet32_stl10|--starts 4 --pick sum"
  "annealed_supervised_resnet64_stl10|"
  "annealed_supervised_resnet64_stl10|--starts 4 --pick sum"
  "annealed_supervised_resnet96_stl10|"
  "annealed_supervised_resnet96_stl10|--starts 4 --pick sum"
  "annealed_less_supervised_plain32_stl10|"
  "annealed_less_supervised_plain32_stl10|--starts 4 --pick sum"
  "annealed_less_supervised_plain64_stl10|"
  "annealed_less_supervised_plain64_stl10|--starts 4 --pick sum"
  "annealed_less_supervised_plain96_stl10|"
  "annealed_less_supervised_plain96_stl10|--starts 4 --pick sum"
  "annealed_less_supervised_resnet32_stl10|"
  "annealed_less_supervised_resnet32_stl10|--starts 4 --pick sum"
  "annealed_less_supervised_resnet64_stl10|"
  "annealed_less_supervised_resnet64_stl10|--starts 4 --pick sum"
  "annealed_less_supervised_resnet96_stl10|"
  "annealed_less_supervised_resnet96_stl10|--starts 4 --pick sum"
  "cnn_annealed_views_plain32_stl10|"
  "cnn_annealed_views_plain64_stl10|"
  "cnn_annealed_views_plain96_stl10|"
  "cnn_annealed_views_resnet32_stl10|"
  "cnn_annealed_views_resnet64_stl10|"
  "cnn_annealed_views_resnet96_stl10|"
  "cnn_annealed_views_every_pose_plain32_stl10|"
  "cnn_annealed_views_every_pose_plain64_stl10|"
  "cnn_annealed_views_every_pose_plain96_stl10|"
  "cnn_annealed_views_every_pose_resnet32_stl10|"
  "cnn_annealed_views_every_pose_resnet64_stl10|"
  "cnn_annealed_views_every_pose_resnet96_stl10|"
  "linear_supervised_32_stl10|"
  "linear_supervised_32_stl10|--references exemplars"
  "linear_supervised_64_stl10|"
  "linear_supervised_64_stl10|--references exemplars"
  "linear_supervised_96_stl10|"
  "linear_supervised_96_stl10|--references exemplars"
  "linear_less_supervised_32_stl10|"
  "linear_less_supervised_64_stl10|"
  "linear_less_supervised_96_stl10|"
  "cnn_linear_views_32_stl10|"
  "cnn_linear_views_64_stl10|"
  "cnn_linear_views_96_stl10|"
)

REPORT=(--results results/stl10)
