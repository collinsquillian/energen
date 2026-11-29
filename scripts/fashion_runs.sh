# The runs of the paper on FashionMNIST: configs/<name>_fashion.yaml, each its MNIST config
# with only the dataset changed, and the same test evaluations. For submit_paper.sh:
#   uv run energen data --config configs/linear_supervised_fashion.yaml   # once, on the login node
#   RUNS_FILE=scripts/fashion_runs.sh bash scripts/submit_paper.sh
# The report goes to results/fashion/ only: its file names are those of the MNIST report,
# which writing/report/ holds.
# The models and their baselines only: the reach and share curves are run on MNIST and KMNIST.
RUNS=(linear_supervised_fashion linear_less_supervised_fashion annealed_supervised_fashion annealed_less_supervised_fashion
      cnn_linear_views_fashion cnn_annealed_views_fashion cnn_annealed_views_every_pose_fashion   # plain CNN baselines
      cnn_annealed_inputs_pose_fashion cnn_annealed_inputs_labelled_fashion)   # on the annealed network's inputs: the matched CNN, and every input labelled

# "<run>|<arguments of energen eval>": one evaluation of every seed of the run
EVALS=(
  "linear_supervised_fashion|"
  "linear_supervised_fashion|--references exemplars"     # the supervised encoder read against labelled exemplars
  "linear_less_supervised_fashion|"
  "annealed_supervised_fashion|"
  "annealed_supervised_fashion|--starts 4 --pick sum"    # four starts round the circle
  "annealed_less_supervised_fashion|"
  "annealed_less_supervised_fashion|--starts 4 --pick sum"
  "cnn_linear_views_fashion|"
  "cnn_annealed_views_fashion|"
  "cnn_annealed_views_every_pose_fashion|"
  "cnn_annealed_inputs_pose_fashion|"
  "cnn_annealed_inputs_labelled_fashion|"
)

REPORT=(--results results/fashion)
