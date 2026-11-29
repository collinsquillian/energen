# The runs of the paper on CIFAR-10: configs/<name>_cifar.yaml, each its MNIST config
# with only the dataset changed, and the same test evaluations. For submit_paper.sh:
#   uv run energen data --config configs/linear_supervised_cifar.yaml   # once, on the login node
#   RUNS_FILE=scripts/cifar_runs.sh bash scripts/submit_paper.sh
# The report goes to results/cifar/ only: its file names are those of the MNIST report,
# which writing/report/ holds.
# The models and their baselines only: the reach and share curves are run on MNIST and KMNIST.
RUNS=(linear_supervised_cifar linear_less_supervised_cifar annealed_supervised_cifar annealed_less_supervised_cifar
      cnn_linear_views_cifar cnn_annealed_views_cifar cnn_annealed_views_every_pose_cifar   # plain CNN baselines
      cnn_annealed_inputs_pose_cifar cnn_annealed_inputs_labelled_cifar)   # on the annealed network's inputs: the matched CNN, and every input labelled

# "<run>|<arguments of energen eval>": one evaluation of every seed of the run
EVALS=(
  "linear_supervised_cifar|"
  "linear_supervised_cifar|--references exemplars"     # the supervised encoder read against labelled exemplars
  "linear_less_supervised_cifar|"
  "annealed_supervised_cifar|"
  "annealed_supervised_cifar|--starts 4 --pick sum"    # four starts round the circle
  "annealed_less_supervised_cifar|"
  "annealed_less_supervised_cifar|--starts 4 --pick sum"
  "cnn_linear_views_cifar|"
  "cnn_annealed_views_cifar|"
  "cnn_annealed_views_every_pose_cifar|"
  "cnn_annealed_inputs_pose_cifar|"
  "cnn_annealed_inputs_labelled_cifar|"
)

REPORT=(--results results/cifar)
