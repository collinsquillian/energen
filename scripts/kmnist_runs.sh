# The runs of the paper on KMNIST: configs/<name>_kmnist.yaml, each its MNIST config
# with only the dataset changed, and the same test evaluations. For submit_paper.sh:
#   uv run energen data --config configs/linear_supervised_kmnist.yaml   # once, on the login node
#   RUNS_FILE=scripts/kmnist_runs.sh bash scripts/submit_paper.sh
# The report goes to results/kmnist/: its file names are those of the MNIST report, so it needs
# a folder of its own. The paper reads models and baselines of this list, none of the reach and share
# curves (scripts/launch_all.sh does not launch them on KMNIST).
RUNS=(linear_supervised_kmnist linear_less_supervised_kmnist annealed_supervised_kmnist annealed_less_supervised_kmnist
      cnn_linear_views_kmnist cnn_annealed_views_kmnist cnn_annealed_views_every_pose_kmnist   # plain CNN baselines
      cnn_annealed_inputs_pose_kmnist cnn_annealed_inputs_labelled_kmnist   # on the annealed network's inputs: the matched CNN, and every input labelled
      annealed_supervised_reach1x_kmnist annealed_supervised_reach1_125x_kmnist annealed_supervised_reach1_25x_kmnist   # how far pose reaches, one descent rising with it
      annealed_supervised_reach1_375x_kmnist annealed_supervised_reach1_5x_kmnist annealed_supervised_reach1_625x_kmnist
      annealed_supervised_reach1_75x_kmnist annealed_supervised_reach1_875x_kmnist annealed_supervised_reach2x_kmnist
      annealed_supervised_reach2_5x_kmnist
      annealed_supervised_reach2x_beyond0_kmnist annealed_supervised_reach2x_beyond1_kmnist annealed_supervised_reach2x_beyond2_5_kmnist   # how many inputs lie beyond the spans, at a reach of 2
      annealed_supervised_reach2x_beyond5_kmnist annealed_supervised_reach2x_beyond10_kmnist annealed_supervised_reach2x_beyond15_kmnist
      annealed_supervised_reach2x_beyond50_kmnist
      cnn_annealed_inputs_pose_reach1x_kmnist cnn_annealed_inputs_pose_reach2x_beyond50_kmnist)   # the matched CNN at the ends only: nothing beyond the spans, half beyond

# "<run>|<arguments of energen eval>": one evaluation of every seed of the run
EVALS=(
  "linear_supervised_kmnist|"
  "linear_supervised_kmnist|--references exemplars"     # the supervised encoder read against labelled exemplars
  "linear_less_supervised_kmnist|"
  "annealed_supervised_kmnist|"
  "annealed_supervised_kmnist|--starts 4 --pick sum"    # four starts round the circle
  "annealed_less_supervised_kmnist|"
  "annealed_less_supervised_kmnist|--starts 4 --pick sum"
  "cnn_linear_views_kmnist|"
  "cnn_annealed_views_kmnist|"
  "cnn_annealed_views_every_pose_kmnist|"
  "cnn_annealed_inputs_pose_kmnist|"
  "cnn_annealed_inputs_labelled_kmnist|"
  "annealed_supervised_reach1x_kmnist|"
  "annealed_supervised_reach1x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_125x_kmnist|"
  "annealed_supervised_reach1_125x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_25x_kmnist|"
  "annealed_supervised_reach1_25x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_375x_kmnist|"
  "annealed_supervised_reach1_375x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_5x_kmnist|"
  "annealed_supervised_reach1_5x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_625x_kmnist|"
  "annealed_supervised_reach1_625x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_75x_kmnist|"
  "annealed_supervised_reach1_75x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach1_875x_kmnist|"
  "annealed_supervised_reach1_875x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_kmnist|"
  "annealed_supervised_reach2x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2_5x_kmnist|"
  "annealed_supervised_reach2_5x_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond0_kmnist|"
  "annealed_supervised_reach2x_beyond0_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond1_kmnist|"
  "annealed_supervised_reach2x_beyond1_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond2_5_kmnist|"
  "annealed_supervised_reach2x_beyond2_5_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond5_kmnist|"
  "annealed_supervised_reach2x_beyond5_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond10_kmnist|"
  "annealed_supervised_reach2x_beyond10_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond15_kmnist|"
  "annealed_supervised_reach2x_beyond15_kmnist|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond50_kmnist|"
  "annealed_supervised_reach2x_beyond50_kmnist|--starts 4 --pick sum"
  "cnn_annealed_inputs_pose_reach1x_kmnist|"
  "cnn_annealed_inputs_pose_reach2x_beyond50_kmnist|"
)

REPORT=(--results results/kmnist)
