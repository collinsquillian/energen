# The runs of the paper and the test evaluations it reports. Sourced by submit_paper.sh
# and slurm_test.sh (RUNS_FILE=<another list> picks another); a run is configs/<name>.yaml.
RUNS=(linear_supervised linear_less_supervised annealed_supervised annealed_less_supervised
      cnn_linear_views cnn_annealed_views cnn_annealed_views_every_pose   # plain CNN baselines
      cnn_annealed_inputs_pose cnn_annealed_inputs_labelled   # on the annealed network's inputs: the matched CNN, and every input labelled
      annealed_supervised_reach1x annealed_supervised_reach1_125x annealed_supervised_reach1_25x   # how far pose reaches, one descent rising with it
      annealed_supervised_reach1_375x annealed_supervised_reach1_5x annealed_supervised_reach1_625x
      annealed_supervised_reach1_75x annealed_supervised_reach1_875x annealed_supervised_reach2x
      annealed_supervised_reach2_5x
      annealed_supervised_reach2x_beyond0 annealed_supervised_reach2x_beyond1 annealed_supervised_reach2x_beyond2_5   # how many inputs lie beyond the spans, at a reach of 2
      annealed_supervised_reach2x_beyond5 annealed_supervised_reach2x_beyond10 annealed_supervised_reach2x_beyond15
      annealed_supervised_reach2x_beyond50
      cnn_annealed_inputs_pose_reach1x cnn_annealed_inputs_pose_reach2x_beyond50)   # the matched CNN at the ends only: nothing beyond the spans, half beyond

# "<run>|<arguments of energen eval>": one evaluation of every seed of the run
EVALS=(
  "linear_supervised|"
  "linear_supervised|--references exemplars"     # the supervised encoder read against labelled exemplars
  "linear_less_supervised|"
  "annealed_supervised|"
  "annealed_supervised|--starts 4 --pick sum"    # four starts round the circle
  "annealed_less_supervised|"
  "annealed_less_supervised|--starts 4 --pick sum"
  "cnn_linear_views|"
  "cnn_annealed_views|"
  "cnn_annealed_views_every_pose|"
  "cnn_annealed_inputs_pose|"
  "cnn_annealed_inputs_labelled|"
  "annealed_supervised_reach1x|"
  "annealed_supervised_reach1x|--starts 4 --pick sum"
  "annealed_supervised_reach1_125x|"
  "annealed_supervised_reach1_125x|--starts 4 --pick sum"
  "annealed_supervised_reach1_25x|"
  "annealed_supervised_reach1_25x|--starts 4 --pick sum"
  "annealed_supervised_reach1_375x|"
  "annealed_supervised_reach1_375x|--starts 4 --pick sum"
  "annealed_supervised_reach1_5x|"
  "annealed_supervised_reach1_5x|--starts 4 --pick sum"
  "annealed_supervised_reach1_625x|"
  "annealed_supervised_reach1_625x|--starts 4 --pick sum"
  "annealed_supervised_reach1_75x|"
  "annealed_supervised_reach1_75x|--starts 4 --pick sum"
  "annealed_supervised_reach1_875x|"
  "annealed_supervised_reach1_875x|--starts 4 --pick sum"
  "annealed_supervised_reach2x|"
  "annealed_supervised_reach2x|--starts 4 --pick sum"
  "annealed_supervised_reach2_5x|"
  "annealed_supervised_reach2_5x|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond0|"
  "annealed_supervised_reach2x_beyond0|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond1|"
  "annealed_supervised_reach2x_beyond1|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond2_5|"
  "annealed_supervised_reach2x_beyond2_5|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond5|"
  "annealed_supervised_reach2x_beyond5|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond10|"
  "annealed_supervised_reach2x_beyond10|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond15|"
  "annealed_supervised_reach2x_beyond15|--starts 4 --pick sum"
  "annealed_supervised_reach2x_beyond50|"
  "annealed_supervised_reach2x_beyond50|--starts 4 --pick sum"
  "cnn_annealed_inputs_pose_reach1x|"
  "cnn_annealed_inputs_pose_reach2x_beyond50|"
)

# where `energen report` writes: results/ and a copy into the paper
REPORT=(--paper writing/report)
