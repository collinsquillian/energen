# Project proposal

*Proposal of 16 October 2026, kept as written then (limit: 500 words without references). The project took another
course: the final report (`../report/main.pdf`) says what was built and found.*

**Working title:** Concepts That Resist Perturbation: Energy-Based Models for
Robust Viewpoint Generalization.

## Motivation

Human vision generalizes to novel viewpoints, categories, and nuisances far more
gracefully than current networks, which fail on small, *in-distribution* changes to
camera pose and lighting. We ask whether **energy-based models (EBMs)** — which learn
an unnormalized density over inputs rather than a discriminative boundary — generalize
better, and whether lightweight architectural tweaks widen that advantage. Thesis:
good generalization means learning **concepts that are hard to perturb**.

## Operationalization: viewpoint invariance as the test vehicle

We use **viewpoint invariance** to operationalize generalization because it is
(i) precisely parameterizable (camera azimuth/elevation, lighting), (ii) tied to a
documented human–machine gap, and (iii) admits ground-truth perturbations.
Generalization is scored as the *stability* of a model's decision-relevant structure
across viewpoint — not merely in-distribution accuracy.

## Plan: 2D first, then 3D

1. **2D transformations** (in-plane rotation, translation, scale) — cheap on the
   laptop; establish baselines and validate the EBM tweaks quickly.
2. **3D viewpoint** (out-of-plane pose, camera position, lighting) from rendered
   scenes — scaled on the L4 cluster.

## Adversarial viewpoints → stable view-angle windows

Beyond average accuracy, we **probe with adversarial viewpoints**: search the
viewpoint manifold (gradient-free, CMA-style) for nearby camera angles that flip a
prediction. This quantifies each concept's **stable view-angle window** — the
contiguous range of poses over which the decision holds — a direct, interpretable
measure of "hard-to-perturb." We compare baseline vs. tweaked EBMs, and EBMs vs.
discriminative baselines, on window size under matched search budgets.

## Mental rotation as a test-time signature

We train an EBM jointly over **image, class, and transformation parameter**
(e.g. rotation angle on MNIST), so the transformation is an explicit variable the
model can search over. At test time we watch inference *do* the rotation: Langevin
descent over the transform variable should trace an angle trajectory, and the number
of steps to converge should grow with angular disparity — the Shepard–Metzler
reaction-time signature. This yields a behavioral prediction, not just an accuracy
number, and connects the perturbation-stability thesis to iterative inference
(cf. gated Boltzmann machines; "mental rotation by optimizing transforming distance").

**Baselines for this experiment:** (i) a simple **feed-forward** conditional net
trained on the same (image, class, transform) triples, one-shot; (ii) a **recurrent**
net that applies small transformation steps and composes them. This separates the
benefit of the energy formulation from the benefit of iterative inference alone.

**OOD generalization:** hold out angle ranges at training time (unseen angles), then
transfer to datasets beyond MNIST (FashionMNIST, then rendered 3D views) to test
whether the learned transform variable generalizes across content.

## Baselines (note)

We compare against architectures that handle viewpoint *statically* rather than by
traversal: (i) **Spatial Transformer Networks (STN)** — a learned module that predicts
and *undoes* an input transformation in a single feed-forward warp (canonicalizes pose
before classification), the closest existing analogue to our energy-traversal idea but
non-iterative and non-inspectable; and (ii) **Group-Equivariant CNNs** (G-CNNs and
their steerable/E(2) variants) — a model class with rotation/reflection equivariance
baked into the architecture. Contrast: these bake in invariance implicitly, whereas our
EBM treats viewpoint as an *explicit variable it searches over*, yielding both a
prediction and a recovered pose.

## Intended contributions

- Frame generalization as perturbation-stability, measured by stable view-angle
  windows.
- Architectural tweaks to EBMs for smoother, harder-to-perturb energy landscapes over
  viewpoint.
- A 2D→3D evaluation protocol with adversarial-viewpoint probing.

## Open questions

- Do EBMs' wide energy basins translate into wider view-angle windows?
- Does 2D stability predict 3D stability?

## Additional directions (ideas)

- **Covariate-shift / corruption generalization.** Use energy-as-typicality on standard
  corruption suites (MNIST-C, CIFAR-10-C): does a smoother energy landscape yield both
  better shift/OOD detection *and* higher accuracy under corruption vs. matched
  discriminative baselines? Fills a gap the EBM literature leaves open.
- **Low-resource regime.** Test whether the EBM's generative term helps most with few
  labels (cf. ST-JEM: +3% at 4k CIFAR-10 labels) — the setting where a defensible EBM
  advantage over discriminative baselines is most likely.

## References

### A. The behavioral effect (mental rotation in humans and monkeys)

- R. N. Shepard, J. Metzler. *Mental rotation of three-dimensional objects.* Science
  171(3972), 701–703 (1971). doi:10.1126/science.171.3972.701
- L. A. Cooper, R. N. Shepard. *Chronometric studies of the rotation of mental images.*
  In W. G. Chase (ed.), Visual Information Processing, Academic Press, 75–176 (1973).
- M. A. Just, P. A. Carpenter. *Eye fixations and cognitive processes.* Cognitive
  Psychology 8(4), 441–480 (1976). doi:10.1016/0010-0285(76)90015-3
- G. E. Hinton. *Some demonstrations of the effects of structural descriptions in mental
  imagery.* Cognitive Science 3(3), 231–250 (1979). doi:10.1207/s15516709cog0303_3
- A. P. Georgopoulos, J. T. Lurito, M. Petrides, A. B. Schwartz, J. T. Massey. *Mental
  rotation of the neuronal population vector.* Science 243(4888), 234–236 (1989).
  doi:10.1126/science.2911737
- J. M. Zacks. *Neuroimaging studies of mental rotation: a meta-analysis and review.*
  Journal of Cognitive Neuroscience 20(1), 1–19 (2008). doi:10.1162/jocn.2008.20013

### B. Transformation-learning models (Boltzmann / gated era)

- M. Seibert, A. M. Waxman. *Learning aspect graph representations from view sequences.*
  NeurIPS 2 (1989).
- R. Memisevic, G. E. Hinton. *Unsupervised learning of image transformations.* CVPR
  (2007). doi:10.1109/CVPR.2007.383036
- R. Memisevic, G. E. Hinton. *Learning to represent spatial transformations with
  factored higher-order Boltzmann machines.* Neural Computation 22(6), 1473–1492 (2010).
  doi:10.1162/neco.2010.01-09-953
- G. E. Hinton, A. Krizhevsky, S. D. Wang. *Transforming auto-encoders.* ICANN (2011).
  doi:10.1007/978-3-642-21735-7_6
- R. Memisevic. *Learning to relate images.* IEEE TPAMI 35(8), 1829–1846 (2013).
  arXiv:1110.0107. doi:10.1109/TPAMI.2013.53
- O. Sigaud, C. Masson, D. Filliat, F. Stulp. *Gated networks: an inventory.*
  arXiv:1512.03201 (2015).

### C. Models built to reproduce mental rotation

- W. Ding, G. W. Taylor. *"Mental rotation" by optimizing transforming distance.*
  arXiv:1406.3010 (2014).
- J. Yang, S. Reed, M.-H. Yang, H. Lee. *Weakly-supervised disentangling with recurrent
  transformations for 3D view synthesis.* NeurIPS 28 (2015). arXiv:1601.00706
- J. L. McKinstry, J. G. Fleischer, Y. Chen, W. E. Gall, G. M. Edelman. *Imagery may
  arise from associations formed through sensory experience: a network of spiking neurons
  controlling a robot learns visual sequences in order to perform a mental rotation task.*
  PLoS ONE 11(9), e0162155 (2016). doi:10.1371/journal.pone.0162155
- S. Lattner, M. Grachten. *Improving content-invariance in gated autoencoders for 2D and
  3D object rotation.* arXiv:1707.01357 (2017).
- R. Khazoum, D. Fernandes, A. Krylov, Q. Li, S. Deny. *A deep learning model of mental
  rotation informed by interactive VR experiments.* arXiv:2512.13517 (2025).
- A. Aubret, J. Triesch. *Re-assessing the evidence for mental rotation abilities in
  children using computational models.* Developmental Science (2026); arXiv:2512.17972.
  doi:10.1111/desc.70240

### D. Probing standard deep networks for rotation ability

- L. Tuggener, T. Stadelmann, J. Schmidhuber. *Efficient rotation invariance in deep neural
  networks through artificial mental rotation.* Frontiers in Computer Science 7 (2025);
  arXiv:2311.08525. doi:10.3389/fcomp.2025.1644044
- A. Perin, S. Deny. *On the ability of deep networks to learn symmetries from data: a
  neural kernel theory.* JMLR 26, 1–68 (2025). arXiv:2412.11521
- S. R. Mason, A. Gjølbye, L. Tětková, P. C. Højbjerg, L. K. Hansen. *Large vision models
  can solve mental rotation problems.* ICASSP 2026; arXiv:2509.15271.
- N. Budny, K. Ghods, D. Campbell, R. Marjieh, A. Joshi, S. Kumar, J. D. Cohen, T. W. Webb,
  T. L. Griffiths. *Visual serial processing deficits explain divergences in human and VLM
  reasoning.* arXiv:2509.25142 (2025).
- H. Deng. *Video models start to solve chess, maze, Sudoku, mental rotation, and Raven's
  matrices.* arXiv:2512.05969 (2025).
- *Do vision language models rotate in mind? Evaluating spatial transformation reasoning*
  (TransformEval). OpenReview up2LD7vVdW (2025).

### E. Viewpoint generalization (original project references)

- S. Madan, T. Sasaki, H. Pfister, T.-M. Li, X. Boix. *In-distribution adversarial
  attacks on object recognition models using gradient-free search* (CMA-Search;
  camera & lighting). arXiv:2106.16198; TMLR 2025.
  <https://github.com/Spandan-Madan/in_distribution_adversarial_examples>
- S. Madan, T. Henry, J. Dozier, et al. *When and how convolutional neural networks
  generalize to out-of-distribution category–viewpoint combinations.* Nature Machine
  Intelligence 4, 146–153 (2022). doi:10.1038/s42256-021-00437-5.
  <https://github.com/Spandan-Madan/generalization_biased_category_pose>

PDFs for groups A–D are collected and annotated in `../Library/MentalRotation/`
(see its `README.md` for how each paper feeds the mental-rotation experiment).
