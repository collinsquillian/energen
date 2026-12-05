"""The annealed model: an energy over the parameters of a warp (report, Section 3.2).

Recognition is again energy minimization over a transformation, but the
transformation acts on the image itself, by a warp that is built in, and the
energy is a network of the un-warped image. Where the linear latent model
blurs its energy over transformations in closed form, this model learns one
landscape per noise level (after IRED, Du, Mao and Tenenbaum, 2024).

    warp        the five parameters of a pose, the two resamplings, the kinds of change
    energy      the network (one energy per class and level; plain or residual) and its slope with respect to the un-warp
    losses      what the network is shown (draw); slope matching, class cross-entropy, far-turn
                contrast, hard negatives; `reach` (how far) and `beyond` (how many) bound what lies beyond the spans
    inference   descent level by level from the view as given; several starts
    eval        every kind swept across and beyond its training span
    train       the training loop
"""
from __future__ import annotations

from . import losses
from . import train as train_module
from .energy import Net, ResNet, any_class, levels, network, slope
from .eval import conditions, evaluate, summary
from .inference import descend, descend_once, end_energy, read
from .losses import draw, total, training_losses
from .train import build, probe_images, show, train
from .warp import OWNS, Uprights, Warp, inverse, left_over, resample, toward
