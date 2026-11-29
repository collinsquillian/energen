from __future__ import annotations

import math
import warnings
from pathlib import Path

import pytest
import torch

from conftest import devices, sampler
from ebm.config import Config, DescentConfig, LatentConfig, LossConfig, ModelConfig, StateSpec
from ebm.model import (Action, BlockRotation, References, blur_schedule, build_model, compute_losses, descend,
                       grid_readout, infer_change, landscape_loss, to_unit)

ROOT = Path(__file__).resolve().parent.parent
RAD = math.pi / 180


def model(seed: int = 0, **latent):
    torch.manual_seed(seed)
    cfg = Config()
    if latent:
        cfg.model.latent = LatentConfig(**latent)
    return build_model(cfg)


def embeddings(n: int, dim: int = 72, seed: int = 0) -> torch.Tensor:
    return torch.randn(n, dim, generator=torch.Generator().manual_seed(seed))


# --- action ------------------------------------------------------------------

def test_action_is_a_representation_of_rotation():
    rho, z = BlockRotation(LatentConfig()), embeddings(5)
    s, t = torch.tensor([0.7]), torch.tensor([-1.9])
    assert torch.equal(rho(z, torch.zeros(1)), z)
    assert torch.allclose(rho(rho(z, s), t), rho(z, s + t), atol=1e-5)
    assert torch.allclose(rho(z, torch.tensor([2 * math.pi])), z, atol=1e-4)
    assert torch.allclose(rho(z, t).norm(dim=1), z.norm(dim=1), atol=1e-5)


def test_invariant_dims_stay_and_blocks_turn_at_their_frequency():
    rho = BlockRotation(LatentConfig(invariant=3, frequencies=[1, 2], copies=1))
    z = torch.tensor([5., 6., 7., 1., 0., 1., 0.])
    quarter = rho(z, torch.tensor([math.pi / 2]))
    # frequency 1 turns (1, 0) to (0, 1); frequency 2 turns it to (-1, 0)
    assert torch.allclose(quarter, torch.tensor([5., 6., 7., 0., 1., -1., 0.]), atol=1e-6)


def test_closed_form_agrees_with_the_matrix_exponential():
    rho, z, t = BlockRotation(LatentConfig()), embeddings(5), torch.tensor([[0.3], [-2.0], [1.1], [3.0], [0.0]])
    assert torch.allclose(rho(z, t), Action.forward(rho, z, t), atol=1e-4)


def test_action_broadcasts_embeddings_against_transformations():
    rho = BlockRotation(LatentConfig())
    assert rho(embeddings(5)[:, None], torch.zeros(7, 1)).shape == (5, 7, 72)


def test_blur_damps_what_turns_fast_and_keeps_what_does_not():
    rho, v, blur = BlockRotation(LatentConfig()), embeddings(3), torch.tensor([0.7])
    damped = rho.damp(v, blur)
    assert torch.allclose(damped, Action.damp(rho, v, blur), atol=1e-5)      # closed form = general form
    assert torch.equal(damped[:, :8], v[:, :8])                                # invariant dims
    assert torch.allclose(damped[:, 8:10], v[:, 8:10] * math.exp(-0.5 * 0.7 ** 2))            # frequency 1
    assert torch.allclose(damped[:, -2:], v[:, -2:] * math.exp(-0.5 * (0.7 * 8) ** 2))        # frequency 8
    assert torch.allclose(rho.damp(v, torch.zeros(1)), v)


# --- energy ------------------------------------------------------------------

def test_energy_is_zero_at_the_true_explanation():
    m, z, t = model(), embeddings(6), torch.linspace(-3, 3, 6)[:, None]
    assert m.energy(z, t, m.action(z, t)).max() < 1e-8
    assert m.energy(z, t + 0.5, m.action(z, t)).min() > 1e-2


def test_blurred_energy_is_the_energy_averaged_over_nearby_transformations():
    m, z, t, blur = model(), embeddings(4), torch.tensor([[0.4]]), torch.tensor([0.5])
    r = m.prototypes[:3].detach()
    eps = torch.linspace(-6, 6, 2401)[:, None, None] * blur    # a Gaussian cloud around t, by quadrature
    weight = torch.exp(-0.5 * (eps[:, 0, 0] / blur) ** 2)
    cloud = m.energy(z[:, None, None], t + eps, r)              # [4, cloud, 3]
    averaged = (cloud * weight[None, :, None]).sum(1) / weight.sum()
    assert torch.allclose(m.energy(z[:, None], t, r, blur), averaged, atol=1e-4)
    assert torch.allclose(m.energy(z[:, None], t, r, torch.zeros(1)), m.energy(z[:, None], t, r), atol=1e-5)


def test_grid_energy_matches_the_energy_of_each_candidate():
    m, z = model(), embeddings(4)
    energy = m.grid_energy(z)
    assert energy.shape == (4, 36, 10)
    for b, j, c in [(0, 0, 0), (1, 17, 3), (3, 35, 9)]:
        assert energy[b, j, c].item() == pytest.approx(m.energy(z[b], m.grid[j], m.prototypes[c]).item(), rel=1e-5)


def test_grid_index_snaps_to_the_nearest_point_around_the_circle():
    m = model()
    t = torch.tensor([[-180.], [-30.], [-33.7], [170.], [178.], [0.]]) * RAD
    assert torch.rad2deg(m.grid[m.grid_index(t), 0]).round().tolist() == [-180, -30, -30, 170, -180, 0]


def test_build_warns_only_when_training_states_miss_the_grid():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_model(Config())
    off = Config()
    off.data.train_states = {"rotation": StateSpec([[-60, 60]], 5)}
    with pytest.warns(UserWarning, match="not on the candidate grid"):
        build_model(off)


# --- losses ------------------------------------------------------------------

def test_landscape_gradient_is_beta_times_q_minus_p():
    g = torch.Generator().manual_seed(0)
    energy = torch.rand(5, 4, 3, generator=g, requires_grad=True)
    beta, j, y = torch.tensor(2.0), torch.tensor([0, 1, 2, 3, 0]), torch.tensor([0, 1, 2, 0, 1])
    landscape_loss(energy, beta, j, y).backward()
    p = torch.softmax(-beta * energy.detach().flatten(1), 1)
    q = torch.zeros_like(p)
    q[torch.arange(5), j * 3 + y] = 1
    # positive at the true candidate, so a descent step lowers its energy and raises the others
    assert torch.allclose(energy.grad.flatten(1), beta * (q - p) / 5, atol=1e-6)


def test_untrained_landscape_loss_is_near_uniform():
    losses = compute_losses(model(), sampler().batch(0))
    assert losses.land.item() == pytest.approx(math.log(36 * 10), abs=0.3)
    assert not losses.oracle.requires_grad


def test_each_loss_trains_the_parameters_the_report_lists():
    m = model()
    losses = compute_losses(m, sampler().batch(0))
    groups = {"encoder": list(m.encoder.parameters()), "decoder": list(m.decoder.parameters()),
              "prototypes": [m.prototypes], "beta": [m.log_beta]}
    trains = {"auto": {"encoder", "decoder"}, "trans": {"encoder"}, "pred": {"encoder", "decoder"},
              "land": {"encoder", "prototypes", "beta"}}
    for name, expected in trains.items():
        reached = set()
        for group, params in groups.items():
            grads = torch.autograd.grad(getattr(losses, name), params, retain_graph=True, allow_unused=True)
            if any(g is not None and g.abs().sum() > 0 for g in grads):
                reached.add(group)
        assert reached == expected, name


def test_total_weights_the_losses():
    losses = compute_losses(model(), sampler().batch(0))
    w = LossConfig(auto=0.5, trans=2.0, land=3.0)
    want = losses.pred + 0.5 * losses.auto + 2.0 * losses.trans + 3.0 * losses.land
    assert losses.total(w).item() == pytest.approx(want.item())


# --- inference ---------------------------------------------------------------

def views_of_class_zero(m, degrees: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Embeddings of the class-0 prototype at the given states, and the way back for each."""
    t = torch.tensor(degrees)[:, None] * RAD
    return m.action(m.prototypes[0].detach(), -t), t


def test_descent_finds_any_angle_when_the_landscape_has_one_minimum():
    m = model(invariant=0, frequencies=[1], copies=36)          # E(t) is a single cosine
    z, t = views_of_class_zero(m, [20., 90., 150., -120.])
    cfg = DescentConfig(delta_max={"rotation": 10.0}, max_steps=500, tol=1e-9)
    with torch.no_grad():
        out = descend(m, z, cfg, record_path=True)
    assert out.pred.tolist() == [0, 0, 0, 0]
    assert torch.allclose(out.t, t, atol=1 * RAD)
    assert out.energy[:, 0].max() < 1e-3
    assert (out.path[1:] - out.path[:-1]).abs().max() <= 10 * RAD + 1e-6
    assert (out.path[0] == 0).all() and out.path.shape[1:] == (4, 10, 1)
    walked = out.steps[:, 0]
    assert (walked >= t.abs().squeeze(1) / (10 * RAD) - 1e-3).all() and (walked < 500).all()
    assert all(p.grad is None for p in m.parameters())


def test_descent_finds_a_nearby_angle_with_all_frequencies():
    m = model()
    z, t = views_of_class_zero(m, [15., -20.])
    out = descend(m, z, DescentConfig(max_steps=500, tol=1e-9))
    assert out.pred.tolist() == [0, 0] and torch.allclose(out.t, t, atol=1 * RAD)


def test_blur_schedule_halves_the_blur_and_never_steps_wider_than_it():
    m = model()
    blurs, steps = zip(*blur_schedule(m, DescentConfig()))
    assert blurs[-1] is None
    assert [b.item() / RAD for b in blurs[:-1]] == pytest.approx([90, 45, 22.5, 11.25, 5.625], rel=1e-5)
    assert [s.item() / RAD for s in steps] == pytest.approx([10, 10, 10, 10, 5.625, 2.8125], rel=1e-5)
    (blur, step), = blur_schedule(m, DescentConfig(blur_levels=0))
    assert blur is None and step.item() == pytest.approx(10 * RAD)


def test_blurred_descent_reaches_far_angles_where_plain_descent_stalls():
    m = model()                                                 # all eight frequencies
    z, t = views_of_class_zero(m, [150., -120., 90., 180., 30.])
    off = lambda out: ((out.t_all[:, 0] - t) / RAD + 180).remainder(360) - 180
    blurred = descend(m, z, DescentConfig())
    assert blurred.pred.tolist() == [0] * 5 and off(blurred).abs().max() < 1 and not blurred.capped.any()
    assert blurred.steps[:, 0].tolist() == [15, 12, 9, 18, 3]   # ten degrees at a time: steps grow with the angle
    plain = descend(m, z, DescentConfig(blur_levels=0))
    assert (off(plain)[:4].abs() > 30).all()                    # stuck in a dip on the way


def test_grid_readout_finds_the_lowest_candidate():
    m = model()
    z, t = views_of_class_zero(m, [150., -40., 0.])
    out = grid_readout(m, z)
    assert out.pred.tolist() == [0, 0, 0]
    assert torch.allclose(out.t, t, atol=1e-5) and out.energy[:, 0].max() < 1e-6
    assert out.energy.shape == (3, 10) and out.t_all.shape == (3, 10, 1)


def test_many_references_count_as_their_nearest_of_each_class():
    m = model()
    z, t = views_of_class_zero(m, [150., -40., 0.])
    far = m.prototypes.detach() + 1.0                           # a second, worse reference of every class
    refs = References(torch.cat([far, m.prototypes.detach()]), torch.arange(10).repeat(2))
    out, plain = grid_readout(m, z, refs), grid_readout(m, z)
    assert refs.n_classes == 10 and out.pred.tolist() == [0, 0, 0]
    assert torch.allclose(out.energy, plain.energy, atol=1e-3) and torch.allclose(out.t, t, atol=1e-5)
    walked = descend(m, z, DescentConfig(), refs=refs)
    assert walked.pred.tolist() == [0, 0, 0] and walked.energy.shape == (3, 10)


# --- without labels, states and changes --------------------------------------

def less_supervised() -> Config:
    return Config.from_yaml(ROOT / "configs/linear_less_supervised.yaml")


def test_inferred_change_is_the_turn_after_which_one_view_looks_like_the_other():
    m = model(invariant=0, frequencies=[1], copies=4)
    m.decode = lambda z: z[:, None, None, :]                    # a decoder for which the square commutes exactly
    z_a, turn = embeddings(5, 8), torch.tensor([23., -47., 5., 170., -111.])[:, None] * RAD
    found = infer_change(m, z_a, m.decode(m.action(z_a, turn)))
    assert found.shape == (5, 1) and torch.allclose(found, turn, atol=0.2 * RAD)   # between the candidates, 10 degrees apart


def test_inferred_changes_are_scaled_to_the_given_typical_size():
    torch.manual_seed(0)
    m = build_model(less_supervised())
    assert m.unit.item() == pytest.approx(52.9 * RAD, rel=2e-3)                    # of the training states, by default
    t = torch.randn(64, 1) * 0.01                                # an untrained model sees almost no change
    assert to_unit(m, t).pow(2).mean().sqrt().item() == pytest.approx(m.unit.item(), rel=1e-5)
    assert torch.equal(to_unit(model(), t), t)                  # the supervised model has no unit


def test_less_supervised_training_reads_no_label_and_no_state():
    torch.manual_seed(0)
    cfg = less_supervised()
    m, batch = build_model(cfg), sampler().batch(0)
    want = compute_losses(m, batch, cfg.loss)
    blind = type(batch)(batch.x_a, batch.x_b, batch.phi_a + 1.0, batch.phi_b - 2.0, torch.zeros_like(batch.y), batch.idx)
    m.change_rms.zero_()
    got = compute_losses(m, blind, cfg.loss)
    assert got.total(cfg.loss).item() == pytest.approx(want.total(cfg.loss).item(), rel=1e-6)
    assert want.land == 0 and math.isnan(want.land_acc)


def test_less_supervised_yaml_differs_from_the_supervised_one_where_it_says():
    a, b = Config.from_yaml(ROOT / "configs/linear_supervised.yaml").to_dict(), less_supervised().to_dict()
    flat = lambda d, at="": {k2: v2 for k, v in d.items() for k2, v2 in
                             (flat(v, f"{at}{k}.").items() if isinstance(v, dict) else [(f"{at}{k}", v)])}
    a, b = flat(a), flat(b)
    assert {k for k in a if a[k] != b[k]} == {"name", "model.latent.length", "model.readout.references", "loss.land",
                                              "loss.change", "train.lr_ramp", "train.eval_every", "train.select_on"}


def test_build_refuses_what_a_regime_cannot_train():
    cfg = less_supervised()
    cfg.loss.land = 1.0
    with pytest.raises(ValueError, match="loss.land"):
        build_model(cfg)
    cfg = Config()
    cfg.loss.land = 0.0
    with pytest.raises(ValueError, match="no prototype is trained"):
        build_model(cfg)


# --- end to end --------------------------------------------------------------

def test_overfitting_one_batch_lowers_the_objective():
    torch.manual_seed(0)
    cfg = Config()
    cfg.model.channels = [8, 16, 32]                            # small, to keep the test fast
    m, batch, w = build_model(cfg), sampler().batch(0), LossConfig()
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    first = compute_losses(m, batch)
    for _ in range(100):
        losses = compute_losses(m, batch)
        opt.zero_grad()
        losses.total(w).backward()
        opt.step()
    last = compute_losses(m, batch)
    assert last.total(w) < 0.5 * first.total(w)
    for name in ("auto", "pred", "land"):
        assert getattr(last, name) < getattr(first, name), name
    assert last.land_acc > first.land_acc


# --- config and devices ------------------------------------------------------

def test_supervised_yaml_spells_out_the_model_defaults():
    cfg = Config.from_yaml(ROOT / "configs/linear_supervised.yaml")
    assert cfg.model == ModelConfig() and cfg.loss == LossConfig()
    assert cfg.model.latent.dim == 72


@pytest.mark.parametrize("device", devices())
def test_every_device_computes_the_same_losses(device):
    want = compute_losses(model(), sampler().batch(0)).floats()
    got = compute_losses(model().to(device), sampler(device=device).batch(0)).floats()
    assert got == pytest.approx(want, rel=1e-3, abs=1e-3)
