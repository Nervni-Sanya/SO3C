"""
Test — so3c benchmark models: invariance by construction, eta-blindness.

Verifies:
  • SO3CInvariantsClassifier and SO3CFlowClassifier produce IDENTICAL logits
    under random SO(3,C) transformations of the input (rotations + boosts).
  • EtaOnlyClassifier is invariant too (Re z.z is SO(3,C)-invariant) but is
    structurally constant w.r.t. changes of Im(z.z) at fixed Re(z.z).
  • The generator produces the prescribed invariants exactly.

Run:
    python tests/test_so3c_models.py
    python -m pytest tests/test_so3c_models.py -v
"""

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from benchmarks.so3c_models import (
    EtaOnlyClassifier,
    SO3CFlowClassifier,
    SO3CInvariantsClassifier,
)
from benchmarks.so3c_synthetic import generate_em_invariant_dataset
from so3c.algebra import bilinear_invariant, random_group_element


def test_generator_invariants() -> None:
    X, y, _ = generate_em_invariant_dataset(n_samples=2000, seed=0,
                                            invariant_mode="im")
    q = bilinear_invariant(X)
    im0 = q.imag[y == 0]
    im1 = q.imag[y == 1]
    assert im0.min() > 0.5 - 1e-9 and im0.max() < 1.5 + 1e-9, "class-0 band broken"
    assert im1.min() > 2.5 - 1e-9 and im1.max() < 4.5 + 1e-9, "class-1 band broken"
    print(f"  ✓ generator bands: class0 Im(z.z) in [{im0.min():.2f}, {im0.max():.2f}], "
          f"class1 in [{im1.min():.2f}, {im1.max():.2f}]")


def test_classifier_invariance() -> None:
    gen = torch.Generator().manual_seed(1)
    X, _, _ = generate_em_invariant_dataset(n_samples=256, seed=1)
    torch.manual_seed(1)
    models = {
        "so3c_invariants": SO3CInvariantsClassifier(),
        "so3c_flow": SO3CFlowClassifier(),
        "eta_only": EtaOnlyClassifier(),
    }
    g = random_group_element(rot_scale=1.0, boost_scale=1.0, generator=gen)
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            base = model(X)
            transformed = model(X @ g.T)
        err = (transformed - base).abs().max().item()
        assert err < 1e-9, f"{name} not invariant: {err:.2e}"
        print(f"  ✓ {name}: logit shift under g = {err:.1e}")


def test_eta_only_blindness() -> None:
    """At fixed Re(z.z), changing Im(z.z) must not move EtaOnly's logits."""
    torch.manual_seed(2)
    model = EtaOnlyClassifier()
    # Two batches with identical Re(z.z) but different Im(z.z):
    # z = sqrt(q) * e1  =>  z.z = q.
    q_a = torch.complex(torch.linspace(-2, 2, 64, dtype=torch.float64),
                        torch.full((64,), 1.0, dtype=torch.float64))
    q_b = torch.complex(q_a.real,
                        torch.full((64,), 4.0, dtype=torch.float64))

    def embed(q):
        z = torch.zeros(64, 3, dtype=torch.complex128)
        z[:, 0] = torch.sqrt(q)
        return torch.cat([z.real, z.imag], dim=-1)

    with torch.no_grad():
        diff = (model(embed(q_a)) - model(embed(q_b))).abs().max().item()
    assert diff < 1e-12, f"eta_only saw Im(z.z): {diff:.2e}"
    print(f"  ✓ eta_only blind to Im(z.z) at fixed Re(z.z) ({diff:.1e})")


def test_tabular_factory_wiring() -> None:
    """build_model must return working flat tabular models for so3c names:
    forward on float32 (B, 28), finite backward, regularization contract."""
    from benchmarks.models import build_model, SO3C_MODELS

    torch.manual_seed(3)
    x = torch.randn(16, 28, dtype=torch.float32)
    y = torch.randint(0, 2, (16,))
    for name in SO3C_MODELS:
        model = build_model(name, in_features=28, out_features=2)
        logits = model(x)
        assert logits.shape == (16, 2), f"{name}: bad output shape"
        loss = torch.nn.functional.cross_entropy(logits, y) + model.regularization_loss()
        loss.backward()
        for pname, p in model.named_parameters():
            assert p.grad is not None, f"{name}: missing grad {pname}"
            assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad {pname}"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ {name}: forward/backward OK ({n_params} params)")

    # Constituents representation must be rejected explicitly.
    try:
        build_model("so3c", in_features=4, out_features=2,
                    representation="constituents")
    except ValueError:
        print("  ✓ constituents representation rejected for so3c")
    else:
        raise AssertionError("so3c must reject representation='constituents'")


def _random_jets(B: int, K: int, gen: torch.Generator) -> torch.Tensor:
    """(B, K, 5) physical-ish constituent sets with a ragged mask."""
    p = torch.randn(B, K, 3, dtype=torch.float64, generator=gen)
    m = torch.rand(B, K, dtype=torch.float64, generator=gen) * 0.1
    E = torch.sqrt(m * m + p.pow(2).sum(-1))
    mask = (torch.arange(K).unsqueeze(0)
            < torch.randint(3, K + 1, (B, 1), generator=gen)).double()
    x = torch.cat([E.unsqueeze(-1), p, mask.unsqueeze(-1)], dim=-1)
    return x * torch.cat([mask.unsqueeze(-1).expand(B, K, 4),
                          torch.ones(B, K, 1, dtype=torch.float64)], dim=-1)


def test_set_factory_wiring() -> None:
    """_build_deepsets branches for the so3c set family: forward/backward."""
    from benchmarks.models import build_model, SO3C_SET_MODELS

    torch.manual_seed(4)
    x = _random_jets(4, 8, torch.Generator().manual_seed(4))
    y = torch.randint(0, 2, (4,))
    for name in SO3C_SET_MODELS:
        model = build_model(name, in_features=4, out_features=2,
                            representation="constituents")
        logits = model(x)
        assert logits.shape == (4, 2), f"{name}: bad output shape"
        loss = torch.nn.functional.cross_entropy(logits, y) + model.regularization_loss()
        loss.backward()
        assert all(torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.grad is not None), \
            f"{name}: non-finite grads"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ {name}: forward/backward OK ({n_params} params)")


def test_set_lorentz_invariance() -> None:
    """Logits must be invariant under Lorentz transformations of the jet —
    the defining property of the whole set family. Exact-flow models to
    near machine precision, the ODE model to solver tolerance."""
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(5)
    x = _random_jets(6, 10, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=0.5, generator=gen)
    p4_t = x[..., :4] @ L.T
    x_t = torch.cat([p4_t, x[..., 4:]], dim=-1)

    tolerances = {
        "so3c_invariant_set": 1e-9,
        "so3c_equivariant_set": 1e-9,
        "so3c_interaction_set": 1e-3,
    }
    for name, tol in tolerances.items():
        torch.manual_seed(6)
        model = build_model(name, in_features=4, out_features=2,
                            representation="constituents")
        model.eval()
        with torch.no_grad():
            base = model(x)
            transformed = model(x_t)
        err = (transformed - base).abs().max().item()
        assert err < tol, f"{name}: logits moved under Lorentz: {err:.2e}"
        print(f"  ✓ {name}: Lorentz-invariant logits ({err:.1e})")


def _excite_connection(model, seed: int = 0) -> None:
    """Give every flow in the model a non-zero connection.

    Freshly built models zero-initialise the connection MLP so the flow
    starts as the identity map. An invariance test on a fresh model
    therefore only exercises the readout -- the flow is a no-op and cannot
    break anything. Training moves the connection away from zero, so the
    property has to be checked there.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in model.modules():
            metric = getattr(mod, "metric", None)
            if metric is not None:
                metric.net[-1].weight.normal_(0, 0.5, generator=gen)
                metric.net[-1].bias.normal_(0, 0.5, generator=gen)
        if hasattr(model, "channel_weights"):
            model.channel_weights.normal_(0, 0.5, generator=gen)


def test_trained_regime_invariance() -> None:
    """Which set models stay Lorentz-invariant once the flow is switched on.

    so3c_invariant_set is invariant by construction: it reads pooled
    invariants of the bivector lift and has no flow.

    so3c_equivariant_set is NOT. Its connection a(s) is built from
    invariants, so under z -> Qz the invariants are unchanged, a is
    unchanged, and the flow applies the same rotation in the new frame
    instead of the conjugated one it would need. Per-particle invariants
    survive (an antisymmetric connection conserves z.z), but the pairwise
    z_a.z_b terms the readout depends on do not. Measured cost: a trained
    model loses 0.095 AUC under a rapidity-2 boost while the invariant
    model loses nothing.

    This test pins the behaviour so the distinction cannot be lost again;
    it is not an endorsement of the broken case.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(11)
    x = _random_jets(8, 12, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=0.5, generator=gen)
    x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)

    def shift(name):
        torch.manual_seed(7)
        m = build_model(name, in_features=4, out_features=2,
                        representation="constituents")
        m.eval()
        _excite_connection(m)
        with torch.no_grad():
            return (m(x_t) - m(x)).abs().max().item()

    inv = shift("so3c_invariant_set")
    assert inv < 1e-9, f"so3c_invariant_set must stay invariant: {inv:.2e}"
    print(f"  ✓ so3c_invariant_set invariant with a live flow ({inv:.1e})")

    eq = shift("so3c_equivariant_set")
    assert eq > 1e-5, (
        "so3c_equivariant_set is expected to BREAK invariance once its "
        f"connection is non-zero; got {eq:.2e}. If this now holds, the "
        "connection was made covariant and the docs must be updated."
    )
    print(f"  ✓ so3c_equivariant_set breaks invariance as documented ({eq:.1e})")


def test_interaction_set_is_equivariant_when_excited() -> None:
    """SO3CInteraction builds its connection from particle bivectors, which
    transform in the adjoint, so it stays equivariant with a live flow --
    the property so3c_equivariant_set lacks."""
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(12)
    x = _random_jets(4, 10, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=0.5, generator=gen)
    x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)

    torch.manual_seed(7)
    m = build_model("so3c_interaction_set", in_features=4, out_features=2,
                    representation="constituents")
    m.eval()
    with torch.no_grad():
        last = m.interaction.phi[-1]
        last.weight.normal_(0, 0.5, generator=gen)
        last.bias.normal_(0, 0.5, generator=gen)
    with torch.no_grad():
        err = (m(x_t) - m(x)).abs().max().item()
    assert err < 1e-5, f"interaction model lost equivariance: {err:.2e}"
    print(f"  ✓ so3c_interaction_set equivariant with a live flow ({err:.1e})")


def test_covariant_set_is_equivariant_when_excited() -> None:
    """The repair: a connection built from cross products stays covariant.

    a_a = z_a x sum_b phi(invariants) z_b transforms as a -> Q a, because
    the cross product is covariant for SO(3, C) (det Q = 1) and the weights
    are invariants. Then exp(-T [Qa]_x)(Q z) = Q exp(-T [a]_x) z exactly.

    Contrast with test_trained_regime_invariance, where the same flow fed by
    a NON-covariant connection shifts the logits by ~3.6e-3. Trained on
    20k jets the two differ sharply under a rapidity-2 boost: the broken
    model drops 0.095 AUC, this one drops 0.0000 and is more accurate
    besides (0.9565 vs 0.9424).

    The reference vector must be an invariant-WEIGHTED sum: the plain total
    vanishes for this lift, since every z_b shares the leg P and
    sum_b bivec(p_b, P) = bivec(P, P) = 0.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(21)
    x = _random_jets(6, 12, gen)

    torch.manual_seed(7)
    m = build_model("so3c_covariant_set", in_features=4, out_features=2,
                    representation="constituents")
    m.eval()
    torch.manual_seed(7)
    identity = build_model("so3c_covariant_set", in_features=4, out_features=2,
                           representation="constituents").eval()
    with torch.no_grad():
        m.phi[-1].weight.normal_(0, 0.5, generator=gen)
        m.phi[-1].bias.normal_(0, 0.5, generator=gen)
        # The flow must actually do something, or equivariance is vacuous.
        moved = (m(x) - identity(x)).abs().max().item()
    assert moved > 1e-2, f"flow is inert, test would be vacuous: {moved:.2e}"

    for boost in (0.5, 1.0, 2.0):
        L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=boost,
                                   generator=gen)
        x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)
        with torch.no_grad():
            err = (m(x_t) - m(x)).abs().max().item()
        assert err < 1e-6, f"covariant model lost equivariance at {boost}: {err:.2e}"
        print(f"  ✓ so3c_covariant_set equivariant at boost {boost} ({err:.1e})")
    print(f"    (flow displaces logits by {moved:.2f}, so this is not vacuous)")


def test_message_set_is_equivariant_when_excited() -> None:
    """Multi-round covariant message passing keeps exact equivariance.

    Each round adds three things that could break it and do not:

    * a scalar channel h, updated from bilinear invariants only, so h is
      itself invariant and may be fed back into the edge features;
    * a complex channel mixing M, which commutes with Q because Q is
      complex linear;
    * a second and third application of the flow, whose connection is
      rebuilt covariantly from the already-rotated states.

    As in the single-round test, the weight heads are zero-initialised, so
    the flow must be excited by hand or the assertion would hold vacuously
    for the identity map.

    The tolerance is a float64 tolerance, and the generator is pinned for a
    reason. `random_lorentz_pair(boost_scale=s)` draws each beta component
    from N(0, s), so a draw at s = 2 can reach rapidity 5, where the lift's
    E_p q - E_q p cancels away real digits before the states are normalised.
    Errors of 1e-5 are reachable there in double precision. If this ever
    fails on a new draw, check the rapidity actually sampled before
    concluding the symmetry broke.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(21)
    x = _random_jets(6, 12, gen)

    torch.manual_seed(7)
    m = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents").eval()
    torch.manual_seed(7)
    identity = build_model("so3c_message_set", in_features=4, out_features=2,
                           representation="constituents").eval()
    with torch.no_grad():
        for r in range(m.rounds):
            m.w_head[r].weight.normal_(0, 0.5, generator=gen)
            m.w_head[r].bias.normal_(0, 0.5, generator=gen)
            m.mix[r].normal_(0, 0.3, generator=gen)
        base = m(x)
        moved = (base - identity(x)).abs().max().item()
    assert moved > 1e-2, f"flow is inert, test would be vacuous: {moved:.2e}"

    for boost in (0.5, 1.0, 2.0, 3.0):
        L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=boost,
                                   generator=gen)
        x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)
        with torch.no_grad():
            err = (m(x_t) - base).abs().max().item()
        assert err < 1e-6, f"message model lost equivariance at {boost}: {err:.2e}"
        print(f"  ✓ so3c_message_set equivariant at boost {boost} ({err:.1e})")
    print(f"    (3 rounds displace logits by {moved:.2f}, so this is not vacuous)")


def test_message_set_neighbour_graph_is_equivariant() -> None:
    """kNN sparsification preserves equivariance because the ranking key is
    an invariant: |Re z_a.z_b| does not move under z -> Qz, so every jet
    keeps the SAME neighbour index set in any frame. A key built from a
    frame-dependent quantity (angular distance, pT ordering) would silently
    reshuffle edges under a boost and break the symmetry with no error.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(5)
    x = _random_jets(6, 16, gen)

    torch.manual_seed(3)
    m = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"neighbors": 6}).eval()
    torch.manual_seed(3)
    identity = build_model("so3c_message_set", in_features=4, out_features=2,
                           representation="constituents",
                           so3c_kwargs={"neighbors": 6}).eval()
    with torch.no_grad():
        for r in range(m.rounds):
            m.w_head[r].weight.normal_(0, 0.5, generator=gen)
            m.w_head[r].bias.normal_(0, 0.5, generator=gen)
        base = m(x)
        moved = (base - identity(x)).abs().max().item()
    assert moved > 1e-2, f"flow is inert, test would be vacuous: {moved:.2e}"

    for boost in (1.0, 2.0):
        L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=boost,
                                   generator=gen)
        x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)
        with torch.no_grad():
            err = (m(x_t) - base).abs().max().item()
        assert err < 1e-6, f"kNN model lost equivariance at {boost}: {err:.2e}"
        print(f"  ✓ so3c_message_set(kNN) equivariant at boost {boost} ({err:.1e})")


def test_message_set_beams_are_covariant_inputs() -> None:
    """With beam particles the architecture stays exactly Lorentz covariant.

    LorentzNet and PELICAN append two beam particles (1, 0, 0, +-1) so the
    network can see lab-frame energies and transverse momenta. They enter as
    ordinary 4-vectors, so moving the jet AND the beams by one Lorentz matrix
    must leave the logits unchanged. Moving the jet alone must change them --
    otherwise the beams are not wired in -- except for a rotation about the
    beam axis, which fixes both beam vectors.
    """
    from benchmarks.models import build_model
    from so3c.lift import lorentz_matrix, random_lorentz_pair

    gen = torch.Generator().manual_seed(33)
    x = _random_jets(6, 12, gen)
    torch.manual_seed(5)
    m = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"beams": True}).eval()
    with torch.no_grad():
        for r in range(m.rounds):
            m.w_head[r].weight.normal_(0, 0.5, generator=gen)
            m.w_head[r].bias.normal_(0, 0.5, generator=gen)
            m.mix[r].normal_(0, 0.3, generator=gen)
        beams = m.beam_p4.clone()
        base = m(x)

        L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=1.0, generator=gen)
        x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)
        jet_only = (m(x_t) - base).abs().max().item()
        m.beam_p4.copy_(beams @ L.T)
        joint = (m(x_t) - base).abs().max().item()
        m.beam_p4.copy_(beams)

        theta = torch.tensor(0.7, dtype=torch.float64)
        zero = torch.zeros((), dtype=torch.float64)
        R = lorentz_matrix(torch.stack([zero, zero, theta]),
                           torch.zeros(3, dtype=torch.float64))
        x_r = torch.cat([x[..., :4] @ R.T, x[..., 4:]], dim=-1)
        z_rot = (m(x_r) - base).abs().max().item()

    assert joint < 1e-6, f"jet and beams moved together changed the logits: {joint:.2e}"
    assert jet_only > 1e-3, f"moving the jet alone changed nothing: beams not wired in ({jet_only:.2e})"
    assert z_rot < 1e-6, f"a rotation about the beam axis changed the logits: {z_rot:.2e}"

    m.train()
    m(x).sum().backward()
    assert m.h_init.weight.grad is not None and m.h_init.weight.grad.abs().sum() > 0
    print(f"  ✓ beams: joint {joint:.1e}, jet only {jet_only:.1e}, z-rotation {z_rot:.1e}")


def test_message_set_bundle_defaults_are_unchanged() -> None:
    """The four new switches default to the model the headline was measured with.

    Parameter counts are pinned to the published configurations, and a model
    built with the defaults written out explicitly produces identical logits.
    """
    from benchmarks.models import build_model

    counts = {
        (): 13862,
        (("beams", True),): 15038,
        (("beams", True), ("channels", 8)): 22834,
    }
    for kw, expected in counts.items():
        m = build_model("so3c_message_set", in_features=4, out_features=2,
                        representation="constituents", so3c_kwargs=dict(kw))
        n = sum(q.numel() for q in m.parameters())
        assert n == expected, f"{dict(kw)}: {n} params, expected {expected}"

    gen = torch.Generator().manual_seed(8)
    x = _random_jets(4, 10, gen)
    torch.manual_seed(2)
    a = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"beams": True}).eval()
    torch.manual_seed(2)
    b = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"beams": True, "mass_input": True,
                                 "self_edges": True, "relnorm_edge": False,
                                 "falpha": 0}).eval()
    with torch.no_grad():
        assert torch.equal(a(x), b(x)), "explicit defaults changed the logits"
    print("  ✓ bundle defaults reproduce the published models")


def test_message_set_bundle_is_exactly_covariant() -> None:
    """All four switches on, with and without beams: still exactly covariant.

    They only change which invariants are computed (no m^2, d_ab added, no
    self-edge) and how they are compressed (f_alpha), so moving the jet --
    and the beams, when present -- by one Lorentz matrix must leave the logits
    unchanged. Each switch must also actually change the output, or the test
    would pass for a switch that is never read.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    bundle = {"mass_input": False, "self_edges": False,
              "relnorm_edge": True, "falpha": 3}
    gen = torch.Generator().manual_seed(44)
    x = _random_jets(6, 12, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=1.0, generator=gen)
    x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)

    for beams in (False, True):
        torch.manual_seed(9)
        m = build_model("so3c_message_set", in_features=4, out_features=2,
                        representation="constituents",
                        so3c_kwargs=dict(bundle, beams=beams)).eval()
        with torch.no_grad():
            for r in range(m.rounds):
                m.w_head[r].weight.normal_(0, 0.5, generator=gen)
                m.w_head[r].bias.normal_(0, 0.5, generator=gen)
                m.mix[r].normal_(0, 0.3, generator=gen)
            base = m(x)
            if beams:
                beams0 = m.beam_p4.clone()
                m.beam_p4.copy_(beams0 @ L.T)
            err = (m(x_t) - base).abs().max().item()
            if beams:
                m.beam_p4.copy_(beams0)
        assert err < 1e-6, f"bundle (beams={beams}) lost covariance: {err:.2e}"
        print(f"  ✓ bundle, beams={beams}: covariant ({err:.1e})")

    gen = torch.Generator().manual_seed(45)
    x = _random_jets(6, 12, gen)
    for key, value in bundle.items():
        torch.manual_seed(3)
        ref = build_model("so3c_message_set", in_features=4, out_features=2,
                          representation="constituents",
                          so3c_kwargs={"beams": True}).eval()
        torch.manual_seed(3)
        alt = build_model("so3c_message_set", in_features=4, out_features=2,
                          representation="constituents",
                          so3c_kwargs={"beams": True, key: value}).eval()
        ref_sd, alt_sd = ref.state_dict(), alt.state_dict()
        shared = {k: v for k, v in ref_sd.items()
                  if k in alt_sd and alt_sd[k].shape == v.shape}
        alt.load_state_dict(shared, strict=False)
        with torch.no_grad():
            for mod in (ref, alt):
                g = torch.Generator().manual_seed(46)
                for r in range(mod.rounds):
                    mod.w_head[r].weight.normal_(0, 0.5, generator=g)
                    mod.w_head[r].bias.normal_(0, 0.5, generator=g)
            moved = (ref(x) - alt(x)).abs().max().item()
        assert moved > 1e-6, f"switch {key}={value} changed nothing"
        print(f"  ✓ switch {key}={value} is wired in ({moved:.1e})")


def test_message_set_edge_norm_and_log_knee() -> None:
    """The two conditioning switches: exact covariance with every head excited,
    permutation invariance, wired in, trainable, and off by default.

    edge_norm normalises invariant activations pair by pair; log_knee rescales
    invariants before asinh. Neither touches a covariant quantity, so moving
    the jet -- and the beams, when present -- by one Lorentz matrix must leave
    the logits unchanged, on the dense graph and on the kNN graph.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    def make(**kw):
        return build_model("so3c_message_set", in_features=4, out_features=2,
                           representation="constituents", so3c_kwargs=kw)

    # Parameter counts: off adds nothing; on adds 2 x act_hidden per round
    # (LayerNorm) and 2 x rounds + 1 knees.
    head = {"beams": True, "channels": 8}
    assert sum(q.numel() for q in make(**head).parameters()) == 22834
    assert sum(q.numel() for q in make(**head, edge_norm=True).parameters()) == 22834 + 3 * 2 * 16
    assert sum(q.numel() for q in make(**head, log_knee=True).parameters()) == 22834 + 2 * 3 + 1
    try:
        make(**head, log_knee=True, falpha=3)
    except ValueError:
        pass
    else:
        raise AssertionError("log_knee with falpha must be refused")

    gen = torch.Generator().manual_seed(61)
    x = _random_jets(6, 12, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=1.0, generator=gen)
    x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)
    perm = torch.randperm(12, generator=gen)
    cases = [dict(edge_norm=True), dict(log_knee=True),
             dict(edge_norm=True, log_knee=True)]
    for sw in cases:
        for extra in (dict(beams=False), dict(beams=True),
                      dict(beams=False, neighbors=4), dict(beams=True, neighbors=4)):
            torch.manual_seed(10)
            m = make(**sw, **extra, channels=4).double().eval()
            with torch.no_grad():
                for r in range(m.rounds):
                    m.w_head[r].weight.normal_(0, 0.5, generator=gen)
                    m.w_head[r].bias.normal_(0, 0.5, generator=gen)
                    m.mix[r].normal_(0, 0.3, generator=gen)
                    if m.edge_ln is not None:
                        m.edge_ln[r].weight.normal_(1, 0.3, generator=gen)
                        m.edge_ln[r].bias.normal_(0, 0.3, generator=gen)
                if m.knee_pair is not None:
                    m.knee_pair.normal_(4, 1, generator=gen)
                    m.knee_node.normal_(4, 1, generator=gen)
                    m.knee_q.normal_(4, 1, generator=gen)
                base = m(x)
                if m.beams:
                    beams0 = m.beam_p4.clone()
                    m.beam_p4.copy_(beams0 @ L.T)
                err = (m(x_t) - base).abs().max().item()
                if m.beams:
                    m.beam_p4.copy_(beams0)
                perr = (m(x[:, perm]) - base).abs().max().item()
            assert err < 1e-6, f"{sw} {extra}: lost covariance ({err:.2e})"
            assert perr < 1e-9, f"{sw} {extra}: not permutation invariant ({perr:.2e})"
            print(f"  ✓ {sw} {extra}: covariant ({err:.1e}), permutation-invariant ({perr:.1e})")

    # Wired in: with the shared weights loaded, each switch moves the logits,
    # and its own parameters receive gradient.
    for sw in (dict(edge_norm=True), dict(log_knee=True)):
        torch.manual_seed(3)
        ref = make(beams=True).eval()
        torch.manual_seed(3)
        alt = make(beams=True, **sw).eval()
        alt.load_state_dict(ref.state_dict(), strict=False)
        with torch.no_grad():
            for mod in (ref, alt):
                g = torch.Generator().manual_seed(46)
                for r in range(mod.rounds):
                    mod.w_head[r].weight.normal_(0, 0.5, generator=g)
                    mod.w_head[r].bias.normal_(0, 0.5, generator=g)
            moved = (ref(x) - alt(x)).abs().max().item()
        assert moved > 1e-6, f"switch {sw} changed nothing"
        alt.train()
        alt(x).sum().backward()
        new = [p for n, p in alt.named_parameters() if n.startswith(("edge_ln", "knee_"))]
        assert new and all(p.grad is not None and torch.isfinite(p.grad).all()
                           and p.grad.abs().sum() > 0 for p in new), f"{sw}: no gradient"
        print(f"  ✓ switch {sw} is wired in ({moved:.1e}) and trainable")


def test_message_set_falpha_learns() -> None:
    """The f_alpha exponents receive gradient, and f_alpha is odd and finite."""
    from benchmarks.models import build_model
    from benchmarks.so3c_models import _SignedFAlpha

    f = _SignedFAlpha(3, torch.float64)
    xs = torch.tensor([-50.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 50.0], dtype=torch.float64)
    ys = f(xs.unsqueeze(-1))
    assert torch.isfinite(ys).all()
    assert torch.allclose(f((-xs).unsqueeze(-1)), -ys)
    assert torch.all(ys[3] == 0)

    gen = torch.Generator().manual_seed(12)
    x = _random_jets(4, 10, gen)
    torch.manual_seed(4)
    m = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"beams": True, "falpha": 3})
    m(x).sum().backward()
    g = m.falpha_embed.alpha.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    print(f"  ✓ f_alpha gradient {g.abs().sum().item():.2e}")


def test_message_set_vector_channel_is_exactly_covariant() -> None:
    """The vector channel keeps exact covariance, with and without beams.

    v_a starts as p_a, edge invariants are Minkowski products, the update is an
    invariant-weighted linear combination of 4-vectors, and the readout pools
    Minkowski products. Moving the jet -- and the beams, when present -- by one
    Lorentz matrix must leave the logits unchanged. Every head is excited,
    including the zero-initialised vector heads, so the check cannot pass on an
    identity update.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(61)
    x = _random_jets(6, 12, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=1.0, generator=gen)
    x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)

    for beams in (False, True):
        torch.manual_seed(13)
        m = build_model("so3c_message_set", in_features=4, out_features=2,
                        representation="constituents",
                        so3c_kwargs={"vector_channel": True, "beams": beams}).eval()
        torch.manual_seed(13)
        still = build_model("so3c_message_set", in_features=4, out_features=2,
                            representation="constituents",
                            so3c_kwargs={"vector_channel": True, "beams": beams}).eval()
        with torch.no_grad():
            for r in range(m.rounds):
                m.w_head[r].weight.normal_(0, 0.5, generator=gen)
                m.w_head[r].bias.normal_(0, 0.5, generator=gen)
                m.mix[r].normal_(0, 0.3, generator=gen)
                m.v_head[r].weight.normal_(0, 0.5, generator=gen)
                m.v_head[r].bias.normal_(0, 0.5, generator=gen)
            still.load_state_dict({k: v for k, v in m.state_dict().items()
                                   if not k.startswith("v_head")}, strict=False)
            base = m(x)
            vector_moved = (base - still(x)).abs().max().item()
            if beams:
                beams0 = m.beam_p4.clone()
                m.beam_p4.copy_(beams0 @ L.T)
            err = (m(x_t) - base).abs().max().item()
            if beams:
                m.beam_p4.copy_(beams0)
        assert vector_moved > 1e-4, (
            f"the vector update changed nothing (beams={beams}): {vector_moved:.2e}")
        assert err < 1e-6, f"vector channel (beams={beams}) lost covariance: {err:.2e}"
        print(f"  ✓ vector channel, beams={beams}: covariant ({err:.1e}), "
              f"update moves logits by {vector_moved:.1e}")


def test_message_set_vector_channel_trains() -> None:
    """Parameters and gradients: the defaults are untouched and v_head learns.

    With the switch off the model has no vector heads and its parameter count
    is the published one. With it on, a backward pass reaches every vector head
    once the zero-init head of each round is nudged off zero -- otherwise the
    first backward could legitimately leave later heads at zero gradient.
    """
    from benchmarks.models import build_model

    off = build_model("so3c_message_set", in_features=4, out_features=2,
                      representation="constituents",
                      so3c_kwargs={"beams": True, "channels": 8})
    assert sum(q.numel() for q in off.parameters()) == 22834
    assert len(off.v_head) == 0

    gen = torch.Generator().manual_seed(62)
    x = _random_jets(4, 10, gen)
    torch.manual_seed(14)
    m = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"beams": True, "channels": 8,
                                 "vector_channel": True})
    extra = sum(q.numel() for q in m.parameters()) - 22834
    with torch.no_grad():
        for r in range(m.rounds):
            m.v_head[r].weight.normal_(0, 0.1, generator=gen)
    m(x).sum().backward()
    for r in range(m.rounds):
        g = m.v_head[r].weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, r
    print(f"  ✓ vector channel adds {extra} parameters; every vector head learns")

    import pytest
    with pytest.raises(ValueError):
        build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"vector_channel": True, "neighbors": 4})


def test_message_set_eq2to2_is_permutation_equivariant() -> None:
    """Each of the 7 rank-2 maps commutes with relabelling the particles.

    Permuting rows and columns of the input by the same permutation must
    permute the output the same way. An indexing slip -- a row mean placed
    along the wrong axis, a diagonal broadcast the wrong way -- still gives a
    tensor of the right shape, and only this check catches it.
    """
    from benchmarks.so3c_models import SO3CMessageSetClassifier

    gen = torch.Generator().manual_seed(71)
    B, K, C = 3, 7, 4
    T = torch.randn(B, K, K, C, dtype=torch.float64, generator=gen)
    m = torch.ones(B, K, dtype=torch.float64)
    m[0, 5:] = 0.0
    m[2, 3:] = 0.0
    M = m.unsqueeze(-1) * m.unsqueeze(-2)
    out = SO3CMessageSetClassifier._eq2to2(T, M)
    assert out.shape == (B, K, K, 7 * C)

    perm = torch.randperm(K, generator=gen)
    Tp = T[:, perm][:, :, perm]
    Mp = M[:, perm][:, :, perm]
    outp = SO3CMessageSetClassifier._eq2to2(Tp, Mp)
    err = (outp - out[:, perm][:, :, perm]).abs().max().item()
    assert err < 1e-12, f"Eq2to2 is not permutation-equivariant: {err:.2e}"

    row = out[..., 2 * C:3 * C]
    col = out[..., 3 * C:4 * C]
    assert torch.allclose(row[..., 0, :], row[..., 1, :]), "row mean must not vary along b"
    assert torch.allclose(col[:, 0], col[:, 1]), "column mean must not vary along a"
    print(f"  ✓ Eq2to2 permutation-equivariant ({err:.1e}); row/column maps on the right axes")


def test_message_set_pair_latent_symmetries() -> None:
    """With the pair latent on: exactly Lorentz covariant, permutation invariant.

    The pair state is built from invariants and from the invariant edge hidden
    state, so moving the jet (and the beams, when present) by one Lorentz
    matrix leaves the logits unchanged. Relabelling the real constituents must
    also leave them unchanged. Every head is excited, and a model differing only
    in its pair-mixing weights must give different logits, so neither check can
    pass on an inert pair stream.
    """
    from benchmarks.models import build_model
    from so3c.lift import random_lorentz_pair

    gen = torch.Generator().manual_seed(72)
    x = _random_jets(6, 12, gen)
    L, _ = random_lorentz_pair(rot_scale=1.0, boost_scale=1.0, generator=gen)
    x_t = torch.cat([x[..., :4] @ L.T, x[..., 4:]], dim=-1)
    n_min = int(x[..., 4].sum(dim=-1).min().item())
    perm = torch.cat([torch.randperm(n_min, generator=gen),
                      torch.arange(n_min, x.shape[1])])
    x_p = x[:, perm]

    for beams in (False, True):
        kw = {"pair_latent": 6, "beams": beams}
        torch.manual_seed(15)
        m = build_model("so3c_message_set", in_features=4, out_features=2,
                        representation="constituents", so3c_kwargs=kw).eval()
        with torch.no_grad():
            for r in range(m.rounds):
                m.w_head[r].weight.normal_(0, 0.5, generator=gen)
                m.w_head[r].bias.normal_(0, 0.5, generator=gen)
                m.mix[r].normal_(0, 0.3, generator=gen)
            base = m(x)
            perm_err = (m(x_p) - base).abs().max().item()
            if beams:
                beams0 = m.beam_p4.clone()
                m.beam_p4.copy_(beams0 @ L.T)
            lorentz_err = (m(x_t) - base).abs().max().item()
            if beams:
                m.beam_p4.copy_(beams0)
            other = build_model("so3c_message_set", in_features=4, out_features=2,
                                representation="constituents", so3c_kwargs=kw).eval()
            other.load_state_dict({k: v for k, v in m.state_dict().items()
                                   if not k.startswith("pair_mix")}, strict=False)
            for r in range(other.rounds):
                other.pair_mix[r][0].weight.normal_(0, 0.5, generator=gen)
            pair_moved = (other(x) - base).abs().max().item()
        assert lorentz_err < 1e-6, f"pair latent (beams={beams}) lost covariance: {lorentz_err:.2e}"
        assert perm_err < 1e-9, f"pair latent (beams={beams}) not permutation invariant: {perm_err:.2e}"
        assert pair_moved > 1e-4, f"pair-mixing weights change nothing (beams={beams}): {pair_moved:.2e}"
        print(f"  ✓ pair latent, beams={beams}: Lorentz {lorentz_err:.1e}, "
              f"permutation {perm_err:.1e}, pair stream moves logits {pair_moved:.1e}")


def test_message_set_pair_latent_trains() -> None:
    """Off: the published model is untouched. On: every pair-mixing layer learns."""
    from benchmarks.models import build_model

    off = build_model("so3c_message_set", in_features=4, out_features=2,
                      representation="constituents",
                      so3c_kwargs={"beams": True, "channels": 8})
    assert sum(q.numel() for q in off.parameters()) == 22834
    assert off.pair_init is None and len(off.pair_mix) == 0

    gen = torch.Generator().manual_seed(73)
    x = _random_jets(4, 10, gen)
    torch.manual_seed(16)
    m = build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"beams": True, "channels": 8, "pair_latent": 8})
    added = sum(q.numel() for q in m.parameters()) - 22834
    m(x).sum().backward()
    for name, mod in [("pair_init", m.pair_init)] + [
            ("pair_mix[%d]" % r, m.pair_mix[r][0]) for r in range(m.rounds)]:
        g = mod.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    print(f"  ✓ pair latent adds {added} parameters; init and every mixing layer learn")

    import pytest
    with pytest.raises(ValueError):
        build_model("so3c_message_set", in_features=4, out_features=2,
                    representation="constituents",
                    so3c_kwargs={"pair_latent": 4, "neighbors": 4})


def _case_outputs(name: str, device: str, cls=None):
    """(logits, gradient fingerprint) as numpy for one golden case, float64
    on ``device``; ``cls`` swaps in another implementation, same weights."""
    from tests.message_golden import CONFIGS, build_case, gradient_fingerprint
    model, x, y = build_case(name)
    if cls is not None:
        other = cls(dtype=torch.float64, **CONFIGS[name])
        other.load_state_dict(model.state_dict())
        model = other
    model, x, y = model.to(device), x.to(device), y.to(device)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    grad = gradient_fingerprint(torch.cat([g.reshape(-1) for g in grads]).cpu())
    return logits.detach().cpu().numpy(), grad.numpy()


def _rel(a, b) -> float:
    import numpy as np
    return float(np.abs(a - b).max() / np.abs(b).max())


def _golden_errors(device: str) -> dict:
    """{case: (logit error, gradient error)} against the golden fixture,
    both relative to the largest reference entry, float64 on ``device``."""
    import numpy as np
    from tests.message_golden import CONFIGS

    golden = np.load(pathlib.Path(__file__).resolve().parent / "data"
                     / "so3c_message_golden.npz")
    errors = {}
    for name in CONFIGS:
        logits, grad = _case_outputs(name, device)
        errors[name] = (_rel(logits, golden[name + "/logits"]),
                        _rel(grad, golden[name + "/grad"]))
    return errors


def _reference_errors(device: str) -> dict:
    """{case: (logit error, gradient error)} of the current implementation
    against the pre-rewrite one (16302b1) on the same device and weights.
    Independent of any stored fixture, so no platform difference enters."""
    from tests.message_golden import CONFIGS, load_reference_module
    ref_cls = load_reference_module().SO3CMessageSetClassifier
    errors = {}
    for name in CONFIGS:
        new_l, new_g = _case_outputs(name, device)
        old_l, old_g = _case_outputs(name, device, ref_cls)
        errors[name] = (_rel(new_l, old_l), _rel(new_g, old_g))
    return errors


def test_message_set_knn_carries_beams() -> None:
    """Beams on the sparse graph: forced into every neighbourhood, and still
    exactly covariant when jet and beams move together.

    The beams are the only lab-frame information the model has, and a
    neighbour list ranked by |Re(z_a . z_b)| can leave them out, so they are
    excluded from the ranking and appended to every node's list instead. That
    is a fixed set of node indices, identical in every frame, so the graph
    stays frame-independent. The flow heads are excited: with them at zero
    the flow is the identity and this would test only the readout.
    """
    from benchmarks.so3c_models import SO3CMessageSetClassifier
    from so3c.lift import bivector_lift

    def boost_z(p4, rapidity):
        ch, sh = torch.cosh(rapidity), torch.sinh(rapidity)
        E, px, py, pz = p4.unbind(-1)
        return torch.stack([ch * E + sh * pz, px, py, sh * E + ch * pz], -1)

    torch.manual_seed(0)
    model = SO3CMessageSetClassifier(channels=4, rounds=2, beams=True,
                                     neighbors=4, dtype=torch.float64)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for head in model.w_head:
            head.weight.copy_(0.4 * torch.randn(head.weight.shape,
                                                dtype=torch.float64, generator=g))
            head.bias.copy_(0.1 * torch.randn(head.bias.shape,
                                              dtype=torch.float64, generator=g))
    B, K = 4, 12
    n = torch.tensor([K, K - 2, 5, K - 4])
    mask = (torch.arange(K)[None, :] < n[:, None]).double()
    pv = (torch.randn(B, K, 3, dtype=torch.float64, generator=g) * 0.4
          + torch.tensor([2.0, 0.5, 1.0], dtype=torch.float64))
    E = pv.norm(dim=-1, keepdim=True)
    x = torch.cat([torch.cat([E, pv], -1) * mask[..., None], mask[..., None]], -1)

    out = model(x)
    assert out.abs().max() > 1e-3, "flow is inactive; the test would be vacuous"

    # every real constituent must have both beam nodes as neighbours
    P = (x[..., :4] * mask.unsqueeze(-1)).sum(1, keepdim=True)
    beams = model.beam_p4.unsqueeze(0).expand(B, 2, 4)
    p4_all = torch.cat([x[..., :4] * mask.unsqueeze(-1), beams], dim=1)
    mask_all = torch.cat([mask, mask.new_ones(B, 2)], dim=1)
    z = bivector_lift(p4_all, P.expand_as(p4_all))
    z = z / model._invariant_scale(z).unsqueeze(-1)
    idx, emask = model._neighbour_graph(z, mask_all, n_forced=2)
    N = p4_all.shape[1]
    assert idx.shape[-1] == 4 + 2, idx.shape
    assert ((idx[:, :K] == N - 2).any(-1) & (idx[:, :K] == N - 1).any(-1)).all()
    assert emask[:, N - 2, -2].max() == 0.0 and emask[:, N - 1, -1].max() == 0.0, \
        "a beam is its own neighbour"

    # covariance: transform the jet and the beams together
    rapidity = torch.tensor(1.3, dtype=torch.float64)
    moved = SO3CMessageSetClassifier(channels=4, rounds=2, beams=True,
                                     neighbors=4, dtype=torch.float64)
    moved.load_state_dict(model.state_dict())
    with torch.no_grad():
        moved.beam_p4.copy_(boost_z(model.beam_p4, rapidity))
    xb = x.clone()
    xb[..., :4] = boost_z(x[..., :4], rapidity) * mask.unsqueeze(-1)
    assert (moved(xb) - out).abs().max() < 1e-10 * max(1.0, out.abs().max().item())


def test_beam_energy_keeps_parameters_default_and_covariance() -> None:
    """beam_energy (plan C1): same parameters; the default is untouched; at
    E_b = 0.02 the model is still exactly covariant with the beams moved
    along; and the value really reaches the model (logits change), so the
    covariance check is not vacuous."""
    from benchmarks.so3c_models import SO3CMessageSetClassifier

    def boost_z(p4, rapidity):
        ch, sh = torch.cosh(rapidity), torch.sinh(rapidity)
        E, px, py, pz = p4.unbind(-1)
        return torch.stack([ch * E + sh * pz, px, py, sh * E + ch * pz], -1)

    def make(**kw):
        torch.manual_seed(0)
        return SO3CMessageSetClassifier(channels=4, rounds=2, beams=True,
                                        dtype=torch.float64, **kw)

    ref, low, unit = make(), make(beam_energy=0.02), make(beam_energy=1.0)
    count = lambda m: sum(q.numel() for q in m.parameters())
    assert count(ref) == count(low) == count(unit)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for head in ref.w_head:
            head.weight.copy_(0.4 * torch.randn(head.weight.shape, dtype=torch.float64, generator=g))
    for m in (low, unit):
        m.load_state_dict({k: v for k, v in ref.state_dict().items() if k != "beam_p4"},
                          strict=False)
    B, K = 3, 9
    n = torch.tensor([K, 6, 4])
    mask = (torch.arange(K)[None, :] < n[:, None]).double()
    pv = (torch.randn(B, K, 3, dtype=torch.float64, generator=g) * 0.4
          + torch.tensor([2.0, 0.5, 1.0], dtype=torch.float64))
    E = pv.norm(dim=-1, keepdim=True)
    x = torch.cat([torch.cat([E, pv], -1) * mask[..., None], mask[..., None]], -1)

    out_ref, out_unit, out_low = ref(x), unit(x), low(x)
    assert torch.equal(out_ref, out_unit), "explicit beam_energy=1.0 must equal the default"
    assert (out_low - out_ref).abs().max() > 1e-4, "beam_energy did not reach the model"

    rapidity = torch.tensor(1.1, dtype=torch.float64)
    moved = make(beam_energy=0.02)
    moved.load_state_dict(low.state_dict())
    with torch.no_grad():
        moved.beam_p4.copy_(boost_z(low.beam_p4, rapidity))
    xb = x.clone()
    xb[..., :4] = boost_z(x[..., :4], rapidity) * mask.unsqueeze(-1)
    assert (moved(xb) - out_low).abs().max() < 1e-10 * max(1.0, out_low.abs().max().item())


def _lab_jets(B=4, K=9, seed=5):
    """Massless jets along a random-ish axis, float64, with padding."""
    g = torch.Generator().manual_seed(seed)
    n = torch.tensor([K, 7, 4, K - 2][:B])
    mask = (torch.arange(K)[None, :] < n[:, None]).double()
    pv = (torch.randn(B, K, 3, dtype=torch.float64, generator=g) * 0.3
          + torch.tensor([1.5, -0.7, 0.9], dtype=torch.float64))
    E = pv.norm(dim=-1, keepdim=True)
    p4 = torch.cat([E, pv], -1) * mask[..., None]
    return p4, mask, g


def _lorentz(rapidity_vec, angle_z=0.0):
    """4x4 Lorentz matrix: a rotation about z, then a boost along a vector."""
    eta = torch.as_tensor(rapidity_vec, dtype=torch.float64)
    r = eta.norm()
    n = eta / r
    ch, sh = torch.cosh(r), torch.sinh(r)
    L = torch.eye(4, dtype=torch.float64)
    L[0, 0] = ch
    L[0, 1:] = sh * n
    L[1:, 0] = sh * n
    L[1:, 1:] = torch.eye(3, dtype=torch.float64) + (ch - 1) * torch.outer(n, n)
    a = torch.tensor(angle_z, dtype=torch.float64)   # float32 here broke orthogonality at 1e-8
    c, s_ = torch.cos(a), torch.sin(a)
    Rz = torch.eye(4, dtype=torch.float64)
    Rz[1, 1], Rz[1, 2], Rz[2, 1], Rz[2, 2] = c, -s_, s_, c
    return L @ Rz


def test_lab_features_match_direct_lab_frame() -> None:
    """Plan C4/C5: the invariant formulas reproduce ParT's features computed
    directly from the lab-frame components, at two beam energies."""
    from benchmarks.so3c_models import _lab_node_features, _lab_pair_features
    p4, mask, _ = _lab_jets()
    P = (p4 * mask[..., None]).sum(1, keepdim=True)
    E, px, py, pz = p4.unbind(-1)
    EJ, pxJ, pyJ, pzJ = P.unbind(-1)
    pt, ptJ = torch.hypot(px, py), torch.hypot(pxJ, pyJ)
    y = 0.5 * torch.log((E + pz) / (E - pz))
    yJ = 0.5 * torch.log((EJ + pzJ) / (EJ - pzJ))
    dphi = torch.remainder(torch.atan2(py, px) - torch.atan2(pyJ, pxJ) + torch.pi,
                           2 * torch.pi) - torch.pi
    want_node = torch.stack([torch.log(E), torch.log(pt), torch.log(E / EJ),
                             torch.log(pt / ptJ), y - yJ, dphi.abs(),
                             torch.sqrt((y - yJ) ** 2 + dphi ** 2)], -1)
    phi = torch.atan2(py, px)
    dphi_ab = torch.remainder(phi[:, :, None] - phi[:, None, :] + torch.pi, 2 * torch.pi) - torch.pi
    dy_ab = y[:, :, None] - y[:, None, :]
    delta = torch.sqrt(dy_ab ** 2 + dphi_ab ** 2)
    ptmin = torch.minimum(pt[:, :, None], pt[:, None, :])
    m2 = 2 * (E[:, :, None] * E[:, None, :] - p4[..., 1:] @ p4[..., 1:].transpose(-1, -2))
    want_pair = torch.stack([torch.log(delta), torch.log(ptmin * delta),
                             torch.log(ptmin / (pt[:, :, None] + pt[:, None, :])),
                             torch.log(m2)], -1)
    K = p4.shape[1]
    off = (mask[:, :, None] * mask[:, None, :] * (1 - torch.eye(K, dtype=torch.float64))).bool()
    for eb in (1.0, 0.02):
        beams = torch.tensor([[eb, 0, 0, eb], [eb, 0, 0, -eb]], dtype=torch.float64)
        got = _lab_node_features(p4, P, beams, mask)
        assert torch.allclose(got[mask.bool()], want_node[mask.bool()], atol=1e-6), eb
        got_pair = _lab_pair_features(p4, beams, mask)
        assert torch.allclose(got_pair[off], want_pair[off], atol=1e-6), eb
        assert got_pair[~off].abs().max() == 0.0


def _lab_model(**kw):
    from benchmarks.so3c_models import SO3CMessageSetClassifier
    torch.manual_seed(0)
    m = SO3CMessageSetClassifier(channels=4, rounds=2, beams=True,
                                 dtype=torch.float64, **kw)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for head in m.w_head:
            head.weight.copy_(0.4 * torch.randn(head.weight.shape, dtype=torch.float64, generator=g))
    return m


def test_flow_T_zero_switches_the_flow_off() -> None:
    """T=0 makes the logits independent of the flow heads, with zero but
    finite gradients through them; T=1 keeps the flow active."""
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)
    m0 = _lab_model(pair_lab=True, T=0.0)
    m1 = _lab_model(pair_lab=True)
    m1.load_state_dict(m0.state_dict())
    before0, before1 = m0(x), m1(x)
    with torch.no_grad():
        for model in (m0, m1):
            for head in model.w_head:
                head.weight.add_(1.0)
    after0 = m0(x)
    assert torch.equal(after0, before0)
    assert not torch.equal(m1(x), before1)
    m0.zero_grad()
    torch.nn.functional.cross_entropy(after0, torch.tensor([0, 1, 1, 0])).backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in m0.parameters())
    assert all(torch.count_nonzero(head.weight.grad) == 0 for head in m0.w_head)


def test_lab_switches_exactly_covariant_and_beam_axis_invariant() -> None:
    """With the beams moved along, a general Lorentz transformation leaves
    the logits unchanged; with the beams fixed, so does a rotation about the
    beam axis. The flow heads are excited so the checks are not vacuous."""
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)
    for kw in ({"lab_scalars": True}, {"pair_lab": True},
               {"lab_scalars": True, "pair_lab": True}):
        m = _lab_model(**kw)
        out = m(x)
        assert out.abs().max() > 1e-3
        L = _lorentz([0.6, -0.4, 0.9], angle_z=0.7)
        moved = _lab_model(**kw)
        moved.load_state_dict(m.state_dict())
        with torch.no_grad():
            moved.beam_p4.copy_(m.beam_p4 @ L.T)
        xb = x.clone()
        xb[..., :4] = (p4 @ L.T) * mask[..., None]
        assert (moved(xb) - out).abs().max() < 1e-9 * max(1.0, out.abs().max().item()), kw
        Rz = _lorentz([0.0, 0.0, 1e-30], angle_z=1.3)        # pure rotation about z
        xr = x.clone()
        xr[..., :4] = (p4 @ Rz.T) * mask[..., None]
        assert (m(xr) - out).abs().max() < 1e-9 * max(1.0, out.abs().max().item()), kw


def test_lab_switches_finite_at_zero_pt_and_wired_in() -> None:
    """A constituent along the beam axis (pT = 0) keeps logits and gradients
    finite; the new inputs reach trainable weights; parameter counts grow by
    7 x scalar_dim (lab_scalars) and 4 x act_hidden per round (pair_lab)."""
    p4, mask, _ = _lab_jets()
    p4[0, 1] = torch.tensor([2.0, 0.0, 0.0, 2.0], dtype=torch.float64)   # pT = 0
    x = torch.cat([p4, mask[..., None]], -1)
    base = _lab_model()
    count = lambda m: sum(q.numel() for q in m.parameters())
    lab, pair = _lab_model(lab_scalars=True), _lab_model(pair_lab=True)
    assert count(lab) - count(base) == 7 * 8                  # scalar_dim 8
    assert count(pair) - count(base) == 4 * 16 * 2            # act_hidden 16, 2 rounds
    for m, grab in ((lab, lambda m: m.h_init.weight.grad[:, -7:]),
                    (pair, lambda m: m.edge[0][0].weight.grad[:, m._n_pair_in - 4:m._n_pair_in])):
        out = m(x)
        assert torch.isfinite(out).all()
        torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 1, 0])).backward()
        assert all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)
        assert grab(m).abs().max() > 0, "the new inputs do not reach the weights"


def test_pair_lab_set_selects_features_and_keeps_all_identical() -> None:
    """The 2026-10-18 ablation: pair_lab_set="all" is the existing model
    bit for bit; "frame" (ln Delta, ln kT, ln z) and "mass" (ln m^2) feed 3
    and 1 of the four features, each reaches trainable weights, and the model
    stays exactly covariant with the beams moved along. "delta_z" (ln Delta,
    ln z; 2026-11-08) has no momentum scale, so it can form neither ln kT nor
    ln m^2."""
    import pytest
    from benchmarks.so3c_models import (PAIR_LAB_FEATURES, PAIR_LAB_SETS,
                                         SO3CMessageSetClassifier)
    names = lambda key: tuple(PAIR_LAB_FEATURES[i] for i in PAIR_LAB_SETS[key])
    assert names("frame") == ("ln_delta", "ln_kt", "ln_z") and names("mass") == ("ln_m2",)
    assert names("delta_z") == ("ln_delta", "ln_z")
    assert names("all") == PAIR_LAB_FEATURES
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)
    # the 4th stacked feature really is ln m^2 = ln((p_a + p_b)^2)
    from benchmarks.so3c_models import _lab_pair_features
    beams = torch.tensor([[1.0, 0, 0, 1.0], [1.0, 0, 0, -1.0]], dtype=torch.float64)
    m2 = 2 * (p4[..., 0, None] * p4[..., None, :, 0] - p4[..., 1:] @ p4[..., 1:].transpose(-1, -2))
    got = _lab_pair_features(p4, beams, mask)[..., 3]
    off = (mask[:, :, None] * mask[:, None, :] * (1 - torch.eye(p4.shape[1], dtype=torch.float64))).bool()
    assert torch.allclose(got[off], torch.log(m2[off]), atol=1e-6)
    count = lambda m: sum(q.numel() for q in m.parameters())
    old, new = _lab_model(pair_lab=True), _lab_model(pair_lab=True, pair_lab_set="all")
    assert [(k, v.shape) for k, v in old.state_dict().items()] == \
           [(k, v.shape) for k, v in new.state_dict().items()]
    assert torch.equal(old(x), new(x))
    base = _lab_model()
    L = _lorentz([0.6, -0.4, 0.9], angle_z=0.7)
    for name, n_feat in (("frame", 3), ("mass", 1), ("delta_z", 2)):
        m = _lab_model(pair_lab=True, pair_lab_set=name)
        assert count(m) - count(base) == n_feat * 16 * 2, name     # act_hidden 16, 2 rounds
        out = m(x)
        assert torch.isfinite(out).all()
        torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 1, 0])).backward()
        w = m.edge[0][0].weight.grad[:, m._n_pair_in - n_feat:m._n_pair_in]
        assert w.abs().max() > 0, "the selected features do not reach the weights: " + name
        moved = _lab_model(pair_lab=True, pair_lab_set=name)
        moved.load_state_dict(m.state_dict())
        with torch.no_grad():
            moved.beam_p4.copy_(m.beam_p4 @ L.T)
            xb = x.clone()
            xb[..., :4] = (p4 @ L.T) * mask[..., None]
            ref = m(x)
            assert (moved(xb) - ref).abs().max() < 1e-9 * max(1.0, ref.abs().max().item()), name
    with pytest.raises(ValueError):
        SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, pair_lab_set="mass")
    with pytest.raises(ValueError):
        SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, pair_lab=True,
                                 pair_lab_set="no-such-set")


def test_pair_lab_set_cli_guard() -> None:
    import pytest
    from benchmarks.run_top_tagging import main
    with pytest.raises(SystemExit):
        main(["--quick", "--beams", "--pair-lab-set", "mass"])


def test_pair_lab_permutation_invariant_and_guards() -> None:
    import pytest
    from benchmarks.so3c_models import SO3CMessageSetClassifier
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)
    m = _lab_model(pair_lab=True, lab_scalars=True)
    out = m(x)
    perm = torch.tensor([3, 0, 8, 5, 1, 7, 2, 6, 4])
    xp = x[:, perm]
    assert (m(xp) - out).abs().max() < 1e-10 * max(1.0, out.abs().max().item())
    with pytest.raises(ValueError):
        SO3CMessageSetClassifier(channels=4, rounds=2, lab_scalars=True)
    with pytest.raises(ValueError):          # the ranking metric needs a sparse graph
        SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, knn_metric="angle")
    with pytest.raises(ValueError):
        SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, neighbors=4,
                                 knn_metric="no-such-metric")


def _knn_model(**kw):
    """A small so3c_knn_set-style model with every zero-init head excited."""
    from benchmarks.so3c_models import SO3CMessageSetClassifier
    torch.manual_seed(0)
    m = SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, dtype=torch.float64, **kw)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for head in list(m.w_head) + list(m.att_head):
            head.weight.copy_(0.4 * torch.randn(head.weight.shape, dtype=torch.float64, generator=g))
            head.bias.copy_(0.2 * torch.randn(head.bias.shape, dtype=torch.float64, generator=g))
    return m


def test_knn_set_angle_graph_is_the_jet_frame_angle_and_frame_independent() -> None:
    """so3c_knn_set's ranking key is 1 - cos theta*_ab in the jet rest frame
    (checked against an explicit boost to that frame), its neighbour sets
    are the same in every frame (beams moved along), and the beams are in
    every real node's list."""
    p4, mask, _ = _lab_jets()
    m = _knn_model(neighbors=3, knn_metric="angle", attention=True, pair_lab=True)
    beam = m.beam_p4.unsqueeze(0).expand(p4.shape[0], 2, 4)
    p4_all = torch.cat([p4 * mask[..., None], beam], 1)
    mask_all = torch.cat([mask, mask.new_ones(p4.shape[0], 2)], 1)
    z = torch.zeros(p4_all.shape[:2] + (3,), dtype=torch.complex128)
    idx, em = m._neighbour_graph(z, mask_all, n_forced=2, p4=p4_all)
    # the angle by brute force: boost each jet to its rest frame
    for b in range(p4.shape[0]):
        n = int(mask[b].sum())
        P = p4[b, :n].sum(0)
        beta = P[1:] / P[0]
        g = 1.0 / torch.sqrt(1 - beta @ beta)
        bb = beta @ beta
        L = torch.eye(4, dtype=torch.float64)
        L[0, 0] = g
        L[0, 1:] = -g * beta
        L[1:, 0] = -g * beta
        L[1:, 1:] += (g - 1) * torch.outer(beta, beta) / bb
        q = p4[b, :n] @ L.T
        u = q[:, 1:] / q[:, 1:].norm(dim=-1, keepdim=True)
        ang = 1 - u @ u.T
        ang.fill_diagonal_(float("inf"))
        for a in range(n):
            want = set(ang[a].argsort()[:min(3, n - 1)].tolist())
            got = set(idx[b, a, :3][em[b, a, :3] > 0].tolist())
            assert got == want, (b, a, got, want)
            assert idx[b, a, 3:].tolist() == [p4.shape[1], p4.shape[1] + 1]   # the beams
    # the same sets after a general Lorentz transformation of jet and beams
    L = _lorentz([0.6, -0.4, 0.9], angle_z=0.7)
    idx2, em2 = m._neighbour_graph(z, mask_all, n_forced=2, p4=p4_all @ L.T)
    for b in range(p4.shape[0]):
        for a in range(int(mask[b].sum())):
            assert set(idx[b, a][em[b, a] > 0].tolist()) == set(idx2[b, a][em2[b, a] > 0].tolist())


def test_knn_set_attention_starts_as_the_mean_and_full_graph_equals_dense() -> None:
    """Zero-init attention is the mean aggregation exactly; and a sparse graph
    that covers every partner reproduces the dense model (self-edges off), with
    the pair features gathered per edge in the dense layout."""
    from benchmarks.so3c_models import SO3CMessageSetClassifier
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)

    def build(**kw):
        torch.manual_seed(0)
        return SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, pair_lab=True,
                                        self_edges=False, dtype=torch.float64, **kw)
    g = torch.Generator().manual_seed(9)
    dense = build()
    with torch.no_grad():
        for head in dense.w_head:
            head.weight.copy_(0.4 * torch.randn(head.weight.shape, dtype=torch.float64, generator=g))
    ref = dense(x)
    assert ref.abs().max() > 1e-3
    for kw in ({"attention": True}, {"neighbors": 9}, {"neighbors": 9, "knn_metric": "angle"},
               {"neighbors": 9, "knn_metric": "angle", "attention": True}):
        m = build(**kw)
        missing, unexpected = m.load_state_dict(dense.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("att_head") for k in missing), (missing, unexpected)
        assert (m(x) - ref).abs().max() < 1e-12 * max(1.0, ref.abs().max().item()), kw


def test_knn_set_is_covariant_permutation_invariant_and_trains() -> None:
    """The default so3c_knn_set (angle kNN, attention, beams, pair_lab), with
    every head excited and a graph smaller than the jet: exactly covariant with
    the beams moved along, invariant under rotations about the beam axis and
    under relabelling; attention changes the function once excited; finite
    gradients reach the attention heads."""
    from benchmarks.models import build_model
    m = build_model("so3c_knn_set", in_features=4, out_features=2,
                    representation="constituents", so3c_kwargs={"channels": 4, "rounds": 2})
    assert (m.neighbors, m.knn_metric, m.attention, m.pair_lab, m.beams) == (16, "angle", True, True, True)
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)
    kw = dict(neighbors=3, knn_metric="angle", attention=True, pair_lab=True)
    m = _knn_model(**kw)
    out = m(x)
    tol = 1e-9 * max(1.0, out.abs().max().item())
    L = _lorentz([0.6, -0.4, 0.9], angle_z=0.7)
    moved = _knn_model(**kw)
    moved.load_state_dict(m.state_dict())
    with torch.no_grad():
        moved.beam_p4.copy_(m.beam_p4 @ L.T)
        xb, xr = x.clone(), x.clone()
        xb[..., :4] = (p4 @ L.T) * mask[..., None]
        Rz = _lorentz([0.0, 0.0, 1e-30], angle_z=1.3)
        xr[..., :4] = (p4 @ Rz.T) * mask[..., None]
        assert (moved(xb) - out).abs().max() < tol
        assert (m(xr) - out).abs().max() < tol
        perm = torch.tensor([3, 0, 8, 5, 1, 7, 2, 6, 4])
        assert (m(x[:, perm]) - out).abs().max() < tol
        mean = _knn_model(neighbors=3, knn_metric="angle", attention=False, pair_lab=True)
        mean.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("att_head")})
        assert (mean(x) - out).abs().max() > 1e-4, "excited attention changes nothing"
    torch.nn.functional.cross_entropy(m(x), torch.tensor([0, 1, 1, 0])).backward()
    assert all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)
    assert m.att_head[0].weight.grad.abs().max() > 0


def test_knn_set_runs_at_k128() -> None:
    """At K=128 the default so3c_knn_set builds a 16 + 2 graph per node and
    trains a step in float32 (shapes and finiteness; synthetic jets)."""
    from benchmarks.models import build_model
    g = torch.Generator().manual_seed(1)
    x = _random_jets(3, 128, g).float()
    torch.manual_seed(0)
    m = build_model("so3c_knn_set", in_features=4, out_features=2, dtype=torch.float32,
                    representation="constituents", so3c_kwargs={})
    out = m(x)
    assert out.shape == (3, 2) and torch.isfinite(out).all()
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 1])).backward()
    assert all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)


def test_pair_lab_fp64_fixes_collinear_pairs_and_changes_nothing_else() -> None:
    """pair_lab_fp64 (2026-10-25 probe screen): in a float32 model the pair
    features become the float64 ones cast back, which fixes the near-collinear
    pairs float32 garbles; the parameters, the float64 model and the default
    (off) path are unchanged, and covariance with the beams moved along holds."""
    import pytest
    from benchmarks.so3c_models import SO3CMessageSetClassifier, _lab_pair_features
    p4, mask, _ = _lab_jets()
    # two nearly parallel constituents in jet 0 (1 mrad): <p_a, p_b> cancels in
    # float32. The momenta are made float32-representable, as the stored data
    # are, so the float64 features of the float32 inputs are the exact ones.
    p4[0, 1] = p4[0, 0] * 0.7
    p4[0, 1, 1:] += 1e-3 * torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64)
    p4[0, 1, 0] = p4[0, 1, 1:].norm()
    p4 = p4.float().double()
    x = torch.cat([p4, mask[..., None]], -1)
    beams = torch.tensor([[1.0, 0, 0, 1.0], [1.0, 0, 0, -1.0]], dtype=torch.float64)
    exact = _lab_pair_features(p4, beams, mask)
    off32 = _lab_pair_features(p4.float(), beams.float(), mask.float()).double()
    assert (off32[0, 0, 1] - exact[0, 0, 1]).abs().max() > 0.1      # float32 is garbled here

    def build(dt, **kw):
        torch.manual_seed(0)
        return SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, pair_lab=True,
                                        dtype=dt, **kw)
    m32, f32 = build(torch.float32), build(torch.float32, pair_lab_fp64=True)
    assert [(k, v.shape) for k, v in m32.state_dict().items()] == \
           [(k, v.shape) for k, v in f32.state_dict().items()]
    # the features the switched model feeds its edges: the float64 ones, cast back
    seen = {}
    import benchmarks.so3c_models as SM
    orig = SM._lab_pair_features
    def spy(*a):
        out = orig(*a); seen.setdefault("dtype", a[0].dtype); seen["out"] = out
        return out
    SM._lab_pair_features = spy
    try:
        f32(x.float())
    finally:
        SM._lab_pair_features = orig
    assert seen["dtype"] == torch.float64
    # real constituents only (the model appends the two beam nodes)
    assert (seen["out"][:, :9, :9] - exact).abs().max() < 1e-9
    # float64 model: the switch is a no-op, bit for bit
    m64, s64 = build(torch.float64), build(torch.float64, pair_lab_fp64=True)
    assert torch.equal(m64(x), s64(x))
    # the switched float32 model is much closer to the float64 one on the garbled jet
    with torch.no_grad():
        ref = m64(x)[0]
        for m in (m32, f32):
            m.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
        err_off = (m32(x.float())[0].double() - ref).abs().max()
        err_on = (f32(x.float())[0].double() - ref).abs().max()
    assert err_on < err_off, (err_on, err_off)
    # covariance with the beams moved along (float64 model with the switch on)
    L = _lorentz([0.6, -0.4, 0.9], angle_z=0.7)
    moved = build(torch.float64, pair_lab_fp64=True)
    moved.load_state_dict(s64.state_dict())
    with torch.no_grad():
        moved.beam_p4.copy_(s64.beam_p4 @ L.T)
        xb = x.clone(); xb[..., :4] = (p4 @ L.T) * mask[..., None]
        out = s64(x)
        assert (moved(xb) - out).abs().max() < 1e-9 * max(1.0, out.abs().max().item())
    with pytest.raises(ValueError):
        SO3CMessageSetClassifier(channels=4, rounds=2, beams=True, pair_lab_fp64=True)
    from benchmarks.run_top_tagging import main
    with pytest.raises(SystemExit):
        main(["--quick", "--beams", "--pair-lab-fp64"])


def test_pair_lab_with_pair_latent_and_width() -> None:
    """Window 2026-10-24: --pair-lab on top of the pair latent and of w64s24.
    The four features reach the edge layer and, with the pair latent, its
    initial state E (pair_init reads the same edge input); the parameter
    count grows by exactly that; the model stays exactly covariant with the
    beams moved along, invariant under a rotation about the beam axis and
    under relabelling the constituents."""
    p4, mask, _ = _lab_jets()
    x = torch.cat([p4, mask[..., None]], -1)
    count = lambda m: sum(q.numel() for q in m.parameters())
    L = _lorentz([0.6, -0.4, 0.9], angle_z=0.7)
    Rz = _lorentz([0.0, 0.0, 1e-30], angle_z=1.3)
    perm = torch.tensor([3, 0, 8, 5, 1, 7, 2, 6, 4])
    for kw, hid, extra in (({"pair_latent": 3}, 16, 4 * 3),
                           ({"act_hidden": 32, "msg_dim": 12, "scalar_dim": 12}, 32, 0)):
        without, m = _lab_model(**kw), _lab_model(pair_lab=True, **kw)
        assert count(m) - count(without) == 4 * hid * 2 + extra, kw   # 2 rounds
        out = m(x)
        assert torch.isfinite(out).all() and out.abs().max() > 1e-3, kw
        torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 1, 0])).backward()
        # every input column of every round's edge layer, and of the pair
        # state's initialisation, reaches the loss: no block of the edge input
        # (pair | lab | node | h | E) is mis-sliced into dead columns
        o = m._n_pair_in
        for r in range(m.rounds):
            live = m.edge[r][0].weight.grad.abs().amax(0) > 0
            assert live.all(), (kw, r, (~live).nonzero().flatten().tolist())
            assert live[o - 4:o].all(), (kw, r)
        if m.pair_latent:
            assert (m.pair_init.weight.grad.abs().amax(0) > 0).all(), "E does not see pair_lab"
        tol = 1e-9 * max(1.0, out.abs().max().item())
        moved = _lab_model(pair_lab=True, **kw)
        moved.load_state_dict(m.state_dict())
        with torch.no_grad():
            moved.beam_p4.copy_(m.beam_p4 @ L.T)
            xb, xr = x.clone(), x.clone()
            xb[..., :4] = (p4 @ L.T) * mask[..., None]
            xr[..., :4] = (p4 @ Rz.T) * mask[..., None]
            ref = m(x)
            assert (moved(xb) - ref).abs().max() < tol, kw
            assert (m(xr) - ref).abs().max() < tol, kw
            assert (m(x[:, perm]) - ref).abs().max() < 1e-10 * max(1.0, ref.abs().max().item()), kw


def test_message_set_matches_golden() -> None:
    """Logits and parameter gradients equal those of the implementation the
    published numbers were measured with, for every switch combination.

    tests/data/so3c_message_golden.npz was written from that implementation
    (SO3C repo at 16302b1) before the forward pass was rewritten for speed,
    so a rewrite has to be the same function, not merely a covariant one.
    Gradients are stored as 32 fixed random projections
    (gradient_fingerprint), which keeps the fixture small enough to ship in
    a notebook bundle.
    Every zero-init head is excited (tests/message_golden.py), so the flow,
    the vector update and the pair latent are all live.
    """
    for name, (err_l, err_g) in _golden_errors("cpu").items():
        assert err_l < 1e-10 and err_g < 1e-9, (name, err_l, err_g)


def test_message_set_matches_reference() -> None:
    """The same claim without a stored fixture: the current forward pass
    against the pre-rewrite implementation, same weights, same device."""
    for name, (err_l, err_g) in _reference_errors("cpu").items():
        assert err_l < 1e-10 and err_g < 1e-9, (name, err_l, err_g)


def test_message_set_soft_mask_matches_reference() -> None:
    """Equivalence beyond 0/1 masks: with a fractional mask the current and
    the pre-rewrite implementation give the same logits and the same
    gradient with respect to every input column, including the mask.
    (A review found the first version of _pair_mix_pre matched only on 0/1
    masks, having dropped a mask multiply that is a no-op there.)"""
    from tests.message_golden import load_reference_module
    from benchmarks.so3c_models import SO3CMessageSetClassifier as New
    Old = load_reference_module().SO3CMessageSetClassifier
    kw = dict(channels=3, rounds=2, vector_channel=True, pair_latent=3,
              falpha=2, self_edges=False, beams=True)
    torch.manual_seed(0)
    new = New(dtype=torch.float64, **kw)
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for p in new.parameters():
            p.add_(0.3 * torch.randn(p.shape, dtype=torch.float64, generator=g))
    old = Old(dtype=torch.float64, **kw)
    old.load_state_dict(new.state_dict())
    pv = torch.tensor([[[2.0, 0.5, 1.0], [1.8, 0.7, 1.2], [1.1, 0.2, 0.9]]],
                      dtype=torch.float64)
    E = pv.norm(dim=-1, keepdim=True) * 1.05
    mask = torch.tensor([[[0.7], [1.0], [0.3]]], dtype=torch.float64)
    outs = []
    for m in (old, new):
        x = torch.cat([E, pv, mask], -1).requires_grad_(True)
        y = m(x)
        y.sum().backward()
        outs.append((y.detach(), x.grad))
    (yo, go), (yn, gn) = outs
    assert (yo - yn).abs().max() / yo.abs().max() < 1e-12
    assert (go - gn).abs().max() / go.abs().max() < 1e-12


def test_message_set_matches_golden_cuda() -> None:
    """The same function on the card: CUDA kernels for the cross products,
    complex arithmetic and broadcasts must reproduce the CPU fixture.

    CPU tests cannot see device-specific behaviour (the resume bug that
    lost two seeds was GPU-only), so the K=64 notebooks run this on the card
    before training and require it to pass, not skip.
    """
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("no CUDA here")
    for name, (err_l, err_g) in _reference_errors("cuda").items():
        assert err_l < 1e-10 and err_g < 1e-9, ("vs reference", name, err_l, err_g)
    for name, (err_l, err_g) in _golden_errors("cuda").items():
        assert err_l < 1e-10 and err_g < 1e-9, ("vs fixture", name, err_l, err_g)


if __name__ == "__main__":
    print("\n── so3c benchmark-model tests ──")
    test_generator_invariants()
    test_classifier_invariance()
    test_eta_only_blindness()
    test_tabular_factory_wiring()
    test_set_factory_wiring()
    test_set_lorentz_invariance()
    test_trained_regime_invariance()
    test_interaction_set_is_equivariant_when_excited()
    test_covariant_set_is_equivariant_when_excited()
    test_message_set_is_equivariant_when_excited()
    test_message_set_neighbour_graph_is_equivariant()
    test_message_set_beams_are_covariant_inputs()
    test_message_set_bundle_defaults_are_unchanged()
    test_message_set_bundle_is_exactly_covariant()
    test_message_set_falpha_learns()
    test_message_set_vector_channel_is_exactly_covariant()
    test_message_set_vector_channel_trains()
    test_message_set_eq2to2_is_permutation_equivariant()
    test_message_set_pair_latent_symmetries()
    test_message_set_pair_latent_trains()
    test_message_set_knn_carries_beams()
    test_beam_energy_keeps_parameters_default_and_covariance()
    test_message_set_matches_golden()
    test_message_set_matches_reference()
    test_message_set_soft_mask_matches_reference()
    test_message_set_matches_golden_cuda()
    print("All so3c model tests passed.\n")
