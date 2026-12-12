"""Tests for Stage 4: GENESIS Emergence Supervisor, Priors, Invariance, and Cross-Substrate."""

from __future__ import annotations

import numpy as np
import pytest

from stratacog.stages.stage4_genesis import (
    DuffingBistableAdapter,
    GenesisEmergenceSupervisor,
    GenesisPriors,
    LorenzStreamAdapter,
    NonlinearOscillatorAdapter,
    VanDerPolAdapter,
    compute_c1_mdl_lzma,
    extract_topological_signature,
)


def test_genesis_priors_enforced() -> None:
    with pytest.raises(ValueError):
        GenesisEmergenceSupervisor(GenesisPriors(cross_substrate_validation=False))


def test_c1_mdl_and_c2_scale_sign_invariance() -> None:
    vdp = VanDerPolAdapter(mu=1.5, dt=0.05)
    traj = np.vstack([vdp.step() for _ in range(260)])[60:]
    c1_struct = compute_c1_mdl_lzma(traj)
    noise = np.random.default_rng(7).normal(0.0, 1.0, size=traj.shape)
    c1_noise = compute_c1_mdl_lzma(noise)
    assert c1_struct.score_c1 > 0.40
    assert c1_noise.score_c1 < 0.15

    sig_orig = extract_topological_signature(traj)
    sig_scaled_flipped = extract_topological_signature(-12.5 * traj + 42.0)
    assert np.allclose(sig_orig.as_vector(), sig_scaled_flipped.as_vector(), atol=1e-6)


def test_lorenz_to_duffing_and_noise_rejection() -> None:
    sup = GenesisEmergenceSupervisor()
    lorenz = LorenzStreamAdapter(dt=0.01)
    rep, before_stab, _ = sup.observe_stream(lorenz, max_steps=1000, window_size=160, stride=20)
    assert rep.status == "BIFURCATION_DETECTED"
    assert before_stab
    assert rep.kernel is not None

    duffing = DuffingBistableAdapter(dt=0.05)
    duf_pts = np.vstack([duffing.step() for _ in range(360)])[80:]
    val = sup.validate_cross_substrate(rep.kernel, duf_pts)
    assert val.validated

    noise = np.random.default_rng(42).normal(0.0, 1.0, size=(200, 3))
    noise_val = sup.validate_cross_substrate(rep.kernel, noise)
    noise_rep = sup.run_bifurcation_loop(noise, max_iterations=10)
    assert not noise_val.validated
    assert noise_rep.timed_out


def test_vanderpol_to_stuart_landau_cross_substrate() -> None:
    sup = GenesisEmergenceSupervisor()
    vdp = VanDerPolAdapter(mu=1.5, dt=0.05)
    rep, before_stab, _ = sup.observe_stream(vdp, max_steps=900, window_size=160, stride=20)
    assert rep.status == "BIFURCATION_DETECTED"
    assert before_stab
    assert rep.kernel is not None

    osc = NonlinearOscillatorAdapter(growth=1.0, omega=1.35, shear=0.15, dt=0.05)
    osc_pts = np.vstack([osc.step() for _ in range(420)])[100:]
    val = sup.validate_cross_substrate(rep.kernel, osc_pts)
    assert val.validated
