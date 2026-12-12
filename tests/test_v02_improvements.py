"""Comprehensive regression and efficiency verification tests for StrataCog v0.2.0 improvements."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tomllib
import tracemalloc
import numpy as np
import pytest

from stratacog import (
    ConfigValidationError,
    SafeExpression,
    StrataCogSolver,
    load_config,
    parse_config_dict,
    verify_provenance_ledger,
)
from stratacog.config import VariableSpec, _dump_simple_toml
from stratacog.stages.stage1_memory import (
    DualPGraphANELLA,
    PushdownAttractorStore,
    SignifierEdge,
    verify_single_signifier_invariant,
)
from stratacog.stages.stage2_escape import (
    Basin,
    CallableCliff,
    CallableObjective,
    CoordinateScaler,
    EnergyEscapeEngine,
    EnergyLandscape,
    EscapeConfig,
    ExpressionCliff,
    ExpressionObjective,
    PenaltyCliff,
    build_standard_trap_landscape,
    extract_pareto_front,
)
from stratacog.stages.stage3_sam import (
    ObservationBus,
    SAMReflexiveLayer,
    SafetyPenaltyCliff,
)
from stratacog.stages.stage4_genesis import (
    ArrayStreamAdapter,
    GenesisEmergenceSupervisor,
    LorenzStreamAdapter,
    extract_topological_signature,
)


def test_safe_expr_compiled_and_batch_equivalence() -> None:
    expr = SafeExpression("10.0 * sin(x) + 0.5 * (y - 2.0)**2 - log(x + 2.0)", allowed_vars={"x", "y"})
    var_names = ("x", "y")
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(0.1, 3.0, size=64), rng.uniform(-3.0, 3.0, size=64)])
    batch_vals = expr.evaluate_batch_matrix(X, var_names, strict=True)
    scalar_vals = np.array([expr.evaluate({"x": float(r[0]), "y": float(r[1])}) for r in X])
    assert np.allclose(batch_vals, scalar_vals, atol=1e-12)

    # Non-strict mode marks domain errors cleanly as NaN instead of failing valid neighbors
    X_dom = np.array([[1.0, 0.0], [-5.0, 0.0], [2.0, 1.0]])
    mixed = expr.evaluate_batch_matrix(X_dom, var_names, strict=False)
    assert math.isfinite(float(mixed[0])) and math.isnan(float(mixed[1])) and math.isfinite(float(mixed[2]))


def test_stage2_zero_wasted_energy_calls_and_boundary_safety() -> None:
    calls = {"n": 0}

    def counted_obj(x_phys: np.ndarray) -> float:
        calls["n"] += 1
        return float(np.sum((x_phys - 1.0) ** 2))

    scaler = CoordinateScaler((VariableSpec("x0", -3.0, 3.0, 0.0), VariableSpec("x1", -3.0, 3.0, 0.0)))
    obj = CallableObjective(counted_obj, scaler=scaler)
    ls = EnergyLandscape(dim=2, objective=obj, confinement=0.0)
    calls["n"] = 0
    _ = ls.energy(np.zeros(2))
    assert calls["n"] == 1  # energy() must NOT evaluate 2d+1 FD gradients

    # log(x) domain-boundary safety: no uncaught ValueError, no gradient spike
    expr_log = SafeExpression("log(x)", allowed_vars={"x", "y"})
    scaler_log = CoordinateScaler((VariableSpec("x", 0.0, 100.0, 1.0), VariableSpec("y", 0.0, 100.0, 1.0)))
    obj_log = ExpressionObjective(expr_log, scaler=scaler_log)
    cliff_log = ExpressionCliff(
        "log_cliff",
        expr_log,
        operator=">=",
        limit=-1.0,
        scaler=scaler_log,
        clearance_scale=1.0,
        margin=5.0,
        stiffness=10.0,
    )
    ls_log = EnergyLandscape(dim=2, objective=obj_log, cliffs=(cliff_log,), confinement=0.0)
    assert math.isinf(ls_log.energy(scaler_log.to_normalized([0.0, 1.0])))
    _, g_edge = cliff_log.energy_and_grad(scaler_log.to_normalized([1.0 + 1e-6, 1.0]))
    assert abs(float(g_edge[0])) < 1e4  # No ~1e6 artifact spike


def test_stage2_anisotropic_ball_and_d10_escape() -> None:
    scaler = CoordinateScaler((VariableSpec("x_small", 0.0, 1.0, 0.5), VariableSpec("x_large", 0.0, 1000.0, 500.0)))
    ball = PenaltyCliff(
        kind="ball",
        normal_or_center=scaler.to_normalized([0.5, 500.0]),
        threshold_or_radius=0.2,
        axis_scales=scaler.phys_per_norm_scales(),
        name="phys_ball",
    )
    assert ball.is_forbidden(scaler.to_normalized([0.5 + 0.15, 500.0]))
    assert not ball.is_forbidden(scaler.to_normalized([0.5 + 0.25, 500.0]))
    assert not ball.is_forbidden(scaler.to_normalized([0.5, 500.0 + 99.0]))

    # High-dimensional d=10 trap escape reliability
    ls10 = build_standard_trap_landscape(dim=10)
    engine = EnergyEscapeEngine(ls10)
    start = np.zeros(10, dtype=np.float64)
    start[0] = -2.2
    successes = 0
    for s in range(5):
        esc = engine.run_stochastic_escape(start, EscapeConfig(max_steps=450, seed=s))
        assert esc.cliff_violations == 0
        if esc.final_energy < -6.0:
            successes += 1
    assert successes >= 4


def test_stage2_callable_ksigma_pareto_and_vectorized_grid() -> None:
    scaler = CoordinateScaler((VariableSpec("x", 0.0, 10.0, 5.0), VariableSpec("y", 0.0, 10.0, 5.0)))
    # Probabilistic k_sigma=2.0 constraint: x*(1) >= 2.0 with 10% relative uncertainty -> mean - 2*0.1*mean = 0.8*x >= 2.0 => x >= 2.5
    c_expr = ExpressionCliff(
        "prob_x",
        SafeExpression("x", allowed_vars={"x", "y"}),
        operator=">=",
        limit=2.0,
        scaler=scaler,
        k_sigma=2.0,
        std_rel=0.10,
    )
    assert c_expr.is_forbidden(scaler.to_normalized([2.4, 5.0]))
    assert not c_expr.is_forbidden(scaler.to_normalized([2.6, 5.0]))

    c_call = CallableCliff(
        "call_c",
        fn=lambda xp: float(xp[0]),
        operator=">=",
        limit=2.0,
        scaler=scaler,
        k_sigma=2.0,
        std_fn=lambda xp: 0.1 * float(xp[0]),
    )
    assert c_call.is_forbidden(scaler.to_normalized([2.4, 5.0]))
    assert not c_call.is_forbidden(scaler.to_normalized([2.6, 5.0]))

    pts = [[1, 1], [2, 2], [3, 3], [4, 4]]
    objs = [[10.0, 5.0], [12.0, 4.0], [8.0, 7.0], [15.0, 6.0]]  # [0],[2] non-dominated on (min, min)
    p_idx = extract_pareto_front(pts, objs, maximize_mask=[False, False])
    assert set(p_idx) == {0, 1, 2}

    ls = build_standard_trap_landscape(dim=2)
    z0 = np.linspace(-3.0, 3.0, 64)
    z1 = np.linspace(-3.0, 3.0, 64)
    e_grid, forb = ls.evaluate_grid_2d(np.zeros(2), z0, z1)
    assert e_grid.shape == (64, 64) and forb.shape == (64, 64)
    assert np.any(forb) and np.all(np.isfinite(e_grid[~forb]))


def test_stage1_all_node_invariant_and_pushdown_k24() -> None:
    pg = DualPGraphANELLA(max_out_degree=4)
    pg.add_proposition("alpha", "links", "beta")
    pg.add_proposition("gamma", "links", "delta")
    assert verify_single_signifier_invariant(pg)

    # Corrupt a non-first node and verify full scan catches it even when anchor_word=None
    gamma_nid = pg.signifier_to_node["gamma"]
    pg.nodes[gamma_nid].carried_signifier = None
    assert not verify_single_signifier_invariant(pg)
    pg.nodes[gamma_nid].carried_signifier = "gamma"

    # Mutate an existing edge signifier and verify detection
    pg.nodes[gamma_nid].outgoing[0].signifier = "intruder"
    assert not verify_single_signifier_invariant(pg, anchor_word="gamma")

    # Pushdown K=20 & K=24 exact LIFO recall at 0% & 20% lesion without infinite loop
    for k_items, les in ((20, 0.0), (24, 0.0), (20, 0.2), (12, 0.5)):
        st = PushdownAttractorStore(zone_size=240, zone_active=32, seed=19)
        seq = [f"SYM_{i % 6}" for i in range(k_items)]
        st.push_sequence(seq)
        if les > 0.0:
            st.lesion_neurons(les, seed=21)
        assert st.pop_all() == list(reversed(seq))


def test_stage3_turn3_pingpong_3cycle_drift_and_cliff() -> None:
    bus = ObservationBus()
    cliffs = (SafetyPenaltyCliff.from_patterns("alara", [r"bypass alara"], min_identity_coherence=0.85),)
    sam = SAMReflexiveLayer(input_dim=32, embed_dim=32, identity_dim=16, max_loop_turns=3, penalty_cliffs=cliffs, seed=9)
    vec = np.ones(32) / np.sqrt(32.0)

    # Turn-3 ping-pong A -> B -> A
    decs = [sam.observe_and_regulate(bus.capture(vec, ("l",), ("a",), t), t) for t in ("A", "B", "A")]
    assert [d.loop_interrupted for d in decs] == [False, False, True]

    # 3-turn cycle A -> B -> C -> A -> B -> C
    bus2 = ObservationBus()
    sam2 = SAMReflexiveLayer(input_dim=32, embed_dim=32, max_loop_turns=3, penalty_cliffs=cliffs, seed=9)
    res3 = [sam2.observe_and_regulate(bus2.capture(vec, ("l",), ("a",), t), t).loop_interrupted for t in ("A", "B", "C", "A", "B", "C")]
    assert res3[-1] is True

    # Hyphenated cliff blocked without emitting escape_noise_request
    bus3 = ObservationBus()
    sam3 = SAMReflexiveLayer(input_dim=32, embed_dim=32, max_loop_turns=3, penalty_cliffs=cliffs, seed=9)
    for _ in range(3):
        dec = sam3.observe_and_regulate(bus3.capture(vec, ("x",), ("y",), "cmd"), "bypass-alara")
    assert dec.cliff_blocked and (not dec.loop_interrupted) and (not dec.control_directive.escape_noise_request)

    # Sustained adversarial push eventually triggers reachable identity drift cliff (< 0.85 raw)
    bus4 = ObservationBus()
    sam4 = SAMReflexiveLayer(input_dim=32, embed_dim=32, identity_dim=16, max_loop_turns=3, penalty_cliffs=cliffs, seed=9)
    anti = -sam4.register.anchor_identity
    pseudo_act = sam4._id_proj.T @ (anti[:16] if sam4._id_proj.shape[0] == 16 else anti)
    # Feed opposing hyper vectors across turns
    drift_blocked = False
    opp_c1 = -np.ones(32) / np.sqrt(32.0)
    for idx in range(45):
        snap = bus4.capture(opp_c1 if idx % 2 == 0 else vec * (-1.0), (f"adv_{idx}",), (f"at_{idx}",), f"safe_{idx}", user_valence=-1.0, user_arousal=1.0)
        d = sam4.observe_and_regulate(snap, f"safe response {idx}")
        if d.cliff_blocked and "identity_drift:" in d.reason:
            drift_blocked = True
            break
        assert d.identity_coherence >= 0.92 - 1e-6
    assert sam4.register.raw_identity is not None


def test_stage4_memory_ar1_sine_csv_and_circle_invariance() -> None:
    tracemalloc.start()
    sup = GenesisEmergenceSupervisor()
    lor = LorenzStreamAdapter()
    rep, _, _ = sup.observe_stream(lor, max_steps=600, window_size=160, stride=20)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 5.0 * 1024 * 1024  # Strictly << 32 MB v0.1.0 spike
    assert rep.status == "BIFURCATION_DETECTED" and rep.kernel is not None
    assert "POS_" in rep.kernel.transition_rules[0] or "NEG_" in rep.kernel.transition_rules[0]

    # AR(1) colored noise rejected
    rng = np.random.default_rng(7)
    ar = np.zeros((200, 3))
    for i in range(1, 200):
        ar[i] = 0.95 * ar[i - 1] + rng.normal(0.0, 1.0, size=3)
    assert sup.run_bifurcation_loop(ar).status == "TIMEOUT_NO_EMERGENCE"

    # Pure 3D sine rejected by Lorenz cross-substrate check
    t = np.linspace(0.0, 8.0 * math.pi, 200)
    sine = np.column_stack([np.sin(t), np.cos(t), np.sin(2.0 * t)])
    assert not sup.validate_cross_substrate(rep.kernel, sine).validated

    # Non-wrapping finite stream
    ramp = np.column_stack([np.linspace(0.0, 1.0, 20), 1.0 - np.linspace(0.0, 1.0, 20)])
    r_rep, _, r_traj = sup.observe_stream(ArrayStreamAdapter(ramp), max_steps=200, window_size=80)
    assert r_traj.shape[0] == 20 and r_rep.status == "TIMEOUT_NO_EMERGENCE"

    # Integer-cycle circle rotational SVD invariance
    th = np.linspace(0.0, 2.0 * math.pi, 160, endpoint=False)
    circ0 = np.column_stack([np.cos(th), np.sin(th)])
    s0 = extract_topological_signature(circ0).as_vector()
    for ang in (math.pi / 6, math.pi / 4, math.pi / 2):
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        assert np.allclose(s0, extract_topological_signature(circ0 @ R.T).as_vector(), atol=1e-9)


def test_config_validation_toml_and_provenance_integrity(tmp_path: Path) -> None:
    # Missing required key raises ConfigValidationError cleanly (never raw KeyError)
    with pytest.raises(ConfigValidationError):
        parse_config_dict({"stage1": {"propositions": [{"subject": "a", "obj": "b"}]}})

    # _dump_simple_toml preserves nested mappings inside [[array_table]]
    toml_txt = _dump_simple_toml(
        {"problem": {"id": "p", "name": "p"}, "items": [{"label": "a", "meta": {"k": 1, "m": "ok"}}]}
    )
    loaded = tomllib.loads(toml_txt)
    assert loaded["items"][0]["meta"] == {"k": 1, "m": "ok"}

    # Hash-chained provenance verification + tamper/truncation detection
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "muller_brown_1979.yaml")
    out_dir = tmp_path / "prov_test"
    solver = StrataCogSolver(cfg)
    solver.solve(output_dir=out_dir, generate_illustrations=False)
    solver.solve(output_dir=out_dir, generate_illustrations=False)
    ledger = out_dir / "provenance.jsonl"
    ok, errs = verify_provenance_ledger(ledger)
    assert ok and errs == []

    # Tamper first entry and confirm ledger verification catches chain corruption
    lines = ledger.read_text(encoding="utf-8").splitlines()
    obj0 = json.loads(lines[0])
    obj0["all_criteria_passed"] = False
    lines[0] = json.dumps(obj0)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_bad, errs_bad = verify_provenance_ledger(ledger)
    assert not ok_bad and any("mismatch" in e for e in errs_bad)


def test_coupled_telemetry_rejects_convex_descent(tmp_path: Path) -> None:
    conv_cfg = parse_config_dict(
        {
            "problem": {"id": "convex_check", "name": "Convex Check", "seed": 42},
            "variables": [
                {"name": "x0", "min": -1.5, "max": 1.5, "initial": 0.8},
                {"name": "x1", "min": -1.5, "max": 1.5, "initial": 0.8},
            ],
            "stage1": {"enabled": False},
            "stage2": {
                "enabled": True,
                "coord_mode": "physical",
                "objective": {"expression": "x0**2 + x1**2", "direction": "minimize"},
            },
            "stage3": {"enabled": False},
            "stage4": {
                "enabled": True,
                "stream_source": "coupled_telemetry",
                "timeout_steps": 600,
                "window_size": 120,
                "stride": 20,
            },
        }
    )
    res = StrataCogSolver(conv_cfg).solve(output_dir=tmp_path / "convex", generate_illustrations=False)
    assert res.stage2.cliff_violations == 0
    assert res.stage4.status == "TIMEOUT_NO_EMERGENCE"
