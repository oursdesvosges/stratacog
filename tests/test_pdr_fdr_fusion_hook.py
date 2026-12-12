"""PDR/FDR D-T fusion tests covering config k_sigma cliffs, callable hooks, and Pareto trade-offs."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from stratacog import (
    ConfigValidationError,
    StrataCogSolver,
    load_config,
    parse_config_dict,
    verify_provenance_ledger,
)
from stratacog.stages.stage2_escape import CallableCliff, extract_pareto_front

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REACTOR_CFG_PATH = PACKAGE_ROOT / "configs" / "reactor_blanket_design.yaml"


def _coupled_pdr_tbr(be_cm: float, shield_cm: float) -> float:
    return 1.36 * (1.0 - math.exp(-be_cm / 19.0)) * (1.0 - 0.075)


def _coupled_pdr_objective(x_phys: np.ndarray) -> float:
    be_cm = float(x_phys[0])
    shield_cm = float(x_phys[1])
    tbr = _coupled_pdr_tbr(be_cm, shield_cm)
    radial_pen = 0.0022 * (be_cm + shield_cm - 75.0)
    shaping = 0.00045 * (shield_cm - 38.0) ** 2 + 0.00018 * (be_cm - 53.0) ** 2
    return tbr - radial_pen - shaping


def _exp_tf_heating_mean(x_phys: np.ndarray) -> float:
    be_cm = float(x_phys[0])
    shield_cm = float(x_phys[1])
    return 950.0 * math.exp(-0.032 * (be_cm - 25.0) - 0.085 * shield_cm)


def _exp_tf_heating_std(x_phys: np.ndarray) -> float:
    return 0.15 * _exp_tf_heating_mean(x_phys) + 1.5


def test_cliff_spec_ksigma_validation_and_roundtrip() -> None:
    cfg = load_config(REACTOR_CFG_PATH)
    c0, c1 = cfg.stage2.cliffs
    assert c0.k_sigma == pytest.approx(2.0)
    assert c0.std_rel == pytest.approx(0.15)
    assert c1.k_sigma == pytest.approx(2.0)
    assert "abs(" in c1.std_expr

    # Negative k_sigma or std_rel rejected cleanly
    base = {
        "problem": {"id": "k_val", "name": "k_val"},
        "variables": [
            {"name": "x", "min": 0.0, "max": 10.0, "initial": 5.0},
            {"name": "y", "min": 0.0, "max": 10.0, "initial": 5.0},
        ],
        "stage2": {
            "enabled": True,
            "cliffs": [
                {"kind": "expression", "name": "bad", "expr": "x + y", "operator": "<=", "limit": 8.0, "k_sigma": -1.0}
            ],
        },
    }
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)

    # Geometric cliff with probabilistic fields rejected cleanly
    base["stage2"]["cliffs"] = [
        {"kind": "halfspace", "name": "geom", "vector": [1.0, 0.0], "threshold_or_radius": 9.0, "k_sigma": 2.0}
    ]
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)

    # Unsafe or unknown-variable std_expr rejected cleanly
    base["stage2"]["cliffs"] = [
        {
            "kind": "expression",
            "name": "bad_std",
            "expr": "x",
            "operator": "<=",
            "limit": 8.0,
            "k_sigma": 2.0,
            "std_expr": "0.1 * unknown_var",
        }
    ]
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)


def test_reactor_blanket_yaml_2sigma_margins_shift_envelope(tmp_path: Path) -> None:
    cfg = load_config(REACTOR_CFG_PATH)
    res = StrataCogSolver(cfg).solve(output_dir=tmp_path / "blanket_2s", generate_illustrations=False)

    assert res.all_criteria_passed
    assert res.stage2.cliff_violations == 0
    assert res.stage2.landscape is not None and res.stage2.scaler is not None

    shield_opt = res.stage2.escaped_final_physical[1]
    assert shield_opt >= 31.7

    # Points that pass deterministically (mean <= limit) must be FORBIDDEN under 2-sigma PDR/FDR margins
    ls = res.stage2.landscape
    sc = res.stage2.scaler
    assert ls.is_forbidden(sc.to_normalized(np.array([52.0, 28.0])))  # TF heat mean=43.0<=50, 2s=55.9>50
    assert ls.is_forbidden(sc.to_normalized(np.array([31.0, 24.0])))  # VV dpa mean=2.71<=2.75, 2s=3.195>2.75


def test_pdr_fdr_callable_objective_and_cliff_hooks_e2e(tmp_path: Path) -> None:
    cfg = load_config(REACTOR_CFG_PATH)
    calls = {"n": 0}

    def tracked_obj(x_phys: np.ndarray) -> float:
        calls["n"] += 1
        return _coupled_pdr_objective(x_phys)

    def build_exp_tf_cliff(scaler):
        return CallableCliff(
            name="exp_tf_nuclear_heating_2sigma",
            fn=_exp_tf_heating_mean,
            operator="<=",
            limit=50.0,
            scaler=scaler,
            clearance_scale=5.0,
            margin=0.35,
            stiffness=45.0,
            k_sigma=2.0,
            std_fn=_exp_tf_heating_std,
        )

    out_dir = tmp_path / "pdr_fdr_hooks"
    res = StrataCogSolver(cfg, objective_hook=tracked_obj, cliff_hooks=(build_exp_tf_cliff,)).solve(
        output_dir=out_dir, generate_illustrations=True
    )

    assert res.all_criteria_passed, f"Acceptance failed: {res.acceptance}"
    assert res.stage2.cliff_violations == 0
    assert calls["n"] > 100

    x_opt = np.asarray(res.stage2.escaped_final_physical, dtype=np.float64)
    q_mean = _exp_tf_heating_mean(x_opt)
    q_std = _exp_tf_heating_std(x_opt)
    assert q_mean + 2.0 * q_std <= 50.0

    for fname in (
        "fig0_architecture_pipeline.png",
        "fig1_stage1_memory_and_stack.png",
        "fig2_stage2_energy_landscape.png",
        "fig3_stage3_sam_governance.png",
        "fig4_stage4_genesis_emergence.png",
        "report.md",
        "results.json",
        "provenance.jsonl",
    ):
        assert (out_dir / fname).is_file()

    ok, errs = verify_provenance_ledger(out_dir / "provenance.jsonl")
    assert ok and errs == []


def test_pdr_fdr_pareto_front_tradeoff() -> None:
    cfg = load_config(REACTOR_CFG_PATH)
    res0 = StrataCogSolver(cfg).solve(generate_illustrations=False, generate_report=False, write_provenance=False)
    assert res0.stage2.landscape is not None and res0.stage2.scaler is not None
    ls = res0.stage2.landscape
    sc = res0.stage2.scaler

    exp_cliff = CallableCliff(
        name="exp_tf_nuclear_heating_2sigma",
        fn=_exp_tf_heating_mean,
        operator="<=",
        limit=50.0,
        scaler=sc,
        clearance_scale=5.0,
        k_sigma=2.0,
        std_fn=_exp_tf_heating_std,
    )

    feasible_pts = []
    objectives = []
    for be_cm in np.linspace(40.0, 64.0, 13):
        for shield_cm in np.linspace(32.0, 52.0, 11):
            x = np.array([be_cm, shield_cm], dtype=np.float64)
            z = sc.to_normalized(x)
            if ls.is_forbidden(z) or exp_cliff.is_forbidden(z):
                continue
            feasible_pts.append(x)
            objectives.append([_coupled_pdr_tbr(be_cm, shield_cm), be_cm + shield_cm])

    assert len(feasible_pts) >= 20
    front_idx = extract_pareto_front(feasible_pts, objectives, maximize_mask=(True, False))
    assert len(front_idx) >= 4

    # All Pareto designs obey 2-sigma bounds and display strictly increasing TBR with radial build
    front_pairs = sorted((objectives[i][1], objectives[i][0]) for i in front_idx)
    for radial_cm, tbr in front_pairs:
        assert radial_cm >= 72.0 and tbr >= 1.10
    tbr_vals = [p[1] for p in front_pairs]
    assert tbr_vals == sorted(tbr_vals)
