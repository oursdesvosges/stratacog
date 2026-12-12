"""PDR/FDR D-T fusion demonstration using StrataCog v0.2.0 2-sigma cliffs and runtime hooks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np

from stratacog import (
    StrataCogSolver,
    load_config,
    verify_provenance_ledger,
)
from stratacog.stages.stage2_escape import CallableCliff, extract_pareto_front


def pdr_tbr(be_cm: float, shield_cm: float) -> float:
    return 1.36 * (1.0 - math.exp(-be_cm / 19.0)) * (1.0 - 0.075)


def pdr_objective(x_phys: np.ndarray) -> float:
    be_cm = float(x_phys[0])
    shield_cm = float(x_phys[1])
    tbr = pdr_tbr(be_cm, shield_cm)
    radial_pen = 0.0022 * (be_cm + shield_cm - 75.0)
    shaping = 0.00045 * (shield_cm - 38.0) ** 2 + 0.00018 * (be_cm - 53.0) ** 2
    return tbr - radial_pen - shaping


def exp_tf_heating_mean(x_phys: np.ndarray) -> float:
    return 950.0 * math.exp(-0.032 * (float(x_phys[0]) - 25.0) - 0.085 * float(x_phys[1]))


def exp_tf_heating_std(x_phys: np.ndarray) -> float:
    return 0.15 * exp_tf_heating_mean(x_phys) + 1.5


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PDR/FDR reactor blanket sizing demo with v0.2.0 hooks.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "configs" / "reactor_blanket_design.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./stratacog_output/pdr_fdr_demo"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    tf_exp_cliff = lambda scaler: CallableCliff(  # noqa: E731
        name="exp_tf_nuclear_heating_2sigma",
        fn=exp_tf_heating_mean,
        operator="<=",
        limit=50.0,
        scaler=scaler,
        clearance_scale=5.0,
        margin=0.35,
        stiffness=45.0,
        k_sigma=2.0,
        std_fn=exp_tf_heating_std,
    )

    solver = StrataCogSolver(cfg, objective_hook=pdr_objective, cliff_hooks=(tf_exp_cliff,))
    res = solver.solve(output_dir=args.output_dir, generate_illustrations=True)
    ok_prov, prov_errs = verify_provenance_ledger(args.output_dir / "provenance.jsonl")

    x_opt = np.asarray(res.stage2.escaped_final_physical, dtype=np.float64)
    q_mean = exp_tf_heating_mean(x_opt)
    q_std = exp_tf_heating_std(x_opt)

    # Extract non-dominated TBR vs radial build Pareto trade-off across feasible space
    ls = res.stage2.landscape
    sc = res.stage2.scaler
    assert ls is not None and sc is not None
    candidates = []
    objs = []
    for be in np.linspace(40.0, 64.0, 13):
        for sh in np.linspace(32.0, 52.0, 11):
            pt = np.array([be, sh], dtype=np.float64)
            z = sc.to_normalized(pt)
            if not ls.is_forbidden(z):
                candidates.append(pt)
                objs.append([pdr_tbr(be, sh), be + sh])
    pareto_idx = extract_pareto_front(candidates, objs, maximize_mask=(True, False))

    print(f"passed={res.all_criteria_passed}, violations={res.stage2.cliff_violations}, prov_ok={ok_prov} ({len(prov_errs)} errs)")
    print(f"optimal=(be_cm={x_opt[0]:.2f}, shield_cm={x_opt[1]:.2f}), TBR={pdr_tbr(x_opt[0], x_opt[1]):.4f}, q_tf_2sigma={q_mean + 2.0 * q_std:.2f} W/m^3")
    print(f"pareto_points={len(pareto_idx)} (TBR vs be+shield radial build)")
    return 0 if res.all_criteria_passed and res.stage2.cliff_violations == 0 and ok_prov else 1


if __name__ == "__main__":
    raise SystemExit(main())
