"""Tests for Stage 2: Energy Landscape, CoordinateScaler, and 4-Level Stochastic Escape."""

from __future__ import annotations

import numpy as np

from stratacog.config import VariableSpec
from stratacog.safe_expr import SafeExpression
from stratacog.stages.stage2_escape import (
    Basin,
    CoordinateScaler,
    EnergyEscapeEngine,
    EnergyLandscape,
    EscapeConfig,
    ExpressionCliff,
    ExpressionObjective,
    build_standard_trap_landscape,
)


def test_standard_trap_escape_zero_violations() -> None:
    ls = build_standard_trap_landscape(dim=3)
    engine = EnergyEscapeEngine(ls)
    start = np.array([-2.2, 0.0, 0.0], dtype=np.float64)
    base = engine.run_local_descent(start, steps=120, lr=0.11)
    esc = engine.run_stochastic_escape(start, EscapeConfig(max_steps=420, seed=42))

    assert not base.escaped_initial_basin
    assert esc.escaped_initial_basin
    assert esc.final_energy < base.final_energy - 4.0
    assert esc.cliff_violations == 0


def test_physical_expression_objective_and_cliff() -> None:
    vars_spec = (
        VariableSpec("x", 0.0, 100.0, 20.0),
        VariableSpec("y", 0.0, 50.0, 25.0),
    )
    scaler = CoordinateScaler(vars_spec)
    obj = ExpressionObjective(
        SafeExpression("0.01*(x - 75.0)**2 + 0.02*(y - 25.0)**2", allowed_vars={"x", "y"}),
        scaler=scaler,
        direction="minimize",
        scale=1.0,
    )
    cliff = ExpressionCliff(
        name="upper_sum",
        expr=SafeExpression("x + y", allowed_vars={"x", "y"}),
        operator="<=",
        limit=108.0,
        scaler=scaler,
        clearance_scale=5.0,
    )
    basins = (
        Basin(center=scaler.to_normalized([20.0, 25.0]), depth=2.6, width=0.6),
        Basin(center=scaler.to_normalized([75.0, 25.0]), depth=8.5, width=0.6),
    )
    ls = EnergyLandscape(dim=2, basins=basins, cliffs=(cliff,), objective=obj, confinement=0.02)
    engine = EnergyEscapeEngine(ls)
    start_z = scaler.to_normalized([20.0, 25.0])
    base = engine.run_local_descent(start_z, steps=100, lr=0.1)
    esc = engine.run_stochastic_escape(start_z, EscapeConfig(max_steps=420, seed=7))

    assert esc.cliff_violations == 0
    assert esc.final_energy < base.final_energy
    phys = scaler.to_physical_dict(esc.final_state)
    assert phys["x"] + phys["y"] <= 108.0
    assert phys["x"] > 55.0
