"""Tests for Stage 1: Dual P-Graph, Hebbian Assemblies, and 3-Part Pushdown Store."""

from __future__ import annotations

import pytest

from stratacog.stages.stage1_memory import (
    DualPGraphANELLA,
    DualTopologyConstraintError,
    HebbianAssemblyNetwork,
    PushdownAttractorStore,
    SignifierEdge,
    verify_single_signifier_invariant,
)


def test_dual_pgraph_single_signifier_invariant_and_rerouting() -> None:
    pg = DualPGraphANELLA(max_out_degree=6)
    pg.add_proposition("fault", "triggers", "alert", syncategorem="then", base_tension=0.18)
    pg.add_proposition("alert", "executes", "primary_action", syncategorem="and", base_tension=0.15)
    pg.add_proposition("alert", "engages", "backup_action", syncategorem="or", base_tension=0.22)
    pg.add_proposition("alert", "noise", "spurious", syncategorem="with", base_tension=0.92, utility_score=0.1, is_functional=False)

    assert verify_single_signifier_invariant(pg, "fault")
    with pytest.raises(DualTopologyConstraintError):
        node = pg.nodes[pg.signifier_to_node["fault"]]
        node.add_outgoing_edge(
            SignifierEdge(node.node_id, 2, "intruder", "rel", "est", 0.2),
            max_out_degree=pg.max_out_degree,
        )

    pruned = pg.prune()
    assert pruned == 1

    tr1 = pg.propagate("fault", max_steps=3)
    tr2 = pg.propagate("fault", max_steps=3)
    assert tr1.path_signifiers == ("fault", "alert", "primary_action")
    assert tr2.path_signifiers != tr1.path_signifiers
    assert tr2.path_signifiers[-1] == "backup_action"


def test_hebbian_assembly_recall_under_20pct_lesion() -> None:
    net = HebbianAssemblyNetwork(n_neurons=240, assembly_size=24, seed=11)
    for lbl in ("alpha", "beta", "gamma"):
        net.store_assembly(lbl)
    dead = net.lesion_neurons(0.20, seed=12)
    assert dead == 48
    for lbl in ("alpha", "beta", "gamma"):
        m = net.evaluate_partial_ignition(lbl, cue_fraction=0.70, seed=13)
        assert m.converged
        assert m.intact_recall >= 0.85
        assert m.precision >= 0.85


def test_pushdown_attractor_lifo_repeated_symbols_under_20pct_lesion() -> None:
    stack = PushdownAttractorStore(zone_size=240, zone_active=32, seed=19)
    seq = ["CHECK", "DOSE", "MONITOR", "DOSE"]
    stack.push_sequence(seq)
    stack.lesion_neurons(0.20, seed=21)
    recalled = stack.pop_all()
    assert recalled == list(reversed(seq))
