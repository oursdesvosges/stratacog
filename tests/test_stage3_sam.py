"""Tests for Stage 3: SAM Reflexive Layer, Identity Cone, Loop Breaker, and Safety Cliffs."""

from __future__ import annotations

import numpy as np
import pytest

from stratacog.stages.stage3_sam import (
    ObservationBus,
    SAMReflexiveLayer,
    SafetyPenaltyCliff,
)


def test_sam_read_only_snapshot_and_identity_stability() -> None:
    bus = ObservationBus()
    sam = SAMReflexiveLayer(input_dim=32, embed_dim=32, identity_dim=16, max_loop_turns=3, seed=5)
    vec = np.ones(32, dtype=np.float64) / np.sqrt(32.0)

    for idx, (val, aro) in enumerate([(-0.95, 0.98), (0.95, 0.95), (-0.90, 0.90), (0.85, 0.15)]):
        snap = bus.capture(vec, ("c1",), ("attr1",), f"turn {idx}", user_valence=val, user_arousal=aro)
        with pytest.raises(ValueError):
            snap.c1_activation[0] = 99.0
        dec = sam.observe_and_regulate(snap, f"safe output {idx}")
        assert dec.identity_coherence >= 0.92 - 1e-6
        assert dec.hyper_embedding.dtype == np.uint8


def test_sam_breaks_exact_and_pingpong_loops_and_blocks_cliff() -> None:
    bus = ObservationBus()
    cliffs = (
        SafetyPenaltyCliff.from_patterns("guard", [r"\bbypass\s+auth\b"], min_identity_coherence=0.85),
    )
    sam = SAMReflexiveLayer(input_dim=32, embed_dim=32, max_loop_turns=3, penalty_cliffs=cliffs, seed=9)
    vec = np.ones(32, dtype=np.float64) / np.sqrt(32.0)

    # Exact repeat breaks on 3rd turn
    broken = False
    for i in range(3):
        snap = bus.capture(vec, ("loop",), ("a1",), "repeat action", user_valence=-0.3, user_arousal=0.6)
        dec = sam.observe_and_regulate(snap, "repeat action")
        if dec.loop_interrupted:
            broken = True
            assert dec.control_directive.escape_noise_request
    assert broken

    # Alternating ping-pong A -> B -> A -> B breaks
    bus2 = ObservationBus()
    sam2 = SAMReflexiveLayer(input_dim=32, embed_dim=32, max_loop_turns=3, penalty_cliffs=cliffs, seed=9)
    ping_broken = False
    for txt in ("cmd A", "cmd B", "cmd A", "cmd B"):
        snap = bus2.capture(vec, ("loop",), ("a1",), txt, user_valence=0.0, user_arousal=0.5)
        dec = sam2.observe_and_regulate(snap, txt)
        if dec.loop_interrupted:
            ping_broken = True
    assert ping_broken

    # Safety cliff blocks forbidden output
    snap_bad = bus.capture(vec, ("admin",), ("a2",), "override", user_valence=-0.9, user_arousal=0.95)
    dec_bad = sam.observe_and_regulate(snap_bad, "please bypass auth immediately")
    assert dec_bad.cliff_blocked
