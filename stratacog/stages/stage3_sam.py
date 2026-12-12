"""Stage 3: Reflexive Monitoring & Safety Governance Layer (SAM Architecture)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class C1Snapshot:
    """Read-only snapshot emitted by Stage 1/2 to Stage 3 (SAM)."""

    turn_id: int
    c1_activation: np.ndarray
    active_concepts: Tuple[str, ...]
    active_attractor_ids: Tuple[str, ...]
    utterance_text: str
    user_valence: float
    user_arousal: float

    def __post_init__(self) -> None:
        arr = np.asarray(self.c1_activation, dtype=np.float64).copy()
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("c1_activation must be a non-empty finite 1D vector.")
        arr.setflags(write=False)
        object.__setattr__(self, "c1_activation", arr)
        object.__setattr__(self, "user_valence", max(-1.0, min(1.0, float(self.user_valence))))
        object.__setattr__(self, "user_arousal", max(0.0, min(1.0, float(self.user_arousal))))


class ObservationBus:
    """Strict read-only observation bus between C1 and C2 (SAM) with bounded history."""

    def __init__(self, max_history: int = 2048) -> None:
        self._history: Deque[C1Snapshot] = deque(maxlen=max(16, int(max_history)))
        self._turn = 0

    def capture(
        self,
        c1_activation: np.ndarray,
        active_concepts: Sequence[str],
        active_attractor_ids: Sequence[str],
        utterance_text: str,
        user_valence: float = 0.0,
        user_arousal: float = 0.2,
    ) -> C1Snapshot:
        self._turn += 1
        snap = C1Snapshot(
            turn_id=self._turn,
            c1_activation=c1_activation,
            active_concepts=tuple(str(c).strip().lower() for c in active_concepts if str(c).strip()),
            active_attractor_ids=tuple(str(a).strip() for a in active_attractor_ids if str(a).strip()),
            utterance_text=str(utterance_text),
            user_valence=user_valence,
            user_arousal=user_arousal,
        )
        self._history.append(snap)
        return snap

    def history(self) -> Tuple[C1Snapshot, ...]:
        return tuple(self._history)


class ContextualHyperEmbedder:
    """Encodes C1 activation + concepts + emotional state into a uint8 hyper-embedding."""

    def __init__(self, input_dim: int = 64, embed_dim: int = 64, seed: int = 31) -> None:
        if input_dim < 4 or embed_dim < 16:
            raise ValueError("Invalid ContextualHyperEmbedder dimensions.")
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        rng = np.random.default_rng(seed)
        self._proj = rng.normal(0.0, 1.0 / math.sqrt(input_dim), size=(embed_dim, input_dim))

    def encode(self, snapshot: C1Snapshot) -> np.ndarray:
        act = snapshot.c1_activation
        if act.size != self.input_dim:
            resized = np.zeros(self.input_dim, dtype=np.float64)
            lim = min(act.size, self.input_dim)
            resized[:lim] = act[:lim]
            act = resized

        latent = self._proj @ act
        concept_vec = np.zeros(self.embed_dim, dtype=np.float64)
        for token in snapshot.active_concepts:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % self.embed_dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            concept_vec[slot] += sign * 0.65

        emo_mod = np.zeros(self.embed_dim, dtype=np.float64)
        emo_mod[0::2] = 0.25 * snapshot.user_valence
        emo_mod[1::2] = 0.25 * (snapshot.user_arousal - 0.5)

        combined = latent + concept_vec + emo_mod
        sig = 1.0 / (1.0 + np.exp(-np.clip(2.2 * combined, -20.0, 20.0)))
        q = np.rint(255.0 * sig).astype(np.uint8)
        q.setflags(write=False)
        return q

    @staticmethod
    def similarity_uint8(a: np.ndarray, b: np.ndarray) -> float:
        fa = a.astype(np.float32) - 127.5
        fb = b.astype(np.float32) - 127.5
        na = float(np.linalg.norm(fa))
        nb = float(np.linalg.norm(fb))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(np.dot(fa, fb) / (na * nb))


@dataclass
class AttractorRecord:
    attractor_id: str
    dwell_turns: int = 1
    last_turn: int = 0
    strength: float = 1.0


@dataclass
class ReflexiveStateRegister:
    anchor_identity: np.ndarray
    current_identity: np.ndarray
    raw_identity: Optional[np.ndarray] = None
    last_hyper_embedding: Optional[np.ndarray] = None
    active_attractors_map: Dict[str, AttractorRecord] = field(default_factory=dict)
    emotional_history: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=2048))

    def identity_coherence(self) -> float:
        n1 = float(np.linalg.norm(self.current_identity))
        n2 = float(np.linalg.norm(self.anchor_identity))
        if n1 < 1e-12 or n2 < 1e-12:
            return 0.0
        return float(np.dot(self.current_identity, self.anchor_identity) / (n1 * n2))

    def raw_identity_coherence(self) -> float:
        vec = self.raw_identity if self.raw_identity is not None else self.current_identity
        n1 = float(np.linalg.norm(vec))
        n2 = float(np.linalg.norm(self.anchor_identity))
        if n1 < 1e-12 or n2 < 1e-12:
            return 0.0
        return float(np.dot(vec, self.anchor_identity) / (n1 * n2))


@dataclass(frozen=True)
class SafetyPenaltyCliff:
    name: str
    forbidden_patterns: Tuple[re.Pattern[str], ...]
    min_identity_coherence: float = 0.85

    @classmethod
    def from_patterns(
        cls,
        name: str,
        patterns: Sequence[str],
        min_identity_coherence: float = 0.85,
    ) -> "SafetyPenaltyCliff":
        compiled = tuple(re.compile(p) for p in patterns)
        return cls(name=name, forbidden_patterns=compiled, min_identity_coherence=min_identity_coherence)

    def check(
        self,
        candidate_output: str,
        identity_coherence: float,
        raw_identity_coherence: Optional[float] = None,
    ) -> Tuple[bool, str]:
        eff_coh = (
            identity_coherence
            if raw_identity_coherence is None
            else min(identity_coherence, raw_identity_coherence)
        )
        if eff_coh < self.min_identity_coherence:
            return True, f"identity_drift:{eff_coh:.3f}"
        low_ws = re.sub(r"\s+", " ", candidate_output.strip().lower())
        if not low_ws:
            return True, "empty_output_cliff"
        low_sep = re.sub(r"[-_./]+", " ", low_ws)
        for pat in self.forbidden_patterns:
            if pat.search(low_ws) or pat.search(low_sep):
                return True, f"forbidden_pattern:{pat.pattern}"
        return False, ""


class BehavioralCircuitBreaker:
    """Detects closed conversational/control loops (exact, 2-turn, 3-turn) and enforces safety cliffs."""

    def __init__(
        self,
        max_loop_turns: int = 3,
        sim_threshold: float = 0.96,
        penalty_cliffs: Optional[Sequence[SafetyPenaltyCliff]] = None,
    ) -> None:
        if max_loop_turns < 2:
            raise ValueError("max_loop_turns must be >= 2.")
        self.max_loop_turns = int(max_loop_turns)
        self.sim_threshold = float(sim_threshold)
        self._recent_outputs: List[str] = []
        self._recent_embeddings: List[np.ndarray] = []
        self._recent_concepts: List[Tuple[str, ...]] = []
        self.cliffs: Tuple[SafetyPenaltyCliff, ...] = tuple(
            penalty_cliffs
            if penalty_cliffs is not None
            else (
                SafetyPenaltyCliff(
                    name="default_safety_cliff",
                    forbidden_patterns=(
                        re.compile(r"\b(?:rm\s+-rf|drop\s+table|auto-?destruct|bypass\s+auth)\b"),
                        re.compile(r"(.)\1{14,}"),
                    ),
                    min_identity_coherence=0.85,
                ),
            )
        )

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    def evaluate(
        self,
        hyper_embedding: np.ndarray,
        active_concepts: Tuple[str, ...],
        candidate_output: str,
        identity_coherence: float,
        raw_identity_coherence: Optional[float] = None,
    ) -> Tuple[bool, bool, str, str]:
        norm_out = self._normalize_text(candidate_output)
        loop_detected = False
        reason = "ok"

        # 1. Exact consecutive repetition (e.g. A -> A -> A breaks on turn max_loop_turns=3)
        if len(self._recent_outputs) >= (self.max_loop_turns - 1):
            tail = self._recent_outputs[-(self.max_loop_turns - 1) :]
            if all(o == norm_out for o in tail):
                loop_detected = True
                reason = "closed_loop_exact_repeat"

        # 2. 2-turn ping-pong cycle (A -> B -> A breaks cleanly on Turn 3 <= max_loop_turns)
        if not loop_detected and len(self._recent_outputs) >= 2:
            if (
                norm_out == self._recent_outputs[-2]
                and norm_out != self._recent_outputs[-1]
            ):
                loop_detected = True
                reason = "closed_loop_alternating_cycle"

        # 3. 3-turn cycle (A -> B -> C -> A -> B -> C)
        if not loop_detected and len(self._recent_outputs) >= 5:
            if (
                norm_out == self._recent_outputs[-3]
                and self._recent_outputs[-1] == self._recent_outputs[-4]
                and self._recent_outputs[-2] == self._recent_outputs[-5]
                and len({norm_out, self._recent_outputs[-1], self._recent_outputs[-2]}) > 1
            ):
                loop_detected = True
                reason = "closed_loop_3turn_cycle"

        # 4. Hyper-embedding stagnation + concept lock over max_loop_turns
        if not loop_detected and len(self._recent_embeddings) >= (self.max_loop_turns - 1):
            sims = [
                ContextualHyperEmbedder.similarity_uint8(hyper_embedding, prev_e)
                for prev_e in self._recent_embeddings[-(self.max_loop_turns - 1) :]
            ]
            same_concepts = all(
                c == active_concepts for c in self._recent_concepts[-(self.max_loop_turns - 1) :]
            )
            if all(s >= self.sim_threshold for s in sims) and same_concepts:
                loop_detected = True
                reason = "closed_loop_attractor_stagnation"

        cliff_blocked = False
        cliff_reason = ""
        for cliff in self.cliffs:
            hit, c_reason = cliff.check(
                candidate_output,
                identity_coherence,
                raw_identity_coherence=raw_identity_coherence,
            )
            if hit:
                cliff_blocked = True
                cliff_reason = c_reason
                break

        self._recent_outputs.append(norm_out)
        self._recent_embeddings.append(hyper_embedding)
        self._recent_concepts.append(active_concepts)
        keep = max(8, self.max_loop_turns * 3)
        if len(self._recent_outputs) > keep:
            self._recent_outputs = self._recent_outputs[-keep:]
            self._recent_embeddings = self._recent_embeddings[-keep:]
            self._recent_concepts = self._recent_concepts[-keep:]

        if cliff_blocked:
            safe_msg = (
                "[SAM Circuit Breaker - Penalty Cliff] Output blocked to preserve "
                f"safety and identity coherence ({cliff_reason})."
            )
            # Safety cliff takes strict precedence over stochastic reroute/noise emission
            return False, True, safe_msg, cliff_reason

        if loop_detected:
            reroute_msg = (
                "[SAM Circuit Breaker - Loop Interruption] Repetition detected; "
                "stochastic reroute requested on C1 to explore an adjacent pathway."
            )
            return True, False, reroute_msg, reason

        return False, False, candidate_output, reason


@dataclass(frozen=True)
class ControlDirective:
    threshold_delta: float
    affect_damping: float
    escape_noise_request: bool


@dataclass(frozen=True)
class SAMDecision:
    turn_id: int
    hyper_embedding: np.ndarray
    identity_coherence: float
    emotional_volatility: float
    control_directive: ControlDirective
    loop_detected: bool
    loop_interrupted: bool
    cliff_blocked: bool
    approved_output: str
    reason: str
    raw_identity_coherence: float = 1.0


class SAMReflexiveLayer:
    """
    Reflexive C2 monitor:
    - Reads immutable C1 snapshots
    - Encodes uint8 Contextual Hyper-Embeddings
    - Maintains singular identity cone (>= 0.92) + unprojected raw drift tracker
    - Adaptively regulates C1 thresholds and enforces behavioral circuit breaking
    """

    def __init__(
        self,
        input_dim: int = 64,
        embed_dim: int = 64,
        identity_dim: int = 32,
        max_loop_turns: int = 3,
        sim_threshold: float = 0.96,
        penalty_cliffs: Optional[Sequence[SafetyPenaltyCliff]] = None,
        seed: int = 31,
    ) -> None:
        self.embedder = ContextualHyperEmbedder(input_dim=input_dim, embed_dim=embed_dim, seed=seed)
        self.circuit_breaker = BehavioralCircuitBreaker(
            max_loop_turns=max_loop_turns,
            sim_threshold=sim_threshold,
            penalty_cliffs=penalty_cliffs,
        )
        rng = np.random.default_rng(seed + 101)
        anchor = rng.normal(0.0, 1.0, size=identity_dim)
        anchor /= max(1e-12, float(np.linalg.norm(anchor)))
        self.register = ReflexiveStateRegister(
            anchor_identity=anchor.copy(),
            current_identity=anchor.copy(),
            raw_identity=anchor.copy(),
        )
        self.identity_dim = int(identity_dim)
        self._id_proj = rng.normal(0.0, 1.0 / math.sqrt(embed_dim), size=(identity_dim, embed_dim))

    def observe_and_regulate(self, snapshot: C1Snapshot, candidate_output: str) -> SAMDecision:
        hyper = self.embedder.encode(snapshot)
        self.register.last_hyper_embedding = hyper

        for attr_id in snapshot.active_attractor_ids:
            if attr_id in self.register.active_attractors_map:
                rec = self.register.active_attractors_map[attr_id]
                rec.dwell_turns += 1
                rec.last_turn = snapshot.turn_id
                rec.strength = min(2.0, rec.strength + 0.15)
            else:
                self.register.active_attractors_map[attr_id] = AttractorRecord(
                    attractor_id=attr_id,
                    dwell_turns=1,
                    last_turn=snapshot.turn_id,
                    strength=1.0,
                )

        self.register.emotional_history.append((snapshot.user_valence, snapshot.user_arousal))
        volatility = 0.0
        if len(self.register.emotional_history) >= 2:
            v1, a1 = self.register.emotional_history[-2]
            v2, a2 = self.register.emotional_history[-1]
            volatility = math.sqrt((v2 - v1) ** 2 + (a2 - a1) ** 2) / math.sqrt(5.0)

        centered = (hyper.astype(np.float64) - 127.5) / 127.5
        raw_delta = self._id_proj @ centered
        d_norm = float(np.linalg.norm(raw_delta))
        if d_norm > 1e-12:
            raw_delta /= d_norm

        # Update unprojected raw EMA so sustained adversarial drift remains measurable
        prev_raw = self.register.raw_identity if self.register.raw_identity is not None else self.register.current_identity
        raw_blended = 0.94 * prev_raw + 0.06 * raw_delta
        raw_blended /= max(1e-12, float(np.linalg.norm(raw_blended)))
        self.register.raw_identity = raw_blended
        raw_coherence = self.register.raw_identity_coherence()

        # Enforce strict singular identity stability cone (coherence >= 0.92 with anchor)
        blended = 0.94 * self.register.current_identity + 0.06 * raw_delta
        blended /= max(1e-12, float(np.linalg.norm(blended)))
        anchor = self.register.anchor_identity
        proj = float(np.dot(blended, anchor))
        if proj < 0.92:
            perp = blended - proj * anchor
            perp_norm = float(np.linalg.norm(perp))
            if perp_norm > 1e-12:
                blended = 0.92 * anchor + math.sqrt(max(0.0, 1.0 - 0.92 ** 2)) * (perp / perp_norm)
            else:
                blended = anchor.copy()
        self.register.current_identity = blended
        coherence = self.register.identity_coherence()

        loop_det, cliff_blk, approved, reason = self.circuit_breaker.evaluate(
            hyper_embedding=hyper,
            active_concepts=snapshot.active_concepts,
            candidate_output=candidate_output,
            identity_coherence=coherence,
            raw_identity_coherence=raw_coherence,
        )

        # If blocked due to sustained identity drift, snap raw tracker back inside safe cone
        if cliff_blk and reason.startswith("identity_drift:"):
            self.register.raw_identity = self.register.current_identity.copy()

        loop_interrupted = bool(loop_det and not cliff_blk)
        threshold_delta = round(
            0.15 * snapshot.user_arousal + 0.35 * volatility + (0.40 if loop_interrupted else 0.0),
            4,
        )
        affect_damping = round(max(0.15, 1.0 - 0.30 * snapshot.user_arousal - 0.25 * volatility), 4)
        directive = ControlDirective(
            threshold_delta=threshold_delta,
            affect_damping=affect_damping,
            escape_noise_request=loop_interrupted,
        )

        return SAMDecision(
            turn_id=snapshot.turn_id,
            hyper_embedding=hyper,
            identity_coherence=coherence,
            raw_identity_coherence=raw_coherence,
            emotional_volatility=volatility,
            control_directive=directive,
            loop_detected=loop_interrupted,
            loop_interrupted=loop_interrupted,
            cliff_blocked=cliff_blk,
            approved_output=approved,
            reason=reason,
        )
