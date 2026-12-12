"""Stage 4: GENESIS (C1 ∩ C2) Online Emergence Supervisor & Plug-and-Play Stream Adapters."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import hashlib
import lzma
import math
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Protocol, Sequence, Tuple
import numpy as np


_LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "dict_size": 4096, "preset": 1}]
_LZMA_EMPTY_OVERHEAD = len(lzma.compress(b"", format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS))


def _canonical_pc1(centered: np.ndarray) -> np.ndarray:
    """Project centered trajectory onto PC1 cleanly, resolving sigma_1 == sigma_2 degeneracy."""
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    if s.size >= 2 and (float(s[0]) - float(s[1])) <= 1e-5 * max(1e-12, float(s[0])):
        v2 = vt[:2]
        axis_cand: Optional[np.ndarray] = None
        for r in range(centered.shape[0]):
            proj = v2.T @ (v2 @ centered[r])
            nrm = float(np.linalg.norm(proj))
            if nrm > 1e-12:
                axis_cand = proj / nrm
                break
        if axis_cand is not None:
            return centered @ axis_cand
    return centered @ vt[0]


def _compute_speed_cv(arr: np.ndarray) -> float:
    """Normalized speed coefficient of variation std(||dx||)/mean(||dx||) along trajectory."""
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < 4:
        return 0.0
    speeds = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    mean_s = float(np.mean(speeds))
    if mean_s < 1e-12:
        return 0.0
    return float(np.std(speeds) / mean_s)


@dataclass(frozen=True)
class GenesisPriors:
    """The 5 constraining GENESIS priors required for emergence detection."""

    generative_exploration: bool = True
    bidirectional_env_coupling: bool = True
    structural_compression_c1: bool = True
    energetic_attractor_preference: bool = True
    cross_substrate_validation: bool = True

    def validate(self) -> None:
        missing = [
            name
            for name, active in (
                ("generative_exploration", self.generative_exploration),
                ("bidirectional_env_coupling", self.bidirectional_env_coupling),
                ("structural_compression_c1", self.structural_compression_c1),
                ("energetic_attractor_preference", self.energetic_attractor_preference),
                ("cross_substrate_validation", self.cross_substrate_validation),
            )
            if not active
        ]
        if missing:
            raise ValueError(f"Missing required GENESIS priors: {', '.join(missing)}")


@dataclass(frozen=True)
class C1Metrics:
    score_c1: float
    mdl_bits: float
    bits_per_symbol: float
    raw_bytes_len: int
    compressed_bytes_len: int
    shuffled_compressed_bytes_len: int


@dataclass(frozen=True)
class TopologicalSignature:
    lobe_persistence: float
    bistable_balance: float
    quadrant_persistence: float
    rotational_circulation: float
    transition_predictability: float
    spectral_coherence: float
    outer_mass: float

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                self.lobe_persistence,
                self.bistable_balance,
                self.quadrant_persistence,
                self.rotational_circulation,
                self.transition_predictability,
                self.spectral_coherence,
                self.outer_mass,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SymbolicKernel:
    archetype: str
    num_regimes: int
    transition_rules: Tuple[str, ...]
    predicted_topology: Dict[str, object]
    signature_vector: np.ndarray
    c1_score: float
    c2_score: float
    mdl_bits: float
    detected_at_step: int


@dataclass(frozen=True)
class BifurcationReport:
    status: str  # "BIFURCATION_DETECTED" or "TIMEOUT_NO_EMERGENCE"
    iterations_used: int
    max_iterations: int
    c1_metrics: C1Metrics
    c2_score: float
    signature: TopologicalSignature
    kernel: Optional[SymbolicKernel]
    timed_out: bool


@dataclass(frozen=True)
class CrossSubstrateValidation:
    validated: bool
    analogical_coherence_c2: float
    c1_score: float
    matched_invariants: Tuple[str, ...]
    failed_invariants: Tuple[str, ...]


def _symbolize_trajectory(window: np.ndarray, n_bins: int = 8) -> bytes:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < 8 or not np.all(np.isfinite(arr)):
        raise ValueError("Trajectory window must be finite with at least 8 samples.")

    centered = arr - np.mean(arr, axis=0, keepdims=True)
    pc1 = _canonical_pc1(centered)
    std = float(np.std(pc1))
    if std < 1e-12:
        return bytes([0] * arr.shape[0])
    z = np.clip(pc1 / std, -2.5, 2.5)
    scaled = np.floor(((z + 2.5) / 5.0) * (n_bins - 1e-6)).astype(np.uint8)
    return scaled.tobytes()


def compute_c1_mdl_lzma(
    data: np.ndarray | Sequence[str] | bytes,
    n_bins: int = 8,
    seed: int = 17,
) -> C1Metrics:
    """Compute operational C1 (MDL structural compression via low-memory raw LZMA2 vs shuffled null)."""
    if isinstance(data, (bytes, bytearray)):
        stream = bytes(data)
    elif isinstance(data, np.ndarray):
        stream = _symbolize_trajectory(data, n_bins=n_bins)
    else:
        tokens = [str(t).strip().lower() for t in data]
        vocab: Dict[str, int] = {}
        encoded = bytearray()
        for tok in tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab) % 256
            encoded.append(vocab[tok])
        stream = bytes(encoded)

    if len(stream) < 8:
        raise ValueError("Input stream must contain at least 8 symbols.")

    comp_raw = lzma.compress(stream, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS)
    rng = np.random.default_rng(seed)
    arr_b = np.frombuffer(stream, dtype=np.uint8).copy()
    rng.shuffle(arr_b)
    comp_shuf = lzma.compress(arr_b.tobytes(), format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS)

    payload_raw = max(1, len(comp_raw) - _LZMA_EMPTY_OVERHEAD)
    payload_shuf = max(1, len(comp_shuf) - _LZMA_EMPTY_OVERHEAD)
    score_c1 = max(0.0, min(1.0, 1.0 - (payload_raw / float(payload_shuf))))
    mdl_bits = float(8 * payload_raw)
    bps = mdl_bits / float(len(stream))
    return C1Metrics(
        score_c1=score_c1,
        mdl_bits=mdl_bits,
        bits_per_symbol=bps,
        raw_bytes_len=len(stream),
        compressed_bytes_len=len(comp_raw),
        shuffled_compressed_bytes_len=len(comp_shuf),
    )


def _quadrant_transition_matrix(window: np.ndarray, lag: int = 1) -> Tuple[TopologicalSignature, np.ndarray]:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[0] < 16 or not np.all(np.isfinite(arr)):
        raise ValueError("Window must be finite with >= 16 rows.")

    centered = arr - np.mean(arr, axis=0, keepdims=True)
    pc1 = _canonical_pc1(centered)
    std1 = float(np.std(pc1))
    if std1 < 1e-12:
        sig = TopologicalSignature(1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0)
        return sig, np.zeros((4, 4), dtype=np.float64)
    u = pc1 / std1

    step_lag = max(1, int(lag))
    du = u[step_lag:] - u[:-step_lag]
    u_sub = u[step_lag:]
    std_du = float(np.std(du))
    du_n = du / max(1e-12, std_du)

    lobe = (u_sub >= 0.0).astype(np.int64)
    lobe_persistence = float(np.mean(lobe[1:] == lobe[:-1])) if lobe.size > 1 else 1.0
    pos_frac = float(np.mean(lobe))
    bistable_balance = max(0.0, 1.0 - abs(2.0 * pos_frac - 1.0))

    quads = 2 * lobe + (du_n >= 0.0).astype(np.int64)
    quadrant_persistence = float(np.mean(quads[1:] == quads[:-1])) if quads.size > 1 else 1.0

    counts = np.zeros((4, 4), dtype=np.float64)
    for q0, q1 in zip(quads[:-1], quads[1:]):
        counts[q0, q1] += 1.0
    total_trans = float(np.sum(counts))
    P = counts / total_trans if total_trans > 0.0 else np.zeros((4, 4), dtype=np.float64)
    if total_trans > 0.0:
        P_off = P.copy()
        np.fill_diagonal(P_off, 0.0)
        off_norm = float(np.linalg.norm(P_off))
        asym = P_off - P_off.T
        circ = float(np.linalg.norm(asym) / max(1e-12, math.sqrt(2.0) * off_norm)) if off_norm > 1e-12 else 0.0

        row_sums = np.sum(counts, axis=1)
        entropies: List[float] = []
        weights: List[float] = []
        ln4 = math.log(4.0)
        for r in range(4):
            if row_sums[r] > 0.0:
                probs = counts[r] / row_sums[r]
                nz = probs[probs > 0.0]
                h = -float(np.sum(nz * np.log(nz)))
                entropies.append(h / ln4)
                weights.append(row_sums[r])
        avg_h = float(np.average(entropies, weights=weights)) if weights else 1.0
        predictability = max(0.0, min(1.0, 1.0 - avg_h))
    else:
        circ = 0.0
        predictability = 0.0

    n = u.size
    max_tau = max(3, n // 3)
    min_tau = min(3, max_tau - 1)
    u_zero = u - float(np.mean(u))
    denom = float(np.dot(u_zero, u_zero))
    best_acf = 0.0
    if denom > 1e-12 and max_tau > min_tau:
        for tau in range(min_tau, max_tau):
            c = float(np.dot(u_zero[:-tau], u_zero[tau:]) / denom)
            if c > best_acf:
                best_acf = c

    outer_mass = float(np.mean(np.abs(u) > 0.35))
    sig = TopologicalSignature(
        lobe_persistence=max(0.0, min(1.0, lobe_persistence)),
        bistable_balance=max(0.0, min(1.0, bistable_balance)),
        quadrant_persistence=max(0.0, min(1.0, quadrant_persistence)),
        rotational_circulation=max(0.0, min(1.0, circ)),
        transition_predictability=max(0.0, min(1.0, predictability)),
        spectral_coherence=max(0.0, min(1.0, best_acf)),
        outer_mass=max(0.0, min(1.0, outer_mass)),
    )
    return sig, P


def extract_topological_signature(window: np.ndarray, lag: int = 1) -> TopologicalSignature:
    """Extract a scale-, coordinate-, and sign-flip-invariant 7D topological signature."""
    sig, _ = _quadrant_transition_matrix(window, lag=lag)
    return sig


def _build_dynamic_transition_rules(
    arch: str,
    trans_mat: np.ndarray,
    is_token_stream: bool,
) -> Tuple[str, ...]:
    if is_token_stream:
        return (
            f"{arch}: TOKEN_INIT --(ngram_mdl)--> PATTERN_LOCK",
            f"{arch}: PATTERN_LOCK --(cycle_repeat)--> GRAMMAR_REGIME",
        )
    off = trans_mat.copy()
    np.fill_diagonal(off, 0.0)
    flat_idx = np.argsort(off.ravel())[::-1]
    rules: List[str] = []
    q_labels = ("NEG_DEC", "NEG_INC", "POS_DEC", "POS_INC")
    for idx in flat_idx:
        p = float(off.ravel()[idx])
        if p <= 0.0 or len(rules) >= 3:
            break
        r, c = divmod(int(idx), 4)
        rules.append(f"{arch}: {q_labels[r]} --(p={p:.3f})--> {q_labels[c]}")
    if not rules:
        rules.append(f"{arch}: STEADY_ATTRACTOR --(self=1.000)--> STEADY_ATTRACTOR")
    return tuple(rules)


def compute_c2_analogical_coherence(
    sig: TopologicalSignature,
    reference_sig: Optional[TopologicalSignature] = None,
) -> Tuple[float, str]:
    """Compute cross-substrate analogical coherence C2 in [0, 1] and identify dominant archetype."""
    vec = sig.as_vector()
    if reference_sig is not None:
        ref = reference_sig.as_vector()
        l1_sim = max(0.0, 1.0 - float(np.mean(np.abs(vec - ref))) / 0.65)
        cos_sim = float(np.dot(vec, ref) / max(1e-12, float(np.linalg.norm(vec) * np.linalg.norm(ref))))
        return max(0.0, min(1.0, 0.55 * l1_sim + 0.45 * cos_sim)), "reference_matched"

    bistable_rotational = np.array([0.94, 0.78, 0.90, 0.85, 0.78, 0.85, 0.80], dtype=np.float64)
    cyclic_limit = np.array([0.94, 0.92, 0.90, 0.90, 0.82, 0.92, 0.82], dtype=np.float64)

    def _match(target: np.ndarray) -> float:
        l1_sim = max(0.0, 1.0 - float(np.mean(np.abs(vec - target))) / 0.65)
        cos_sim = float(np.dot(vec, target) / max(1e-12, float(np.linalg.norm(vec) * np.linalg.norm(target))))
        order_gate = min(1.0, sig.transition_predictability / 0.35) * min(1.0, sig.rotational_circulation / 0.28)
        return max(0.0, min(1.0, (0.50 * l1_sim + 0.50 * cos_sim) * (0.45 + 0.55 * order_gate)))

    s_bi = _match(bistable_rotational)
    s_cyc = _match(cyclic_limit)
    if s_bi >= s_cyc:
        return s_bi, "bistable_rotational_attractor"
    return s_cyc, "cyclic_limit_attractor"


class StreamAdapter(Protocol):
    def step(self) -> np.ndarray:
        ...

    def is_stabilized(self) -> bool:
        ...

    @property
    def step_count(self) -> int:
        ...


class LorenzStreamAdapter:
    """Plug-and-play Lorenz chaotic bistable attractor integrated with RK4 (bounded history)."""

    def __init__(
        self,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        dt: float = 0.01,
        initial_state: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.sigma = float(sigma)
        self.rho = float(rho)
        self.beta = float(beta)
        self.dt = float(dt)
        self.state = np.array(initial_state, dtype=np.float64)
        self._step_count = 0
        self._history: Deque[np.ndarray] = deque(maxlen=1400)

    @property
    def step_count(self) -> int:
        return self._step_count

    def _rhs(self, s: np.ndarray) -> np.ndarray:
        x, y, z = float(s[0]), float(s[1]), float(s[2])
        return np.array(
            [
                self.sigma * (y - x),
                x * (self.rho - z) - y,
                x * y - self.beta * z,
            ],
            dtype=np.float64,
        )

    def step(self) -> np.ndarray:
        dt = self.dt
        s = self.state
        k1 = self._rhs(s)
        k2 = self._rhs(s + 0.5 * dt * k1)
        k3 = self._rhs(s + 0.5 * dt * k2)
        k4 = self._rhs(s + dt * k3)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self._step_count += 1
        self._history.append(self.state.copy())
        return self.state.copy()

    def is_stabilized(self) -> bool:
        if self._step_count < 1200 or len(self._history) < 400:
            return False
        arr = np.vstack(tuple(self._history))
        m_prev = np.mean(arr[:-200], axis=0)
        m_curr = np.mean(arr, axis=0)
        v_prev = np.var(arr[:-200], axis=0)
        v_curr = np.var(arr, axis=0)
        mean_drift = float(np.linalg.norm(m_curr - m_prev) / max(1.0, float(np.linalg.norm(m_curr))))
        var_drift = float(np.linalg.norm(v_curr - v_prev) / max(1.0, float(np.linalg.norm(v_curr))))
        return mean_drift < 0.015 and var_drift < 0.025


class DuffingBistableAdapter:
    """Forced double-well Duffing oscillator sharing bistable rotational topology."""

    def __init__(
        self,
        delta: float = 0.25,
        gamma: float = 0.40,
        omega: float = 1.20,
        dt: float = 0.05,
        initial_state: Sequence[float] = (0.5, 0.0),
    ) -> None:
        self.delta = float(delta)
        self.gamma = float(gamma)
        self.omega = float(omega)
        self.dt = float(dt)
        self.state = np.array(initial_state, dtype=np.float64)
        self.t = 0.0
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count

    def _rhs(self, s: np.ndarray, t: float) -> np.ndarray:
        x, v = float(s[0]), float(s[1])
        dv = -self.delta * v + x - (x ** 3) + self.gamma * math.cos(self.omega * t)
        return np.array([v, dv], dtype=np.float64)

    def step(self) -> np.ndarray:
        dt = self.dt
        s = self.state
        t = self.t
        k1 = self._rhs(s, t)
        k2 = self._rhs(s + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = self._rhs(s + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = self._rhs(s + dt * k3, t + dt)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.t += dt
        self._step_count += 1
        return self.state.copy()

    def is_stabilized(self) -> bool:
        return self._step_count >= 1200


class VanDerPolAdapter:
    """Van der Pol relaxation/limit-cycle oscillator (x'' - mu*(1 - x^2)*x' + x = 0)."""

    def __init__(
        self,
        mu: float = 1.5,
        dt: float = 0.05,
        initial_state: Sequence[float] = (0.4, 0.0),
    ) -> None:
        self.mu = float(mu)
        self.dt = float(dt)
        self.state = np.array(initial_state, dtype=np.float64)
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count

    def _rhs(self, s: np.ndarray) -> np.ndarray:
        x, v = float(s[0]), float(s[1])
        dv = self.mu * (1.0 - x * x) * v - x
        return np.array([v, dv], dtype=np.float64)

    def step(self) -> np.ndarray:
        dt = self.dt
        s = self.state
        k1 = self._rhs(s)
        k2 = self._rhs(s + 0.5 * dt * k1)
        k3 = self._rhs(s + 0.5 * dt * k2)
        k4 = self._rhs(s + dt * k3)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self._step_count += 1
        return self.state.copy()

    def is_stabilized(self) -> bool:
        return self._step_count >= 1200


class NonlinearOscillatorAdapter:
    """Independent Stuart-Landau limit-cycle oscillator for cross-substrate validation."""

    def __init__(
        self,
        growth: float = 1.0,
        omega: float = 1.35,
        shear: float = 0.15,
        dt: float = 0.05,
        initial_state: Sequence[float] = (0.35, 0.15),
    ) -> None:
        self.growth = float(growth)
        self.omega = float(omega)
        self.shear = float(shear)
        self.dt = float(dt)
        self.state = np.array(initial_state, dtype=np.float64)
        self._step_count = 0

    @property
    def step_count(self) -> int:
        return self._step_count

    def _rhs(self, s: np.ndarray) -> np.ndarray:
        x, y = float(s[0]), float(s[1])
        r2 = x * x + y * y
        dx = (self.growth - r2) * x - (self.omega - self.shear * r2) * y
        dy = (self.omega - self.shear * r2) * x + (self.growth - r2) * y
        return np.array([dx, dy], dtype=np.float64)

    def step(self) -> np.ndarray:
        dt = self.dt
        s = self.state
        k1 = self._rhs(s)
        k2 = self._rhs(s + 0.5 * dt * k1)
        k3 = self._rhs(s + 0.5 * dt * k2)
        k4 = self._rhs(s + dt * k3)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self._step_count += 1
        return self.state.copy()

    def is_stabilized(self) -> bool:
        return self._step_count >= 1200


class ArrayStreamAdapter:
    """Adapts a pre-recorded (T, D) numpy array into a stream (non-wrapping by default)."""

    def __init__(
        self,
        trajectory: np.ndarray,
        stabilize_after: Optional[int] = None,
        allow_wrap: bool = False,
    ) -> None:
        arr = np.asarray(trajectory, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] < 16 or not np.all(np.isfinite(arr)):
            raise ValueError("Trajectory must be finite with >= 16 rows.")
        self.data = arr
        self._idx = 0
        self.allow_wrap = bool(allow_wrap)
        self._stabilize_after = stabilize_after if stabilize_after is not None else max(16, int(0.8 * arr.shape[0]))

    @property
    def step_count(self) -> int:
        return self._idx

    @property
    def exhausted(self) -> bool:
        return (not self.allow_wrap) and (self._idx >= self.data.shape[0])

    def step(self) -> np.ndarray:
        if not self.allow_wrap and self._idx >= self.data.shape[0]:
            raise StopIteration("ArrayStreamAdapter stream exhausted (allow_wrap=False).")
        pt = self.data[self._idx % self.data.shape[0]]
        self._idx += 1
        return pt.copy()

    def is_stabilized(self) -> bool:
        return self._idx >= self._stabilize_after


class CSVTrajectoryAdapter(ArrayStreamAdapter):
    """Loads numeric trajectory columns from a CSV file for Stage 4 monitoring."""

    def __init__(
        self,
        csv_path: str | Path,
        columns: Optional[Sequence[str]] = None,
        allow_wrap: bool = False,
    ) -> None:
        p = Path(csv_path)
        if not p.is_file():
            raise FileNotFoundError(f"CSV trajectory file not found: {p}")
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file '{p}' has no header row.")
            cols = list(columns) if columns else list(reader.fieldnames)
            rows: List[List[float]] = []
            for row in reader:
                rows.append([float(row[c]) for c in cols])
        super().__init__(np.array(rows, dtype=np.float64), allow_wrap=allow_wrap)


class LLMTokenStreamAdapter:
    """Plug-and-play adapter over an existing token stream (zero retraining)."""

    def __init__(self, embed_dim: int = 8, ema_alpha: float = 0.35) -> None:
        self.embed_dim = int(embed_dim)
        self.ema_alpha = float(ema_alpha)
        self._state = np.zeros(self.embed_dim, dtype=np.float64)
        self._tokens: List[str] = []
        self._trajectory: List[np.ndarray] = []

    @staticmethod
    def _token_vec(token: str, dim: int) -> np.ndarray:
        digest = hashlib.blake2b(token.strip().lower().encode("utf-8"), digest_size=dim).digest()
        raw = np.frombuffer(digest, dtype=np.uint8).astype(np.float64)
        v = (raw - 127.5) / 127.5
        n = float(np.linalg.norm(v))
        return v / max(1e-12, n)

    def observe_tokens(self, tokens: Sequence[str]) -> Tuple[np.ndarray, Tuple[str, ...]]:
        for tok in tokens:
            t = str(tok).strip().lower()
            if not t:
                continue
            self._tokens.append(t)
            tv = self._token_vec(t, self.embed_dim)
            self._state = (1.0 - self.ema_alpha) * self._state + self.ema_alpha * tv
            self._trajectory.append(self._state.copy())
        return np.vstack(self._trajectory), tuple(self._tokens)


class GenesisEmergenceSupervisor:
    """Online recursive bifurcation detector computing C1 ∩ C2 with strict timeout & innovation checks."""

    def __init__(self, priors: Optional[GenesisPriors] = None) -> None:
        self.priors = priors or GenesisPriors()
        self.priors.validate()

    def run_bifurcation_loop(
        self,
        window: np.ndarray,
        max_iterations: int = 24,
        c1_threshold: float = 0.35,
        c2_threshold: float = 0.65,
        token_stream: Optional[Sequence[str]] = None,
        detected_at_step: int = 0,
        env_feedback_fn: Optional[Callable[[int, float, float], Optional[np.ndarray]]] = None,
    ) -> BifurcationReport:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1.")

        current_window = np.asarray(window, dtype=np.float64)
        best_c1 = compute_c1_mdl_lzma(token_stream if token_stream is not None else current_window)
        best_sig, best_trans = _quadrant_transition_matrix(current_window, lag=1)
        best_c2, best_arch = compute_c2_analogical_coherence(best_sig)

        bin_schedule = (8, 6, 10, 5, 12, 4)
        lag_schedule = (1, 2, 3, 4)
        iterations_used = 0

        # Check innovation compressibility for continuous streams to reject stochastic AR(1)/random walks
        innov_c1_ok = True
        if token_stream is None and current_window.shape[0] >= 12:
            diffs = np.diff(current_window, axis=0)
            if float(np.std(diffs)) > 1e-12:
                innov_c1 = compute_c1_mdl_lzma(diffs, n_bins=8, seed=17).score_c1
                innov_c1_ok = innov_c1 >= 0.14

        for it in range(1, max_iterations + 1):
            iterations_used = it
            n_bins = bin_schedule[(it - 1) % len(bin_schedule)]
            lag = lag_schedule[((it - 1) // len(bin_schedule)) % len(lag_schedule)]

            c1_m = compute_c1_mdl_lzma(
                token_stream if token_stream is not None else current_window,
                n_bins=n_bins,
                seed=17 + it,
            )
            sig, trans = _quadrant_transition_matrix(current_window, lag=lag)
            c2_val, arch = compute_c2_analogical_coherence(sig)

            if (c1_m.score_c1 + c2_val) > (best_c1.score_c1 + best_c2):
                best_c1, best_sig, best_trans, best_c2, best_arch = c1_m, sig, trans, c2_val, arch

            if env_feedback_fn is not None:
                updated = env_feedback_fn(it, best_c1.score_c1, best_c2)
                if updated is not None:
                    current_window = np.asarray(updated, dtype=np.float64)
                    if token_stream is None and current_window.shape[0] >= 12:
                        diffs = np.diff(current_window, axis=0)
                        if float(np.std(diffs)) > 1e-12:
                            innov_c1_ok = compute_c1_mdl_lzma(diffs, n_bins=8, seed=17).score_c1 >= 0.14

            if best_c1.score_c1 >= c1_threshold and best_c2 >= c2_threshold and innov_c1_ok:
                arch_name = best_arch if token_stream is None else "structured_token_grammar"
                speed_cv = _compute_speed_cv(current_window)
                kernel = SymbolicKernel(
                    archetype=arch_name,
                    num_regimes=4 if best_sig.rotational_circulation >= 0.28 else 2,
                    transition_rules=_build_dynamic_transition_rules(
                        arch_name, best_trans, is_token_stream=(token_stream is not None)
                    ),
                    predicted_topology={
                        "bistable_lobes": best_sig.outer_mass > 0.55 and best_sig.bistable_balance > 0.35,
                        "rotational_circulation": round(best_sig.rotational_circulation, 4),
                        "lobe_persistence": round(best_sig.lobe_persistence, 4),
                        "transition_predictability": round(best_sig.transition_predictability, 4),
                        "speed_cv": round(speed_cv, 4),
                    },
                    signature_vector=best_sig.as_vector(),
                    c1_score=best_c1.score_c1,
                    c2_score=best_c2,
                    mdl_bits=best_c1.mdl_bits,
                    detected_at_step=detected_at_step,
                )
                return BifurcationReport(
                    status="BIFURCATION_DETECTED",
                    iterations_used=iterations_used,
                    max_iterations=max_iterations,
                    c1_metrics=best_c1,
                    c2_score=best_c2,
                    signature=best_sig,
                    kernel=kernel,
                    timed_out=False,
                )

        return BifurcationReport(
            status="TIMEOUT_NO_EMERGENCE",
            iterations_used=iterations_used,
            max_iterations=max_iterations,
            c1_metrics=best_c1,
            c2_score=best_c2,
            signature=best_sig,
            kernel=None,
            timed_out=True,
        )

    def observe_stream(
        self,
        adapter: StreamAdapter,
        max_steps: int = 1200,
        window_size: int = 160,
        stride: int = 20,
        max_iterations_per_window: int = 16,
        c1_threshold: float = 0.35,
        c2_threshold: float = 0.65,
    ) -> Tuple[BifurcationReport, bool, np.ndarray]:
        """Observe a dynamical stream online and return (report, detected_before_stabilization, trajectory)."""
        buffer: List[np.ndarray] = []
        last_report: Optional[BifurcationReport] = None

        for _ in range(max_steps):
            if getattr(adapter, "exhausted", False):
                break
            pt = adapter.step()
            buffer.append(pt)
            if len(buffer) >= window_size and (adapter.step_count % stride == 0):
                win = np.vstack(buffer[-window_size:])
                report = self.run_bifurcation_loop(
                    win,
                    max_iterations=max_iterations_per_window,
                    c1_threshold=c1_threshold,
                    c2_threshold=c2_threshold,
                    detected_at_step=adapter.step_count,
                )
                last_report = report
                if report.status == "BIFURCATION_DETECTED":
                    return report, (not adapter.is_stabilized()), np.vstack(buffer)

        traj = np.vstack(buffer)
        if last_report is None:
            last_report = self.run_bifurcation_loop(
                traj,
                max_iterations=max_iterations_per_window,
                c1_threshold=c1_threshold,
                c2_threshold=c2_threshold,
                detected_at_step=adapter.step_count,
            )
        return last_report, False, traj

    def validate_cross_substrate(
        self,
        kernel: SymbolicKernel,
        second_substrate_window: np.ndarray,
        min_coherence: float = 0.65,
        min_c1: float = 0.30,
    ) -> CrossSubstrateValidation:
        c1_m = compute_c1_mdl_lzma(second_substrate_window)
        sig2 = extract_topological_signature(second_substrate_window, lag=1)
        ref_sig = TopologicalSignature(*kernel.signature_vector.tolist())
        c2_cross, _ = compute_c2_analogical_coherence(sig2, reference_sig=ref_sig)

        matched: List[str] = []
        failed: List[str] = []

        if c2_cross >= min_coherence:
            matched.append("analogical_coherence_c2")
        else:
            failed.append("analogical_coherence_c2")

        if c1_m.score_c1 >= min_c1:
            matched.append("mdl_compressibility_c1")
        else:
            failed.append("mdl_compressibility_c1")

        # Require innovation compressibility on second substrate as well
        arr2 = np.asarray(second_substrate_window, dtype=np.float64)
        if arr2.ndim == 2 and arr2.shape[0] >= 12:
            diffs2 = np.diff(arr2, axis=0)
            if float(np.std(diffs2)) > 1e-12:
                if compute_c1_mdl_lzma(diffs2, n_bins=8, seed=17).score_c1 < 0.14:
                    failed.append("innovation_compressibility")

        if sig2.rotational_circulation >= 0.28:
            matched.append("rotational_circulation")
        else:
            failed.append("rotational_circulation")

        if sig2.transition_predictability >= 0.35:
            matched.append("transition_predictability")
        else:
            failed.append("transition_predictability")

        if kernel.predicted_topology.get("bistable_lobes", False):
            if sig2.outer_mass >= 0.55 and sig2.lobe_persistence >= 0.70:
                matched.append("bistable_lobe_structure")
            else:
                failed.append("bistable_lobe_structure")

        # Chaotic / multi-well bistable attractors must not match trivial uniform-loop harmonic sines
        ref_speed_cv = float(kernel.predicted_topology.get("speed_cv", 0.0))
        ref_circ = float(kernel.predicted_topology.get("rotational_circulation", 1.0))
        if ref_circ < 0.85 and ref_speed_cv >= 0.30:
            if _compute_speed_cv(arr2) >= 0.30 or sig2.rotational_circulation < 0.88:
                matched.append("nonlinear_bistable_modulation")
            else:
                failed.append("nonlinear_bistable_modulation")

        return CrossSubstrateValidation(
            validated=(len(failed) == 0),
            analogical_coherence_c2=c2_cross,
            c1_score=c1_m.score_c1,
            matched_invariants=tuple(matched),
            failed_invariants=tuple(failed),
        )
