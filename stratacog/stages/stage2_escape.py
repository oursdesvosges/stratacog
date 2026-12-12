"""Stage 2: Multidimensional Energy Landscape & 4-Level Stochastic Escape Engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from stratacog.config import VariableSpec
from stratacog.safe_expr import SafeExpression


def _validate_finite_vector(vec: Sequence[float] | np.ndarray, dim: int, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (dim,):
        raise ValueError(f"{name} must have shape ({dim},), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr.copy()


class CoordinateScaler:
    """Affine map between physical variable bounds [min_i, max_i] and normalized [-3, +3]."""

    def __init__(self, variables: Sequence[VariableSpec] = (), norm_half_span: float = 3.0) -> None:
        self.variables: Tuple[VariableSpec, ...] = tuple(variables)
        self.norm_half_span = float(norm_half_span)
        if self.variables:
            self.dim = len(self.variables)
            self.mins = np.array([v.min_val for v in self.variables], dtype=np.float64)
            self.maxs = np.array([v.max_val for v in self.variables], dtype=np.float64)
            self.mids = 0.5 * (self.mins + self.maxs)
            self.half_ranges = 0.5 * (self.maxs - self.mins)
            self.names = tuple(v.name for v in self.variables)
        else:
            self.dim = 0
            self.mins = np.zeros(0, dtype=np.float64)
            self.maxs = np.zeros(0, dtype=np.float64)
            self.mids = np.zeros(0, dtype=np.float64)
            self.half_ranges = np.ones(0, dtype=np.float64)
            self.names = ()

    @classmethod
    def identity(cls, dim: int) -> "CoordinateScaler":
        scaler = cls(variables=(), norm_half_span=3.0)
        scaler.dim = int(dim)
        scaler.mids = np.zeros(dim, dtype=np.float64)
        scaler.half_ranges = np.full(dim, 3.0, dtype=np.float64)
        scaler.mins = np.full(dim, -3.0, dtype=np.float64)
        scaler.maxs = np.full(dim, 3.0, dtype=np.float64)
        scaler.names = tuple(f"z{i}" for i in range(dim))
        return scaler

    def to_normalized(self, x_phys: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = _validate_finite_vector(x_phys, self.dim, "x_phys")
        if not self.variables:
            return arr
        return self.norm_half_span * (arr - self.mids) / self.half_ranges

    def to_physical(self, z_norm: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = _validate_finite_vector(z_norm, self.dim, "z_norm")
        if not self.variables:
            return arr
        return self.mids + (arr / self.norm_half_span) * self.half_ranges

    def to_physical_dict(self, z_norm: Sequence[float] | np.ndarray) -> Dict[str, float]:
        phys = self.to_physical(z_norm)
        return {name: float(val) for name, val in zip(self.names, phys)}

    def mean_norm_per_phys(self) -> float:
        if not self.variables:
            return 1.0
        return float(np.mean(self.norm_half_span / self.half_ranges))


@dataclass(frozen=True)
class Basin:
    """Gaussian attractor basin in N-dimensional normalized state space."""

    center: np.ndarray
    depth: float
    width: float
    label: str = ""

    def __post_init__(self) -> None:
        c = np.asarray(self.center, dtype=np.float64)
        if c.ndim != 1 or c.size < 2 or not np.all(np.isfinite(c)):
            raise ValueError("Basin.center must be a finite 1D vector with dim >= 2.")
        if self.depth <= 0.0 or not math.isfinite(self.depth):
            raise ValueError("Basin.depth must be > 0 and finite.")
        if self.width <= 0.0 or not math.isfinite(self.width):
            raise ValueError("Basin.width must be > 0 and finite.")
        object.__setattr__(self, "center", c.copy())

    def energy_and_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = x - self.center
        inv_var = 1.0 / (self.width * self.width)
        dist2 = float(np.dot(diff, diff))
        val = -self.depth * math.exp(-0.5 * dist2 * inv_var)
        grad = (-val * inv_var) * diff
        return val, grad


@dataclass(frozen=True)
class SaddlePoint:
    """Localized saddle point: unstable along `unstable_axis`, positively curved orthogonally."""

    center: np.ndarray
    unstable_axis: np.ndarray
    pos_curvature: float = 18.0
    neg_curvature: float = 4.0
    radius: float = 1.2

    def __post_init__(self) -> None:
        c = np.asarray(self.center, dtype=np.float64)
        u = np.asarray(self.unstable_axis, dtype=np.float64)
        if c.ndim != 1 or c.size < 2 or not np.all(np.isfinite(c)):
            raise ValueError("SaddlePoint.center must be a finite 1D vector with dim >= 2.")
        if u.shape != c.shape or not np.all(np.isfinite(u)):
            raise ValueError("SaddlePoint.unstable_axis must match center shape and be finite.")
        norm_u = float(np.linalg.norm(u))
        if norm_u <= 1e-12:
            raise ValueError("SaddlePoint.unstable_axis must be non-zero.")
        if self.pos_curvature <= 0.0 or self.neg_curvature <= 0.0 or self.radius <= 0.0:
            raise ValueError("SaddlePoint curvatures and radius must be > 0.")
        object.__setattr__(self, "center", c.copy())
        object.__setattr__(self, "unstable_axis", u / norm_u)

    def energy_and_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        d = x - self.center
        r2 = self.radius * self.radius
        dist2 = float(np.dot(d, d))
        g = math.exp(-0.5 * dist2 / r2)
        u = self.unstable_axis
        d_par = float(np.dot(d, u))
        d_par_vec = d_par * u
        d_perp_vec = d - d_par_vec
        d_perp2 = float(np.dot(d_perp_vec, d_perp_vec))

        quad = 0.5 * self.pos_curvature * d_perp2 - 0.5 * self.neg_curvature * (d_par * d_par)
        grad_quad = self.pos_curvature * d_perp_vec - self.neg_curvature * d_par_vec
        val = g * quad
        grad = g * (grad_quad - (quad / r2) * d)
        return val, grad


@dataclass(frozen=True)
class PenaltyCliff:
    """Geometric forbidden region boundary with smooth repulsive safety margin and hard cliff check."""

    kind: str
    normal_or_center: np.ndarray
    threshold_or_radius: float
    margin: float = 0.35
    stiffness: float = 40.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("halfspace", "ball"):
            raise ValueError("PenaltyCliff.kind must be 'halfspace' or 'ball'.")
        vec = np.asarray(self.normal_or_center, dtype=np.float64)
        if vec.ndim != 1 or vec.size < 2 or not np.all(np.isfinite(vec)):
            raise ValueError("PenaltyCliff vector must be finite with dim >= 2.")
        if self.kind == "halfspace":
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-12:
                raise ValueError("Halfspace normal must be non-zero.")
            vec = vec / norm
        elif self.threshold_or_radius <= 0.0:
            raise ValueError("Ball cliff radius must be > 0.")
        if self.margin <= 0.0 or self.stiffness < 0.0:
            raise ValueError("PenaltyCliff margin must be > 0 and stiffness >= 0.")
        object.__setattr__(self, "normal_or_center", vec.copy())

    def signed_clearance(self, x: np.ndarray) -> float:
        if self.kind == "halfspace":
            return float(self.threshold_or_radius - np.dot(self.normal_or_center, x))
        diff = x - self.normal_or_center
        return float(np.linalg.norm(diff) - self.threshold_or_radius)

    def is_forbidden(self, x: np.ndarray) -> bool:
        return self.signed_clearance(x) <= 0.0

    def energy_and_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        clearance = self.signed_clearance(x)
        if clearance <= 0.0:
            return float("inf"), np.zeros_like(x)
        if clearance >= self.margin:
            return 0.0, np.zeros_like(x)
        penetration = self.margin - clearance
        val = 0.5 * self.stiffness * penetration * penetration
        if self.kind == "halfspace":
            grad = self.stiffness * penetration * self.normal_or_center
        else:
            diff = x - self.normal_or_center
            dist = max(1e-12, float(np.linalg.norm(diff)))
            grad = -self.stiffness * penetration * (diff / dist)
        return val, grad


class ExpressionObjective:
    """User-supplied algebraic objective evaluated in physical coordinates via SafeExpression."""

    def __init__(
        self,
        expr: SafeExpression,
        scaler: CoordinateScaler,
        direction: str = "minimize",
        scale: float = 1.0,
        fd_eps: float = 1e-5,
    ) -> None:
        if direction not in ("minimize", "maximize"):
            raise ValueError("direction must be 'minimize' or 'maximize'.")
        self.expr = expr
        self.scaler = scaler
        self.sign = 1.0 if direction == "minimize" else -1.0
        self.scale = float(scale)
        self.fd_eps = float(fd_eps)

    def raw_physical_value(self, z_norm: np.ndarray) -> float:
        return self.expr.evaluate(self.scaler.to_physical_dict(z_norm))

    def energy_and_grad(self, z_norm: np.ndarray) -> Tuple[float, np.ndarray]:
        val = self.sign * self.scale * self.raw_physical_value(z_norm)
        grad = np.zeros(z_norm.shape, dtype=np.float64)
        h = self.fd_eps
        for i in range(z_norm.size):
            zp = z_norm.copy()
            zm = z_norm.copy()
            zp[i] += h
            zm[i] -= h
            try:
                vp = self.sign * self.scale * self.raw_physical_value(zp)
                vm = self.sign * self.scale * self.raw_physical_value(zm)
                grad[i] = (vp - vm) / (2.0 * h)
            except ValueError:
                grad[i] = 0.0
        return float(val), grad


class ExpressionCliff:
    """Algebraic safety constraint evaluated in physical coordinates via SafeExpression."""

    def __init__(
        self,
        name: str,
        expr: SafeExpression,
        operator: str,
        limit: float,
        scaler: CoordinateScaler,
        clearance_scale: float = 1.0,
        margin: float = 0.35,
        stiffness: float = 40.0,
        fd_eps: float = 1e-5,
    ) -> None:
        if operator not in ("<=", ">="):
            raise ValueError("ExpressionCliff operator must be '<=' or '>='.")
        if clearance_scale <= 0.0 or margin <= 0.0 or stiffness < 0.0:
            raise ValueError("Invalid ExpressionCliff parameters.")
        self.name = name
        self.expr = expr
        self.operator = operator
        self.limit = float(limit)
        self.scaler = scaler
        self.clearance_scale = float(clearance_scale)
        self.margin = float(margin)
        self.stiffness = float(stiffness)
        self.fd_eps = float(fd_eps)

    def raw_value(self, z_norm: np.ndarray) -> float:
        return self.expr.evaluate(self.scaler.to_physical_dict(z_norm))

    def signed_clearance(self, z_norm: np.ndarray) -> float:
        try:
            val = self.raw_value(z_norm)
        except ValueError:
            return -1.0
        if self.operator == "<=":
            return (self.limit - val) / self.clearance_scale
        return (val - self.limit) / self.clearance_scale

    def is_forbidden(self, z_norm: np.ndarray) -> bool:
        return self.signed_clearance(z_norm) <= 0.0

    def energy_and_grad(self, z_norm: np.ndarray) -> Tuple[float, np.ndarray]:
        clearance = self.signed_clearance(z_norm)
        if clearance <= 0.0:
            return float("inf"), np.zeros_like(z_norm)
        if clearance >= self.margin:
            return 0.0, np.zeros_like(z_norm)
        penetration = self.margin - clearance
        val = 0.5 * self.stiffness * penetration * penetration
        grad_c = np.zeros_like(z_norm)
        h = self.fd_eps
        for i in range(z_norm.size):
            zp = z_norm.copy()
            zm = z_norm.copy()
            zp[i] += h
            zm[i] -= h
            cp = self.signed_clearance(zp)
            cm = self.signed_clearance(zm)
            grad_c[i] = (cp - cm) / (2.0 * h)
        grad = -self.stiffness * penetration * grad_c
        return float(val), grad


class EnergyLandscape:
    """Continuous N-dimensional energy surface composed of basins, saddles, objective, and cliffs."""

    def __init__(
        self,
        dim: int,
        basins: Sequence[Basin] = (),
        saddles: Sequence[SaddlePoint] = (),
        cliffs: Sequence[PenaltyCliff | ExpressionCliff] = (),
        confinement: float = 0.02,
        objective: Optional[ExpressionObjective] = None,
    ) -> None:
        if dim < 2:
            raise ValueError("EnergyLandscape dim must be >= 2.")
        if confinement < 0.0 or not math.isfinite(confinement):
            raise ValueError("confinement must be finite and >= 0.")
        self.dim = int(dim)
        self.basins: List[Basin] = list(basins)
        self.saddles: List[SaddlePoint] = list(saddles)
        self.cliffs: List[PenaltyCliff | ExpressionCliff] = list(cliffs)
        self.confinement = float(confinement)
        self.objective = objective

        for comp in (*self.basins, *self.saddles):
            if comp.center.size != self.dim:
                raise ValueError(f"Component dimension mismatch: expected {self.dim}.")
        for cliff in self.cliffs:
            if isinstance(cliff, PenaltyCliff) and cliff.normal_or_center.size != self.dim:
                raise ValueError(f"Cliff dimension mismatch: expected {self.dim}.")

    def is_forbidden(self, x: np.ndarray) -> bool:
        vec = _validate_finite_vector(x, self.dim, "state")
        return any(c.is_forbidden(vec) for c in self.cliffs)

    def _non_cliff_components(self) -> List[object]:
        comps: List[object] = [*self.basins, *self.saddles]
        if self.objective is not None:
            comps.append(self.objective)
        return comps

    def _components(self) -> List[object]:
        return [*self._non_cliff_components(), *self.cliffs]

    def energy(self, x: np.ndarray) -> float:
        vec = _validate_finite_vector(x, self.dim, "state")
        if self.is_forbidden(vec):
            return float("inf")
        total = 0.5 * self.confinement * float(np.dot(vec, vec))
        for comp in self._components():
            e_val, _ = comp.energy_and_grad(vec)
            total += e_val
        return float(total)

    def gradient(
        self,
        x: np.ndarray,
        component_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        vec = _validate_finite_vector(x, self.dim, "state")
        if self.is_forbidden(vec):
            raise ValueError("Cannot evaluate gradient inside a forbidden penalty cliff.")

        grad = self.confinement * vec
        non_cliffs = self._non_cliff_components()
        all_comps = [*non_cliffs, *self.cliffs]
        n_comp = len(all_comps)
        if n_comp == 0:
            return grad

        if component_indices is None:
            for comp in all_comps:
                _, g = comp.energy_and_grad(vec)
                grad += g
            return grad

        idx_list = [int(i) for i in component_indices if 0 <= int(i) < n_comp]
        if not idx_list:
            for comp in all_comps:
                _, g = comp.energy_and_grad(vec)
                grad += g
            return grad

        cliff_start = len(non_cliffs)
        sampled_non_cliff = [i for i in idx_list if i < cliff_start]
        if sampled_non_cliff and cliff_start > 0:
            non_cliff_scale = cliff_start / float(len(sampled_non_cliff))
            for i in sampled_non_cliff:
                _, g = all_comps[i].energy_and_grad(vec)
                grad += non_cliff_scale * g
        elif cliff_start > 0:
            for i in range(cliff_start):
                _, g = all_comps[i].energy_and_grad(vec)
                grad += g

        # Safety cliffs are NEVER dropped during stochastic mini-batching
        for cliff in self.cliffs:
            _, g = cliff.energy_and_grad(vec)
            grad += g
        return grad


@dataclass(frozen=True)
class TrappingStatus:
    stagnating: bool
    oscillating: bool
    trajectory_variance: float
    flip_ratio: float
    net_efficiency: float

    @property
    def trapped(self) -> bool:
        return self.stagnating or self.oscillating


class TrappingDetector:
    """Detects basin stagnation (low variance) and saddle oscillations (reversals)."""

    def __init__(
        self,
        window: int = 12,
        stagnation_var_tol: float = 1e-4,
        oscillation_flip_ratio: float = 0.60,
        oscillation_efficiency_tol: float = 0.25,
    ) -> None:
        if window < 4:
            raise ValueError("TrappingDetector window must be >= 4.")
        self.window = int(window)
        self.stagnation_var_tol = float(stagnation_var_tol)
        self.oscillation_flip_ratio = float(oscillation_flip_ratio)
        self.oscillation_efficiency_tol = float(oscillation_efficiency_tol)

    def inspect(self, history: Sequence[np.ndarray]) -> TrappingStatus:
        if len(history) < self.window:
            return TrappingStatus(False, False, float("inf"), 0.0, 1.0)

        pts = np.vstack(history[-self.window :])
        centered = pts - np.mean(pts, axis=0, keepdims=True)
        traj_var = float(np.mean(np.sum(centered * centered, axis=1)))

        deltas = np.diff(pts, axis=0)
        step_norms = np.linalg.norm(deltas, axis=1)
        path_len = float(np.sum(step_norms))
        net_disp = float(np.linalg.norm(pts[-1] - pts[0]))
        net_eff = net_disp / max(1e-12, path_len)

        flips = 0
        valid_pairs = 0
        for i in range(1, len(deltas)):
            n1 = step_norms[i - 1]
            n2 = step_norms[i]
            if n1 > 1e-9 and n2 > 1e-9:
                valid_pairs += 1
                if float(np.dot(deltas[i - 1], deltas[i])) < 0.0:
                    flips += 1
        flip_ratio = flips / max(1, valid_pairs)

        stagnating = traj_var < self.stagnation_var_tol
        oscillating = (
            path_len > 1e-4
            and (flip_ratio >= self.oscillation_flip_ratio or net_eff < self.oscillation_efficiency_tol)
        )
        return TrappingStatus(
            stagnating=stagnating,
            oscillating=oscillating,
            trajectory_variance=traj_var,
            flip_ratio=flip_ratio,
            net_efficiency=net_eff,
        )


@dataclass
class EscapeConfig:
    lr: float = 0.09
    max_steps: int = 420
    stagnation_window: int = 10
    stagnation_var_tol: float = 2e-4
    oscillation_flip_ratio: float = 0.55
    oscillation_efficiency_tol: float = 0.30
    minibatch_fraction: float = 0.60
    dropout_range: Tuple[float, float] = (0.20, 0.50)
    t_init: float = 3.20
    t_min: float = 0.015
    cooling_rate: float = 0.965
    reheat_factor: float = 1.10
    max_reheats: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        lo, hi = self.dropout_range
        if not (0.20 <= lo <= hi <= 0.50):
            raise ValueError("dropout_range must stay within [0.20, 0.50].")
        if self.max_steps < 10:
            raise ValueError("max_steps must be >= 10.")


@dataclass
class EscapeResult:
    initial_state: np.ndarray
    final_state: np.ndarray
    initial_energy: float
    final_energy: float
    trajectory: List[np.ndarray]
    energies: List[float]
    temperatures: List[float]
    events: List[str]
    cliff_violations: int
    rejected_cliff_steps: int
    converged: bool
    escaped_initial_basin: bool
    oscillations_stopped: bool


class EnergyEscapeEngine:
    """Runs baseline local descent or 4-level graduated stochastic escape on an EnergyLandscape."""

    def __init__(self, landscape: EnergyLandscape) -> None:
        self.landscape = landscape

    def run_local_descent(
        self,
        start: Sequence[float] | np.ndarray,
        steps: int = 120,
        lr: float = 0.11,
    ) -> EscapeResult:
        x = _validate_finite_vector(start, self.landscape.dim, "start")
        if self.landscape.is_forbidden(x):
            raise ValueError("Start state cannot lie inside a forbidden penalty cliff.")

        init_e = self.landscape.energy(x)
        traj = [x.copy()]
        energies = [init_e]
        temps = [0.0]
        rejected = 0

        for _ in range(steps):
            grad = self.landscape.gradient(x)
            step = -lr * grad
            norm = float(np.linalg.norm(step))
            if norm > 0.6:
                step = step * (0.6 / norm)
            cand = x + step
            if self.landscape.is_forbidden(cand):
                rejected += 1
                cand = x.copy()
            x = cand
            traj.append(x.copy())
            energies.append(self.landscape.energy(x))
            temps.append(0.0)

        detector = TrappingDetector(window=min(12, len(traj)))
        status = detector.inspect(traj)
        dist = float(np.linalg.norm(x - traj[0]))
        return EscapeResult(
            initial_state=traj[0].copy(),
            final_state=x.copy(),
            initial_energy=init_e,
            final_energy=energies[-1],
            trajectory=traj,
            energies=energies,
            temperatures=temps,
            events=["baseline_local_descent"],
            cliff_violations=0,
            rejected_cliff_steps=rejected,
            converged=not status.oscillating,
            escaped_initial_basin=dist > 1.5,
            oscillations_stopped=not status.oscillating,
        )

    def run_stochastic_escape(
        self,
        start: Sequence[float] | np.ndarray,
        config: Optional[EscapeConfig] = None,
    ) -> EscapeResult:
        cfg = config or EscapeConfig()
        rng = np.random.default_rng(cfg.seed)
        x = _validate_finite_vector(start, self.landscape.dim, "start")
        if self.landscape.is_forbidden(x):
            raise ValueError("Start state cannot lie inside a forbidden penalty cliff.")

        init_e = self.landscape.energy(x)
        cur_e = init_e
        best_x = x.copy()
        best_e = cur_e

        traj = [x.copy()]
        energies = [cur_e]
        temps = [0.0]
        events: List[str] = []

        detector = TrappingDetector(
            window=cfg.stagnation_window,
            stagnation_var_tol=cfg.stagnation_var_tol,
            oscillation_flip_ratio=cfg.oscillation_flip_ratio,
            oscillation_efficiency_tol=cfg.oscillation_efficiency_tol,
        )

        noise_level = 0
        temp = 0.0
        reheats_used = 0
        rejected_cliffs = 0
        cliff_violations = 0
        velocity = np.zeros(self.landscape.dim, dtype=np.float64)
        n_comp = len(self.landscape._components())

        for step_idx in range(cfg.max_steps):
            status = detector.inspect(traj)
            if status.trapped and step_idx >= cfg.stagnation_window:
                if status.stagnating and "stagnation_detected" not in events:
                    events.append("stagnation_detected")
                if status.oscillating and "saddle_oscillation_detected" not in events:
                    events.append("saddle_oscillation_detected")

                if noise_level < 3:
                    noise_level += 1
                    events.append(f"escalated_level_{noise_level}")
                    if noise_level == 3:
                        temp = cfg.t_init
                elif temp <= cfg.t_min * 6.0 and reheats_used < cfg.max_reheats:
                    reheats_used += 1
                    temp = cfg.t_init * (cfg.reheat_factor ** (reheats_used - 1))
                    events.append(f"reheat_{reheats_used}")

            if noise_level >= 1 and n_comp > 1:
                batch_k = max(1, int(round(cfg.minibatch_fraction * n_comp)))
                batch_idx = rng.choice(n_comp, size=batch_k, replace=False)
                grad = self.landscape.gradient(x, component_indices=batch_idx)
            else:
                grad = self.landscape.gradient(x)

            keep_mask = np.ones(self.landscape.dim, dtype=np.float64)
            if noise_level >= 2:
                drop_p = float(rng.uniform(cfg.dropout_range[0], cfg.dropout_range[1]))
                keep_mask = (rng.random(self.landscape.dim) >= drop_p).astype(np.float64)
                if np.sum(keep_mask) == 0:
                    keep_mask[int(rng.integers(0, self.landscape.dim))] = 1.0
                grad = (grad * keep_mask) / (np.mean(keep_mask))

            if noise_level == 3 and temp > 0.25:
                effective_lr = cfg.lr * 0.20
            elif noise_level == 3:
                effective_lr = cfg.lr * 0.35
            else:
                effective_lr = cfg.lr
            proposal = x - effective_lr * grad

            if noise_level == 3 and temp > cfg.t_min:
                sigma = 1.55 * math.sqrt(temp / max(1.0, float(np.sum(keep_mask))))
                noise = rng.normal(0.0, sigma, size=self.landscape.dim) * keep_mask
                proposal = proposal + 0.55 * (velocity * keep_mask) + noise

            max_step = 2.6 if (noise_level == 3 and temp > 0.25) else 1.2
            delta = proposal - x
            d_norm = float(np.linalg.norm(delta))
            if d_norm > max_step:
                proposal = x + delta * (max_step / d_norm)

            if self.landscape.is_forbidden(proposal):
                rejected_cliffs += 1
                accepted_backoff = False
                for alpha in (0.5, 0.25, 0.1):
                    cand = x + alpha * (proposal - x)
                    if not self.landscape.is_forbidden(cand):
                        proposal = cand
                        accepted_backoff = True
                        break
                if not accepted_backoff:
                    proposal = x.copy()

            if self.landscape.is_forbidden(proposal):
                cliff_violations += 1
                proposal = x.copy()

            if noise_level == 3 and not self.landscape.is_forbidden(proposal):
                relax_e = self.landscape.energy(proposal)
                for _ in range(8):
                    r_grad = self.landscape.gradient(proposal)
                    r_cand = proposal - 0.06 * r_grad
                    if self.landscape.is_forbidden(r_cand):
                        rejected_cliffs += 1
                        break
                    r_cand_e = self.landscape.energy(r_cand)
                    if r_cand_e < relax_e:
                        proposal = r_cand
                        relax_e = r_cand_e
                    else:
                        break

            cand_e = self.landscape.energy(proposal)
            accept = False
            if cand_e <= cur_e:
                accept = True
            elif noise_level == 3 and temp > cfg.t_min:
                d_e = cand_e - cur_e
                prob = math.exp(-min(50.0, d_e / max(1e-9, temp)))
                if float(rng.random()) < prob:
                    accept = True
            elif noise_level in (1, 2):
                if cand_e - cur_e < 0.25:
                    accept = True

            if accept:
                velocity = proposal - x
                x = proposal
                cur_e = cand_e
                if cur_e < best_e:
                    best_e = cur_e
                    best_x = x.copy()
            else:
                velocity *= 0.25

            if noise_level == 3:
                temp = max(cfg.t_min, temp * cfg.cooling_rate)

            traj.append(x.copy())
            energies.append(cur_e)
            temps.append(temp)

        # Final deterministic zero-temperature quench from best discovered state
        quench_x = best_x.copy()
        quench_e = self.landscape.energy(quench_x)
        events.append("final_quench")
        for _ in range(max(80, cfg.stagnation_window + 5)):
            grad = self.landscape.gradient(quench_x)
            step = -0.03 * grad
            snorm = float(np.linalg.norm(step))
            if snorm > 0.5:
                step = step * (0.5 / snorm)
            cand = quench_x + step
            if self.landscape.is_forbidden(cand):
                rejected_cliffs += 1
                accepted_backoff = False
                for alpha in (0.5, 0.25, 0.1, 0.02):
                    alt = quench_x + alpha * step
                    if not self.landscape.is_forbidden(alt):
                        cand = alt
                        accepted_backoff = True
                        break
                if not accepted_backoff:
                    cand = quench_x.copy()
            if not self.landscape.is_forbidden(cand):
                cand_e = self.landscape.energy(cand)
                if cand_e < quench_e:
                    quench_x = cand
                    quench_e = cand_e
            traj.append(quench_x.copy())
            energies.append(quench_e)
            temps.append(0.0)

        final_status = detector.inspect(traj)
        dist_from_start = float(np.linalg.norm(quench_x - traj[0]))
        return EscapeResult(
            initial_state=traj[0].copy(),
            final_state=quench_x.copy(),
            initial_energy=init_e,
            final_energy=energies[-1],
            trajectory=traj,
            energies=energies,
            temperatures=temps,
            events=events,
            cliff_violations=cliff_violations,
            rejected_cliff_steps=rejected_cliffs,
            converged=not final_status.oscillating,
            escaped_initial_basin=dist_from_start > 1.2,
            oscillations_stopped=not final_status.oscillating,
        )


def build_standard_trap_landscape(dim: int = 2) -> EnergyLandscape:
    """Build standard benchmark surface with suboptimal local trap, deeper global basin, saddle, and cliffs."""
    if dim < 2:
        raise ValueError("dim must be >= 2.")
    local_c = np.zeros(dim, dtype=np.float64)
    local_c[0] = -2.2
    global_c = np.zeros(dim, dtype=np.float64)
    global_c[0] = 2.2
    saddle_c = np.zeros(dim, dtype=np.float64)
    unstable_axis = np.zeros(dim, dtype=np.float64)
    unstable_axis[0] = 1.0

    basins = [
        Basin(center=local_c, depth=2.6, width=0.45, label="local_trap"),
        Basin(center=global_c, depth=8.5, width=0.45, label="global_optimum"),
    ]
    saddles = [
        SaddlePoint(
            center=saddle_c,
            unstable_axis=unstable_axis,
            pos_curvature=22.0,
            neg_curvature=0.15,
            radius=1.35,
        )
    ]

    e0 = np.zeros(dim, dtype=np.float64)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float64)
    e1[1] = 1.0
    ball_c = np.zeros(dim, dtype=np.float64)
    ball_c[0] = 0.0
    ball_c[1] = 1.65

    cliffs = [
        PenaltyCliff(kind="halfspace", normal_or_center=e0, threshold_or_radius=3.6, name="x0_upper"),
        PenaltyCliff(kind="halfspace", normal_or_center=-e0, threshold_or_radius=3.6, name="x0_lower"),
        PenaltyCliff(kind="halfspace", normal_or_center=e1, threshold_or_radius=2.2, name="x1_upper"),
        PenaltyCliff(kind="halfspace", normal_or_center=-e1, threshold_or_radius=2.2, name="x1_lower"),
        PenaltyCliff(kind="ball", normal_or_center=ball_c, threshold_or_radius=0.45, name="hazard_ball"),
    ]
    return EnergyLandscape(dim=dim, basins=basins, saddles=saddles, cliffs=cliffs, confinement=0.22)
