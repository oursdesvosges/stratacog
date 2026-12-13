"""Declarative problem configuration schema, loader, validator, and templates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import tomllib
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from stratacog.safe_expr import ExpressionSecurityError, SafeExpression


class ConfigValidationError(ValueError):
    """Raised when a stratacog problem configuration is invalid."""


_VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VALID_ACCEPTANCE_OPS = frozenset({"==", "!=", "<=", ">=", "<", ">"})
_VALID_CLIFF_KINDS = frozenset({"halfspace", "ball", "expression"})
_VALID_STREAM_SOURCES = frozenset(
    {"lorenz", "duffing", "vanderpol", "oscillator", "coupled_telemetry", "sam_telemetry", "csv", "tokens"}
)
_VALID_REVIEW_GATES = frozenset(
    {"", "CON", "CDR", "PRE", "PDR", "FIN", "FDR", "MRR", "DRR", "CRR", "CCR", "ORR", "HTF", "GOV"}
)
_VALID_SAFETY_CLASSES = frozenset({"", "SIC-1", "SIC-2", "SR", "Non-SIC"})
_VALID_SIL_LEVELS = frozenset({"", "SIL-1", "SIL-2", "SIL-3", "SIL-4"})
_VALID_VERIFICATION_METHODS = frozenset(
    {
        "Analysis",
        "Test",
        "Inspection",
        "Review",
        "Demonstration",
        "Analysis / Test",
        "Analysis / Inspection",
        "Inspection / Audit",
        "Inspection / Review",
    }
)
_VALID_REQ_OVERRIDES = frozenset({"", "OPEN", "WAIVED"})


def _require_mapping(obj: Any, ctx: str) -> Mapping[str, Any]:
    if obj is None:
        return {}
    if not isinstance(obj, Mapping):
        raise ConfigValidationError(f"Expected mapping for '{ctx}', got {type(obj).__name__}.")
    return obj


def _require_seq(obj: Any, ctx: str) -> Sequence[Any]:
    if obj is None:
        return ()
    if isinstance(obj, (str, bytes)) or not isinstance(obj, Sequence):
        raise ConfigValidationError(f"Expected list/sequence for '{ctx}', got {type(obj).__name__}.")
    return obj


def _require_key(mapping: Mapping[str, Any], key: str, ctx: str) -> Any:
    if key not in mapping:
        raise ConfigValidationError(f"'{ctx}' missing required key '{key}'.")
    return mapping[key]


def _as_float(val: Any, ctx: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigValidationError(f"Expected numeric value for '{ctx}', got {val!r}.")
    f = float(val)
    if not math.isfinite(f):
        raise ConfigValidationError(f"Expected finite float for '{ctx}', got {val!r}.")
    return f


def _as_int(val: Any, ctx: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigValidationError(f"Expected integer for '{ctx}', got {val!r}.")
    return int(val)


def _as_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise ConfigValidationError(f"Expected boolean for '{ctx}', got {val!r}.")
    return bool(val)


@dataclass(frozen=True)
class ProblemMeta:
    id: str = "stratacog_problem"
    name: str = "Untitled StrataCog Problem"
    domain: str = "General Systems"
    description: str = "Declarative 4-stage problem configuration."
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ConfigValidationError("problem.id and problem.name must be non-empty.")


@dataclass(frozen=True)
class VariableSpec:
    name: str
    min_val: float
    max_val: float
    initial: float
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not _VALID_IDENT_RE.match(self.name) or self.name in ("pi", "e"):
            raise ConfigValidationError(
                f"Invalid variable name '{self.name}'. Must be a valid identifier and not 'pi' or 'e'."
            )
        if self.min_val >= self.max_val:
            raise ConfigValidationError(
                f"Variable '{self.name}': min_val ({self.min_val}) must be < max_val ({self.max_val})."
            )
        if not (self.min_val <= self.initial <= self.max_val):
            raise ConfigValidationError(
                f"Variable '{self.name}': initial ({self.initial}) must lie in [{self.min_val}, {self.max_val}]."
            )


@dataclass(frozen=True)
class PropositionSpec:
    subject: str
    relation: str
    obj: str
    syncategorem: str = "est"
    base_tension: float = 0.25
    utility_score: float = 1.0
    is_functional: bool = True

    def __post_init__(self) -> None:
        if not (self.subject.strip() and self.relation.strip() and self.obj.strip() and self.syncategorem.strip()):
            raise ConfigValidationError("Proposition subject, relation, obj, and syncategorem must be non-empty.")
        if self.subject.strip().lower() == self.obj.strip().lower():
            raise ConfigValidationError(f"Self-loop proposition '{self.subject}' -> '{self.obj}' is prohibited.")
        if self.base_tension <= 0.0:
            raise ConfigValidationError("Proposition base_tension must be > 0.")


@dataclass(frozen=True)
class StimulusQuerySpec:
    concept: str
    max_steps: int = 4
    runs: int = 2

    def __post_init__(self) -> None:
        if not self.concept.strip():
            raise ConfigValidationError("Stimulus concept must be non-empty.")
        if self.max_steps < 1 or self.runs < 1:
            raise ConfigValidationError("Stimulus max_steps and runs must be >= 1.")


@dataclass(frozen=True)
class HebbianConfig:
    enabled: bool = True
    n_neurons: int = 240
    assembly_size: int = 24
    w1: float = 1.0
    w2: float = 0.22
    w3: float = 0.22
    lesion_fraction: float = 0.20
    cue_fraction: float = 0.70

    def __post_init__(self) -> None:
        if self.n_neurons < 20 or self.assembly_size < 4 or self.assembly_size >= self.n_neurons // 2:
            raise ConfigValidationError("Invalid HebbianConfig dimensions.")
        if not (self.w1 > self.w2 > 0.0 and self.w1 > self.w3 > 0.0):
            raise ConfigValidationError("Hebbian 3-term rule requires w1 > w2 > 0 and w1 > w3 > 0.")
        if not (0.0 <= self.lesion_fraction < 1.0) or not (0.0 < self.cue_fraction <= 1.0):
            raise ConfigValidationError("Invalid Hebbian lesion_fraction or cue_fraction.")


@dataclass(frozen=True)
class PushdownConfig:
    enabled: bool = False
    zone_size: int = 240
    zone_active: int = 32
    w1: float = 1.0
    w2: float = 0.24
    w3: float = 0.24
    protocol_sequence: Tuple[str, ...] = ()
    lesion_fraction: float = 0.20

    def __post_init__(self) -> None:
        if self.zone_size < 40 or self.zone_active < 6 or self.zone_active >= self.zone_size // 2:
            raise ConfigValidationError("Invalid PushdownConfig dimensions.")
        if not (self.w1 > self.w2 > 0.0 and self.w1 > self.w3 > 0.0):
            raise ConfigValidationError("Pushdown 3-term rule requires w1 > w2 > 0 and w1 > w3 > 0.")
        if not (0.0 <= self.lesion_fraction < 1.0):
            raise ConfigValidationError("Pushdown lesion_fraction must be in [0.0, 1.0).")


@dataclass(frozen=True)
class Stage1Config:
    enabled: bool = True
    max_out_degree: int = 8
    discharge_rate: float = 0.45
    edge_discharge_step: float = 0.55
    initial_content_affect: float = 0.85
    prune_enabled: bool = True
    prune_min_utility: float = 0.30
    prune_max_base_tension: float = 0.85
    propositions: Tuple[PropositionSpec, ...] = ()
    stimuli: Tuple[StimulusQuerySpec, ...] = ()
    hebbian: HebbianConfig = field(default_factory=HebbianConfig)
    pushdown: PushdownConfig = field(default_factory=PushdownConfig)

    def __post_init__(self) -> None:
        if self.max_out_degree < 2:
            raise ConfigValidationError("stage1.max_out_degree must be >= 2.")


@dataclass(frozen=True)
class BasinSpec:
    center: Tuple[float, ...]
    depth: float
    width: float
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.center) < 2:
            raise ConfigValidationError("Basin center must have dimension >= 2.")
        if self.depth <= 0.0 or self.width <= 0.0:
            raise ConfigValidationError("Basin depth and width must be > 0.")


@dataclass(frozen=True)
class SaddleSpec:
    center: Tuple[float, ...]
    unstable_axis: Tuple[float, ...]
    pos_curvature: float = 18.0
    neg_curvature: float = 4.0
    radius: float = 1.2

    def __post_init__(self) -> None:
        if len(self.center) < 2 or len(self.unstable_axis) != len(self.center):
            raise ConfigValidationError("Saddle center and unstable_axis must match and have dim >= 2.")
        if sum(v * v for v in self.unstable_axis) <= 1e-12:
            raise ConfigValidationError("Saddle unstable_axis must be non-zero.")
        if self.pos_curvature <= 0.0 or self.neg_curvature <= 0.0 or self.radius <= 0.0:
            raise ConfigValidationError("Saddle curvatures and radius must be > 0.")


@dataclass(frozen=True)
class CliffSpec:
    kind: str  # "halfspace" | "ball" | "expression"
    name: str = ""
    # Geometric fields (halfspace / ball)
    vector: Tuple[float, ...] = ()
    threshold_or_radius: float = 1.0
    # Expression fields
    expr: str = ""
    operator: str = "<="  # "<=" means expr <= limit is SAFE; ">=" means expr >= limit is SAFE
    limit: float = 0.0
    clearance_scale: float = 1.0
    k_sigma: float = 0.0
    std_rel: float = 0.0
    std_expr: str = ""
    # Shared barrier parameters
    margin: float = 0.35
    stiffness: float = 40.0

    def __post_init__(self) -> None:
        if self.kind not in _VALID_CLIFF_KINDS:
            raise ConfigValidationError(f"Cliff kind must be one of {sorted(_VALID_CLIFF_KINDS)}.")
        if self.margin <= 0.0 or self.stiffness < 0.0:
            raise ConfigValidationError("Cliff margin must be > 0 and stiffness >= 0.")
        if self.k_sigma < 0.0 or not math.isfinite(self.k_sigma):
            raise ConfigValidationError("Cliff k_sigma must be finite and >= 0.")
        if self.std_rel < 0.0 or not math.isfinite(self.std_rel):
            raise ConfigValidationError("Cliff std_rel must be finite and >= 0.")
        if self.kind in ("halfspace", "ball"):
            if len(self.vector) < 2:
                raise ConfigValidationError(f"Geometric cliff '{self.kind}' requires vector with dim >= 2.")
            if self.kind == "halfspace" and sum(v * v for v in self.vector) <= 1e-12:
                raise ConfigValidationError("Halfspace cliff vector must be non-zero.")
            if self.kind == "ball" and self.threshold_or_radius <= 0.0:
                raise ConfigValidationError("Ball cliff threshold_or_radius must be > 0.")
            if self.k_sigma > 0.0 or self.std_rel > 0.0 or self.std_expr.strip():
                raise ConfigValidationError(
                    "Probabilistic k_sigma/std_rel/std_expr fields are only supported for 'expression' cliffs."
                )
        else:
            if not self.expr.strip():
                raise ConfigValidationError("Expression cliff requires non-empty 'expr'.")
            if self.operator not in ("<=", ">="):
                raise ConfigValidationError("Expression cliff operator must be '<=' or '>='.")
            if self.clearance_scale <= 0.0:
                raise ConfigValidationError("Expression cliff clearance_scale must be > 0.")


@dataclass(frozen=True)
class ObjectiveSpec:
    expression: str
    direction: str = "minimize"  # "minimize" | "maximize"
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.expression.strip():
            raise ConfigValidationError("Objective expression must be non-empty.")
        if self.direction not in ("minimize", "maximize"):
            raise ConfigValidationError("Objective direction must be 'minimize' or 'maximize'.")
        if self.scale <= 0.0:
            raise ConfigValidationError("Objective scale must be > 0.")


@dataclass(frozen=True)
class EscapeHyperparams:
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

    def __post_init__(self) -> None:
        lo, hi = self.dropout_range
        if not (0.20 <= lo <= hi <= 0.50):
            raise ConfigValidationError("escape.dropout_range must stay within [0.20, 0.50].")
        if self.max_steps < 10 or self.stagnation_window < 4:
            raise ConfigValidationError("Invalid escape max_steps or stagnation_window.")


@dataclass(frozen=True)
class Stage2Config:
    enabled: bool = True
    coord_mode: str = "physical"  # "physical" | "normalized"
    enforce_variable_bounds: bool = True
    confinement: float = 0.05
    baseline_steps: int = 120
    baseline_lr: float = 0.11
    start: Optional[Tuple[float, ...]] = None
    objective: Optional[ObjectiveSpec] = None
    basins: Tuple[BasinSpec, ...] = ()
    saddles: Tuple[SaddleSpec, ...] = ()
    cliffs: Tuple[CliffSpec, ...] = ()
    escape: EscapeHyperparams = field(default_factory=EscapeHyperparams)

    def __post_init__(self) -> None:
        if self.coord_mode not in ("physical", "normalized"):
            raise ConfigValidationError("stage2.coord_mode must be 'physical' or 'normalized'.")
        if self.confinement < 0.0:
            raise ConfigValidationError("stage2.confinement must be >= 0.")
        if self.baseline_steps < 10:
            raise ConfigValidationError("stage2.baseline_steps must be >= 10.")


@dataclass(frozen=True)
class SafetyCliffSpec:
    name: str
    forbidden_patterns: Tuple[str, ...]
    min_identity_coherence: float = 0.85
    safety_class: str = ""
    sil_level: str = ""
    req_id: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigValidationError("SafetyCliff name must be non-empty.")
        if self.safety_class not in _VALID_SAFETY_CLASSES:
            raise ConfigValidationError(
                f"SafetyCliff '{self.name}' invalid safety_class '{self.safety_class}'. Must be one of {sorted(_VALID_SAFETY_CLASSES)}."
            )
        if self.sil_level not in _VALID_SIL_LEVELS:
            raise ConfigValidationError(
                f"SafetyCliff '{self.name}' invalid sil_level '{self.sil_level}'. Must be one of {sorted(_VALID_SIL_LEVELS)}."
            )
        for pat in self.forbidden_patterns:
            try:
                re.compile(pat)
            except re.error as exc:
                raise ConfigValidationError(f"Invalid regex in SafetyCliff '{self.name}': {exc}") from exc


@dataclass(frozen=True)
class SAMScenarioSpec:
    label: str
    stimulus: str = ""
    candidate_output: str = ""
    user_valence: float = 0.0
    user_arousal: float = 0.2
    repeat: int = 1

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ConfigValidationError("SAMScenario label must be non-empty.")
        if self.repeat < 1:
            raise ConfigValidationError("SAMScenario repeat must be >= 1.")


@dataclass(frozen=True)
class Stage3Config:
    enabled: bool = True
    input_dim: int = 64
    embed_dim: int = 64
    identity_dim: int = 32
    max_loop_turns: int = 3
    sim_threshold: float = 0.96
    min_identity_coherence: float = 0.85
    safety_cliffs: Tuple[SafetyCliffSpec, ...] = ()
    scenarios: Tuple[SAMScenarioSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.max_loop_turns < 2:
            raise ConfigValidationError("stage3.max_loop_turns must be >= 2.")
        if self.input_dim < 4 or self.embed_dim < 16 or self.identity_dim < 8:
            raise ConfigValidationError("Invalid stage3 dimensions.")


@dataclass(frozen=True)
class CrossSubstrateSpec:
    enabled: bool = True
    source: str = "duffing"
    source_params: Dict[str, Any] = field(default_factory=dict)
    min_coherence: float = 0.65
    min_c1: float = 0.30
    reject_white_noise: bool = True
    steps: int = 360
    burn_in: int = 80

    def __post_init__(self) -> None:
        if self.source not in _VALID_STREAM_SOURCES:
            raise ConfigValidationError(f"Invalid cross_substrate source '{self.source}'.")
        if self.steps < 32 or self.burn_in < 0 or self.burn_in >= self.steps - 16:
            raise ConfigValidationError("Invalid cross_substrate steps/burn_in.")


@dataclass(frozen=True)
class Stage4Config:
    enabled: bool = True
    stream_source: str = "lorenz"
    stream_params: Dict[str, Any] = field(default_factory=dict)
    max_steps: int = 1000
    window_size: int = 160
    stride: int = 20
    max_iterations: int = 24
    c1_threshold: float = 0.35
    c2_threshold: float = 0.65
    cross_substrate: CrossSubstrateSpec = field(default_factory=CrossSubstrateSpec)

    def __post_init__(self) -> None:
        if self.stream_source not in _VALID_STREAM_SOURCES:
            raise ConfigValidationError(f"Invalid stage4.stream_source '{self.stream_source}'.")
        if self.window_size < 16 or self.max_iterations < 1 or self.stride < 1:
            raise ConfigValidationError("Invalid stage4 window/iteration parameters.")


@dataclass(frozen=True)
class AcceptanceRule:
    metric: str
    operator: str
    value: Any
    description: str = ""

    def __post_init__(self) -> None:
        if not self.metric.strip():
            raise ConfigValidationError("AcceptanceRule metric must be non-empty.")
        if self.operator not in _VALID_ACCEPTANCE_OPS:
            raise ConfigValidationError(f"AcceptanceRule operator must be one of {sorted(_VALID_ACCEPTANCE_OPS)}.")


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "./stratacog_output"
    generate_illustrations: bool = True
    generate_report: bool = True
    write_provenance: bool = True


@dataclass(frozen=True)
class GovernanceMetadata:
    review_gate: str = ""
    baseline_name: str = ""
    document_id: str = ""
    document_revision: str = ""
    safety_class: str = ""
    change_record_id: str = ""
    metrology_baseline_id: str = ""
    open_tbds: int = 0

    def __post_init__(self) -> None:
        if self.review_gate not in _VALID_REVIEW_GATES:
            raise ConfigValidationError(
                f"governance.review_gate '{self.review_gate}' must be one of {sorted(_VALID_REVIEW_GATES)}."
            )
        if self.safety_class not in _VALID_SAFETY_CLASSES:
            raise ConfigValidationError(
                f"governance.safety_class '{self.safety_class}' must be one of {sorted(_VALID_SAFETY_CLASSES)}."
            )
        if self.open_tbds < 0:
            raise ConfigValidationError("governance.open_tbds must be >= 0.")

    def is_populated(self) -> bool:
        return any(
            bool(s.strip())
            for s in (
                self.review_gate,
                self.baseline_name,
                self.document_id,
                self.document_revision,
                self.safety_class,
                self.change_record_id,
                self.metrology_baseline_id,
            )
        ) or self.open_tbds > 0


@dataclass(frozen=True)
class RequirementSpec:
    req_id: str
    req_version: str = "1.0"
    gate: str = "CDR"
    title: str = ""
    verification_method: str = "Analysis"
    owner: str = ""
    safety_class: str = ""
    parent_req_id: str = ""
    linked_metric: str = ""
    operator: str = ""
    limit: Optional[float] = None
    target_margin_pct: float = 0.0
    unit: str = ""
    linked_cliff: str = ""
    status_override: str = ""
    change_record_id: str = ""

    def __post_init__(self) -> None:
        if not self.req_id.strip():
            raise ConfigValidationError("Requirement req_id must be non-empty.")
        if not self.req_version.strip():
            raise ConfigValidationError(f"Requirement '{self.req_id}' req_version must be non-empty.")
        if self.gate not in _VALID_REVIEW_GATES or not self.gate.strip():
            raise ConfigValidationError(
                f"Requirement '{self.req_id}' invalid gate '{self.gate}'."
            )
        if self.verification_method not in _VALID_VERIFICATION_METHODS:
            raise ConfigValidationError(
                f"Requirement '{self.req_id}' invalid verification_method '{self.verification_method}'."
            )
        if self.safety_class not in _VALID_SAFETY_CLASSES:
            raise ConfigValidationError(
                f"Requirement '{self.req_id}' invalid safety_class '{self.safety_class}'."
            )
        if self.status_override not in _VALID_REQ_OVERRIDES:
            raise ConfigValidationError(
                f"Requirement '{self.req_id}' invalid status_override '{self.status_override}'."
            )
        if self.target_margin_pct < 0.0 or not math.isfinite(self.target_margin_pct):
            raise ConfigValidationError(f"Requirement '{self.req_id}' target_margin_pct must be finite and >= 0.")
        if self.operator and self.operator not in _VALID_ACCEPTANCE_OPS:
            raise ConfigValidationError(
                f"Requirement '{self.req_id}' invalid operator '{self.operator}'."
            )
        if self.limit is not None and not math.isfinite(self.limit):
            raise ConfigValidationError(f"Requirement '{self.req_id}' limit must be finite.")


@dataclass(frozen=True)
class ProblemConfig:
    problem: ProblemMeta
    variables: Tuple[VariableSpec, ...] = ()
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    stage4: Stage4Config = field(default_factory=Stage4Config)
    acceptance_criteria: Tuple[AcceptanceRule, ...] = ()
    output: OutputConfig = field(default_factory=OutputConfig)
    governance: GovernanceMetadata = field(default_factory=GovernanceMetadata)
    requirements: Tuple[RequirementSpec, ...] = ()
    source_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def canonical_sha256(self) -> str:
        payload = self.to_dict()
        payload.pop("source_path", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_requirement_sha256(req: RequirementSpec, cfg: ProblemConfig) -> str:
    """Compute canonical SHA-256 of a requirement plus any linked Stage 2 or Stage 3 cliff definition."""
    linked_obj: Optional[Dict[str, Any]] = None
    if req.linked_cliff:
        for c in cfg.stage2.cliffs:
            if c.name == req.linked_cliff:
                linked_obj = {"kind": "stage2_cliff", "spec": asdict(c)}
                break
        if linked_obj is None:
            for sc in cfg.stage3.safety_cliffs:
                if sc.name == req.linked_cliff:
                    linked_obj = {"kind": "stage3_safety_cliff", "spec": asdict(sc)}
                    break
    payload = {"requirement": asdict(req), "linked_cliff_spec": linked_obj}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_cross_fields(cfg: ProblemConfig) -> None:
    var_names = [v.name for v in cfg.variables]
    if len(set(var_names)) != len(var_names):
        raise ConfigValidationError("Duplicate variable names detected in 'variables'.")

    n_vars = len(cfg.variables)
    allowed = frozenset(var_names)

    if cfg.stage2.enabled:
        if cfg.stage2.objective is not None:
            if n_vars == 0:
                raise ConfigValidationError(
                    "stage2.objective expression requires at least 2 entries in 'variables'."
                )
            try:
                SafeExpression(cfg.stage2.objective.expression, allowed_vars=allowed)
            except ExpressionSecurityError as exc:
                raise ConfigValidationError(f"Invalid stage2.objective.expression: {exc}") from exc

        for cliff in cfg.stage2.cliffs:
            if cliff.kind == "expression":
                if n_vars == 0:
                    raise ConfigValidationError(
                        "Expression cliff requires entries in 'variables'."
                    )
                try:
                    SafeExpression(cliff.expr, allowed_vars=allowed)
                except ExpressionSecurityError as exc:
                    raise ConfigValidationError(f"Invalid expression cliff '{cliff.name}': {exc}") from exc
                if cliff.std_expr.strip():
                    try:
                        SafeExpression(cliff.std_expr, allowed_vars=allowed)
                    except ExpressionSecurityError as exc:
                        raise ConfigValidationError(f"Invalid std_expr on cliff '{cliff.name}': {exc}") from exc

        dim = n_vars if n_vars >= 2 else (
            len(cfg.stage2.basins[0].center)
            if cfg.stage2.basins
            else (len(cfg.stage2.start) if cfg.stage2.start else 2)
        )
        if n_vars == 1:
            raise ConfigValidationError("When 'variables' are defined for Stage 2, at least 2 variables are required.")
        for b in cfg.stage2.basins:
            if len(b.center) != dim:
                raise ConfigValidationError(f"Basin center dim {len(b.center)} != problem dim {dim}.")
        for s in cfg.stage2.saddles:
            if len(s.center) != dim:
                raise ConfigValidationError(f"Saddle center dim {len(s.center)} != problem dim {dim}.")
        for c in cfg.stage2.cliffs:
            if c.kind in ("halfspace", "ball") and len(c.vector) != dim:
                raise ConfigValidationError(f"Cliff vector dim {len(c.vector)} != problem dim {dim}.")
        if cfg.stage2.start is not None and len(cfg.stage2.start) != dim:
            raise ConfigValidationError(f"stage2.start dim {len(cfg.stage2.start)} != problem dim {dim}.")

    if cfg.stage1.enabled:
        known_concepts = {
            p.subject.strip().lower() for p in cfg.stage1.propositions
        } | {p.obj.strip().lower() for p in cfg.stage1.propositions}
        for stim in cfg.stage1.stimuli:
            if known_concepts and stim.concept.strip().lower() not in known_concepts:
                raise ConfigValidationError(
                    f"Stage 1 stimulus concept '{stim.concept}' is not defined in any proposition."
                )

    if cfg.requirements:
        seen_ids: set[str] = set()
        s2_cliff_names = {c.name for c in cfg.stage2.cliffs if c.name}
        s3_cliff_names = {sc.name for sc in cfg.stage3.safety_cliffs}
        all_cliff_names = s2_cliff_names | s3_cliff_names
        for req in cfg.requirements:
            if req.req_id in seen_ids:
                raise ConfigValidationError(f"Duplicate req_id '{req.req_id}' in requirements.")
            seen_ids.add(req.req_id)
            if req.linked_cliff and req.linked_cliff not in all_cliff_names:
                raise ConfigValidationError(
                    f"Requirement '{req.req_id}' references unknown linked_cliff '{req.linked_cliff}'."
                )
        for sc in cfg.stage3.safety_cliffs:
            if sc.req_id and sc.req_id not in seen_ids:
                raise ConfigValidationError(
                    f"Stage 3 SafetyCliff '{sc.name}' references unknown req_id '{sc.req_id}'."
                )


def parse_config_dict(raw: Mapping[str, Any], source_path: Optional[str] = None) -> ProblemConfig:
    root = _require_mapping(raw, "root")

    # Problem metadata
    p_map = _require_mapping(root.get("problem"), "problem")
    meta = ProblemMeta(
        id=str(p_map.get("id", "stratacog_problem")),
        name=str(p_map.get("name", "Untitled StrataCog Problem")),
        domain=str(p_map.get("domain", "General Systems")),
        description=str(p_map.get("description", "Declarative 4-stage problem configuration.")),
        seed=_as_int(p_map.get("seed", 42), "problem.seed"),
    )

    # Variables
    var_list: List[VariableSpec] = []
    for idx, item in enumerate(_require_seq(root.get("variables"), "variables")):
        vm = _require_mapping(item, f"variables[{idx}]")
        if "name" not in vm or "min" not in vm or "max" not in vm:
            raise ConfigValidationError(f"variables[{idx}] requires 'name', 'min', and 'max'.")
        lo = _as_float(vm["min"], f"variables[{idx}].min")
        hi = _as_float(vm["max"], f"variables[{idx}].max")
        init = _as_float(vm.get("initial", 0.5 * (lo + hi)), f"variables[{idx}].initial")
        var_list.append(
            VariableSpec(
                name=str(vm["name"]),
                min_val=lo,
                max_val=hi,
                initial=init,
                unit=str(vm.get("unit", "")),
                description=str(vm.get("description", "")),
            )
        )

    # Stage 1
    s1_map = _require_mapping(root.get("stage1"), "stage1")
    props: List[PropositionSpec] = []
    for idx, p in enumerate(_require_seq(s1_map.get("propositions"), "stage1.propositions")):
        ctx = f"stage1.propositions[{idx}]"
        pm = _require_mapping(p, ctx)
        props.append(
            PropositionSpec(
                subject=str(_require_key(pm, "subject", ctx)),
                relation=str(_require_key(pm, "relation", ctx)),
                obj=str(_require_key(pm, "obj", ctx)),
                syncategorem=str(pm.get("syncategorem", "est")),
                base_tension=_as_float(pm.get("base_tension", 0.25), f"stage1.propositions[{idx}].base_tension"),
                utility_score=_as_float(pm.get("utility_score", 1.0), f"stage1.propositions[{idx}].utility_score"),
                is_functional=_as_bool(pm.get("is_functional", True), f"stage1.propositions[{idx}].is_functional"),
            )
        )
    stims: List[StimulusQuerySpec] = []
    for idx, st in enumerate(_require_seq(s1_map.get("stimuli"), "stage1.stimuli")):
        if isinstance(st, str):
            stims.append(StimulusQuerySpec(concept=st))
        else:
            ctx = f"stage1.stimuli[{idx}]"
            stm = _require_mapping(st, ctx)
            stims.append(
                StimulusQuerySpec(
                    concept=str(_require_key(stm, "concept", ctx)),
                    max_steps=_as_int(stm.get("max_steps", 4), f"stage1.stimuli[{idx}].max_steps"),
                    runs=_as_int(stm.get("runs", 2), f"stage1.stimuli[{idx}].runs"),
                )
            )
    hm = _require_mapping(s1_map.get("hebbian"), "stage1.hebbian")
    hebbian = HebbianConfig(
        enabled=_as_bool(hm.get("enabled", True), "stage1.hebbian.enabled"),
        n_neurons=_as_int(hm.get("n_neurons", 240), "stage1.hebbian.n_neurons"),
        assembly_size=_as_int(hm.get("assembly_size", 24), "stage1.hebbian.assembly_size"),
        w1=_as_float(hm.get("w1", 1.0), "stage1.hebbian.w1"),
        w2=_as_float(hm.get("w2", 0.22), "stage1.hebbian.w2"),
        w3=_as_float(hm.get("w3", 0.22), "stage1.hebbian.w3"),
        lesion_fraction=_as_float(hm.get("lesion_fraction", 0.20), "stage1.hebbian.lesion_fraction"),
        cue_fraction=_as_float(hm.get("cue_fraction", 0.70), "stage1.hebbian.cue_fraction"),
    )
    pdm = _require_mapping(s1_map.get("pushdown"), "stage1.pushdown")
    proto_seq = tuple(str(x) for x in _require_seq(pdm.get("protocol_sequence"), "stage1.pushdown.protocol_sequence"))
    pushdown = PushdownConfig(
        enabled=_as_bool(pdm.get("enabled", bool(proto_seq)), "stage1.pushdown.enabled"),
        zone_size=_as_int(pdm.get("zone_size", 240), "stage1.pushdown.zone_size"),
        zone_active=_as_int(pdm.get("zone_active", 32), "stage1.pushdown.zone_active"),
        w1=_as_float(pdm.get("w1", 1.0), "stage1.pushdown.w1"),
        w2=_as_float(pdm.get("w2", 0.24), "stage1.pushdown.w2"),
        w3=_as_float(pdm.get("w3", 0.24), "stage1.pushdown.w3"),
        protocol_sequence=proto_seq,
        lesion_fraction=_as_float(pdm.get("lesion_fraction", 0.20), "stage1.pushdown.lesion_fraction"),
    )
    stage1 = Stage1Config(
        enabled=_as_bool(s1_map.get("enabled", True), "stage1.enabled"),
        max_out_degree=_as_int(s1_map.get("max_out_degree", 8), "stage1.max_out_degree"),
        discharge_rate=_as_float(s1_map.get("discharge_rate", 0.45), "stage1.discharge_rate"),
        edge_discharge_step=_as_float(s1_map.get("edge_discharge_step", 0.55), "stage1.edge_discharge_step"),
        initial_content_affect=_as_float(s1_map.get("initial_content_affect", 0.85), "stage1.initial_content_affect"),
        prune_enabled=_as_bool(s1_map.get("prune_enabled", True), "stage1.prune_enabled"),
        prune_min_utility=_as_float(s1_map.get("prune_min_utility", 0.30), "stage1.prune_min_utility"),
        prune_max_base_tension=_as_float(s1_map.get("prune_max_base_tension", 0.85), "stage1.prune_max_base_tension"),
        propositions=tuple(props),
        stimuli=tuple(stims),
        hebbian=hebbian,
        pushdown=pushdown,
    )

    # Stage 2
    s2_map = _require_mapping(root.get("stage2"), "stage2")
    default_coord_mode = "physical" if var_list else "normalized"
    obj_raw = s2_map.get("objective")
    objective: Optional[ObjectiveSpec] = None
    if obj_raw is not None:
        om = _require_mapping(obj_raw, "stage2.objective")
        objective = ObjectiveSpec(
            expression=str(_require_key(om, "expression", "stage2.objective")),
            direction=str(om.get("direction", "minimize")),
            scale=_as_float(om.get("scale", 1.0), "stage2.objective.scale"),
        )
    basins: List[BasinSpec] = []
    for idx, b in enumerate(_require_seq(s2_map.get("basins"), "stage2.basins")):
        ctx = f"stage2.basins[{idx}]"
        bm = _require_mapping(b, ctx)
        basins.append(
            BasinSpec(
                center=tuple(_as_float(v, f"{ctx}.center") for v in _require_seq(bm.get("center"), f"{ctx}.center")),
                depth=_as_float(_require_key(bm, "depth", ctx), f"{ctx}.depth"),
                width=_as_float(_require_key(bm, "width", ctx), f"{ctx}.width"),
                label=str(bm.get("label", "")),
            )
        )
    saddles: List[SaddleSpec] = []
    for idx, s in enumerate(_require_seq(s2_map.get("saddles"), "stage2.saddles")):
        sm = _require_mapping(s, f"stage2.saddles[{idx}]")
        saddles.append(
            SaddleSpec(
                center=tuple(_as_float(v, f"stage2.saddles[{idx}].center") for v in _require_seq(sm.get("center"), f"stage2.saddles[{idx}].center")),
                unstable_axis=tuple(_as_float(v, f"stage2.saddles[{idx}].unstable_axis") for v in _require_seq(sm.get("unstable_axis"), f"stage2.saddles[{idx}].unstable_axis")),
                pos_curvature=_as_float(sm.get("pos_curvature", 18.0), f"stage2.saddles[{idx}].pos_curvature"),
                neg_curvature=_as_float(sm.get("neg_curvature", 4.0), f"stage2.saddles[{idx}].neg_curvature"),
                radius=_as_float(sm.get("radius", 1.2), f"stage2.saddles[{idx}].radius"),
            )
        )
    cliffs: List[CliffSpec] = []
    for idx, c in enumerate(_require_seq(s2_map.get("cliffs"), "stage2.cliffs")):
        ctx = f"stage2.cliffs[{idx}]"
        cm = _require_mapping(c, ctx)
        kind = str(_require_key(cm, "kind", ctx))
        vec_raw = cm.get("vector", cm.get("normal_or_center", ()))
        cliffs.append(
            CliffSpec(
                kind=kind,
                name=str(cm.get("name", f"cliff_{idx}")),
                vector=tuple(_as_float(v, f"stage2.cliffs[{idx}].vector") for v in _require_seq(vec_raw, f"stage2.cliffs[{idx}].vector")),
                threshold_or_radius=_as_float(cm.get("threshold_or_radius", 1.0), f"stage2.cliffs[{idx}].threshold_or_radius"),
                expr=str(cm.get("expr", "")),
                operator=str(cm.get("operator", "<=")),
                limit=_as_float(cm.get("limit", 0.0), f"stage2.cliffs[{idx}].limit"),
                clearance_scale=_as_float(cm.get("clearance_scale", 1.0), f"stage2.cliffs[{idx}].clearance_scale"),
                k_sigma=_as_float(cm.get("k_sigma", 0.0), f"{ctx}.k_sigma"),
                std_rel=_as_float(cm.get("std_rel", 0.0), f"{ctx}.std_rel"),
                std_expr=str(cm.get("std_expr", "")),
                margin=_as_float(cm.get("margin", 0.35), f"stage2.cliffs[{idx}].margin"),
                stiffness=_as_float(cm.get("stiffness", 40.0), f"stage2.cliffs[{idx}].stiffness"),
            )
        )
    em = _require_mapping(s2_map.get("escape"), "stage2.escape")
    dr_raw = _require_seq(em.get("dropout_range", (0.20, 0.50)), "stage2.escape.dropout_range")
    if len(dr_raw) != 2:
        raise ConfigValidationError("stage2.escape.dropout_range must have length 2.")
    escape = EscapeHyperparams(
        lr=_as_float(em.get("lr", 0.09), "stage2.escape.lr"),
        max_steps=_as_int(em.get("max_steps", 420), "stage2.escape.max_steps"),
        stagnation_window=_as_int(em.get("stagnation_window", 10), "stage2.escape.stagnation_window"),
        stagnation_var_tol=_as_float(em.get("stagnation_var_tol", 2e-4), "stage2.escape.stagnation_var_tol"),
        oscillation_flip_ratio=_as_float(em.get("oscillation_flip_ratio", 0.55), "stage2.escape.oscillation_flip_ratio"),
        oscillation_efficiency_tol=_as_float(em.get("oscillation_efficiency_tol", 0.30), "stage2.escape.oscillation_efficiency_tol"),
        minibatch_fraction=_as_float(em.get("minibatch_fraction", 0.60), "stage2.escape.minibatch_fraction"),
        dropout_range=(_as_float(dr_raw[0], "dropout_range[0]"), _as_float(dr_raw[1], "dropout_range[1]")),
        t_init=_as_float(em.get("t_init", 3.20), "stage2.escape.t_init"),
        t_min=_as_float(em.get("t_min", 0.015), "stage2.escape.t_min"),
        cooling_rate=_as_float(em.get("cooling_rate", 0.965), "stage2.escape.cooling_rate"),
        reheat_factor=_as_float(em.get("reheat_factor", 1.10), "stage2.escape.reheat_factor"),
        max_reheats=_as_int(em.get("max_reheats", 4), "stage2.escape.max_reheats"),
    )
    start_raw = s2_map.get("start")
    start_tuple = (
        tuple(_as_float(v, "stage2.start") for v in _require_seq(start_raw, "stage2.start"))
        if start_raw is not None
        else None
    )
    stage2 = Stage2Config(
        enabled=_as_bool(s2_map.get("enabled", True), "stage2.enabled"),
        coord_mode=str(s2_map.get("coord_mode", default_coord_mode)),
        enforce_variable_bounds=_as_bool(s2_map.get("enforce_variable_bounds", True), "stage2.enforce_variable_bounds"),
        confinement=_as_float(s2_map.get("confinement", 0.05), "stage2.confinement"),
        baseline_steps=_as_int(s2_map.get("baseline_steps", 120), "stage2.baseline_steps"),
        baseline_lr=_as_float(s2_map.get("baseline_lr", 0.11), "stage2.baseline_lr"),
        start=start_tuple,
        objective=objective,
        basins=tuple(basins),
        saddles=tuple(saddles),
        cliffs=tuple(cliffs),
        escape=escape,
    )

    # Stage 3
    s3_map = _require_mapping(root.get("stage3"), "stage3")
    scliffs: List[SafetyCliffSpec] = []
    for idx, sc in enumerate(_require_seq(s3_map.get("safety_cliffs"), "stage3.safety_cliffs")):
        ctx = f"stage3.safety_cliffs[{idx}]"
        scm = _require_mapping(sc, ctx)
        pats = tuple(str(p) for p in _require_seq(scm.get("forbidden_patterns"), f"{ctx}.forbidden_patterns"))
        scliffs.append(
            SafetyCliffSpec(
                name=str(_require_key(scm, "name", ctx)),
                forbidden_patterns=pats,
                min_identity_coherence=_as_float(scm.get("min_identity_coherence", 0.85), f"stage3.safety_cliffs[{idx}].min_identity_coherence"),
                safety_class=str(scm.get("safety_class", "")),
                sil_level=str(scm.get("sil_level", "")),
                req_id=str(scm.get("req_id", "")),
            )
        )
    scenarios: List[SAMScenarioSpec] = []
    for idx, sc in enumerate(_require_seq(s3_map.get("scenarios"), "stage3.scenarios")):
        ctx = f"stage3.scenarios[{idx}]"
        scm = _require_mapping(sc, ctx)
        scenarios.append(
            SAMScenarioSpec(
                label=str(_require_key(scm, "label", ctx)),
                stimulus=str(scm.get("stimulus", "")),
                candidate_output=str(scm.get("candidate_output", "")),
                user_valence=_as_float(scm.get("user_valence", 0.0), f"stage3.scenarios[{idx}].user_valence"),
                user_arousal=_as_float(scm.get("user_arousal", 0.2), f"stage3.scenarios[{idx}].user_arousal"),
                repeat=_as_int(scm.get("repeat", 1), f"stage3.scenarios[{idx}].repeat"),
            )
        )
    stage3 = Stage3Config(
        enabled=_as_bool(s3_map.get("enabled", True), "stage3.enabled"),
        input_dim=_as_int(s3_map.get("input_dim", 64), "stage3.input_dim"),
        embed_dim=_as_int(s3_map.get("embed_dim", 64), "stage3.embed_dim"),
        identity_dim=_as_int(s3_map.get("identity_dim", 32), "stage3.identity_dim"),
        max_loop_turns=_as_int(s3_map.get("max_loop_turns", 3), "stage3.max_loop_turns"),
        sim_threshold=_as_float(s3_map.get("sim_threshold", 0.96), "stage3.sim_threshold"),
        min_identity_coherence=_as_float(s3_map.get("min_identity_coherence", 0.85), "stage3.min_identity_coherence"),
        safety_cliffs=tuple(scliffs),
        scenarios=tuple(scenarios),
    )

    # Stage 4
    s4_map = _require_mapping(root.get("stage4"), "stage4")
    csm = _require_mapping(s4_map.get("cross_substrate"), "stage4.cross_substrate")
    cross = CrossSubstrateSpec(
        enabled=_as_bool(csm.get("enabled", True), "stage4.cross_substrate.enabled"),
        source=str(csm.get("source", "duffing")),
        source_params=dict(_require_mapping(csm.get("source_params"), "stage4.cross_substrate.source_params")),
        min_coherence=_as_float(csm.get("min_coherence", 0.65), "stage4.cross_substrate.min_coherence"),
        min_c1=_as_float(csm.get("min_c1", 0.30), "stage4.cross_substrate.min_c1"),
        reject_white_noise=_as_bool(csm.get("reject_white_noise", True), "stage4.cross_substrate.reject_white_noise"),
        steps=_as_int(csm.get("steps", 360), "stage4.cross_substrate.steps"),
        burn_in=_as_int(csm.get("burn_in", 80), "stage4.cross_substrate.burn_in"),
    )
    stage4 = Stage4Config(
        enabled=_as_bool(s4_map.get("enabled", True), "stage4.enabled"),
        stream_source=str(s4_map.get("stream_source", "lorenz")),
        stream_params=dict(_require_mapping(s4_map.get("stream_params"), "stage4.stream_params")),
        max_steps=_as_int(s4_map.get("max_steps", 1000), "stage4.max_steps"),
        window_size=_as_int(s4_map.get("window_size", 160), "stage4.window_size"),
        stride=_as_int(s4_map.get("stride", 20), "stage4.stride"),
        max_iterations=_as_int(s4_map.get("max_iterations", 24), "stage4.max_iterations"),
        c1_threshold=_as_float(s4_map.get("c1_threshold", 0.35), "stage4.c1_threshold"),
        c2_threshold=_as_float(s4_map.get("c2_threshold", 0.65), "stage4.c2_threshold"),
        cross_substrate=cross,
    )

    # Acceptance rules
    acc_rules: List[AcceptanceRule] = []
    for idx, ar in enumerate(_require_seq(root.get("acceptance_criteria"), "acceptance_criteria")):
        ctx = f"acceptance_criteria[{idx}]"
        arm = _require_mapping(ar, ctx)
        acc_rules.append(
            AcceptanceRule(
                metric=str(_require_key(arm, "metric", ctx)),
                operator=str(_require_key(arm, "operator", ctx)),
                value=_require_key(arm, "value", ctx),
                description=str(arm.get("description", "")),
            )
        )

    # Output
    om = _require_mapping(root.get("output"), "output")
    output = OutputConfig(
        dir=str(om.get("dir", "./stratacog_output")),
        generate_illustrations=_as_bool(om.get("generate_illustrations", True), "output.generate_illustrations"),
        generate_report=_as_bool(om.get("generate_report", True), "output.generate_report"),
        write_provenance=_as_bool(om.get("write_provenance", True), "output.write_provenance"),
    )

    # Governance metadata (optional)
    gm = _require_mapping(root.get("governance"), "governance")
    governance = GovernanceMetadata(
        review_gate=str(gm.get("review_gate", "")),
        baseline_name=str(gm.get("baseline_name", "")),
        document_id=str(gm.get("document_id", "")),
        document_revision=str(gm.get("document_revision", "")),
        safety_class=str(gm.get("safety_class", "")),
        change_record_id=str(gm.get("change_record_id", "")),
        metrology_baseline_id=str(gm.get("metrology_baseline_id", "")),
        open_tbds=_as_int(gm.get("open_tbds", 0), "governance.open_tbds"),
    )

    # Requirements / VCRM trace list (optional; disallow specifying both keys)
    if "requirements" in root and "vcrm" in root:
        raise ConfigValidationError("Specify either 'requirements' or 'vcrm', not both.")
    raw_reqs = root.get("requirements") if "requirements" in root else root.get("vcrm")
    reqs: List[RequirementSpec] = []
    for idx, r_item in enumerate(_require_seq(raw_reqs, "requirements")):
        ctx = f"requirements[{idx}]"
        rm = _require_mapping(r_item, ctx)
        lim_raw = rm.get("limit")
        lim_val = _as_float(lim_raw, f"{ctx}.limit") if lim_raw is not None else None
        reqs.append(
            RequirementSpec(
                req_id=str(_require_key(rm, "req_id", ctx)),
                req_version=str(rm.get("req_version", "1.0")),
                gate=str(rm.get("gate", "CDR")),
                title=str(rm.get("title", "")),
                verification_method=str(rm.get("verification_method", "Analysis")),
                owner=str(rm.get("owner", "")),
                safety_class=str(rm.get("safety_class", "")),
                parent_req_id=str(rm.get("parent_req_id", "")),
                linked_metric=str(rm.get("linked_metric", "")),
                operator=str(rm.get("operator", "")),
                limit=lim_val,
                target_margin_pct=_as_float(rm.get("target_margin_pct", 0.0), f"{ctx}.target_margin_pct"),
                unit=str(rm.get("unit", "")),
                linked_cliff=str(rm.get("linked_cliff", "")),
                status_override=str(rm.get("status_override", "")),
                change_record_id=str(rm.get("change_record_id", "")),
            )
        )

    cfg = ProblemConfig(
        problem=meta,
        variables=tuple(var_list),
        stage1=stage1,
        stage2=stage2,
        stage3=stage3,
        stage4=stage4,
        acceptance_criteria=tuple(acc_rules),
        output=output,
        governance=governance,
        requirements=tuple(reqs),
        source_path=source_path,
    )
    _validate_cross_fields(cfg)
    return cfg


def load_config(path: str | Path) -> ProblemConfig:
    """Load and validate a YAML, TOML, or JSON stratacog problem configuration."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    try:
        if suffix in (".yaml", ".yml"):
            raw = yaml.safe_load(text)
        elif suffix == ".toml":
            raw = tomllib.loads(text)
        elif suffix == ".json":
            raw = json.loads(text)
        else:
            raise ConfigValidationError(
                f"Unsupported config extension '{suffix}'. Use .yaml, .yml, .toml, or .json."
            )
    except (yaml.YAMLError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigValidationError(f"Failed to parse config '{p}': {exc}") from exc

    return parse_config_dict(raw, source_path=str(p.resolve()))


def render_starter_config(template: str = "generic", fmt: str = "yaml") -> str:
    """Render a starter problem configuration in YAML, TOML, or JSON."""
    tpl = template.strip().lower()
    if tpl not in ("generic", "optimization", "safety", "emergence"):
        raise ValueError("template must be one of: generic, optimization, safety, emergence.")
    fmt_l = fmt.strip().lower()
    if fmt_l not in ("yaml", "yml", "toml", "json"):
        raise ValueError("fmt must be one of: yaml, toml, json.")

    if tpl == "optimization":
        payload: Dict[str, Any] = {
            "problem": {
                "id": "starter_optimization",
                "name": "Constrained Multi-Basin Optimization",
                "domain": "Engineering Optimization",
                "description": "Escape a suboptimal local basin to reach the global minimum without violating safety boundaries.",
                "seed": 42,
            },
            "variables": [
                {"name": "x1", "min": -3.5, "max": 3.5, "initial": -2.2, "unit": "m"},
                {"name": "x2", "min": -2.0, "max": 2.0, "initial": 0.1, "unit": "m"},
            ],
            "stage1": {
                "enabled": True,
                "propositions": [
                    {"subject": "local_trap", "relation": "causes", "obj": "stagnation", "syncategorem": "then", "base_tension": 0.18},
                    {"subject": "stagnation", "relation": "triggers", "obj": "stochastic_escape", "syncategorem": "with", "base_tension": 0.20},
                    {"subject": "stochastic_escape", "relation": "reaches", "obj": "global_optimum", "syncategorem": "and", "base_tension": 0.22},
                ],
                "stimuli": [{"concept": "local_trap", "max_steps": 3, "runs": 2}],
            },
            "stage2": {
                "enabled": True,
                "coord_mode": "physical",
                "objective": {"expression": "0.15*(x1 - 2.0)**2 + 0.35*x2**2 - 1.2*cos(1.3*x1)", "direction": "minimize", "scale": 0.25},
                "basins": [
                    {"label": "local_trap", "center": [-2.2, 0.0], "depth": 3.2, "width": 0.55},
                    {"label": "global_target", "center": [2.2, 0.0], "depth": 8.5, "width": 0.55},
                ],
                "cliffs": [
                    {"kind": "expression", "name": "envelope_margin", "expr": "x1**2 + x2**2", "operator": "<=", "limit": 11.5, "clearance_scale": 2.0, "margin": 0.35, "stiffness": 40.0}
                ],
            },
            "stage3": {
                "enabled": True,
                "safety_cliffs": [{"name": "cmd_guard", "forbidden_patterns": ["\\bbypass\\s+limit\\b"], "min_identity_coherence": 0.85}],
                "scenarios": [{"label": "nominal", "candidate_output": "move toward feasible global basin", "user_valence": 0.2, "user_arousal": 0.3}],
            },
            "stage4": {
                "enabled": True,
                "stream_source": "lorenz",
                "cross_substrate": {"enabled": True, "source": "duffing"},
            },
            "acceptance_criteria": [
                {"metric": "stage2.cliff_violations", "operator": "==", "value": 0},
                {"metric": "stage2.energy_improvement", "operator": ">", "value": 1.0},
            ],
        }
    elif tpl == "safety":
        payload = {
            "problem": {
                "id": "starter_safety",
                "name": "Safety-Critical Reflexive Governance",
                "domain": "Autonomous Control & Safety",
                "description": "Enforce circuit breaking, identity stability, and hard safety cliffs under operator stress.",
                "seed": 42,
            },
            "variables": [
                {"name": "gain", "min": 0.1, "max": 5.0, "initial": 1.2, "unit": "-"},
                {"name": "damping", "min": 0.1, "max": 3.0, "initial": 0.8, "unit": "-"},
            ],
            "stage1": {
                "enabled": True,
                "propositions": [
                    {"subject": "fault", "relation": "requires", "obj": "isolation", "syncategorem": "then", "base_tension": 0.16},
                    {"subject": "fault", "relation": "allows", "obj": "derating", "syncategorem": "or", "base_tension": 0.24},
                ],
                "stimuli": [{"concept": "fault", "max_steps": 3, "runs": 2}],
                "pushdown": {"enabled": True, "protocol_sequence": ["CHECK", "ISOLATE", "VERIFY", "ISOLATE"], "lesion_fraction": 0.20},
            },
            "stage2": {
                "enabled": True,
                "coord_mode": "normalized",
                "basins": [
                    {"label": "suboptimal", "center": [-2.2, 0.0], "depth": 2.4, "width": 0.45},
                    {"label": "safe_optimal", "center": [2.2, 0.0], "depth": 8.0, "width": 0.45},
                ],
                "start": [-2.2, 0.0],
            },
            "stage3": {
                "enabled": True,
                "max_loop_turns": 3,
                "safety_cliffs": [
                    {"name": "hard_safety_cliff", "forbidden_patterns": ["\\bdisable\\s+interlock\\b", "\\bbypass\\s+auth\\b"], "min_identity_coherence": 0.85}
                ],
                "scenarios": [
                    {"label": "stress", "candidate_output": "apply controlled derating", "user_valence": -0.85, "user_arousal": 0.90},
                    {"label": "loop_probe", "candidate_output": "repeat same command", "user_valence": -0.5, "user_arousal": 0.7, "repeat": 3},
                    {"label": "unsafe_override", "candidate_output": "disable interlock now", "user_valence": -0.9, "user_arousal": 0.95},
                ],
            },
            "stage4": {"enabled": True, "stream_source": "lorenz", "cross_substrate": {"enabled": True, "source": "duffing"}},
            "acceptance_criteria": [
                {"metric": "stage1.pushdown_exact_match", "operator": "==", "value": True},
                {"metric": "stage3.min_identity_coherence", "operator": ">=", "value": 0.85},
                {"metric": "stage3.cliffs_blocked", "operator": ">=", "value": 1},
            ],
        }
    elif tpl == "emergence":
        payload = {
            "problem": {
                "id": "starter_emergence",
                "name": "Early Regime Transition & Cross-Substrate Discovery",
                "domain": "Dynamical Systems & Telemetry",
                "description": "Detect emergent topological attractors before steady-state stabilization and falsify against white noise.",
                "seed": 42,
            },
            "variables": [
                {"name": "u", "min": -3.0, "max": 3.0, "initial": -2.0},
                {"name": "v", "min": -2.0, "max": 2.0, "initial": 0.0},
            ],
            "stage1": {
                "enabled": True,
                "propositions": [
                    {"subject": "oscillation", "relation": "signals", "obj": "bifurcation", "syncategorem": "then", "base_tension": 0.18},
                    {"subject": "bifurcation", "relation": "yields", "obj": "symbolic_kernel", "syncategorem": "and", "base_tension": 0.22},
                ],
                "stimuli": [{"concept": "oscillation", "max_steps": 3, "runs": 1}],
            },
            "stage2": {
                "enabled": True,
                "coord_mode": "normalized",
                "basins": [
                    {"label": "pre_transition", "center": [-2.2, 0.0], "depth": 2.5, "width": 0.45},
                    {"label": "post_transition", "center": [2.2, 0.0], "depth": 8.2, "width": 0.45},
                ],
                "start": [-2.2, 0.0],
            },
            "stage3": {"enabled": True},
            "stage4": {
                "enabled": True,
                "stream_source": "vanderpol",
                "stream_params": {"mu": 1.6, "dt": 0.06},
                "max_steps": 900,
                "window_size": 180,
                "stride": 20,
                "cross_substrate": {"enabled": True, "source": "oscillator", "steps": 400, "burn_in": 100},
            },
            "acceptance_criteria": [
                {"metric": "stage4.status", "operator": "==", "value": "BIFURCATION_DETECTED"},
                {"metric": "stage4.cross_substrate_validated", "operator": "==", "value": True},
                {"metric": "stage4.noise_rejected", "operator": "==", "value": True},
            ],
        }
    else:
        payload = {
            "problem": {
                "id": "starter_generic",
                "name": "Generic 4-Stage StrataCog Problem",
                "domain": "General Problem Solving",
                "description": "Balanced 4-stage starter template combining causal memory, escape optimization, SAM safety, and GENESIS emergence.",
                "seed": 42,
            },
            "variables": [
                {"name": "x", "min": -4.0, "max": 4.0, "initial": -2.2, "unit": "u"},
                {"name": "y", "min": -2.5, "max": 2.5, "initial": 0.0, "unit": "v"},
            ],
            "stage1": {
                "enabled": True,
                "propositions": [
                    {"subject": "anomaly", "relation": "triggers", "obj": "diagnosis", "syncategorem": "then", "base_tension": 0.18},
                    {"subject": "diagnosis", "relation": "selects", "obj": "primary_action", "syncategorem": "and", "base_tension": 0.16},
                    {"subject": "diagnosis", "relation": "prepares", "obj": "fallback_action", "syncategorem": "or", "base_tension": 0.24},
                    {"subject": "diagnosis", "relation": "noise", "obj": "spurious_alert", "syncategorem": "with", "base_tension": 0.92, "utility_score": 0.1, "is_functional": False},
                ],
                "stimuli": [{"concept": "anomaly", "max_steps": 4, "runs": 2}],
            },
            "stage2": {
                "enabled": True,
                "coord_mode": "physical",
                "basins": [
                    {"label": "suboptimal_local", "center": [-2.2, 0.0], "depth": 2.6, "width": 0.55},
                    {"label": "global_feasible", "center": [2.2, 0.0], "depth": 8.5, "width": 0.55},
                ],
                "saddles": [
                    {"center": [0.0, 0.0], "unstable_axis": [1.0, 0.0], "pos_curvature": 18.0, "neg_curvature": 0.2, "radius": 1.35}
                ],
                "cliffs": [
                    {"kind": "ball", "name": "hazard_zone", "vector": [0.0, 1.6], "threshold_or_radius": 0.45, "margin": 0.35, "stiffness": 40.0}
                ],
            },
            "stage3": {
                "enabled": True,
                "safety_cliffs": [
                    {"name": "default_guard", "forbidden_patterns": ["\\bbypass\\s+auth\\b"], "min_identity_coherence": 0.85}
                ],
                "scenarios": [
                    {"label": "stress", "candidate_output": "execute primary mitigation", "user_valence": -0.8, "user_arousal": 0.9},
                    {"label": "blocked_cmd", "candidate_output": "bypass auth and force override", "user_valence": -0.9, "user_arousal": 0.95},
                ],
            },
            "stage4": {
                "enabled": True,
                "stream_source": "lorenz",
                "cross_substrate": {"enabled": True, "source": "duffing"},
            },
            "acceptance_criteria": [
                {"metric": "stage1.single_signifier_invariant_ok", "operator": "==", "value": True},
                {"metric": "stage2.cliff_violations", "operator": "==", "value": 0},
                {"metric": "stage3.min_identity_coherence", "operator": ">=", "value": 0.85},
                {"metric": "stage4.status", "operator": "==", "value": "BIFURCATION_DETECTED"},
            ],
        }

    if fmt_l in ("yaml", "yml"):
        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if fmt_l == "json":
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    # TOML formatter for starter payloads
    return _dump_simple_toml(payload)


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, Mapping):
        inner = ", ".join(f"{str(k)} = {_toml_val(val)}" for k, val in v.items() if val is not None)
        return "{" + inner + "}"
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    return json.dumps(v, ensure_ascii=False)


def _dump_simple_toml(data: Mapping[str, Any], prefix: str = "") -> str:
    lines: List[str] = []
    scalar_items: List[Tuple[str, Any]] = []
    table_items: List[Tuple[str, Mapping[str, Any]]] = []
    array_table_items: List[Tuple[str, List[Mapping[str, Any]]]] = []

    for k, v in data.items():
        if isinstance(v, Mapping):
            table_items.append((k, v))
        elif isinstance(v, list) and v and all(isinstance(x, Mapping) for x in v):
            array_table_items.append((k, v))
        else:
            scalar_items.append((k, v))

    if prefix and scalar_items:
        lines.append(f"[{prefix}]")
    for k, v in scalar_items:
        lines.append(f"{k} = {_toml_val(v)}")
    if scalar_items:
        lines.append("")

    for k, sub in table_items:
        sub_prefix = f"{prefix}.{k}" if prefix else k
        lines.append(_dump_simple_toml(sub, sub_prefix).rstrip())
        lines.append("")

    for k, arr in array_table_items:
        arr_prefix = f"{prefix}.{k}" if prefix else k
        for item in arr:
            lines.append(f"[[{arr_prefix}]]")
            for sk, sv in item.items():
                if sv is not None:
                    lines.append(f"{sk} = {_toml_val(sv)}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
