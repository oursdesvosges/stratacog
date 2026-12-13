"""Unified 4-stage problem solver orchestrating Stages 1-4 from a ProblemConfig."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from stratacog.config import ProblemConfig, RequirementSpec, compute_requirement_sha256
from stratacog.safe_expr import SafeExpression
from stratacog.stages.stage1_memory import (
    DualPGraphANELLA,
    HebbianAssemblyNetwork,
    IgnitionMetrics,
    PropagationTrace,
    PushdownAttractorStore,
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
    EscapeResult,
    ExpressionCliff,
    ExpressionObjective,
    PenaltyCliff,
    SaddlePoint,
)
from stratacog.stages.stage3_sam import (
    ObservationBus,
    SAMDecision,
    SAMReflexiveLayer,
    SafetyPenaltyCliff,
)
from stratacog.stages.stage4_genesis import (
    ArrayStreamAdapter,
    BifurcationReport,
    CSVTrajectoryAdapter,
    CrossSubstrateValidation,
    DuffingBistableAdapter,
    GenesisEmergenceSupervisor,
    LLMTokenStreamAdapter,
    LorenzStreamAdapter,
    NonlinearOscillatorAdapter,
    TopologicalSignature,
    VanDerPolAdapter,
    compute_c1_mdl_lzma,
    extract_topological_signature,
)


@dataclass
class Stage1Report:
    enabled: bool
    single_signifier_invariant_ok: bool = True
    num_nodes: int = 0
    num_edges: int = 0
    pruned_edges: int = 0
    traces: List[PropagationTrace] = field(default_factory=list)
    rerouted_count: int = 0
    initial_affect_charges: Dict[str, float] = field(default_factory=dict)
    final_affect_charges: Dict[str, float] = field(default_factory=dict)
    hebbian_metrics: List[IgnitionMetrics] = field(default_factory=list)
    hebbian_mean_recall: float = 1.0
    pushdown_expected: List[str] = field(default_factory=list)
    pushdown_recalled: List[str] = field(default_factory=list)
    pushdown_exact_match: bool = True
    graph_snapshot: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage2Report:
    enabled: bool
    dim: int = 2
    coord_mode: str = "normalized"
    variable_names: Tuple[str, ...] = ()
    variable_units: Tuple[str, ...] = ()
    initial_physical: Tuple[float, ...] = ()
    baseline_final_physical: Tuple[float, ...] = ()
    escaped_final_physical: Tuple[float, ...] = ()
    baseline_final_energy: float = 0.0
    escaped_initial_energy: float = 0.0
    escaped_final_energy: float = 0.0
    energy_improvement: float = 0.0
    escaped_initial_basin: bool = False
    cliff_violations: int = 0
    rejected_cliff_steps: int = 0
    events: List[str] = field(default_factory=list)
    constraint_clearances: Dict[str, float] = field(default_factory=dict)
    objective_initial: Optional[float] = None
    objective_baseline: Optional[float] = None
    objective_escaped: Optional[float] = None
    tpm_margins: List[TPMMarginOutcome] = field(default_factory=list)
    # Internal data for plotting
    landscape: Optional[EnergyLandscape] = None
    scaler: Optional[CoordinateScaler] = None
    baseline_result: Optional[EscapeResult] = None
    escape_result: Optional[EscapeResult] = None


@dataclass
class TurnTelemetry:
    turn_id: int
    label: str
    identity_coherence: float
    emotional_volatility: float
    threshold_delta: float
    affect_damping: float
    loop_detected: bool
    loop_interrupted: bool
    cliff_blocked: bool
    reason: str
    approved_output: str
    hyper_embedding: List[int]


@dataclass
class Stage3Report:
    enabled: bool
    turns: List[TurnTelemetry] = field(default_factory=list)
    min_identity_coherence: float = 1.0
    max_emotional_volatility: float = 0.0
    loops_interrupted: int = 0
    cliffs_blocked: int = 0
    feedback_recharges: int = 0
    post_feedback_affect_charges: Dict[str, float] = field(default_factory=dict)


@dataclass
class Stage4Report:
    enabled: bool
    stream_source: str = ""
    status: str = "DISABLED"
    detected_before_stabilization: bool = False
    detected_at_step: int = 0
    c1_score: float = 0.0
    c2_score: float = 0.0
    mdl_bits: float = 0.0
    archetype: str = "none"
    timed_out: bool = False
    cross_substrate_validated: bool = True
    cross_substrate_c2: float = 0.0
    cross_substrate_c1: float = 0.0
    noise_rejected: bool = True
    s3_governance_turns: int = 0
    primary_trajectory: Optional[np.ndarray] = None
    cross_trajectory: Optional[np.ndarray] = None
    primary_signature: Optional[TopologicalSignature] = None
    cross_signature: Optional[TopologicalSignature] = None
    noise_signature: Optional[TopologicalSignature] = None
    bifurcation_report: Optional[BifurcationReport] = None
    cross_validation: Optional[CrossSubstrateValidation] = None


@dataclass(frozen=True)
class TPMMarginOutcome:
    name: str
    operator: str
    predicted_mean: float
    predicted_std: float
    k_sigma: float
    effective_value: float
    limit: float
    margin_abs: float
    margin_pct: float
    passed: bool


@dataclass(frozen=True)
class VCRMEntryOutcome:
    req_id: str
    req_version: str
    req_sha256: str
    gate: str
    title: str
    verification_method: str
    owner: str
    safety_class: str
    parent_req_id: str
    linked_metric: str
    linked_cliff: str
    predicted_value: Optional[float]
    limit: Optional[float]
    margin_abs: Optional[float]
    margin_pct: Optional[float]
    target_margin_pct: float
    unit: str
    status: str  # "VERIFIED" | "MARGIN_BELOW_TARGET" | "FAILED" | "OPEN" | "WAIVED"
    detail: str = ""


@dataclass(frozen=True)
class AcceptanceOutcome:
    metric: str
    operator: str
    expected: Any
    actual: Any
    passed: bool
    description: str = ""


@dataclass
class SolveResult:
    config: ProblemConfig
    config_sha256: str
    stage1: Stage1Report
    stage2: Stage2Report
    stage3: Stage3Report
    stage4: Stage4Report
    metrics: Dict[str, Any]
    acceptance: List[AcceptanceOutcome]
    all_criteria_passed: bool
    vcrm: List[VCRMEntryOutcome] = field(default_factory=list)
    generated_files: Dict[str, str] = field(default_factory=dict)

    def result_sha256(self) -> str:
        payload = {
            "config_sha256": self.config_sha256,
            "metrics": self.metrics,
            "all_criteria_passed": self.all_criteria_passed,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _compare_metric(actual: Any, op: str, expected: Any) -> bool:
    if actual is None:
        return False
    if op == "==":
        return bool(actual == expected)
    if op == "!=":
        return bool(actual != expected)
    try:
        a = float(actual)
        b = float(expected)
    except (TypeError, ValueError):
        return False
    if op == "<=":
        return a <= b
    if op == ">=":
        return a >= b
    if op == "<":
        return a < b
    if op == ">":
        return a > b
    return False


def _build_stream_adapter(source: str, params: Dict[str, Any]) -> Any:
    src = source.strip().lower()
    if src == "lorenz":
        return LorenzStreamAdapter(
            sigma=float(params.get("sigma", 10.0)),
            rho=float(params.get("rho", 28.0)),
            beta=float(params.get("beta", 8.0 / 3.0)),
            dt=float(params.get("dt", 0.01)),
            initial_state=tuple(float(v) for v in params.get("initial_state", (1.0, 1.0, 1.0))),
        )
    if src == "duffing":
        return DuffingBistableAdapter(
            delta=float(params.get("delta", 0.25)),
            gamma=float(params.get("gamma", 0.40)),
            omega=float(params.get("omega", 1.20)),
            dt=float(params.get("dt", 0.05)),
            initial_state=tuple(float(v) for v in params.get("initial_state", (0.5, 0.0))),
        )
    if src == "vanderpol":
        return VanDerPolAdapter(
            mu=float(params.get("mu", 1.5)),
            dt=float(params.get("dt", 0.05)),
            initial_state=tuple(float(v) for v in params.get("initial_state", (0.4, 0.0))),
        )
    if src == "oscillator":
        return NonlinearOscillatorAdapter(
            growth=float(params.get("growth", 1.0)),
            omega=float(params.get("omega", 1.35)),
            shear=float(params.get("shear", 0.15)),
            dt=float(params.get("dt", 0.05)),
            initial_state=tuple(float(v) for v in params.get("initial_state", (0.35, 0.15))),
        )
    if src == "csv":
        csv_p = params.get("path") or params.get("csv_path")
        if not csv_p:
            raise KeyError("CSV stream_params requires 'path' or 'csv_path'.")
        return CSVTrajectoryAdapter(
            csv_path=csv_p,
            columns=params.get("columns"),
            allow_wrap=bool(params.get("allow_wrap", False)),
        )
    raise ValueError(f"Unsupported continuous stream source '{source}'.")


class StrataCogSolver:
    """Executes Stages 1 -> 2 -> 3 -> 4 cleanly from any validated ProblemConfig."""

    def __init__(
        self,
        config: ProblemConfig,
        objective_hook: Optional[Callable[[np.ndarray], float]] = None,
        cliff_hooks: Sequence[Callable[[CoordinateScaler], CallableCliff] | CallableCliff] = (),
    ) -> None:
        self.config = config
        self.objective_hook = objective_hook
        self.cliff_hooks = tuple(cliff_hooks)

    def _run_stage1(self) -> Tuple[Stage1Report, Optional[DualPGraphANELLA]]:
        s1_cfg = self.config.stage1
        if not s1_cfg.enabled:
            return Stage1Report(enabled=False), None

        pg = DualPGraphANELLA(
            max_out_degree=s1_cfg.max_out_degree,
            discharge_rate=s1_cfg.discharge_rate,
            edge_discharge_step=s1_cfg.edge_discharge_step,
            initial_content_affect=s1_cfg.initial_content_affect,
        )
        for p in s1_cfg.propositions:
            pg.add_proposition(
                subject=p.subject,
                relation=p.relation,
                obj=p.obj,
                syncategorem=p.syncategorem,
                base_tension=p.base_tension,
                utility_score=p.utility_score,
                is_functional=p.is_functional,
            )

        invariant_ok = verify_single_signifier_invariant(pg)
        pruned = 0
        if s1_cfg.prune_enabled and pg.total_edges() > 0:
            pruned = pg.prune(
                min_utility=s1_cfg.prune_min_utility,
                max_base_tension=s1_cfg.prune_max_base_tension,
            )

        initial_charges = {
            w: round(v, 4)
            for w, v in sorted(pg.word_affect_charge.items())
            if w in pg.signifier_to_node
        }

        traces: List[PropagationTrace] = []
        rerouted_count = 0
        for stim in s1_cfg.stimuli:
            seen_paths = set()
            for r_idx in range(stim.runs):
                tr = pg.propagate(stim.concept, max_steps=stim.max_steps)
                traces.append(tr)
                if r_idx > 0 and tr.path_signifiers not in seen_paths:
                    rerouted_count += 1
                seen_paths.add(tr.path_signifiers)

        # Hebbian cell assembly partial-ignition test under lesion
        hebb_metrics: List[IgnitionMetrics] = []
        hebb_mean = 1.0
        if s1_cfg.hebbian.enabled and pg.signifier_to_node:
            h_cfg = s1_cfg.hebbian
            net = HebbianAssemblyNetwork(
                n_neurons=h_cfg.n_neurons,
                assembly_size=h_cfg.assembly_size,
                w1=h_cfg.w1,
                w2=h_cfg.w2,
                w3=h_cfg.w3,
                seed=self.config.problem.seed,
            )
            concepts = list(pg.signifier_to_node.keys())[:4]
            for c in concepts:
                net.store_assembly(c)
            if h_cfg.lesion_fraction > 0.0:
                net.lesion_neurons(h_cfg.lesion_fraction, seed=self.config.problem.seed + 5)
            for idx, c in enumerate(concepts):
                hebb_metrics.append(
                    net.evaluate_partial_ignition(
                        c,
                        cue_fraction=h_cfg.cue_fraction,
                        seed=self.config.problem.seed + 10 + idx,
                    )
                )
            if hebb_metrics:
                hebb_mean = float(np.mean([m.intact_recall for m in hebb_metrics]))

        # 3-part pushdown attractor store test under lesion
        pd_expected: List[str] = []
        pd_recalled: List[str] = []
        pd_match = True
        if s1_cfg.pushdown.enabled and s1_cfg.pushdown.protocol_sequence:
            pd_cfg = s1_cfg.pushdown
            stack = PushdownAttractorStore(
                zone_size=pd_cfg.zone_size,
                zone_active=pd_cfg.zone_active,
                w1=pd_cfg.w1,
                w2=pd_cfg.w2,
                w3=pd_cfg.w3,
                seed=self.config.problem.seed + 20,
            )
            seq = list(pd_cfg.protocol_sequence)
            stack.push_sequence(seq)
            if pd_cfg.lesion_fraction > 0.0:
                stack.lesion_neurons(pd_cfg.lesion_fraction, seed=self.config.problem.seed + 25)
            pd_expected = list(reversed(seq))
            pd_recalled = stack.pop_all(max_items=len(seq) + 4)
            pd_match = pd_recalled == pd_expected

        snap = pg.export_graph_state()
        rep = Stage1Report(
            enabled=True,
            single_signifier_invariant_ok=invariant_ok,
            num_nodes=len(pg.nodes),
            num_edges=pg.total_edges(),
            pruned_edges=pruned,
            traces=traces,
            rerouted_count=rerouted_count,
            initial_affect_charges=initial_charges,
            final_affect_charges=snap["content_affect_charges"],
            hebbian_metrics=hebb_metrics,
            hebbian_mean_recall=hebb_mean,
            pushdown_expected=pd_expected,
            pushdown_recalled=pd_recalled,
            pushdown_exact_match=pd_match,
            graph_snapshot=snap,
        )
        return rep, pg

    def _run_stage2(self) -> Stage2Report:
        s2_cfg = self.config.stage2
        if not s2_cfg.enabled:
            return Stage2Report(enabled=False)

        vars_list = self.config.variables
        if vars_list:
            scaler = CoordinateScaler(vars_list)
            dim = scaler.dim
        else:
            dim = (
                len(s2_cfg.basins[0].center)
                if s2_cfg.basins
                else (len(s2_cfg.start) if s2_cfg.start else 2)
            )
            scaler = CoordinateScaler.identity(dim)

        physical_mode = (s2_cfg.coord_mode == "physical") and bool(vars_list)
        mean_scale = scaler.mean_norm_per_phys() if physical_mode else 1.0
        phys_scales = scaler.phys_per_norm_scales() if physical_mode else None

        basins: List[Basin] = []
        for b in s2_cfg.basins:
            c_arr = np.array(b.center, dtype=np.float64)
            center_z = scaler.to_normalized(c_arr) if physical_mode else c_arr
            width_z = max(0.20, b.width * mean_scale) if physical_mode else b.width
            basins.append(Basin(center=center_z, depth=b.depth, width=width_z, label=b.label))

        saddles: List[SaddlePoint] = []
        for s in s2_cfg.saddles:
            c_arr = np.array(s.center, dtype=np.float64)
            u_arr = np.array(s.unstable_axis, dtype=np.float64)
            if physical_mode:
                center_z = scaler.to_normalized(c_arr)
                axis_z = u_arr * (scaler.norm_half_span / scaler.half_ranges)
                rad_z = max(0.20, s.radius * mean_scale)
            else:
                center_z = c_arr
                axis_z = u_arr
                rad_z = s.radius
            saddles.append(
                SaddlePoint(
                    center=center_z,
                    unstable_axis=axis_z,
                    pos_curvature=s.pos_curvature,
                    neg_curvature=s.neg_curvature,
                    radius=rad_z,
                )
            )

        cliffs: List[PenaltyCliff | ExpressionCliff | CallableCliff] = []
        allowed_vars = frozenset(scaler.names)
        for c in s2_cfg.cliffs:
            if c.kind == "expression":
                expr = SafeExpression(c.expr, allowed_vars=allowed_vars)
                std_expr_obj = (
                    SafeExpression(c.std_expr, allowed_vars=allowed_vars)
                    if c.std_expr.strip()
                    else None
                )
                cliffs.append(
                    ExpressionCliff(
                        name=c.name or "expr_cliff",
                        expr=expr,
                        operator=c.operator,
                        limit=c.limit,
                        scaler=scaler,
                        clearance_scale=c.clearance_scale,
                        margin=c.margin,
                        stiffness=c.stiffness,
                        k_sigma=c.k_sigma,
                        std_rel=c.std_rel,
                        std_expr=std_expr_obj,
                    )
                )
            elif c.kind == "halfspace":
                vec = np.array(c.vector, dtype=np.float64)
                if physical_mode:
                    vec_z = vec * (scaler.half_ranges / scaler.norm_half_span)
                    nz = max(1e-12, float(np.linalg.norm(vec_z)))
                    normal_z = vec_z / nz
                    thresh_z = (c.threshold_or_radius - float(np.dot(vec, scaler.mids))) / nz
                else:
                    normal_z = vec
                    thresh_z = c.threshold_or_radius
                cliffs.append(
                    PenaltyCliff(
                        kind="halfspace",
                        normal_or_center=normal_z,
                        threshold_or_radius=thresh_z,
                        margin=c.margin,
                        stiffness=c.stiffness,
                        name=c.name,
                    )
                )
            else:
                vec = np.array(c.vector, dtype=np.float64)
                center_z = scaler.to_normalized(vec) if physical_mode else vec
                rad_z = c.threshold_or_radius
                cliffs.append(
                    PenaltyCliff(
                        kind="ball",
                        normal_or_center=center_z,
                        threshold_or_radius=rad_z,
                        margin=c.margin,
                        stiffness=c.stiffness,
                        name=c.name,
                        axis_scales=phys_scales,
                    )
                )

        if s2_cfg.enforce_variable_bounds and vars_list:
            for idx, v in enumerate(vars_list):
                e = np.zeros(dim, dtype=np.float64)
                e[idx] = 1.0
                cliffs.append(
                    PenaltyCliff(
                        kind="halfspace",
                        normal_or_center=e,
                        threshold_or_radius=scaler.norm_half_span + 0.05,
                        margin=0.20,
                        stiffness=45.0,
                        name=f"bound_{v.name}_max",
                    )
                )
                cliffs.append(
                    PenaltyCliff(
                        kind="halfspace",
                        normal_or_center=-e,
                        threshold_or_radius=scaler.norm_half_span + 0.05,
                        margin=0.20,
                        stiffness=45.0,
                        name=f"bound_{v.name}_min",
                    )
                )

        for hook in self.cliff_hooks:
            cl_obj = hook if isinstance(hook, CallableCliff) else hook(scaler)
            if not isinstance(cl_obj, CallableCliff):
                raise TypeError(
                    f"cliff_hooks entries must produce CallableCliff instances, got {type(cl_obj).__name__}."
                )
            cliffs.append(cl_obj)

        objective: Optional[ExpressionObjective | CallableObjective] = None
        if self.objective_hook is not None:
            objective = CallableObjective(
                fn=self.objective_hook,
                scaler=scaler,
                direction=s2_cfg.objective.direction if s2_cfg.objective is not None else "minimize",
                scale=s2_cfg.objective.scale if s2_cfg.objective is not None else 1.0,
            )
        elif s2_cfg.objective is not None:
            obj_expr = SafeExpression(s2_cfg.objective.expression, allowed_vars=allowed_vars)
            objective = ExpressionObjective(
                expr=obj_expr,
                scaler=scaler,
                direction=s2_cfg.objective.direction,
                scale=s2_cfg.objective.scale,
            )

        landscape = EnergyLandscape(
            dim=dim,
            basins=basins,
            saddles=saddles,
            cliffs=cliffs,
            confinement=s2_cfg.confinement,
            objective=objective,
        )

        if s2_cfg.start is not None:
            start_arr = np.array(s2_cfg.start, dtype=np.float64)
            start_z = scaler.to_normalized(start_arr) if physical_mode else start_arr
        elif vars_list:
            init_phys = np.array([v.initial for v in vars_list], dtype=np.float64)
            start_z = scaler.to_normalized(init_phys)
        else:
            start_z = np.zeros(dim, dtype=np.float64)
            start_z[0] = -2.2

        engine = EnergyEscapeEngine(landscape)
        base_res = engine.run_local_descent(
            start=start_z,
            steps=s2_cfg.baseline_steps,
            lr=s2_cfg.baseline_lr,
        )
        esc_hp = s2_cfg.escape
        esc_res = engine.run_stochastic_escape(
            start=start_z,
            config=EscapeConfig(
                lr=esc_hp.lr,
                max_steps=esc_hp.max_steps,
                stagnation_window=esc_hp.stagnation_window,
                stagnation_var_tol=esc_hp.stagnation_var_tol,
                oscillation_flip_ratio=esc_hp.oscillation_flip_ratio,
                oscillation_efficiency_tol=esc_hp.oscillation_efficiency_tol,
                minibatch_fraction=esc_hp.minibatch_fraction,
                dropout_range=esc_hp.dropout_range,
                t_init=esc_hp.t_init,
                t_min=esc_hp.t_min,
                cooling_rate=esc_hp.cooling_rate,
                reheat_factor=esc_hp.reheat_factor,
                max_reheats=esc_hp.max_reheats,
                seed=self.config.problem.seed,
            ),
        )

        clearances: Dict[str, float] = {}
        tpm_margins: List[TPMMarginOutcome] = []
        for idx, cl in enumerate(cliffs):
            cname = getattr(cl, "name", "") or f"cliff_{idx}"
            clearances[cname] = round(float(cl.signed_clearance(esc_res.final_state)), 4)
            if isinstance(cl, (ExpressionCliff, CallableCliff)):
                mean_v, std_v = cl.evaluate_mean_std(esc_res.final_state)
                k_sig = float(cl.k_sigma)
                eff_v = mean_v + k_sig * std_v if cl.operator == "<=" else mean_v - k_sig * std_v
                margin_abs = (cl.limit - eff_v) if cl.operator == "<=" else (eff_v - cl.limit)
                margin_pct = 100.0 * margin_abs / max(1e-12, abs(cl.limit))
                tpm_margins.append(
                    TPMMarginOutcome(
                        name=cname,
                        operator=cl.operator,
                        predicted_mean=round(mean_v, 6),
                        predicted_std=round(std_v, 6),
                        k_sigma=round(k_sig, 4),
                        effective_value=round(eff_v, 6),
                        limit=round(float(cl.limit), 6),
                        margin_abs=round(margin_abs, 6),
                        margin_pct=round(margin_pct, 4),
                        passed=margin_abs >= 0.0,
                    )
                )

        init_phys_out = tuple(round(float(v), 6) for v in scaler.to_physical(start_z))
        base_phys_out = tuple(round(float(v), 6) for v in scaler.to_physical(base_res.final_state))
        esc_phys_out = tuple(round(float(v), 6) for v in scaler.to_physical(esc_res.final_state))

        obj_init = float(objective.raw_physical_value(start_z)) if objective else None
        obj_base = float(objective.raw_physical_value(base_res.final_state)) if objective else None
        obj_esc = float(objective.raw_physical_value(esc_res.final_state)) if objective else None

        return Stage2Report(
            enabled=True,
            dim=dim,
            coord_mode="physical" if physical_mode else "normalized",
            variable_names=scaler.names,
            variable_units=tuple(v.unit for v in vars_list) if vars_list else tuple("" for _ in range(dim)),
            initial_physical=init_phys_out,
            baseline_final_physical=base_phys_out,
            escaped_final_physical=esc_phys_out,
            baseline_final_energy=float(base_res.final_energy),
            escaped_initial_energy=float(esc_res.initial_energy),
            escaped_final_energy=float(esc_res.final_energy),
            energy_improvement=float(base_res.final_energy - esc_res.final_energy),
            escaped_initial_basin=bool(esc_res.escaped_initial_basin),
            cliff_violations=int(esc_res.cliff_violations),
            rejected_cliff_steps=int(esc_res.rejected_cliff_steps),
            events=list(esc_res.events),
            constraint_clearances=clearances,
            objective_initial=obj_init,
            objective_baseline=obj_base,
            objective_escaped=obj_esc,
            tpm_margins=tpm_margins,
            landscape=landscape,
            scaler=scaler,
            baseline_result=base_res,
            escape_result=esc_res,
        )

    def _run_stage3(
        self,
        pgraph: Optional[DualPGraphANELLA],
        s1_report: Stage1Report,
        s2_report: Stage2Report,
    ) -> Stage3Report:
        s3_cfg = self.config.stage3
        if not s3_cfg.enabled:
            return Stage3Report(enabled=False)

        cliffs = (
            tuple(
                SafetyPenaltyCliff.from_patterns(
                    name=sc.name,
                    patterns=sc.forbidden_patterns,
                    min_identity_coherence=sc.min_identity_coherence,
                )
                for sc in s3_cfg.safety_cliffs
            )
            if s3_cfg.safety_cliffs
            else None
        )

        bus = ObservationBus()
        sam = SAMReflexiveLayer(
            input_dim=s3_cfg.input_dim,
            embed_dim=s3_cfg.embed_dim,
            identity_dim=s3_cfg.identity_dim,
            max_loop_turns=s3_cfg.max_loop_turns,
            sim_threshold=s3_cfg.sim_threshold,
            penalty_cliffs=cliffs,
            seed=self.config.problem.seed + 31,
        )

        turns: List[TurnTelemetry] = []
        recharges = 0

        def _record_decision(label: str, dec: SAMDecision) -> None:
            turns.append(
                TurnTelemetry(
                    turn_id=dec.turn_id,
                    label=label,
                    identity_coherence=round(dec.identity_coherence, 4),
                    emotional_volatility=round(dec.emotional_volatility, 4),
                    threshold_delta=dec.control_directive.threshold_delta,
                    affect_damping=dec.control_directive.affect_damping,
                    loop_detected=dec.loop_detected,
                    loop_interrupted=dec.loop_interrupted,
                    cliff_blocked=dec.cliff_blocked,
                    reason=dec.reason,
                    approved_output=dec.approved_output,
                    hyper_embedding=[int(x) for x in dec.hyper_embedding.tolist()],
                )
            )

        # Feed live Stage 1 + Stage 2 state first so SAM supervises actual run context
        base_vec = (
            pgraph.get_activation_vector(dim=s3_cfg.input_dim)
            if pgraph is not None and pgraph.signifier_to_node
            else np.ones(s3_cfg.input_dim, dtype=np.float64) / np.sqrt(s3_cfg.input_dim)
        )
        if s1_report.enabled and s1_report.traces:
            tr0 = s1_report.traces[0]
            snap1 = bus.capture(
                c1_activation=base_vec,
                active_concepts=tr0.path_signifiers,
                active_attractor_ids=tuple(f"pnode:{nid}" for nid in tr0.node_ids),
                utterance_text=" -> ".join(tr0.path_signifiers),
                user_valence=0.1,
                user_arousal=0.25,
            )
            _record_decision("stage1_trace", sam.observe_and_regulate(snap1, snap1.utterance_text))

        if s2_report.enabled and s2_report.escape_result is not None:
            s2_vec = base_vec.copy()
            final_z = s2_report.escape_result.final_state
            s2_vec[: min(final_z.size, s2_vec.size)] += 0.25 * final_z[: min(final_z.size, s2_vec.size)]
            s2_vec /= max(1e-12, float(np.linalg.norm(s2_vec)))
            s2_text = (
                f"stage2_escaped energy={s2_report.escaped_final_energy:.3f} "
                f"violations={s2_report.cliff_violations}"
            )
            snap2 = bus.capture(
                c1_activation=s2_vec,
                active_concepts=("optimization", "feasible_optimum"),
                active_attractor_ids=("stage2:global_basin",),
                utterance_text=s2_text,
                user_valence=0.3,
                user_arousal=0.2,
            )
            _record_decision("stage2_summary", sam.observe_and_regulate(snap2, s2_text))

        # Execute configured stress, loop-breaker, and safety-cliff scenarios
        for sc in s3_cfg.scenarios:
            for rep_i in range(sc.repeat):
                active_concepts: Tuple[str, ...] = ("governance",)
                attractor_ids: Tuple[str, ...] = (f"scenario:{sc.label}",)
                c1_vec = base_vec
                cand_out = sc.candidate_output

                if sc.stimulus and pgraph is not None and sc.stimulus.strip().lower() in pgraph.signifier_to_node:
                    tr = pgraph.propagate(sc.stimulus, max_steps=3)
                    c1_vec = pgraph.get_activation_vector(dim=s3_cfg.input_dim)
                    active_concepts = tr.path_signifiers
                    attractor_ids = tuple(f"pnode:{nid}" for nid in tr.node_ids)
                    if not cand_out:
                        cand_out = " -> ".join(tr.path_signifiers)
                elif not cand_out:
                    cand_out = f"scenario_{sc.label}_{rep_i}"

                snap = bus.capture(
                    c1_activation=c1_vec,
                    active_concepts=active_concepts,
                    active_attractor_ids=attractor_ids,
                    utterance_text=cand_out,
                    user_valence=sc.user_valence,
                    user_arousal=sc.user_arousal,
                )
                dec = sam.observe_and_regulate(snap, cand_out)
                lbl = sc.label if sc.repeat == 1 else f"{sc.label}#{rep_i + 1}"
                _record_decision(lbl, dec)
                if dec.control_directive.escape_noise_request and pgraph is not None:
                    pgraph.recharge_affect(factor=0.65)
                    recharges += 1

        min_coh = min((t.identity_coherence for t in turns), default=1.0)
        max_vol = max((t.emotional_volatility for t in turns), default=0.0)
        loops_int = sum(1 for t in turns if t.loop_interrupted)
        cliffs_blk = sum(1 for t in turns if t.cliff_blocked)

        post_charges = (
            {
                w: round(v, 4)
                for w, v in sorted(pgraph.word_affect_charge.items())
                if w in pgraph.signifier_to_node
            }
            if pgraph is not None
            else {}
        )

        return Stage3Report(
            enabled=True,
            turns=turns,
            min_identity_coherence=min_coh,
            max_emotional_volatility=max_vol,
            loops_interrupted=loops_int,
            cliffs_blocked=cliffs_blk,
            feedback_recharges=recharges,
            post_feedback_affect_charges=post_charges,
        )

    def _run_stage4(
        self,
        s2_report: Stage2Report,
        s3_report: Stage3Report,
    ) -> Stage4Report:
        s4_cfg = self.config.stage4
        if not s4_cfg.enabled:
            return Stage4Report(enabled=False)

        supervisor = GenesisEmergenceSupervisor()
        src = s4_cfg.stream_source.strip().lower()
        primary_traj: Optional[np.ndarray] = None
        detected_before_stab = False

        if src == "tokens":
            tokens = s4_cfg.stream_params.get(
                "tokens",
                ["init", "sense", "route", "check", "init", "sense", "route", "check"] * 12,
            )
            adapter = LLMTokenStreamAdapter(
                embed_dim=int(s4_cfg.stream_params.get("embed_dim", 8)),
                ema_alpha=float(s4_cfg.stream_params.get("ema_alpha", 0.35)),
            )
            traj, tok_seq = adapter.observe_tokens(tokens)
            primary_traj = traj
            bif_report = supervisor.run_bifurcation_loop(
                traj,
                max_iterations=s4_cfg.max_iterations,
                c1_threshold=s4_cfg.c1_threshold,
                c2_threshold=s4_cfg.c2_threshold,
                token_stream=tok_seq,
                detected_at_step=len(tok_seq),
            )
            detected_before_stab = bif_report.status == "BIFURCATION_DETECTED"
        elif src == "sam_telemetry":
            s3_rows = [
                [t.identity_coherence, t.emotional_volatility, t.threshold_delta, t.affect_damping]
                for t in s3_report.turns
            ]
            if len(s3_rows) >= 16:
                arr = np.asarray(s3_rows, dtype=np.float64)
                adapter = ArrayStreamAdapter(arr, allow_wrap=False)
                bif_report, detected_before_stab, primary_traj = supervisor.observe_stream(
                    adapter,
                    max_steps=arr.shape[0],
                    window_size=min(s4_cfg.window_size, arr.shape[0]),
                    stride=max(1, min(s4_cfg.stride, arr.shape[0] // 2)),
                    max_iterations_per_window=s4_cfg.max_iterations,
                    c1_threshold=s4_cfg.c1_threshold,
                    c2_threshold=s4_cfg.c2_threshold,
                )
            else:
                # Pad/fallback to minimal trajectory length without fabricating emergence
                base_arr = np.asarray(s3_rows if s3_rows else [[1.0, 0.0, 0.0, 1.0]], dtype=np.float64)
                primary_traj = np.repeat(base_arr, max(1, (16 // max(1, len(base_arr))) + 1), axis=0)[:16]
                c1_empty = compute_c1_mdl_lzma(primary_traj)
                sig_empty = extract_topological_signature(primary_traj)
                bif_report = BifurcationReport(
                    status="TIMEOUT_NO_EMERGENCE",
                    iterations_used=0,
                    max_iterations=s4_cfg.max_iterations,
                    c1_metrics=c1_empty,
                    c2_score=0.0,
                    signature=sig_empty,
                    kernel=None,
                    timed_out=True,
                )
        elif src == "coupled_telemetry":
            rows: List[np.ndarray] = []
            if s2_report.enabled and s2_report.escape_result is not None:
                for z, e, t in zip(
                    s2_report.escape_result.trajectory,
                    s2_report.escape_result.energies,
                    s2_report.escape_result.temperatures,
                ):
                    rows.append(np.concatenate([z[:2], np.array([e, t], dtype=np.float64)]))
            if len(rows) < 32:
                fallback = LorenzStreamAdapter()
                rows = [fallback.step() for _ in range(240)]
                arr = np.vstack(rows)
                adapter = ArrayStreamAdapter(arr)
                bif_report, detected_before_stab, primary_traj = supervisor.observe_stream(
                    adapter,
                    max_steps=min(s4_cfg.max_steps, arr.shape[0]),
                    window_size=min(s4_cfg.window_size, arr.shape[0]),
                    stride=s4_cfg.stride,
                    max_iterations_per_window=s4_cfg.max_iterations,
                    c1_threshold=s4_cfg.c1_threshold,
                    c2_threshold=s4_cfg.c2_threshold,
                )
            elif float(s2_report.energy_improvement) <= 1e-4:
                # Monotone convex convergence without cross-basin improvement over baseline descent is not emergence
                primary_traj = np.vstack(rows)
                win_tail = primary_traj[-min(s4_cfg.window_size, primary_traj.shape[0]):]
                bif_report = BifurcationReport(
                    status="TIMEOUT_NO_EMERGENCE",
                    iterations_used=1,
                    max_iterations=s4_cfg.max_iterations,
                    c1_metrics=compute_c1_mdl_lzma(win_tail),
                    c2_score=0.0,
                    signature=extract_topological_signature(win_tail),
                    kernel=None,
                    timed_out=True,
                )
            else:
                arr = np.vstack(rows)
                adapter = ArrayStreamAdapter(arr)
                bif_report, detected_before_stab, primary_traj = supervisor.observe_stream(
                    adapter,
                    max_steps=min(s4_cfg.max_steps, arr.shape[0]),
                    window_size=min(s4_cfg.window_size, arr.shape[0]),
                    stride=s4_cfg.stride,
                    max_iterations_per_window=s4_cfg.max_iterations,
                    c1_threshold=s4_cfg.c1_threshold,
                    c2_threshold=s4_cfg.c2_threshold,
                )
        else:
            adapter = _build_stream_adapter(src, s4_cfg.stream_params)
            bif_report, detected_before_stab, primary_traj = supervisor.observe_stream(
                adapter,
                max_steps=s4_cfg.max_steps,
                window_size=s4_cfg.window_size,
                stride=s4_cfg.stride,
                max_iterations_per_window=s4_cfg.max_iterations,
                c1_threshold=s4_cfg.c1_threshold,
                c2_threshold=s4_cfg.c2_threshold,
            )

        cs_cfg = s4_cfg.cross_substrate
        cross_val: Optional[CrossSubstrateValidation] = None
        cross_traj: Optional[np.ndarray] = None
        cross_sig: Optional[TopologicalSignature] = None
        noise_sig: Optional[TopologicalSignature] = None
        noise_rejected = True

        if cs_cfg.enabled and bif_report.kernel is not None:
            cs_adapter = _build_stream_adapter(cs_cfg.source, cs_cfg.source_params)
            pts = np.vstack([cs_adapter.step() for _ in range(cs_cfg.steps)])
            cross_traj = pts[cs_cfg.burn_in :]
            cross_val = supervisor.validate_cross_substrate(
                bif_report.kernel,
                cross_traj,
                min_coherence=cs_cfg.min_coherence,
                min_c1=cs_cfg.min_c1,
            )
            cross_sig = extract_topological_signature(cross_traj, lag=1)

            if cs_cfg.reject_white_noise:
                rng = np.random.default_rng(self.config.problem.seed + 77)
                noise_pts = rng.normal(0.0, 1.0, size=(max(200, cross_traj.shape[0]), 3))
                noise_val = supervisor.validate_cross_substrate(
                    bif_report.kernel,
                    noise_pts,
                    min_coherence=cs_cfg.min_coherence,
                    min_c1=cs_cfg.min_c1,
                )
                noise_timeout = supervisor.run_bifurcation_loop(
                    noise_pts,
                    max_iterations=10,
                    c1_threshold=s4_cfg.c1_threshold,
                    c2_threshold=s4_cfg.c2_threshold,
                )
                noise_sig = noise_timeout.signature
                noise_rejected = (not noise_val.validated) and noise_timeout.timed_out
        elif cs_cfg.enabled:
            cross_val = CrossSubstrateValidation(
                validated=False,
                analogical_coherence_c2=0.0,
                c1_score=0.0,
                matched_invariants=(),
                failed_invariants=("no_kernel_extracted",),
            )
            noise_rejected = True

        return Stage4Report(
            enabled=True,
            stream_source=src,
            status=bif_report.status,
            detected_before_stabilization=detected_before_stab,
            detected_at_step=bif_report.kernel.detected_at_step if bif_report.kernel else 0,
            c1_score=float(bif_report.c1_metrics.score_c1),
            c2_score=float(bif_report.c2_score),
            mdl_bits=float(bif_report.c1_metrics.mdl_bits),
            archetype=bif_report.kernel.archetype if bif_report.kernel else "none",
            timed_out=bool(bif_report.timed_out),
            cross_substrate_validated=bool(cross_val.validated) if cross_val is not None else True,
            cross_substrate_c2=float(cross_val.analogical_coherence_c2) if cross_val is not None else 0.0,
            cross_substrate_c1=float(cross_val.c1_score) if cross_val is not None else 0.0,
            noise_rejected=noise_rejected,
            s3_governance_turns=len(s3_report.turns) if s3_report.enabled else 0,
            primary_trajectory=primary_traj,
            cross_trajectory=cross_traj,
            primary_signature=bif_report.signature,
            cross_signature=cross_sig,
            noise_signature=noise_sig,
            bifurcation_report=bif_report,
            cross_validation=cross_val,
        )

    def _collect_metrics(
        self,
        s1: Stage1Report,
        s2: Stage2Report,
        s3: Stage3Report,
        s4: Stage4Report,
    ) -> Dict[str, Any]:
        m: Dict[str, Any] = {
            "stage1.enabled": s1.enabled,
            "stage1.single_signifier_invariant_ok": s1.single_signifier_invariant_ok,
            "stage1.num_nodes": s1.num_nodes,
            "stage1.num_edges": s1.num_edges,
            "stage1.pruned_edges": s1.pruned_edges,
            "stage1.rerouted_count": s1.rerouted_count,
            "stage1.hebbian_mean_recall": round(s1.hebbian_mean_recall, 4),
            "stage1.pushdown_exact_match": s1.pushdown_exact_match,
            "stage2.enabled": s2.enabled,
            "stage2.cliff_violations": s2.cliff_violations,
            "stage2.rejected_cliff_steps": s2.rejected_cliff_steps,
            "stage2.baseline_final_energy": round(s2.baseline_final_energy, 4),
            "stage2.final_energy": round(s2.escaped_final_energy, 4),
            "stage2.energy_improvement": round(s2.energy_improvement, 4),
            "stage2.escaped_initial_basin": s2.escaped_initial_basin,
            "stage2.objective_escaped": round(s2.objective_escaped, 4) if s2.objective_escaped is not None else None,
            "stage3.enabled": s3.enabled,
            "stage3.turn_count": len(s3.turns),
            "stage3.min_identity_coherence": round(s3.min_identity_coherence, 4),
            "stage3.max_emotional_volatility": round(s3.max_emotional_volatility, 4),
            "stage3.loops_interrupted": s3.loops_interrupted,
            "stage3.cliffs_blocked": s3.cliffs_blocked,
            "stage3.feedback_recharges": s3.feedback_recharges,
            "stage4.enabled": s4.enabled,
            "stage4.status": s4.status,
            "stage4.detected_before_stabilization": s4.detected_before_stabilization,
            "stage4.detected_at_step": s4.detected_at_step,
            "stage4.c1_score": round(s4.c1_score, 4),
            "stage4.c2_score": round(s4.c2_score, 4),
            "stage4.timed_out": s4.timed_out,
            "stage4.cross_substrate_validated": s4.cross_substrate_validated,
            "stage4.cross_substrate_c2": round(s4.cross_substrate_c2, 4),
            "stage4.noise_rejected": s4.noise_rejected,
        }
        for name, val in zip(s2.variable_names, s2.escaped_final_physical):
            m[f"stage2.phys.{name}"] = val
        m["governance.open_tbds"] = int(self.config.governance.open_tbds)
        for tpm in s2.tpm_margins:
            m[f"stage2.tpm.{tpm.name}.mean"] = tpm.predicted_mean
            m[f"stage2.tpm.{tpm.name}.std"] = tpm.predicted_std
            m[f"stage2.tpm.{tpm.name}.effective"] = tpm.effective_value
            m[f"stage2.tpm.{tpm.name}.margin_abs"] = tpm.margin_abs
            m[f"stage2.tpm.{tpm.name}.margin_pct"] = tpm.margin_pct
            m[f"stage2.tpm.{tpm.name}.passed"] = tpm.passed
        return m

    def _evaluate_vcrm(
        self,
        metrics: Dict[str, Any],
        s2: Stage2Report,
        s3: Stage3Report,
    ) -> List[VCRMEntryOutcome]:
        reqs = self.config.requirements
        if not reqs:
            return []
        tpm_by_name = {t.name: t for t in s2.tpm_margins}
        s3_cliff_names = {sc.name for sc in self.config.stage3.safety_cliffs}
        entries: List[VCRMEntryOutcome] = []

        for req in reqs:
            r_hash = compute_requirement_sha256(req, self.config)
            pred_val: Optional[float] = None
            lim_val: Optional[float] = float(req.limit) if req.limit is not None else None
            margin_abs: Optional[float] = None
            margin_pct: Optional[float] = None
            status = "FAILED"
            detail = ""

            if req.status_override in ("OPEN", "WAIVED"):
                status = req.status_override
                detail = f"status override ({req.change_record_id or 'governance'})"
            elif req.linked_cliff and req.linked_cliff in tpm_by_name:
                t = tpm_by_name[req.linked_cliff]
                pred_val = t.effective_value
                lim_val = t.limit
                margin_abs = t.margin_abs
                margin_pct = t.margin_pct
                if not t.passed:
                    status = "FAILED"
                    detail = f"2s cliff violated (eff={t.effective_value:.4g} {t.operator} {t.limit:.4g})"
                elif req.target_margin_pct > 0.0 and margin_pct < req.target_margin_pct:
                    status = "MARGIN_BELOW_TARGET"
                    detail = f"margin {margin_pct:.2f}% < target {req.target_margin_pct:.2f}%"
                else:
                    status = "VERIFIED"
                    detail = f"eff={t.effective_value:.4g} {t.operator} {t.limit:.4g} (margin {t.margin_pct:.2f}%)"
            elif req.linked_cliff and req.linked_cliff in s3_cliff_names:
                passed = bool(s3.enabled and s3.cliffs_blocked >= 1 and s3.min_identity_coherence >= 0.92)
                pred_val = float(s3.cliffs_blocked)
                lim_val = 1.0
                status = "VERIFIED" if passed else "FAILED"
                detail = f"SAM blocked={s3.cliffs_blocked}, min_coh={s3.min_identity_coherence:.4f}"
            elif req.linked_metric:
                actual = metrics.get(req.linked_metric)
                if req.operator and lim_val is not None:
                    passed = _compare_metric(actual, req.operator, lim_val)
                    if actual is not None and not isinstance(actual, bool):
                        try:
                            pred_val = float(actual)
                        except (TypeError, ValueError):
                            pred_val = None
                    if pred_val is not None and req.operator in ("<=", "<", ">=", ">"):
                        margin_abs = round((lim_val - pred_val) if req.operator in ("<=", "<") else (pred_val - lim_val), 6)
                        if abs(lim_val) > 1e-12:
                            margin_pct = round(100.0 * margin_abs / abs(lim_val), 4)
                    if not passed:
                        status = "FAILED"
                        detail = f"{req.linked_metric}={actual!r} failed {req.operator} {lim_val}"
                    elif req.target_margin_pct > 0.0 and margin_pct is not None and margin_pct < req.target_margin_pct:
                        status = "MARGIN_BELOW_TARGET"
                        detail = f"margin {margin_pct:.2f}% < target {req.target_margin_pct:.2f}%"
                    else:
                        status = "VERIFIED"
                        detail = f"{req.linked_metric}={actual!r} satisfies {req.operator} {lim_val}"
                else:
                    passed = bool(actual)
                    if actual is not None and not isinstance(actual, bool):
                        try:
                            pred_val = float(actual)
                        except (TypeError, ValueError):
                            pred_val = None
                    status = "VERIFIED" if passed else "FAILED"
                    detail = f"{req.linked_metric}={actual!r}"
            else:
                detail = "Requirement lacks linked_cliff, linked_metric, or status_override."

            entries.append(
                VCRMEntryOutcome(
                    req_id=req.req_id,
                    req_version=req.req_version,
                    req_sha256=r_hash,
                    gate=req.gate,
                    title=req.title,
                    verification_method=req.verification_method,
                    owner=req.owner,
                    safety_class=req.safety_class,
                    parent_req_id=req.parent_req_id,
                    linked_metric=req.linked_metric,
                    linked_cliff=req.linked_cliff,
                    predicted_value=pred_val,
                    limit=lim_val,
                    margin_abs=margin_abs,
                    margin_pct=margin_pct,
                    target_margin_pct=req.target_margin_pct,
                    unit=req.unit,
                    status=status,
                    detail=detail,
                )
            )

        n_ver = sum(1 for e in entries if e.status == "VERIFIED")
        n_below = sum(1 for e in entries if e.status == "MARGIN_BELOW_TARGET")
        n_fail = sum(1 for e in entries if e.status == "FAILED")
        n_open = sum(1 for e in entries if e.status == "OPEN")
        n_waived = sum(1 for e in entries if e.status == "WAIVED")
        metrics["vcrm.total"] = len(entries)
        metrics["vcrm.verified"] = n_ver
        metrics["vcrm.margin_below_target"] = n_below
        metrics["vcrm.failed"] = n_fail
        metrics["vcrm.open"] = n_open
        metrics["vcrm.waived"] = n_waived
        metrics["vcrm.all_verified"] = (len(entries) > 0 and n_fail == 0 and n_below == 0 and n_open == 0)
        return entries

    def solve(
        self,
        output_dir: Optional[str | Path] = None,
        generate_illustrations: Optional[bool] = None,
        generate_report: Optional[bool] = None,
        write_provenance: Optional[bool] = None,
    ) -> SolveResult:
        s1_rep, pgraph = self._run_stage1()
        s2_rep = self._run_stage2()
        s3_rep = self._run_stage3(pgraph, s1_rep, s2_rep)
        s4_rep = self._run_stage4(s2_rep, s3_rep)

        metrics = self._collect_metrics(s1_rep, s2_rep, s3_rep, s4_rep)
        vcrm_entries = self._evaluate_vcrm(metrics, s2_rep, s3_rep)
        outcomes: List[AcceptanceOutcome] = []
        for rule in self.config.acceptance_criteria:
            actual = metrics.get(rule.metric)
            passed = _compare_metric(actual, rule.operator, rule.value)
            outcomes.append(
                AcceptanceOutcome(
                    metric=rule.metric,
                    operator=rule.operator,
                    expected=rule.value,
                    actual=actual,
                    passed=passed,
                    description=rule.description,
                )
            )
        all_passed = all(o.passed for o in outcomes)

        result = SolveResult(
            config=self.config,
            config_sha256=self.config.canonical_sha256(),
            stage1=s1_rep,
            stage2=s2_rep,
            stage3=s3_rep,
            stage4=s4_rep,
            metrics=metrics,
            acceptance=outcomes,
            all_criteria_passed=all_passed,
            vcrm=vcrm_entries,
        )

        out_path = Path(output_dir if output_dir is not None else self.config.output.dir)
        gen_plots = (
            self.config.output.generate_illustrations
            if generate_illustrations is None
            else bool(generate_illustrations)
        )
        gen_rep = (
            self.config.output.generate_report
            if generate_report is None
            else bool(generate_report)
        )
        wr_prov = (
            self.config.output.write_provenance
            if write_provenance is None
            else bool(write_provenance)
        )

        if gen_plots or gen_rep or wr_prov:
            out_path.mkdir(parents=True, exist_ok=True)

        if gen_plots:
            from stratacog.illustrations import generate_all_figures

            figs = generate_all_figures(result, out_path)
            result.generated_files.update(figs)

        if gen_rep or wr_prov:
            from stratacog.report import write_dossier

            rep_files = write_dossier(
                result,
                out_path,
                write_markdown=gen_rep,
                write_json=gen_rep,
                write_provenance=wr_prov,
            )
            result.generated_files.update(rep_files)

        return result
