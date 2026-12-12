"""Markdown diagnostic dossier, machine-readable JSON results, and provenance ledger writer."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from typing import Any, Dict, List
import numpy as np

from stratacog.solver import SolveResult


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_json_payload(result: SolveResult) -> Dict[str, Any]:
    s1, s2, s3, s4 = result.stage1, result.stage2, result.stage3, result.stage4
    return {
        "generated_utc": _utc_now(),
        "problem": result.config.problem.__dict__,
        "config_sha256": result.config_sha256,
        "result_sha256": result.result_sha256(),
        "all_criteria_passed": result.all_criteria_passed,
        "metrics": result.metrics,
        "acceptance": [
            {
                "metric": a.metric,
                "operator": a.operator,
                "expected": a.expected,
                "actual": a.actual,
                "passed": a.passed,
                "description": a.description,
            }
            for a in result.acceptance
        ],
        "stage1": {
            "enabled": s1.enabled,
            "single_signifier_invariant_ok": s1.single_signifier_invariant_ok,
            "num_nodes": s1.num_nodes,
            "num_edges": s1.num_edges,
            "pruned_edges": s1.pruned_edges,
            "rerouted_count": s1.rerouted_count,
            "traces": [
                {
                    "stimulus": tr.stimulus,
                    "path_signifiers": list(tr.path_signifiers),
                    "relations_used": list(tr.relations_used),
                    "syncategorems_used": list(tr.syncategorems_used),
                    "tensions": [round(float(x), 4) for x in tr.tensions],
                }
                for tr in s1.traces
            ],
            "hebbian_mean_recall": round(s1.hebbian_mean_recall, 4),
            "pushdown_expected": s1.pushdown_expected,
            "pushdown_recalled": s1.pushdown_recalled,
            "pushdown_exact_match": s1.pushdown_exact_match,
        },
        "stage2": {
            "enabled": s2.enabled,
            "dim": s2.dim,
            "coord_mode": s2.coord_mode,
            "variable_names": list(s2.variable_names),
            "initial_physical": list(s2.initial_physical),
            "baseline_final_physical": list(s2.baseline_final_physical),
            "escaped_final_physical": list(s2.escaped_final_physical),
            "baseline_final_energy": round(s2.baseline_final_energy, 6),
            "escaped_final_energy": round(s2.escaped_final_energy, 6),
            "energy_improvement": round(s2.energy_improvement, 6),
            "escaped_initial_basin": s2.escaped_initial_basin,
            "cliff_violations": s2.cliff_violations,
            "rejected_cliff_steps": s2.rejected_cliff_steps,
            "events": s2.events,
            "constraint_clearances": s2.constraint_clearances,
            "objective_initial": s2.objective_initial,
            "objective_baseline": s2.objective_baseline,
            "objective_escaped": s2.objective_escaped,
        },
        "stage3": {
            "enabled": s3.enabled,
            "min_identity_coherence": round(s3.min_identity_coherence, 4),
            "max_emotional_volatility": round(s3.max_emotional_volatility, 4),
            "loops_interrupted": s3.loops_interrupted,
            "cliffs_blocked": s3.cliffs_blocked,
            "feedback_recharges": s3.feedback_recharges,
            "turns": [
                {
                    "turn_id": t.turn_id,
                    "label": t.label,
                    "identity_coherence": t.identity_coherence,
                    "emotional_volatility": t.emotional_volatility,
                    "threshold_delta": t.threshold_delta,
                    "loop_interrupted": t.loop_interrupted,
                    "cliff_blocked": t.cliff_blocked,
                    "reason": t.reason,
                }
                for t in s3.turns
            ],
        },
        "stage4": {
            "enabled": s4.enabled,
            "stream_source": s4.stream_source,
            "status": s4.status,
            "detected_before_stabilization": s4.detected_before_stabilization,
            "detected_at_step": s4.detected_at_step,
            "c1_score": round(s4.c1_score, 4),
            "c2_score": round(s4.c2_score, 4),
            "archetype": s4.archetype,
            "timed_out": s4.timed_out,
            "cross_substrate_validated": s4.cross_substrate_validated,
            "cross_substrate_c2": round(s4.cross_substrate_c2, 4),
            "noise_rejected": s4.noise_rejected,
        },
    }


def _render_markdown(result: SolveResult) -> str:
    cfg = result.config
    s1, s2, s3, s4 = result.stage1, result.stage2, result.stage3, result.stage4
    lines: List[str] = [
        f"# StrataCog Diagnostic Dossier — {cfg.problem.name}",
        "",
        f"- **Problem ID:** `{cfg.problem.id}`",
        f"- **Domain:** {cfg.problem.domain}",
        f"- **Generated (UTC):** `{_utc_now()}`",
        f"- **Config SHA-256:** `{result.config_sha256}`",
        f"- **Result SHA-256:** `{result.result_sha256()}`",
        f"- **Overall Acceptance:** `{'PASS' if result.all_criteria_passed else 'FAIL'}`",
        "",
        f"> {cfg.problem.description}",
        "",
    ]

    if cfg.variables:
        lines.extend([
            "## 1. Decision Variables & Resolved Operating Point",
            "",
            "| Variable | Unit | Range | Initial | Baseline GD | Escaped Optimum |",
            "| :--- | :---: | :---: | ---: | ---: | ---: |",
        ])
        for idx, v in enumerate(cfg.variables):
            b_val = s2.baseline_final_physical[idx] if s2.enabled and idx < len(s2.baseline_final_physical) else v.initial
            e_val = s2.escaped_final_physical[idx] if s2.enabled and idx < len(s2.escaped_final_physical) else v.initial
            lines.append(
                f"| `{v.name}` | {v.unit or '-'} | `[{v.min_val}, {v.max_val}]` | {v.initial:.4g} | {b_val:.4g} | **{e_val:.4g}** |"
            )
        lines.append("")

    lines.extend([
        "## 2. Stage-by-Stage Execution & Theoretical Invariants",
        "",
        "### Stage 1 — Dual P-Graph Associative Memory, Hebbian Assemblies & 3-Part Pushdown",
    ])
    if s1.enabled:
        lines.extend([
            f"- **1-Signifier-per-Cell-Body Invariant:** `{'PASS' if s1.single_signifier_invariant_ok else 'FAIL'}` (nodes: `{s1.num_nodes}`, active edges: `{s1.num_edges}`, pruned noisy edges: `{s1.pruned_edges}`).",
            "- **Mathematical Mechanism:** Winner-take-all routing selects $\\arg\\min_j V_{\\text{affect}}^{(i\\to j)}$ and immediately devalues traversed content-word charges ($q \\leftarrow \\max(0, q - \\Delta q)$) plus edge penalties, forcing adjacent fallback pathways (`rerouted_count=" + f"{s1.rerouted_count}`).",
        ])
        for i, tr in enumerate(s1.traces):
            lines.append(f"  - Trace #{i + 1} (`{tr.stimulus}`): `{' -> '.join(tr.path_signifiers)}`")
        if s1.hebbian_metrics:
            lines.append(f"- **Hebbian 3-Term Cell Assemblies:** Mean intact recall under lesion = `{s1.hebbian_mean_recall:.1%}`.")
        if s1.pushdown_expected:
            lines.append(
                f"- **3-Part Pushdown Attractor Store (`L|C|R`):** Expected LIFO `{s1.pushdown_expected}`, recalled `{s1.pushdown_recalled}` (`exact_match={s1.pushdown_exact_match}`)."
            )
    else:
        lines.append("- Stage 1 disabled in configuration.")
    lines.append("")

    lines.append("### Stage 2 — Multidimensional Energy Landscape & 4-Level Stochastic Escape")
    if s2.enabled:
        lines.extend([
            f"- **Landscape Geometry:** `{s2.dim}D` (`{s2.coord_mode}` mode), baseline local GD trapped at `E={s2.baseline_final_energy:.4f}`, stochastic escape reached `E={s2.escaped_final_energy:.4f}` (improvement `{s2.energy_improvement:+.4f}`, escaped initial basin: `{s2.escaped_initial_basin}`).",
            f"- **Hard Safety Cliff Invariant:** `cliff_violations = {s2.cliff_violations}` (rejected boundary proposals: `{s2.rejected_cliff_steps}`).",
            f"- **Escalation Trace:** `{', '.join(s2.events) if s2.events else 'direct convergence'}`.",
        ])
        if s2.objective_escaped is not None:
            lines.append(
                f"- **Physical Objective Value:** Initial `{s2.objective_initial:.4g}` → Baseline `{s2.objective_baseline:.4g}` → Escaped **`{s2.objective_escaped:.4g}`**."
            )
    else:
        lines.append("- Stage 2 disabled in configuration.")
    lines.append("")

    lines.append("### Stage 3 — Reflexive Governance & Circuit Breaking (SAM C2)")
    if s3.enabled:
        lines.extend([
            f"- **Read-Only Isolation & Singular Identity Cone:** Observed `{len(s3.turns)}` turns; minimum identity coherence = `{s3.min_identity_coherence:.4f}` (cone floor `0.92`, drift cliff `0.85`).",
            f"- **Circuit Breaker & Safety Cliffs:** Loops interrupted = `{s3.loops_interrupted}`, safety cliffs blocked = `{s3.cliffs_blocked}`, Stage 1 affect recharges triggered = `{s3.feedback_recharges}`.",
        ])
    else:
        lines.append("- Stage 3 disabled in configuration.")
    lines.append("")

    lines.append("### Stage 4 — GENESIS Online Emergence Supervisor (C1 ∩ C2)")
    if s4.enabled:
        lines.extend([
            f"- **Online Detection (`{s4.stream_source}`):** Status `{s4.status}`, archetype `{s4.archetype}`, detected at step `{s4.detected_at_step}` (before stabilization: `{s4.detected_before_stabilization}`, timed out: `{s4.timed_out}`).",
            f"- **Dual Compression + Invariance Scores:** Operational LZMA MDL `C1 = {s4.c1_score:.4f}` (`{s4.mdl_bits:.1f} bits`), 7D topological coherence `C2 = {s4.c2_score:.4f}`.",
            f"- **Cross-Substrate & Falsifiability:** Cross-substrate validated = `{s4.cross_substrate_validated}` (`C2_cross = {s4.cross_substrate_c2:.4f}`), white-noise null control rejected = `{s4.noise_rejected}`.",
        ])
    else:
        lines.append("- Stage 4 disabled in configuration.")
    lines.append("")

    if result.acceptance:
        lines.extend([
            "## 3. Acceptance Criteria Audit",
            "",
            "| Metric | Rule | Actual | Status | Description |",
            "| :--- | :--- | ---: | :---: | :--- |",
        ])
        for a in result.acceptance:
            lines.append(
                f"| `{a.metric}` | `{a.operator} {a.expected}` | `{a.actual}` | **{'PASS' if a.passed else 'FAIL'}** | {a.description or '-'} |"
            )
        lines.append("")

    lines.extend([
        "## 4. Generated Illustrations",
        "",
        "- `fig0_architecture_pipeline.png`: 4-stage pipeline blueprint, feedback loops, and live KPIs.",
        "- `fig1_stage1_memory_and_stack.png`: Dual P-Graph routing, pruned edges, and affect devaluation.",
        "- `fig2_stage2_energy_landscape.png`: 2D energy surface slice, hard safety cliffs, and escape schedule.",
        "- `fig3_stage3_sam_governance.png`: SAM identity stability cone and `uint8` hyper-embedding heatmap.",
        "- `fig4_stage4_genesis_emergence.png`: Phase-space portrait and 7D topological signature comparison.",
        "",
    ])
    return "\n".join(lines)


def write_dossier(
    result: SolveResult,
    output_dir: Path,
    write_markdown: bool = True,
    write_json: bool = True,
    write_provenance: bool = True,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    if write_markdown:
        md_path = output_dir / "report.md"
        md_path.write_text(_render_markdown(result), encoding="utf-8")
        written["report_md"] = str(md_path)

    if write_json:
        json_path = output_dir / "results.json"
        json_path.write_text(
            json.dumps(_build_json_payload(result), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written["results_json"] = str(json_path)

    if write_provenance:
        prov_path = output_dir / "provenance.jsonl"
        entry = {
            "timestamp_utc": _utc_now(),
            "problem_id": result.config.problem.id,
            "config_sha256": result.config_sha256,
            "result_sha256": result.result_sha256(),
            "all_criteria_passed": result.all_criteria_passed,
            "stratacog_version": "0.1.0",
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
        }
        with prov_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=True) + "\n")
        written["provenance_jsonl"] = str(prov_path)

    return written
