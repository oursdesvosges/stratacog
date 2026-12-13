"""Markdown diagnostic dossier, machine-readable JSON results, and hash-chained fsync provenance ledger."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple
import numpy as np

from stratacog.config import ProblemConfig, compute_requirement_sha256
from stratacog.solver import SolveResult

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_GENESIS_PREV_HASH = "0" * 64


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_entry_hash(entry_without_hash: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(entry_without_hash).encode("utf-8")).hexdigest()


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of an external artifact on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_provenance_ledger(path: str | Path) -> Tuple[bool, List[str]]:
    """Verify JSONL integrity, required fields, SHA-256 format, and unbroken hash chain."""
    p = Path(path)
    if not p.is_file():
        return False, [f"Ledger file not found: {p}"]
    errors: List[str] = []
    prev_hash = _GENESIS_PREV_HASH
    lines = p.read_text(encoding="utf-8").splitlines()
    if not lines:
        return False, ["Ledger is empty."]

    for idx, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            errors.append(f"line {idx}: blank line not permitted in provenance ledger")
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"line {idx}: expected JSON object")
            continue
        for req in ("timestamp_utc", "problem_id", "config_sha256", "result_sha256", "all_criteria_passed"):
            if req not in obj:
                errors.append(f"line {idx}: missing required field '{req}'")
        for hfield in ("config_sha256", "result_sha256"):
            hval = obj.get(hfield)
            if not isinstance(hval, str) or not _HEX64_RE.match(hval):
                errors.append(f"line {idx}: invalid {hfield} {hval!r} (expected 64 lowercase hex)")

        ext_hashes = obj.get("external_artifact_hashes")
        if ext_hashes is not None:
            if not isinstance(ext_hashes, dict):
                errors.append(f"line {idx}: external_artifact_hashes must be a JSON object")
            else:
                for k, v in ext_hashes.items():
                    if not isinstance(k, str) or not isinstance(v, str) or not _HEX64_RE.match(v):
                        errors.append(f"line {idx}: invalid external_artifact_hashes[{k!r}]={v!r}")

        # Verify hash-chain when present (mandatory for v0.2.0+ entries)
        if "entry_sha256" in obj or "prev_entry_sha256" in obj:
            obs_prev = obj.get("prev_entry_sha256")
            obs_entry = obj.get("entry_sha256")
            if obs_prev != prev_hash:
                errors.append(f"line {idx}: broken prev_entry_sha256 chain ({obs_prev!r} != {prev_hash!r})")
            if not isinstance(obs_entry, str) or not _HEX64_RE.match(obs_entry):
                errors.append(f"line {idx}: invalid entry_sha256 {obs_entry!r}")
            else:
                body = {k: v for k, v in obj.items() if k != "entry_sha256"}
                expected_hash = _compute_entry_hash(body)
                if obs_entry != expected_hash:
                    errors.append(
                        f"line {idx}: entry_sha256 mismatch (tampered record: {obs_entry[:12]} != {expected_hash[:12]})"
                    )
                prev_hash = obs_entry
    return (len(errors) == 0), errors


def audit_suspect_closures(
    ledger_path: str | Path,
    config: ProblemConfig,
    *,
    check_full_history: bool = False,
    flag_removed_as_suspect: bool = False,
) -> Dict[str, Any]:
    """Compare prior provenance closure digests against current requirements & linked cliffs (REQ-FDR-04).

    When `check_full_history=True`, accumulates the latest verified digest for every requirement across all
    prior entries in `ledger_path` instead of looking only at `lines[-1]`, preventing dropped-and-readded
    requirements from evading SUSPECT tracking. When `flag_removed_as_suspect=True`, any prior requirement
    missing from `config.requirements` (`REMOVED`) is included in `suspect_req_ids` / `suspect_count`.
    """
    ok, errs = verify_provenance_ledger(ledger_path)
    if not ok:
        return {
            "ledger_valid": False,
            "errors": errs,
            "prior_config_sha256": None,
            "current_config_sha256": config.canonical_sha256(),
            "config_changed": None,
            "suspect_count": 0,
            "suspect_req_ids": [],
            "removed_req_ids": [],
            "removed_count": 0,
            "check_full_history": check_full_history,
            "entries": [],
        }

    p = Path(ledger_path)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    last = json.loads(lines[-1])
    prior_cfg_sha = str(last.get("config_sha256", ""))
    if check_full_history:
        prior_digests: Dict[str, Any] = {}
        for raw_ln in lines:
            row = json.loads(raw_ln)
            row_digests = row.get("requirements_digests")
            if isinstance(row_digests, dict):
                for rid, rinfo in row_digests.items():
                    if isinstance(rinfo, dict):
                        prior_digests[str(rid)] = rinfo
    else:
        raw_last_digests = last.get("requirements_digests")
        prior_digests = dict(raw_last_digests) if isinstance(raw_last_digests, dict) else {}

    cur_cfg_sha = config.canonical_sha256()
    entries: List[Dict[str, Any]] = []
    cur_ids: set[str] = set()
    for req in config.requirements:
        cur_ids.add(req.req_id)
        cur_sha = compute_requirement_sha256(req, config)
        prev = prior_digests.get(req.req_id)
        if not isinstance(prev, dict):
            entries.append(
                {
                    "req_id": req.req_id,
                    "current_version": req.req_version,
                    "current_sha256": cur_sha,
                    "prior_version": None,
                    "prior_sha256": None,
                    "prior_status": None,
                    "audit_status": "NEW_UNVERIFIED",
                    "reason": "no_prior_closure",
                }
            )
            continue
        prev_ver = str(prev.get("req_version", ""))
        prev_sha = str(prev.get("req_sha256", ""))
        prev_status = str(prev.get("status", ""))
        reasons: List[str] = []
        if prev_ver != req.req_version:
            reasons.append("requirement_version_changed")
        if prev_sha != cur_sha:
            reasons.append("requirement_or_linked_cliff_changed")

        if reasons:
            audit_status = "SUSPECT"
            reason = "; ".join(reasons)
        elif prev_status != "VERIFIED":
            audit_status = "PRIOR_NOT_VERIFIED"
            reason = f"prior_status={prev_status}"
        else:
            audit_status = "CURRENT_VERIFIED"
            reason = "matches_verified_baseline"

        entries.append(
            {
                "req_id": req.req_id,
                "current_version": req.req_version,
                "current_sha256": cur_sha,
                "prior_version": prev_ver,
                "prior_sha256": prev_sha,
                "prior_status": prev_status,
                "audit_status": audit_status,
                "reason": reason,
            }
        )

    for old_id, prev in sorted(prior_digests.items()):
        if old_id not in cur_ids and isinstance(prev, dict):
            entries.append(
                {
                    "req_id": old_id,
                    "current_version": None,
                    "current_sha256": None,
                    "prior_version": str(prev.get("req_version", "")),
                    "prior_sha256": str(prev.get("req_sha256", "")),
                    "prior_status": str(prev.get("status", "")),
                    "audit_status": "REMOVED",
                    "reason": "removed_from_current_config",
                }
            )

    removed_ids = [e["req_id"] for e in entries if e["audit_status"] == "REMOVED"]
    suspect_ids = [
        e["req_id"]
        for e in entries
        if e["audit_status"] == "SUSPECT" or (flag_removed_as_suspect and e["audit_status"] == "REMOVED")
    ]
    return {
        "ledger_valid": True,
        "errors": [],
        "prior_config_sha256": prior_cfg_sha,
        "current_config_sha256": cur_cfg_sha,
        "config_changed": prior_cfg_sha != cur_cfg_sha,
        "suspect_count": len(suspect_ids),
        "suspect_req_ids": suspect_ids,
        "removed_req_ids": removed_ids,
        "removed_count": len(removed_ids),
        "check_full_history": check_full_history,
        "entries": entries,
    }


def _build_json_payload(
    result: SolveResult,
    generated_utc: str,
    prior_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    s1, s2, s3, s4 = result.stage1, result.stage2, result.stage3, result.stage4
    return {
        "generated_utc": generated_utc,
        "problem": result.config.problem.__dict__,
        "config_sha256": result.config_sha256,
        "result_sha256": result.result_sha256(),
        "all_criteria_passed": result.all_criteria_passed,
        "governance": result.config.governance.__dict__ if result.config.governance.is_populated() else {},
        "metrics": result.metrics,
        "vcrm": [
            {
                "req_id": v.req_id,
                "req_version": v.req_version,
                "req_sha256": v.req_sha256,
                "gate": v.gate,
                "title": v.title,
                "verification_method": v.verification_method,
                "owner": v.owner,
                "safety_class": v.safety_class,
                "parent_req_id": v.parent_req_id,
                "linked_metric": v.linked_metric,
                "linked_cliff": v.linked_cliff,
                "predicted_value": v.predicted_value,
                "limit": v.limit,
                "margin_abs": v.margin_abs,
                "margin_pct": v.margin_pct,
                "target_margin_pct": v.target_margin_pct,
                "unit": v.unit,
                "status": v.status,
                "detail": v.detail,
            }
            for v in result.vcrm
        ],
        "suspect_audit": prior_audit if prior_audit is not None else {},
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
            "tpm_margins": [
                {
                    "name": t.name,
                    "operator": t.operator,
                    "predicted_mean": t.predicted_mean,
                    "predicted_std": t.predicted_std,
                    "k_sigma": t.k_sigma,
                    "effective_value": t.effective_value,
                    "limit": t.limit,
                    "margin_abs": t.margin_abs,
                    "margin_pct": t.margin_pct,
                    "passed": t.passed,
                }
                for t in s2.tpm_margins
            ],
        },
        "stage3": {
            "enabled": s3.enabled,
            "min_identity_coherence": round(s3.min_identity_coherence, 4),
            "max_emotional_volatility": round(s3.max_emotional_volatility, 4),
            "loops_interrupted": s3.loops_interrupted,
            "cliffs_blocked": s3.cliffs_blocked,
            "feedback_recharges": s3.feedback_recharges,
            "post_feedback_affect_charges": dict(s3.post_feedback_affect_charges),
            "turns": [
                {
                    "turn_id": t.turn_id,
                    "label": t.label,
                    "identity_coherence": t.identity_coherence,
                    "emotional_volatility": t.emotional_volatility,
                    "threshold_delta": t.threshold_delta,
                    "affect_damping": t.affect_damping,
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
            "s3_governance_turns": s4.s3_governance_turns,
        },
    }


def _render_markdown(
    result: SolveResult,
    generated_utc: str,
    prior_audit: Optional[Dict[str, Any]] = None,
) -> str:
    cfg = result.config
    s1, s2, s3, s4 = result.stage1, result.stage2, result.stage3, result.stage4
    lines: List[str] = [
        f"# StrataCog Diagnostic Dossier — {cfg.problem.name}",
        "",
        f"- **Problem ID:** `{cfg.problem.id}`",
        f"- **Domain:** {cfg.problem.domain}",
        f"- **Generated (UTC):** `{generated_utc}`",
        f"- **Config SHA-256:** `{result.config_sha256}`",
        f"- **Result SHA-256:** `{result.result_sha256()}`",
        f"- **Overall Acceptance:** `{'PASS' if result.all_criteria_passed else 'FAIL'}`",
        "",
        f"> {cfg.problem.description}",
        "",
    ]

    if cfg.governance.is_populated():
        gov = cfg.governance
        lines.extend([
            "## 0. Governance, Gate & Configuration Control Metadata",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| **Review Gate** | `{gov.review_gate or '-'}` |",
            f"| **Baseline Name** | {gov.baseline_name or '-'} |",
            f"| **Document ID / Rev** | `{gov.document_id or '-'}` / `{gov.document_revision or '-'}` |",
            f"| **Safety Importance Class** | `{gov.safety_class or '-'}` |",
            f"| **Change Record (DCR/PCR/DR/NCR)** | `{gov.change_record_id or '-'}` |",
            f"| **As-Built Metrology Baseline** | `{gov.metrology_baseline_id or '-'}` |",
            f"| **Open TBDs / TBRs** | `{gov.open_tbds}` |",
            "",
        ])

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
            f"- **Online Detection (`{s4.stream_source}`):** Status `{s4.status}`, archetype `{s4.archetype}`, detected at step `{s4.detected_at_step}` (before stabilization: `{s4.detected_before_stabilization}`, timed out: `{s4.timed_out}`, S3 turns observed: `{s4.s3_governance_turns}`).",
            f"- **Dual Compression + Invariance Scores:** Operational LZMA2 MDL `C1 = {s4.c1_score:.4f}` (`{s4.mdl_bits:.1f} bits`), 7D topological coherence `C2 = {s4.c2_score:.4f}`.",
            f"- **Cross-Substrate & Falsifiability:** Cross-substrate validated = `{s4.cross_substrate_validated}` (`C2_cross = {s4.cross_substrate_c2:.4f}`), white-noise null control rejected = `{s4.noise_rejected}`.",
        ])
    else:
        lines.append("- Stage 4 disabled in configuration.")
    lines.append("")

    if s2.tpm_margins:
        lines.extend([
            "### Technical Performance Measures (TPM) & Probabilistic Margins",
            "",
            "| Constraint / TPM | Mean | Std | $k\\sigma$ | Effective | Limit | Margin (Abs) | Margin (%) | Status |",
            "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |",
        ])
        for t in s2.tpm_margins:
            lines.append(
                f"| `{t.name}` | {t.predicted_mean:.4g} | {t.predicted_std:.4g} | {t.k_sigma:.2g} | {t.effective_value:.4g} | `{t.operator} {t.limit:.4g}` | {t.margin_abs:+.4g} | {t.margin_pct:+.2f}% | **{'PASS' if t.passed else 'FAIL'}** |"
            )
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

    if result.vcrm:
        lines.extend([
            "## 3B. Verification Cross-Reference Matrix (VCRM)",
            "",
            "| Req ID | Ver | Gate | Safety Class | Method | Predicted | Limit | Margin (%) | Status | Req SHA-256 |",
            "| :--- | :---: | :---: | :---: | :--- | ---: | ---: | ---: | :---: | :--- |",
        ])
        for v in result.vcrm:
            pred_s = f"{v.predicted_value:.4g}" if v.predicted_value is not None else "-"
            lim_s = f"{v.limit:.4g}" if v.limit is not None else "-"
            marg_s = f"{v.margin_pct:+.2f}%" if v.margin_pct is not None else "-"
            lines.append(
                f"| `{v.req_id}` | `{v.req_version}` | `{v.gate}` | `{v.safety_class or '-'}` | {v.verification_method} | {pred_s} | {lim_s} | {marg_s} | **{v.status}** | `{v.req_sha256[:12]}...` |"
            )
        lines.append("")

    if prior_audit and prior_audit.get("ledger_valid"):
        suspects = prior_audit.get("suspect_req_ids", [])
        lines.extend([
            "## 3C. Version-Checked Closure (*Suspect*) Audit vs Prior Baseline",
            "",
            f"- **Prior Config Changed:** `{prior_audit.get('config_changed')}` (`suspect_count={prior_audit.get('suspect_count', 0)}`)",
            f"- **Suspect Requirements Re-Verified in This Run:** `{', '.join(suspects) if suspects else 'None'}`",
            "",
        ])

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


def append_provenance_entry(
    result: SolveResult,
    prov_path: str | Path,
    *,
    generated_utc: Optional[str] = None,
    prior_audit: Optional[Dict[str, Any]] = None,
    external_artifact_hashes: Optional[Mapping[str, str]] = None,
    strict_append: bool = True,
) -> Path:
    """Append a hash-chained entry to a WORM provenance ledger, optionally sealing external artifact SHA-256s."""
    p = Path(prov_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ts = generated_utc or _utc_now()
    prev_hash = _GENESIS_PREV_HASH
    if p.is_file():
        existing = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if existing:
            if strict_append:
                ok_chain, chain_errs = verify_provenance_ledger(p)
                if not ok_chain:
                    raise ValueError(f"Refusing to append to invalid provenance ledger {p}: {chain_errs}")
            last = json.loads(existing[-1])
            if isinstance(last, dict) and isinstance(last.get("entry_sha256"), str):
                prev_hash = last["entry_sha256"]

    entry: Dict[str, Any] = {
        "timestamp_utc": ts,
        "problem_id": result.config.problem.id,
        "config_sha256": result.config_sha256,
        "result_sha256": result.result_sha256(),
        "all_criteria_passed": result.all_criteria_passed,
        "stratacog_version": "0.3.0",
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "prev_entry_sha256": prev_hash,
    }
    if result.config.governance.is_populated():
        entry["governance"] = {
            "review_gate": result.config.governance.review_gate,
            "document_id": result.config.governance.document_id,
            "document_revision": result.config.governance.document_revision,
            "safety_class": result.config.governance.safety_class,
            "change_record_id": result.config.governance.change_record_id,
        }
    if result.vcrm:
        entry["requirements_digests"] = {
            v.req_id: {
                "req_version": v.req_version,
                "req_sha256": v.req_sha256,
                "status": v.status,
            }
            for v in result.vcrm
        }
    if prior_audit is not None:
        entry["suspect_closures"] = list(prior_audit.get("suspect_req_ids", []))
    if external_artifact_hashes:
        cleaned_ext: Dict[str, str] = {}
        for k, v in sorted(external_artifact_hashes.items()):
            if not isinstance(v, str) or not _HEX64_RE.match(v):
                raise ValueError(f"Invalid external SHA-256 digest for {k!r}: {v!r}")
            cleaned_ext[str(k)] = v
        entry["external_artifact_hashes"] = cleaned_ext
    entry["entry_sha256"] = _compute_entry_hash(entry)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(_canonical_json(entry) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return p


def write_dossier(
    result: SolveResult,
    output_dir: Path,
    write_markdown: bool = True,
    write_json: bool = True,
    write_provenance: bool = True,
    *,
    provenance_filename: str = "provenance.jsonl",
    external_artifact_hashes: Optional[Mapping[str, str]] = None,
    strict_append: bool = True,
    check_full_history: bool = False,
    flag_removed_as_suspect: bool = False,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_utc = _utc_now()
    written: Dict[str, str] = {}
    prov_path = output_dir / provenance_filename

    prior_audit: Optional[Dict[str, Any]] = None
    if result.config.requirements and prov_path.is_file():
        prior_audit = audit_suspect_closures(
            prov_path,
            result.config,
            check_full_history=check_full_history,
            flag_removed_as_suspect=flag_removed_as_suspect,
        )

    if write_markdown:
        md_path = output_dir / "report.md"
        md_path.write_text(_render_markdown(result, generated_utc, prior_audit), encoding="utf-8")
        written["report_md"] = str(md_path)

    if write_json:
        json_path = output_dir / "results.json"
        json_path.write_text(
            json.dumps(_build_json_payload(result, generated_utc, prior_audit), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written["results_json"] = str(json_path)

    if write_provenance:
        append_provenance_entry(
            result,
            prov_path,
            generated_utc=generated_utc,
            prior_audit=prior_audit,
            external_artifact_hashes=external_artifact_hashes,
            strict_append=strict_append,
        )
        written["provenance_jsonl"] = str(prov_path)

    return written
