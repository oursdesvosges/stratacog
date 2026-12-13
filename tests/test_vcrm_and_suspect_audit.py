"""Tests for CDR/PDR/FDR VCRM traceability, TPM quantitative margins, and SUSPECT-closure ledger audit."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import pytest

from stratacog import (
    ConfigValidationError,
    GovernanceMetadata,
    RequirementSpec,
    StrataCogSolver,
    append_provenance_entry,
    audit_suspect_closures,
    compute_file_sha256,
    load_config,
    parse_config_dict,
    verify_provenance_ledger,
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
PDR_FDR_CFG_PATH = PACKAGE_ROOT / "configs" / "reactor_blanket_design_pdr_fdr.yaml"


def test_pdr_fdr_vcrm_and_tpm_margins_e2e(tmp_path: Path) -> None:
    cfg = load_config(PDR_FDR_CFG_PATH)
    out_dir = tmp_path / "pdr_fdr_e2e"
    res = StrataCogSolver(cfg).solve(output_dir=out_dir)

    assert res.all_criteria_passed, f"Failed criteria: {[a for a in res.acceptance if not a.passed]}"
    assert res.metrics["vcrm.all_verified"] is True
    assert res.metrics["vcrm.total"] == 10
    assert res.metrics["vcrm.verified"] == 10
    assert res.metrics["governance.open_tbds"] == 0
    assert len(res.stage2.tpm_margins) == 2

    tpm_tf = next(t for t in res.stage2.tpm_margins if t.name == "tf_nuclear_heating_50w_m3_2sigma")
    assert tpm_tf.passed and tpm_tf.margin_pct >= 10.0

    results_payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results_payload["governance"]["review_gate"] == "FDR"
    assert len(results_payload["stage2"]["tpm_margins"]) == 2
    assert len(results_payload["vcrm"]) == 10

    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## 0. Governance, Gate & Configuration Control Metadata" in md_text
    assert "### Technical Performance Measures (TPM) & Probabilistic Margins" in md_text
    assert "## 3B. Verification Cross-Reference Matrix (VCRM)" in md_text

    ok, errs = verify_provenance_ledger(out_dir / "provenance.jsonl")
    assert ok and errs == []


def test_suspect_closure_lifecycle_and_reverification(tmp_path: Path) -> None:
    cfg = load_config(PDR_FDR_CFG_PATH)
    out_dir = tmp_path / "suspect_run"
    ledger = out_dir / "provenance.jsonl"

    StrataCogSolver(cfg).solve(output_dir=out_dir, generate_illustrations=False)
    audit0 = audit_suspect_closures(ledger, cfg)
    assert audit0["ledger_valid"] is True
    assert audit0["suspect_count"] == 0
    assert all(e["audit_status"] == "CURRENT_VERIFIED" for e in audit0["entries"])

    # 1. Simulate updated as-built metrology tolerance on linked Stage 2 cliff -> linked REQ-CDR-02 becomes SUSPECT
    tightened_cliffs = tuple(
        replace(c, std_rel=0.18) if c.name == "tf_nuclear_heating_50w_m3_2sigma" else c
        for c in cfg.stage2.cliffs
    )
    cfg_metrology = replace(cfg, stage2=replace(cfg.stage2, cliffs=tightened_cliffs))
    audit1 = audit_suspect_closures(ledger, cfg_metrology)
    assert audit1["ledger_valid"] is True
    assert "REQ-CDR-02" in audit1["suspect_req_ids"]
    req_cdr_02_entry = next(e for e in audit1["entries"] if e["req_id"] == "REQ-CDR-02")
    assert req_cdr_02_entry["audit_status"] == "SUSPECT"
    assert "requirement_or_linked_cliff_changed" in req_cdr_02_entry["reason"]

    # 2. Simulate requirement version bump on REQ-FDR-02 -> flagged SUSPECT with version reason
    bumped_reqs = tuple(
        replace(r, req_version="4.0") if r.req_id == "REQ-FDR-02" else r
        for r in cfg_metrology.requirements
    )
    cfg_bumped = replace(cfg_metrology, requirements=bumped_reqs)
    audit2 = audit_suspect_closures(ledger, cfg_bumped)
    assert set(audit2["suspect_req_ids"]) >= {"REQ-CDR-02", "REQ-FDR-02"}
    fdr02 = next(e for e in audit2["entries"] if e["req_id"] == "REQ-FDR-02")
    assert "requirement_version_changed" in fdr02["reason"]

    # 3. Re-run solver -> logs re-verified suspect_closures, keeps ledger chain valid, clears future SUSPECT count
    res2 = StrataCogSolver(cfg_bumped).solve(output_dir=out_dir, generate_illustrations=False)
    assert res2.all_criteria_passed
    ok, errs = verify_provenance_ledger(ledger)
    assert ok and errs == []
    last_entry = json.loads(ledger.read_text(encoding="utf-8").splitlines()[-1])
    assert set(last_entry["suspect_closures"]) >= {"REQ-CDR-02", "REQ-FDR-02"}

    md_after = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## 3C. Version-Checked Closure (*Suspect*) Audit vs Prior Baseline" in md_after

    audit3 = audit_suspect_closures(ledger, cfg_bumped)
    assert audit3["suspect_count"] == 0


def test_margin_below_target_status_flagged(tmp_path: Path) -> None:
    cfg = load_config(PDR_FDR_CFG_PATH)
    unrealistic_reqs = tuple(
        replace(r, target_margin_pct=95.0) if r.req_id == "REQ-CDR-02" else r
        for r in cfg.requirements
    )
    cfg2 = replace(cfg, requirements=unrealistic_reqs)
    res = StrataCogSolver(cfg2).solve(
        output_dir=tmp_path / "low_margin", generate_illustrations=False, generate_report=False, write_provenance=False
    )
    req_out = next(v for v in res.vcrm if v.req_id == "REQ-CDR-02")
    assert req_out.status == "MARGIN_BELOW_TARGET"
    assert res.metrics["vcrm.margin_below_target"] == 1
    assert res.metrics["vcrm.all_verified"] is False


def test_vcrm_and_governance_validation_errors() -> None:
    base = {
        "problem": {"id": "val_test", "name": "val_test"},
        "variables": [
            {"name": "x", "min": 0.0, "max": 10.0, "initial": 5.0},
            {"name": "y", "min": 0.0, "max": 10.0, "initial": 5.0},
        ],
        "stage2": {"enabled": True},
        "governance": {"review_gate": "BAD_GATE"},
    }
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)

    base["governance"] = {"review_gate": "PDR", "open_tbds": -1}
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)

    base["governance"] = {"review_gate": "PDR", "open_tbds": 0}
    base["requirements"] = [
        {"req_id": "R1", "gate": "PDR", "linked_cliff": "missing_cliff"},
    ]
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)

    base["requirements"] = [
        {"req_id": "R1", "gate": "PDR", "linked_metric": "stage2.cliff_violations"},
        {"req_id": "R1", "gate": "FDR", "linked_metric": "stage2.cliff_violations"},
    ]
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)

    # Specifying both 'requirements' and alias 'vcrm' raises ConfigValidationError
    base["requirements"] = [{"req_id": "R1", "gate": "PDR", "linked_metric": "stage2.cliff_violations"}]
    base["vcrm"] = [{"req_id": "R2", "gate": "FDR", "linked_metric": "stage2.cliff_violations"}]
    with pytest.raises(ConfigValidationError):
        parse_config_dict(base)


def test_full_history_suspect_audit_and_external_artifact_hashing(tmp_path: Path) -> None:
    """Verify check_full_history + flag_removed_as_suspect + WORM external_artifact_hashes tamper detection."""
    cfg = load_config(PDR_FDR_CFG_PATH)
    out_dir = tmp_path / "full_hist_worm"
    ledger = out_dir / "provenance.jsonl"
    ext_file = tmp_path / "metrology.json"
    ext_file.write_text('{"cyls": 16}', encoding="utf-8")
    ext_hash = compute_file_sha256(ext_file)

    res1 = StrataCogSolver(cfg).solve(output_dir=out_dir, generate_illustrations=False, generate_report=False, write_provenance=False)
    append_provenance_entry(res1, ledger, external_artifact_hashes={"metrology.json": ext_hash})

    # Drop REQ-CDR-02 in Gate 2 -> default ignores REMOVED, strict flags it
    reqs_dropped = tuple(r for r in cfg.requirements if r.req_id != "REQ-CDR-02")
    cfg_dropped = replace(cfg, requirements=reqs_dropped)
    audit_strict = audit_suspect_closures(ledger, cfg_dropped, check_full_history=True, flag_removed_as_suspect=True)
    assert "REQ-CDR-02" in audit_strict["removed_req_ids"]
    assert "REQ-CDR-02" in audit_strict["suspect_req_ids"]
    assert audit_strict["suspect_count"] == 1

    res2 = StrataCogSolver(cfg_dropped).solve(output_dir=out_dir, generate_illustrations=False, generate_report=False, write_provenance=False)
    append_provenance_entry(res2, ledger, prior_audit=audit_strict)

    # Re-introduce REQ-CDR-02 in Gate 3 with bumped version -> lines[-1] misses it, check_full_history=True catches it!
    reqs_readded = tuple(
        replace(r, req_version="9.0") if r.req_id == "REQ-CDR-02" else r
        for r in cfg.requirements
    )
    cfg_readded = replace(cfg, requirements=reqs_readded)
    audit_shallow = audit_suspect_closures(ledger, cfg_readded, check_full_history=False)
    assert "REQ-CDR-02" not in audit_shallow["suspect_req_ids"]
    audit_deep = audit_suspect_closures(ledger, cfg_readded, check_full_history=True, flag_removed_as_suspect=True)
    assert "REQ-CDR-02" in audit_deep["suspect_req_ids"]

    ok, errs = verify_provenance_ledger(ledger)
    assert ok and errs == []

    # Tamper external_artifact_hashes -> verify_provenance_ledger catches tampering & strict_append refuses
    lines = ledger.read_text(encoding="utf-8").splitlines()
    row0 = json.loads(lines[0])
    row0["external_artifact_hashes"]["metrology.json"] = "0" * 64
    lines[0] = json.dumps(row0)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_bad, errs_bad = verify_provenance_ledger(ledger)
    assert not ok_bad and any("entry_sha256 mismatch" in e for e in errs_bad)
    with pytest.raises(ValueError, match="invalid provenance ledger"):
        append_provenance_entry(res2, ledger, strict_append=True)
