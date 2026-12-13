"""End-to-end tests for StrataCogSolver, CLI, outputs, and strict package isolation."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from stratacog.__main__ import main as cli_main
from stratacog.config import load_config
from stratacog.solver import StrataCogSolver


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PACKAGE_ROOT / "configs"


@pytest.mark.parametrize(
    "config_name",
    [
        "microgrid_resilience.yaml",
        "clinical_sepsis_triage.yaml",
        "reactor_blanket_design.yaml",
        "reactor_blanket_design_pdr_fdr.yaml",
        "supply_chain_routing.toml",
        "muller_brown_1979.yaml",
        "three_bar_truss_2001.yaml",
    ],
)
def test_bundled_configs_solve_and_generate_artifacts(tmp_path: Path, config_name: str) -> None:
    cfg = load_config(CONFIGS_DIR / config_name)
    out_dir = tmp_path / cfg.problem.id
    res = StrataCogSolver(cfg).solve(output_dir=out_dir)

    assert res.all_criteria_passed, f"{config_name} failed acceptance: {res.acceptance}"
    assert res.stage2.cliff_violations == 0

    expected_files = [
        "fig0_architecture_pipeline.png",
        "fig1_stage1_memory_and_stack.png",
        "fig2_stage2_energy_landscape.png",
        "fig3_stage3_sam_governance.png",
        "fig4_stage4_genesis_emergence.png",
        "report.md",
        "results.json",
        "provenance.jsonl",
    ]
    for fname in expected_files:
        fp = out_dir / fname
        assert fp.is_file(), f"Missing artifact {fname} for {config_name}"
        assert fp.stat().st_size > 100, f"Empty artifact {fname} for {config_name}"

    parsed = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert parsed["all_criteria_passed"] is True
    assert parsed["config_sha256"] == res.config_sha256


def test_published_benchmarks_accuracy(tmp_path: Path) -> None:
    mb_res = StrataCogSolver(load_config(CONFIGS_DIR / "muller_brown_1979.yaml")).solve(
        output_dir=tmp_path / "mb", generate_illustrations=False, generate_report=False, write_provenance=False
    )
    assert mb_res.stage2.objective_baseline is not None and mb_res.stage2.objective_baseline > -115.0
    assert mb_res.stage2.objective_escaped is not None and mb_res.stage2.objective_escaped <= -145.5

    truss_res = StrataCogSolver(load_config(CONFIGS_DIR / "three_bar_truss_2001.yaml")).solve(
        output_dir=tmp_path / "truss", generate_illustrations=False, generate_report=False, write_provenance=False
    )
    assert truss_res.stage2.cliff_violations == 0
    assert truss_res.stage2.objective_escaped is not None and truss_res.stage2.objective_escaped <= 265.0


def test_cli_validate_init_solve_explain(tmp_path: Path) -> None:
    assert cli_main(["explain", "--stage", "all"]) == 0
    assert cli_main(["validate", str(CONFIGS_DIR / "microgrid_resilience.yaml")]) == 0

    starter = tmp_path / "custom.yaml"
    assert cli_main(["init", str(starter), "--template", "generic"]) == 0
    assert cli_main(["validate", str(starter)]) == 0
    assert cli_main(["solve", str(starter), "--output-dir", str(tmp_path / "run_custom")]) == 0
    assert (tmp_path / "run_custom" / "report.md").is_file()


@pytest.mark.parametrize("tpl", ["generic", "optimization", "safety", "emergence"])
def test_all_starter_templates_solve(tmp_path: Path, tpl: str) -> None:
    starter = tmp_path / f"starter_{tpl}.yaml"
    assert cli_main(["init", str(starter), "--template", tpl]) == 0
    assert cli_main(["validate", str(starter)]) == 0
    assert cli_main(["solve", str(starter), "--output-dir", str(tmp_path / f"run_{tpl}")]) == 0


def test_strict_independence_from_parent_workspace() -> None:
    forbidden = ("quadstage", "unified_proto", "stellarator_cdr", "anella_server")
    src_dir = PACKAGE_ROOT / "stratacog"
    for py_file in src_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden coupling '{token}' found in {py_file}"
