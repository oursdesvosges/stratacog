"""CLI entry point for the StrataCog 4-stage problem-solving package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from stratacog.config import ConfigValidationError, load_config, render_starter_config
from stratacog.solver import StrataCogSolver


_EXPLANATIONS = {
    "1": (
        "Stage 1 — Associative Memory & Symbolic Routing (C1)\n"
        "  • Dual P-Graph ANELLA: nodes are relation hubs carrying at most ONE lexical signifier.\n"
        "    Winner-take-all argmin(V_affect) routing + post-utterance affect devaluation\n"
        "    forces non-repetitive rerouting under saturation, while selective pruning removes noise.\n"
        "  • Hebbian 3-Term Assemblies (+w1, -w2, -w3) + Global Threshold Regulator recover\n"
        "    patterns from partial cues under 20% neuronal lesions without runaway ignition.\n"
        "  • 3-Part Pushdown Attractor Store (L|C|R) performs exact LIFO recall even with\n"
        "    repeated symbols and 20% degradation, without any hidden Python stack list."
    ),
    "2": (
        "Stage 2 — Multidimensional Energy Landscape & 4-Level Stochastic Escape\n"
        "  • Maps physical decision variables [min, max] <-> [-3, +3] normalized space.\n"
        "  • Combines Gaussian basins, anisotropic saddles, algebraic AST-safe objectives,\n"
        "    and smooth/hard safety cliffs (geometric halfspace/ball or algebraic inequalities).\n"
        "  • Escalates only when TrappingDetector detects stagnation or saddle oscillation:\n"
        "    Level 0 (GD) -> Level 1 (Mini-batch) -> Level 2 (Dropout 20-50%) -> Level 3\n"
        "    (Inertial Basin-Hopping Simulated Annealing + Reheats) -> Zero-T Quench.\n"
        "  • Safety cliffs are NEVER dropped in mini-batches and enforce 0 cliff violations."
    ),
    "3": (
        "Stage 3 — Reflexive Monitoring & Safety Governance (SAM C2)\n"
        "  • Strictly read-only C1Snapshot bus prevents reflexive state from corrupting C1.\n"
        "  • Encodes C1 activations, concepts, and user valence/arousal into uint8 embeddings.\n"
        "  • Enforces a bounded singular identity cone (coherence >= 0.92, cliff < 0.85).\n"
        "  • BehavioralCircuitBreaker halts exact repeats, 2-turn ping-pongs, and attractor\n"
        "    stagnation within max_loop_turns while blocking regex safety-cliff violations."
    ),
    "4": (
        "Stage 4 — GENESIS Online Emergence Supervisor (C1 ∩ C2)\n"
        "  • Computes operational MDL structural compression C1 via LZMA vs shuffled null.\n"
        "  • Extracts a 7D scale-, coordinate-, and sign-flip-invariant topological signature.\n"
        "  • Detects bifurcations online before steady-state stabilization under a strict\n"
        "    iteration timeout budget, extracts a SymbolicKernel, validates across an\n"
        "    independent substrate, and falsifies against white noise."
    ),
}


def _configs_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "configs"


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ConfigValidationError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "valid": True,
                "problem_id": cfg.problem.id,
                "name": cfg.problem.name,
                "domain": cfg.problem.domain,
                "variables": [v.name for v in cfg.variables],
                "config_sha256": cfg.canonical_sha256(),
            },
            indent=2,
        )
    )
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ConfigValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    solver = StrataCogSolver(cfg)
    result = solver.solve(
        output_dir=args.output_dir,
        generate_illustrations=(False if args.no_plots else None),
        generate_report=(False if args.no_report else None),
    )
    summary = {
        "problem_id": cfg.problem.id,
        "all_criteria_passed": result.all_criteria_passed,
        "metrics": result.metrics,
        "generated_files": result.generated_files,
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0 if result.all_criteria_passed else 1


def _cmd_init(args: argparse.Namespace) -> int:
    out_p = Path(args.output_path)
    fmt = args.format
    if fmt is None:
        ext = out_p.suffix.lower().lstrip(".")
        fmt = ext if ext in ("yaml", "yml", "toml", "json") else "yaml"
    content = render_starter_config(template=args.template, fmt=fmt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(content, encoding="utf-8")
    print(f"Wrote starter '{args.template}' config ({fmt}) to {out_p}")
    return 0


def _cmd_examples(args: argparse.Namespace) -> int:
    cdir = _configs_dir()
    files = sorted(list(cdir.glob("*.yaml")) + list(cdir.glob("*.yml")) + list(cdir.glob("*.toml")) + list(cdir.glob("*.json")))
    if not args.run_all:
        print(json.dumps({"configs_dir": str(cdir), "examples": [f.name for f in files]}, indent=2))
        return 0

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries: List[dict] = []
    all_ok = True
    for cfg_file in files:
        cfg = load_config(cfg_file)
        run_dir = out_root / cfg.problem.id
        res = StrataCogSolver(cfg).solve(output_dir=run_dir)
        all_ok = all_ok and res.all_criteria_passed
        summaries.append(
            {
                "config": cfg_file.name,
                "problem_id": cfg.problem.id,
                "all_criteria_passed": res.all_criteria_passed,
                "output_dir": str(run_dir),
                "figures": len([k for k in res.generated_files if k.startswith("fig")]),
            }
        )
    print(json.dumps({"all_passed": all_ok, "runs": summaries}, indent=2))
    return 0 if all_ok else 1


def _cmd_explain(args: argparse.Namespace) -> int:
    st = args.stage.lower()
    if st == "all":
        for k in ("1", "2", "3", "4"):
            print(_EXPLANATIONS[k])
            print()
    elif st in _EXPLANATIONS:
        print(_EXPLANATIONS[st])
    else:
        print(f"Unknown stage '{args.stage}'. Use 1, 2, 3, 4, or all.", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratacog",
        description="Independent 4-stage problem-solving engine driven by YAML/TOML/JSON configuration files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a YAML/TOML/JSON problem configuration.")
    p_val.add_argument("config", help="Path to configuration file.")
    p_val.set_defaults(func=_cmd_validate)

    p_solve = sub.add_parser("solve", help="Run all 4 stages on a configuration file.")
    p_solve.add_argument("config", help="Path to configuration file.")
    p_solve.add_argument("--output-dir", default=None, help="Override output directory.")
    p_solve.add_argument("--no-plots", action="store_true", help="Skip generating PNG illustrations.")
    p_solve.add_argument("--no-report", action="store_true", help="Skip generating report.md and results.json.")
    p_solve.set_defaults(func=_cmd_solve)

    p_init = sub.add_parser("init", help="Generate a starter problem configuration file.")
    p_init.add_argument("output_path", help="Destination file path (.yaml, .toml, .json).")
    p_init.add_argument(
        "--template",
        default="generic",
        choices=("generic", "optimization", "safety", "emergence"),
        help="Starter problem template.",
    )
    p_init.add_argument("--format", default=None, choices=("yaml", "toml", "json"), help="Override output format.")
    p_init.set_defaults(func=_cmd_init)

    p_ex = sub.add_parser("examples", help="List or execute bundled example problem configurations.")
    p_ex.add_argument("--run-all", action="store_true", help="Execute all bundled example configs.")
    p_ex.add_argument("--output-root", default="./stratacog_examples_out", help="Output directory root for --run-all.")
    p_ex.set_defaults(func=_cmd_examples)

    p_exp = sub.add_parser("explain", help="Print theoretical overview of the 4 stages.")
    p_exp.add_argument("--stage", default="all", help="Stage number (1, 2, 3, 4) or 'all'.")
    p_exp.set_defaults(func=_cmd_explain)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
