# StrataCog

**Stratified 4-Stage Cognitive Optimization, Reflexive Governance & Dynamical Emergence**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/oursdesvosges/stratacog/actions/workflows/ci.yml/badge.svg)](https://github.com/oursdesvosges/stratacog/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/oursdesvosges/stratacog/actions/workflows/benchmarks.yml/badge.svg)](https://github.com/oursdesvosges/stratacog/actions/workflows/benchmarks.yml)

**StrataCog** is an independent, zero-boilerplate Python framework inspired by the foundational ideas and work of **Paul Jorion** (*Principes des systèmes intelligents*, 1989; **ANELLA** & the **P-graph**; **GENESIS**). It unifies non-convex constrained optimization, fault-tolerant causal routing, autonomous safety governance, and online regime-transition discovery from a **single declarative YAML, TOML, or JSON configuration file** — automatically generating **5 diagnostic Matplotlib figures**, a **Markdown report (`report.md`)**, **structured metrics (`results.json`)**, and an **append-only SHA-256 provenance ledger (`provenance.jsonl`)**.

<p align="center">
  <img src="docs/assets/fig0_architecture_pipeline.png" alt="StrataCog 4-Stage Cognitive Architecture" width="95%">
</p>

---

## Why StrataCog?

| Stage | Module | Problem Solved | Enforced Mathematical Invariants |
| :---: | :--- | :--- | :--- |
| **1** | **Associative Memory (`C1`)**<br>[`stage1_memory.py`](stratacog/stages/stage1_memory.py) | Causal routing under saturation, noisy-edge pruning, fault-tolerant associative & stack recall | 1-signifier-per-cell-body (`DualTopologyConstraintError`); 20% neuronal lesion tolerance |
| **2** | **Energy Landscape & Escape**<br>[`stage2_escape.py`](stratacog/stages/stage2_escape.py) | Escaping suboptimal local basins & anisotropic saddles in constrained non-convex spaces | `cliff_violations == 0` (safety cliffs never dropped in mini-batches; ray back-off projection) |
| **3** | **Reflexive Governance (`SAM C2`)**<br>[`stage3_sam.py`](stratacog/stages/stage3_sam.py) | Preventing closed control loops, identity drift under stress, & unsafe commands | Strictly read-only `C1Snapshot`; identity cone $\ge 0.92$; loop break $\le 3$ turns |
| **4** | **Emergence Supervisor (`GENESIS`)**<br>[`stage4_genesis.py`](stratacog/stages/stage4_genesis.py) | Early bifurcation detection before stabilization & cross-substrate law transfer | Bounded iteration timeout; LZMA MDL $C_1$ + 7D invariant $C_2$; white-noise rejection |

```mermaid
flowchart LR
    CFG["YAML / TOML / JSON Config"] --> S1 & S2 & S3 & S4
    S1["Stage 1: Memory (C1)\nDual P-Graph + Hebbian + L|C|R Stack"] -->|"Activation & Traces"| S3
    S2["Stage 2: Energy & Escape\nBasins + Saddles + Hard Cliffs"] -->|"Escaped Optimum"| S3
    S3["Stage 3: SAM Monitor (C2)\nRead-Only Bus + Cone + Circuit Breaker"] -->|"Affect Recharge"| S1
    S1 & S2 & S3 --> S4["Stage 4: GENESIS (C1 ∩ C2)\nLZMA MDL + 7D Topology"]
    S4 --> OUT["5 Figures + report.md + results.json + provenance.jsonl"]
```

---

## Published Scientific Benchmark Validation

StrataCog is validated directly against classic published optimization and structural engineering benchmarks using pure declarative YAML configs (no custom solver code):

| Published Benchmark | Literature Ground Truth | StrataCog Result | Violations |
| :--- | :--- | :--- | :---: |
| **Müller & Brown (1979)**<br>*Theor. Chim. Acta* 53:75–93 | Local trap $M_B$: $(0.623,\, 0.028),\ V = -108.17$<br>Global min $M_A$: $(-0.558,\, 1.442),\ \mathbf{V^* = -146.70}$ | Escaped $M_B \to (-0.5582,\, 1.4417)$<br>**$V = -146.6995$** (`0.0003%` error) | **`0`** |
| **Three-Bar Truss (Ray & Saini, 2001)**<br>*Eng. Optim.* 33(6):735–748 | Ray & Saini (2001): $f = 264.3\text{ at }(0.795, 0.395)$<br>Exact optimum: $\mathbf{f^* = 263.8958}\text{ at }(0.7887, 0.4082)$ | $(0.7949,\, 0.3910)$<br>**$f = 263.9355$** (`+0.015%` vs. exact) | **`0`** (`g1,g2,g3 <= 0`) |

<table>
  <tr>
    <td align="center"><img src="docs/assets/fig2_muller_brown_1979.png" alt="Müller-Brown 1979 Escape" width="100%"><br><sub><b>Müller & Brown (1979):</b> Escaping local trap M_B across two saddles to global minimum M_A (-146.6995).</sub></td>
    <td align="center"><img src="docs/assets/fig2_three_bar_truss_2001.png" alt="Three-Bar Truss 2001 Constrained Optimum" width="100%"><br><sub><b>Three-Bar Truss (2001):</b> Riding active nonlinear stress boundary g1 <= 0 to f = 263.9355 with 0 violations.</sub></td>
  </tr>
</table>

---

## Installation & Quickstart

```bash
git clone https://github.com/oursdesvosges/stratacog.git
cd stratacog
pip install -e ".[dev]"
```

### CLI Usage

```bash
# Validate any YAML, TOML, or JSON problem configuration
stratacog validate configs/muller_brown_1979.yaml

# Solve a problem and generate 5 figures, report.md, results.json, and provenance.jsonl
stratacog solve configs/muller_brown_1979.yaml --output-dir ./runs/muller_brown

# Generate a starter configuration for your own problem
stratacog init my_problem.yaml --template optimization

# Run all 6 bundled domain examples & benchmarks
stratacog examples --run-all --output-root ./runs/examples

# Print theoretical overview of each stage
stratacog explain --stage all
```

### Python API

```python
from stratacog import load_config, StrataCogSolver

config = load_config("configs/microgrid_resilience.yaml")
result = StrataCogSolver(config).solve(output_dir="./runs/microgrid")

print("Passed:", result.all_criteria_passed)
print("Resolved operating point:", result.stage2.escaped_final_physical)
print("Cliff violations:", result.stage2.cliff_violations)
```

---

## Bundled Domain Configurations (`configs/`)

| Config | Domain | Format | Key Highlights |
| :--- | :--- | :---: | :--- |
| [`muller_brown_1979.yaml`](configs/muller_brown_1979.yaml) | Computational Chemistry | YAML | Escapes 4-Gaussian potential trap $M_B \to M_A$ ($-146.6995$) |
| [`three_bar_truss_2001.yaml`](configs/three_bar_truss_2001.yaml) | Structural Engineering | YAML | Minimizes truss weight under 3 nonlinear stress inequalities ($263.9355$) |
| [`microgrid_resilience.yaml`](configs/microgrid_resilience.yaml) | Energy & Microgrids | YAML | Dispatch/SOC optimization + thermal cliffs + cyber-override block |
| [`clinical_sepsis_triage.yaml`](configs/clinical_sepsis_triage.yaml) | Clinical Decision Support | YAML | Fluid/norepinephrine dosing + 20%-lesioned LIFO protocol stack + Van der Pol emergence |
| [`reactor_blanket_design.yaml`](configs/reactor_blanket_design.yaml) | Nuclear Fusion Sizing | YAML | Blanket/shield radial sizing maximizing TBR proxy under `2σ` TF heating & VV DPA cliffs |
| [`reactor_blanket_design_pdr_fdr.yaml`](configs/reactor_blanket_design_pdr_fdr.yaml) | Fusion CDR/PDR/FDR VCRM | YAML | Full CDR → PDR → FDR gate suite with TPM quantitative margins, `SIC-1`/`SIL-3`, VCRM & `SUSPECT` ledger |
| [`supply_chain_routing.toml`](configs/supply_chain_routing.toml) | Operations Research | TOML | 3D warehouse stock, expediting ratio & safety buffer optimization |

---

## Security, Reproducibility & GitHub Actions

- **AST-Whitelisted Compiled Math (`safe_expr.py`):** All user-supplied objective and inequality expressions are parsed via `ast.parse(..., mode="eval")`, compiled to closures (`evaluate_vector`) and NumPy array kernels (`evaluate_batch_matrix(..., strict=True|False)`), prohibiting `eval()`, `exec()`, imports, attribute access, and unbounded exponents.
- **Black-Box MDO, Uncertainty & Pareto (`stage2_escape.py`):** Supports `CallableObjective` and `CallableCliff` for external solvers, probabilistic margin constraints (`k_sigma` with `std_rel` / `std_expr` / `std_fn`), and non-dominated `extract_pareto_front()` selection.
- **Cryptographic Provenance & Version-Checked (*Suspect*) Closures (`report.py`):** Every solve shares a single UTC timestamp across `provenance.jsonl`, `results.json`, and `report.md`, appends tamper-evident `prev_entry_sha256` → `entry_sha256` entries flushed with `os.fsync()`, validates chains with `verify_provenance_ledger()`, and diffs `requirements_digests` (`audit_suspect_closures()`) to flag modified requirements or linked cliffs as `SUSPECT` across CDR → PDR → FDR baselines.
- **Automated GitHub Actions:**
  - [`.github/workflows/ci.yml`](.github/workflows/ci.yml): Matrix tests (Python 3.11 & 3.12), config validation, and CLI smoke tests.
  - [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml): Runs all 6 configs on `main` pushes / manual dispatch, posts a summary table, and uploads generated figures/reports as artifacts.
  - [`.github/workflows/release.yml`](.github/workflows/release.yml): Builds sdist/wheel and publishes a GitHub Release automatically on `v*` tag pushes.

---

### v0.2.x – v0.3.0 Measured Performance & Verification (`66` Tests across `7` Bundled Configs)

| Benchmark / Verification Metric | v0.1.0 Baseline | v0.2.0 Verified | Improvement |
| :--- | :---: | :---: | :---: |
| `SafeExpression` 4,096-point grid (Müller-Brown) | `117.11 ms` | `1.894 ms` | **61.8× faster** |
| `SafeExpression` 4,096-point grid (Three-Bar `g1`) | `30.75 ms` | `0.148 ms` | **207.8× faster** |
| Stage 2 expression evaluations (Müller-Brown) | `33,198` | `16,032` | **-51.7% evals** |
| Stage 2 grid visualization (`draw_fig2_stage2`, MB) | `0.808 s` | `0.295 s` | **2.7× faster** |
| Stage 4 GENESIS peak allocation (`tracemalloc`) | `32.88 MB` | `1.507 MB` | **21.8× lower RAM** |
| `d=10` multi-well trap escape (10 seeds, `max_steps=450`) | `4/10` (med. `-2.1738`) | `6/10` (med. `-8.0669`) | **Global median solved** |
| `CLI` `stratacog examples --run-all` (all 6 configs) | `17.368 s` | `9.952 s` | **1.75× faster** |

---

## Motivation, Honest Limits & Improvement Roadmap

### Motivation of This Attempt

StrataCog and its V-cycle engineering campaigns were built to bridge a widening gap in high-stakes systems engineering (see [`docs/MOTIVATION.md`](docs/MOTIVATION.md)): uniting non-convex constrained optimization (`cliff_violations == 0` with `k_sigma` probabilistic safety cliffs), read-only reflexive governance (`SAM C2`), emergence monitoring (`GENESIS`), and tamper-evident V-cycle configuration management (`provenance.jsonl` SHA-256 WORM ledgers and full-history `SUSPECT` VCRM closure auditing) inside a reproducible declarative pipeline. A secondary goal of our fusion reactor gate campaigns was to stress-test how far automated V-cycle dossier generation and surrogate-coupled gate checking can scale across complex multi-physics engineering programs.

### Honest Limits of This Method

There is a sharp boundary between **software governance** and **engineering proof**: StrataCog is **strong as a systems-engineering governance, traceability, and workflow-scaffolding harness**, but **not a substitute for first-principles physics, qualified structural/nuclear safety substantiation, or independent cross-concept techno-economic ranking**.

1. **0D Surrogate Collapse & Missing First-Principles Physics:**
   - Parametric 0D power-law and exponential scaling models omit MHD equilibria (Grad-Shafranov / VMEC / DESC), confinement scaling, radiation power losses (the primary viability bottleneck for $\text{D}\text{-}{}^3\text{He}$ and $\text{p}\text{-}{}^{11}\text{B}$ fuels), disruptions/kinetic instabilities, and 3D port-streaming neutronics.
   - Internal auditing against 3D OpenMC/FEM revealed severe 0D-vs-3D cliffs when uncalibrated surrogates are used: up to **112×** coil nuclear heating underestimation, **40.7×** vacuum-vessel DPA underestimation, and **3.07×** coil von Mises stress underestimation — alongside Monte Carlo zero-tally blind spots when particle history counts are too low.
2. **Self-Fulfilling ("Baked-In Pass") Risk in Automated V-Cycle Templates:**
   - Automated V-cycle and fleet template harnesses can produce tautological passes whenever gate progression relies on hardcoded `CDR -> PDR` penalty/remediation multipliers, constant passing PIE safety metrics, simplified generic-cylinder FEA with clamped stress/CUF/buckling floors (or undetected boundary-condition bugs), top-down proportional BOM/mass rescaling instead of bottom-up roll-up, or deterministically synthesized metrology and telemetry streams.
3. **CAD & Drawing Disconnect:**
   - Coarse primitive B-Rep STEP assemblies (revolved shells/lofts lacking diagnostic/heating ports, cooling manifolds, thermal-expansion supports, and clash detection) paired with schematic 2D DXF/PDF drawings coded independently rather than orthogonally projected from 3D solids do not establish manufacturability or a geometric single-source-of-truth.
4. **Algorithmic & Epistemic Limits of StrataCog:**
   - **Dimensionality ceiling:** Stage 2 gradient descent + heuristic escape degrades in higher dimensions (`6/10` global hit rate on a synthetic `d = 10` multi-well benchmark) and cannot alone solve 100+D PDE-constrained shape/coil optimization without adjoint or surrogate solvers.
   - **Scalarization bias:** Hand-weighted scalarized objectives with baseline-anchoring quadratic penalties restrict true multi-objective Pareto trade-space discovery.
   - **Uncorrelated Gaussian UQ:** Flat percentage `std_fn` heuristics ignore correlated multiphysics failure cascades, heavy-tailed off-normal transients, and epistemic model-form error.
   - **Harness vs. plant validation:** When Stages 1, 3, and 4 are driven by small fixed proposition graphs, canned text prompts, or synthetic CSV ramps, passing them validates the software harness rather than real plant resilience.
   - **Provenance ≠ physical validity:** A valid WORM SHA-256 chain proves **immutability after generation**, not correctness of inputs or physics — a dossier can be `100%` cryptographically valid while failing physical engineering reality.
5. **Comparative & Regulatory Inadmissibility:**
   - Comparative outputs anchored to user-supplied baseline assumptions echo those inputs rather than independent common-basis physics or cost engineering, and cannot serve as cross-concept technical due diligence.
   - No nuclear regulator (`ASNR`, `BASE/TÜV`, `NRC`, `ONR`, `CNSC`) will accept unvalidated 0D surrogates, clamped generic-sector FEA, or synthetic metrology as `PDR`/`FDR`/`ORR` licensing evidence without NQA-1 / ISO 19443 qualified solvers and physical Hold-Point qualification.

| Use Case | Verdict | Assessment |
| :--- | :---: | :--- |
| **V-cycle governance, VCRM traceability, `SUSPECT` audit & WORM ledger** | **Strong** | Cryptographic chaining, requirement hashing, and schema checks are genuine and well-tested. |
| **Pre-CDR workflow prototyping & automated deliverable scaffolding** | **Strong** | Fast, reproducible generation of structured baseline packages, matrices, and reports. |
| **Engineering sizing & `PDR`/`FDR`/`ORR` nuclear/structural qualification** | **Invalid** | Requires external V&V'd 3D physics, nonlinear FEA, transient safety codes, and physical testing. |
| **Cross-company techno-economic ranking / technical due diligence** | **Invalid** | Anchored surrogate outputs reflect baseline table assumptions rather than independent physics. |

### Suggested Ways to Improve

1. **Eliminate Baked-In Passes & Enforce Falsifiability:** Remove gate-label multipliers, clamped FEA/buckling/CUF floors, and hardcoded PIE constants; add negative-control CI tests proving that under-shielded, over-stressed, or improperly constrained designs fail their gates.
2. **Couple Verified Multi-Fidelity Physics & High-D Optimizers:** Wire `CallableObjective` and `CallableCliff` to real equilibrium solvers (`DESC`/`VMEC`/`FreeGS`), variance-reduced 3D CAD-to-DAGMC `OpenMC` neutronics with full port penetrations, full-geometry nonlinear thermo-EM-mechanical FEA (with verified boundary conditions and mesh-convergence checks), and transient accident codes (`MELCOR`/`ASTEC`); pair `BoTorch`/`Ax` MOBO or adjoint methods for high-dimensional Pareto discovery.
3. **Enforce Single-Source-of-Truth CAD → Mesh → Drawing → BOM:** Project 2D ISO drawings directly from 3D STEP geometry with automated interference/clash checks, compute component masses bottom-up from solid volumes and material densities, and build cost estimates bottom-up without top-down proportional rescaling.
4. **Upgrade to Correlated/Epistemic UQ & True Multi-Objective Exploration:** Replace flat percentage `std_fn` heuristics with correlated Monte Carlo, polynomial chaos expansion (PCE), or Gaussian-process epistemic uncertainty propagation, and replace baseline-anchoring quadratic pulls with genuine Pareto-front selection.
5. **Ground Stages 1/3/4 in Real Simulators & Enforce Maturity Labeling:** Feed Stage 4 emergence monitoring from real transient plant simulator or hardware-in-the-loop (HIL) telemetry (preserving strict air-gapping from deterministic `SIL-3` hardware protection), watermark every generated package by maturity level (`Pre-Conceptual / TRL 0–1` vs. `Qualified / NQA-1`), and subject safety-relevant tooling to formal NQA-1 / ISO 19443 V&V.

---

## Documentation

- [**Motivation, Vision & Design Philosophy**](docs/MOTIVATION.md) ([**Executive 3-Page PDF**](docs/MOTIVATION.pdf)) — Why StrataCog was created, Paul Jorion's theoretical lineage, head-to-head empirical benchmarks, and ecosystem vision alongside `BoTorch/Ax MOBO` and nuclear `SIL-3` hardware loops.
- [**Deep Algorithmic Mechanisms & Baseline Benchmarks**](docs/MECHANISMS_AND_BENCHMARKS.md) ([**PDF**](docs/MECHANISMS_AND_BENCHMARKS.pdf)) — Equations, `Stage 1–4` internals, head-to-head empirical benchmarks vs. SciPy optimizers (`L-BFGS-B`, `SLSQP`, `COBYLA`, `Basin-Hopping`, `Dual Annealing`, `Differential Evolution`), and capability trade-offs vs. `BoTorch/Ax MOBO`, `DOORS`, and unconstrained AI agents.
- [**Internal Review & Nuclear V-Cycle Assurance**](docs/INTERNAL_REVIEW_VCYCLE_ASSURANCE.md) ([**PDF**](docs/INTERNAL_REVIEW_VCYCLE_ASSURANCE.pdf)) — Why StrataCog functions as a cryptographically verifiable internal gatekeeper (`CDR -> PDR -> FDR -> Frozen ORR`) for `ASNR / BASE / TÜV` licensing, backed by verified Renaissance Fusion & Proxima Fusion benchmarks.
- [**Deep Understanding & Problem Formulation Cookbook**](docs/DEEP_UNDERSTANDING.md) ([**PDF**](docs/DEEP_UNDERSTANDING.pdf)) — Complete mathematical derivations, Paul Jorion's theoretical lineage, closed-loop feedback diagrams, and guide to modeling new domains.
- [**Publishing to GitHub Guide**](docs/PUBLISHING_TO_GITHUB.md) ([**PDF**](docs/PUBLISHING_TO_GITHUB.pdf)) — Step-by-step release instructions.
- Regenerate PDFs anytime from Markdown via `python3 scripts/build_docs_pdf.py` (requires `pandoc` + `pdflatex`).

---

## Theoretical Heritage & References

StrataCog is an independent open-source implementation directly inspired by the theoretical and computational work of **Paul Jorion**:

- **Paul Jorion (1989), *Principes des systèmes intelligents*** (Paris: Masson) — introduced affect-driven associative memory, the separation between content words and structural syncategorems, and emergent logical inference (syllogisms) without hard-coded symbolic rules.
- **ANELLA (*Associative Network with Emergent Logical and Learning Abilities*) & the P-Graph** (Paul Jorion, British Telecom *Connex* AI laboratory, 1989–1990) — introduced the dual **P-graph** memory topology (relation hubs as cell bodies carrying a single lexical signifier, affect tension routing $\arg\min V_{\text{affect}}$, and post-utterance affect devaluation), directly inspiring **Stage 1** ([`stage1_memory.py`](stratacog/stages/stage1_memory.py)).
- **GENESIS** (Paul Jorion, [pauljorion.com](https://www.pauljorion.com)) — research into variational emergence, structural compression ($C_1$), and cross-substrate invariants ($C_2$) for detecting coherent dynamics before steady-state stabilization, directly inspiring **Stage 4** ([`stage4_genesis.py`](stratacog/stages/stage4_genesis.py)).
- **Classical Optimization & Dynamical Literature** — complements Jorion's cognitive architecture with **Pulvermüller, Knoblauch & Wennekers** (Hebbian cell assemblies and neuronal pushdown stores), **Wales & Doye (1997)** (Basin-Hopping), **Müller & Brown (1979)**, and **Ray & Saini (2001)** benchmarks.

---

## Citation

If you use **StrataCog** in your research, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{stratacog_2026,
  title   = {StrataCog: Stratified 4-Stage Cognitive Optimization, Reflexive Governance, and Dynamical Emergence},
  author  = {{StrataCog Contributors}},
  year    = {2026},
  version = {0.3.0},
  license = {MIT},
  url     = {https://github.com/oursdesvosges/stratacog}
}
```

## License

Released under the [MIT License](LICENSE).
