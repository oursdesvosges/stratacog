# Changelog

All notable changes to **StrataCog** are documented in this file.

## [0.3.0] - 2026-12-12

### Added
- **CDR → PDR → FDR Governance Metadata & VCRM Traceability Schema (`config.py`, `solver.py`, `report.py`):**
  - `GovernanceMetadata` (`review_gate`, `baseline_name`, `document_id`, `document_revision`, `safety_class`, `change_record_id`, `metrology_baseline_id`, `open_tbds`) and `SafetyCliffSpec` `safety_class` / `sil_level` / `req_id` classifications.
  - `RequirementSpec` (`requirements:` or `vcrm:` block) linking requirements (`REQ-CDR-*`, `REQ-PDR-*`, `REQ-FDR-*`, `REQ-GOV-*`) with versions, gates, verification methods, owners, target margin percentages, linked Stage 2/Stage 3 cliffs, and metrics.
  - Quantitative **TPM Margin Reporting** (`TPMMarginOutcome` and `stage2.tpm.<cliff>.*` metrics) recording mean, std, `k*sigma`, effective value, limit, absolute margin, and percentage margin in `results.json` and `report.md`.
  - **Version-Checked Closure (*Suspect*) Audit (`audit_suspect_closures`, `compute_requirement_sha256`):** Diffs current requirement definitions and linked cliffs against prior `provenance.jsonl` digests, automatically flagging modified/re-versioned baselines as `SUSPECT` in `results.json`, `report.md`, and the hash-chained ledger.
- **Full Gate Benchmark Configuration ([`configs/reactor_blanket_design_pdr_fdr.yaml`](configs/reactor_blanket_design_pdr_fdr.yaml)):** 10-requirement CDR → PDR → FDR D-T blanket/shield baseline with `SIC-1` / `SIL-3` ALARA cliffs, `2σ` probabilistic TF heating & VV EOL DPA margins, zero open TBDs, and VCRM gate acceptance criteria.
- **VCRM & SUSPECT-Audit Test Suite ([`tests/test_vcrm_and_suspect_audit.py`](tests/test_vcrm_and_suspect_audit.py)).**

## [0.2.1] - 2026-12-12

### Added
- **Declarative `k_sigma` / `std_rel` / `std_expr` Cliff Fields (`config.py`, `solver.py`):** Extended `CliffSpec` and `StrataCogSolver` with probabilistic uncertainty margins (`mean + k*std <= limit` / `mean - k*std >= limit`) validated directly on `ExpressionCliff` configurations.
- **Runtime `objective_hook` & `cliff_hooks` (`solver.py`):** Added `objective_hook` (`CallableObjective`) and `cliff_hooks` (`CallableCliff` instances or `hook(scaler)` factories) injection to `StrataCogSolver` without coupling to external repositories.
- **PDR/FDR Fusion Benchmark Upgrade ([`reactor_blanket_design.yaml`](configs/reactor_blanket_design.yaml), [`pdr_fdr_fusion_hook_demo.py`](scripts/pdr_fdr_fusion_hook_demo.py), [`test_pdr_fdr_fusion_hook.py`](tests/test_pdr_fdr_fusion_hook.py)):** Upgraded `reactor_blanket_design.yaml` to `2σ` TF nuclear heating (`shield_cm >= 31.7 cm`) and `2σ` Vacuum Vessel EOL DPA safety cliffs, added coupled exponential PDR/FDR fusion hooks and Pareto trade-off tests (**61** passing tests total).

## [0.2.0] - 2026-12-12

### Added
- **Compiled & Vectorized `SafeExpression` (`safe_expr.py`):** AST-to-Python-closure scalar compiler (`evaluate_vector`) and NumPy vectorized batch evaluator (`evaluate_batch_matrix(..., strict=True|False)`), delivering **61.8x** faster 4,096-point Muller-Brown evaluation (`1.894 ms` vs `117.11 ms`) and **207.8x** faster Three-Bar `g1` evaluation (`0.148 ms` vs `30.75 ms`) with explicit NaN domain handling.
- **Black-Box MDO, Probabilistic Cliffs & Pareto Extraction (`stage2_escape.py`, `stratacog`):**
  - `CallableObjective` and `CallableCliff` supporting external Python solvers (`stellarator_cdr`, multi-physics pipelines) in normalized or physical coordinates.
  - Epistemic/aleatoric uncertainty margins (`k_sigma`, `std_rel`, `std_expr` on `ExpressionCliff`, `std_fn` on `CallableCliff`) enforcing `mean + k*std <= limit` / `mean - k*std >= limit` without dropping cliffs in mini-batches.
  - `extract_pareto_front()` helper and vectorized `EnergyLandscape.evaluate_grid_2d()` slice evaluation.
- **Hash-Chained Provenance & Ledger Verifier (`report.py`):** Shared single UTC timestamp across `provenance.jsonl`, `results.json`, and `report.md`; `prev_entry_sha256` -> `entry_sha256` hash-chaining with `fsync`; exported `verify_provenance_ledger()` detecting corruption or chain truncation.
- **Cross-Stage Governance Coupling (`solver.py`, `config.py`):** `Stage3Report.post_feedback_affect_charges`, `Stage4Report.s3_governance_turns`, `"sam_telemetry"` stream source in GENESIS, and a 9-test regression suite ([`test_v02_improvements.py`](tests/test_v02_improvements.py), now **57** total tests).

### Fixed & Improved
- **Stage 1 (`stage1_memory.py`):** Full all-node and outgoing-edge `verify_single_signifier_invariant` verification (eliminating anchor-only blind spots); bounded `DualGrowthMonitor` (`deque(maxlen=512)`) with incremental degree tracking; rebalanced `PushdownAttractorStore` inhibition and vectorized `_issued_tags_mat` restoring exact LIFO recall at `K=20, 24` under `20%` neuronal lesions and eliminating empty-pop infinite loops.
- **Stage 2 (`stage2_escape.py`, `solver.py`, `illustrations.py`):** Split `energy_only()` from gradient calls and removed redundant proposal evaluation in L3 escape (cutting Muller-Brown AST evals by **51.7%**, `16,032` vs `33,198`); one-sided finite differences at domain boundaries (preventing `log(0)` gradient spikes); exact anisotropic `axis_scales` on physical `PenaltyCliff(kind="ball")`; prompt L1/L2 stall escalation improving 10-seed `d=10` trap global escape from `4/10` (`median -2.1738`) to `6/10` (`median -8.0669`); vectorized `draw_fig2_stage2` (`0.295s` vs `0.808s` on Muller-Brown); `CLI examples --run-all` runtime improved **1.75x** (`9.952s` vs `17.368s`).
- **Stage 3 (`stage3_sam.py`):** Tracked unprojected `raw_identity_coherence` separately from the `>= 0.92` singular projection cone so sustained drift cliffs fire reliably; added Turn-3 `A->B->A` ping-pong detection, 3-turn cycle detection (`A->B->C->A->B->C`), whitespace/hyphen normalization in `SafetyPenaltyCliff`, mutual exclusion preventing cliff-blocked prompts from emitting `escape_noise_request`, and bounded telemetry deques.
- **Stage 4 (`stage4_genesis.py`, `solver.py`):** Switched C1 compression to raw LZMA2 (`dict_size=4096, preset=1`), cutting Stage 4 peak `tracemalloc` allocation **21.8x** (`1.507 MB` vs `32.88 MB`); canonicalized PC1 sign (`_canonical_pc1`) resolving symmetric-circle SVD ambiguity; added `innov_c1 >= 0.14` (rejecting AR(1) colored noise) and `_compute_speed_cv` bistable/chaotic loop checks (rejecting pure 3D sine under Lorenz kernels while preserving limit-cycle transfers); stopped finite `ArrayStreamAdapter` wrap-around; suppressed `coupled_telemetry` emergence false positives when `energy_improvement <= 1e-4` (monotone convex descent).
- **Configuration Validation & Architecture Diagram (`config.py`, `illustrations.py`):** Enforced explicit `ConfigValidationError` on missing required config keys; fixed nested dictionary serialization inside TOML `[[array_table]]` blocks; updated `draw_fig0_architecture` arrows to reflect actual coupling (`S1 -> S3`, `S2 -> S3`, `S3 -> S1`, `S2/S3 -> S4`).

## [0.1.0] - 2026-12-12

### Added
- Independent 4-stage problem-solving engine (`StrataCogSolver`) driven by declarative **YAML**, **TOML**, and **JSON** configurations:
  - **Stage 1 (`stage1_memory`):** Dual P-Graph associative router with strict 1-signifier-per-cell-body invariant, post-utterance affect devaluation, selective pruning, 3-term Hebbian cell assemblies, and 3-part `(L|C|R)` pushdown attractor store resilient to 20% neuronal lesions.
  - **Stage 2 (`stage2_escape`):** Affine physical-to-normalized `CoordinateScaler`, AST-whitelisted `ExpressionObjective` and `ExpressionCliff` barriers, and 4-level graduated stochastic escape engine (`cliff_violations == 0` invariant).
  - **Stage 3 (`stage3_sam`):** Read-only `C1Snapshot` bus, `uint8` `ContextualHyperEmbedder`, bounded singular identity cone (`>= 0.92`), 3-mode `BehavioralCircuitBreaker`, and regex `SafetyPenaltyCliff` blockers.
  - **Stage 4 (`stage4_genesis`):** Online `GenesisEmergenceSupervisor` computing LZMA MDL compression (`C1`) and scale/coordinate/sign-flip-invariant 7D topological coherence (`C2`) with strict iteration timeout, cross-substrate transfer validation, and white-noise null control falsification.
- Safe AST expression parser (`safe_expr.py`) prohibiting `eval()`, `exec()`, imports, attribute access, and unbounded exponents.
- Automated 5-figure Matplotlib illustration generator (`fig0`–`fig4`), Markdown diagnostic dossier (`report.md`), `results.json`, and SHA-256 `provenance.jsonl` ledger.
- Six bundled configurations spanning energy microgrids, ICU clinical triage, fusion blanket sizing, 3D supply chain routing, and two published scientific benchmarks (**Müller & Brown 1979** and **Three-Bar Truss, Ray & Saini 2001**).
- Full CLI (`validate`, `solve`, `init`, `examples`, `explain`) and 44 unit & end-to-end tests.
