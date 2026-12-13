# StrataCog: Deep Algorithmic Mechanisms, Safety Invariants & Empirical Benchmarks vs. Alternative Methods

This technical reference dissects **how StrataCog works internally across Stages 1–4 and Governance**, documents **exact mathematical equations and implementation mechanics** directly from the codebase, and presents **reproducible empirical benchmarks** comparing StrataCog head-to-head against classical gradient/SQP solvers (`L-BFGS-B`, `SLSQP`, `COBYLA`, `trust-constr`), global metaheuristics (`Basin-Hopping`, `Dual Annealing`, `Differential Evolution`), Multi-Objective Bayesian Optimization (`BoTorch / Ax MOBO`), enterprise RM tools (`DOORS / SysML`), and unconstrained AI agents.

---

## 1. Deep Algorithmic Mechanisms

StrataCog couples four specialized dynamical layers under a single declarative configuration (`YAML / TOML / JSON`) compiled into a tamper-evident execution and provenance pipeline.

```mermaid
flowchart LR
    subgraph S1["Stage 1: Memory (C1)"]
        PG["DualPGraphANELLA\n1-Signifier/Cell Body\nAffect Devaluation"]
        HEB["HebbianAssembly\n3-Term Delta W\nGlobal Threshold"]
        STK["L | C | R Pushdown\n3Z-Neuron Pointer\nLIFO Recall"]
    end

    subgraph S2["Stage 2: Constrained Escape"]
        SC["CoordinateScaler\nx -> z in [-3, +3]^d"]
        CLF["Hard + Smooth Cliffs\nRay Back-Off (0.5,0.25,0.1)\nk_sigma Clearance"]
        LAD["4-Level Ladder\nL0 GD -> L1 Mini-Batch\n-> L2 Dropout -> L3 BH/SA"]
    end

    subgraph S3["Stage 3: SAM C2"]
        BUS["Read-Only C1Snapshot\nuint8 Hyper-Embedder"]
        CON["Identity Cone >= 0.92\n3-Mode Breaker\nAffect Recharge"]
    end

    subgraph S4["Stage 4: GENESIS (C1 ∩ C2)"]
        C1C2["LZMA2 MDL C1\n+ 7D Topology C2\nNull Control Rejection"]
        WORM["WORM provenance.jsonl\nSUSPECT Closure Audit\n5 Figs + MD + JSON"]
    end

    SC --> LAD --> CLF --> BUS --> CON --> C1C2 --> WORM
    CON -->|"Recharge 0.65"| PG
    PG --> BUS
```

### 1.1 Stage 1 — Associative Routing, Fault-Tolerant Assemblies & Neuronal Pushdown (`stage1_memory.py`)

Rather than storing symbolic rules in unconstrained hash tables or ad-hoc Python lists, Stage 1 implements three biologically inspired mechanisms derived from Paul Jorion's ANELLA / P-graph model and Pulvermüller-style assemblies:

1. **Dual P-Graph with 1-Signifier-per-Cell-Body (`DualPGraphANELLA`):**
   - Every relation cell body (`RelationNode`) enforces a strict topological invariant: all outgoing axonal branches share a single `carried_signifier`. Attempting to bind a second distinct signifier to the same cell body raises `DualTopologyConstraintError`.
   - Tokens split cleanly into `CONTENT` concepts (with mutable affect charge $q_w \in [0, 1]$) and `SYNCATEGOREM` connectors (`is`, `then`, `and`, `or`, `via`, `with` carrying structural compatibility $w_{\text{sync}} \in (0, 1]$).
   - **Routing Tension & Post-Utterance Devaluation:** Directed transitions select $\arg\min_{j \notin \text{visited}} V_{\text{affect}}^{(i \to j)}$ where:
     $$V_{\text{affect}}^{(i \to j)} = \frac{T_{\text{base}}^{(i \to j)}}{\max(0.2,\, w_{\text{sync}})} + (1 - q_{\text{target}}) + P_{\text{discharge}}^{(i \to j)} + P_{\text{nonfunc}}$$
     Immediately upon traversal, $q_w \leftarrow \max(0, q_w - r_{\text{discharge}})$ and $P_{\text{discharge}}^{(i \to j)} \leftarrow P_{\text{discharge}}^{(i \to j)} + \Delta P_{\text{edge}}$. Thus repeated activation automatically saturates the dominant path and forces exploration along valid adjacent fallback branches without backtracking heuristics.

2. **Three-Term Hebbian Assembly Network & Global Threshold Regulator:**
   - Binary $k$-of-$N$ patterns learn via $\Delta W = w_1 (x x^\top) - w_2 (x(1-x)^\top) - w_3((1-x)x^\top)$ (`diag = 0`).
   - During partial-cue retrieval (even with **`lesion_neurons(0.20)`** destroying 20% of units), `GlobalThresholdRegulator` raises or clamps the ignition threshold $\theta = \max(\theta_0 + g \max(0, n_{\text{prev}} - k),\; \rho \max_i h_i)$, preventing spurious epileptic cross-assembly ignition.

3. **Pure Attractor Pushdown Stack (`PushdownAttractorStore`):**
   - Nested symbol sequences (even containing repeated symbols such as `["CHECK", "DOSE", "MONITOR", "DOSE"]`) reside strictly in a $3Z$-neuron matrix partitioned into **Left (`L`)**, **Center (`C`)**, and **Right (`R`)** fields, retaining only one neural top pointer (`current_top_r`) — **zero auxiliary Python list**. On `pop()`, clamping `current_top_r` onto `R` settles `(L, C)` by inhibitory competition, recovering symbol `X` and stepping `current_top_r <- L`.

---

### 1.2 Stage 2 — Vectorized AST Physics, `k_sigma` Cliffs & 4-Level Escape (`stage2_escape.py`, `safe_expr.py`)

Stage 2 solves non-convex constrained optimization problems across bounded physical variables without accepting unfeasible iterates.

1. **Affine Normalization (`CoordinateScaler`):** Maps arbitrary engineering units $x_i \in [x_{i,\min}, x_{i,\max}]$ onto $z_i = 3 (x_i - m_i) / h_i \in [-3, +3]^d$, making escape step sizes and temperatures dimensionless and domain-agnostic while keeping objective/constraint evaluation strictly in physical units.

2. **AST-Whitelisted Batch Execution (`SafeExpression`):**
   - User expressions from YAML/TOML/JSON are compiled via `ast.parse(..., mode="eval")` against a strict allowlist (banning `eval`, `exec`, `import`, attribute traversal, lambdas, and unbounded powers like `x ** 100`).
   - Vectorized NumPy array execution (`evaluate_batch_matrix`) cuts 4,096-point evaluation latency by **`61.8x`–`207.8x`** over AST tree-walking (`117.1 ms -> 1.89 ms` on Müller-Brown; `30.75 ms -> 0.148 ms` on Three-Bar Truss `g1`).

3. **Dual-Layer Safety Cliffs & Probabilistic `k_sigma` Reserve:**
   - Every inequality cliff defines a scalar mean $\mu(x)$ and uncertainty $\sigma(x)$ (`std`, `std_rel`, `std_expr`, or callable), producing an effective worst-case boundary $\mu_{\text{eff}}(x) = \mu(x) \pm k_{\sigma}\sigma(x)$ and signed normalized clearance $c(x)$.
   - **Smooth Interior Repulsion:** Inside $0 < c(x) < m$, a quadratic barrier $E_{\text{cliff}} = \frac{1}{2} k_{\text{stiff}}(m - c(x))^2$ steers trajectories away from grazing limits (contrast with SQP/DE riding directly on $c(x) = 0$).
   - **Hard Rejection + Ray Back-Off:** Any candidate with $c(x) \le 0$ returns `is_forbidden == True` ($E = +\infty$) and triggers deterministic **ray back-off** ($\alpha \in \{0.5, 0.25, 0.1\}$ along `proposal - x`, else reject). Hence **`cliff_violations == 0` across every accepted trajectory point**.

4. **Trapping Detection & 4-Level Graduated Escape Ladder:**
   - `TrappingDetector` monitors sliding trajectory variance $\text{Var}(z) < \tau_{\text{var}}$ (basin trapping) and step-reversal ratio $\ge \tau_{\text{flip}}$ or net path efficiency $< \tau_{\text{eff}}$ (anisotropic saddle oscillation). Noise escalates *only when trapped*:
     - **Level 0:** Deterministic gradient descent (`step` norm-clipped to `0.6`).
     - **Level 1 (Mini-Batch):** Subsamples non-cliff landscape components (`minibatch_fraction`, scaled to unbiased gradient expectation) while **always retaining 100% of safety cliffs**.
     - **Level 2 (Coordinate Dropout):** Masks `20%–50%` of coordinates per step (`grad * mask / mean(mask)`) to break symmetric saddle deadlock.
     - **Level 3 (Inertial Basin-Hopping SA + Local Quench):** Applies momentum (`0.55 * velocity * mask`) + temperature-scaled Gaussian impulse ($\sigma = 1.55 \sqrt{T / \sum \text{mask}}$), executes an **8-step greedy feasible local relaxation** per proposal, applies Metropolis acceptance $p = \min(1, e^{-\Delta E / T})$, supports geometric cooling + bounded reheats, and finishes with zero-temperature greedy polishing.

---

### 1.3 Stage 3 — Reflexive Safety & Circuit Breaking (`stage3_sam.py`)

Stage 3 (`SAMReflexiveLayer`) observes Stage 1 & 2 from **outside** through read-only `C1Snapshot` wrappers (`c1_activation.setflags(write=False)`):
- Projects `(c1_activation, blake2b_concepts, user_valence, user_arousal)` into quantized `uint8` vectors (`ContextualHyperEmbedder`).
- Evolves its internal identity (`0.94 * current + 0.06 * delta`) projected back inside a cosine-similarity **singular identity cone $\ge 0.92$** around `anchor_identity` (blocking safety cliffs below `0.85`).
- `BehavioralCircuitBreaker` halts 3 degenerate patterns — exact repetition (`A -> A -> A`), 2-turn ping-pong (`A -> B -> A -> B`), and `uint8` stagnation ($\text{sim} \ge 0.96$) — and injects Stage 1 affect recharge (`recharge_affect(0.65)`) to unlock alternative causal branches.

---

### 1.4 Stage 4 & Governance — Emergence Discovery & Tamper-Evident VCRM (`stage4_genesis.py`, `report.py`)

- **GENESIS ($C_1 \cap C_2$):** Flags dynamical transitions only when BOTH **LZMA2 Minimum Description Length compression** ($C_1 = \max(0, 1 - |\text{LZMA}(\text{raw})|/|\text{LZMA}(\text{shuffled})|)$) AND **7D Scale/Sign-Invariant Topological Coherence** ($C_2$: `lobe_persistence`, `bistable_balance`, `quadrant_persistence`, `rotational_circulation`, `transition_predictability`, `spectral_coherence`, `outer_mass` using degenerate-safe `_canonical_pc1`) pass thresholds, **plus cross-substrate law validation and white-noise null rejection**.
- **WORM Hash-Chained Ledger & Suspect Audit:** `append_provenance_entry` seals `config_sha256`, `result_sha256`, `prev_entry_sha256 -> entry_sha256`, external file digests, and per-requirement `req_sha256` (including linked cliff expressions) with `os.fsync()`. `audit_suspect_closures(..., check_full_history=True, flag_removed_as_suspect=True)` prevents silently dropped or mutated requirements from passing downstream V-cycle gates (`CDR -> PDR -> FDR -> ORR`).

---

## 2. Empirical Head-to-Head Benchmarks vs. Classical & Global Optimizers

All benchmarks below were executed reproducibly by [`scripts/benchmark_vs_baselines.py`](../scripts/benchmark_vs_baselines.py) (raw machine-readable results in [`docs/assets/benchmark_vs_baselines.json`](assets/benchmark_vs_baselines.json)) against SciPy `minimize`, `basinhopping`, `dual_annealing`, and `differential_evolution`.

![StrataCog Empirical Benchmarks vs Classical and Global Optimizers](assets/fig_benchmark_vs_baselines.png)

### Benchmark A — Müller & Brown (1979) Non-Convex Multi-Saddle Trap

Starting strictly inside local minimum $M_B = (0.623, 0.028)$ at $V = -108.1667$, the solver must cross two saddle ridges ($S_2, S_1$) to recover the global minimum $M_A = (-0.558, 1.442)$ at $V^* = -146.6995$:

| Method | Runs / Seeds | Global Hit Rate (`M_A`) | Best `V` | Median `V` | Median Wall Time |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **StrataCog (`4-Stage Escape`)** | **5** | **`100.0%` (5/5)** | **`-146.6995`** | **`-146.6995`** | `428.99 ms` |
| `SciPy L-BFGS-B` | 1 | `0.0%` (0/1) | `-108.1667` | `-108.1667` | `1.72 ms` |
| `SciPy SLSQP` | 1 | `0.0%` (0/1) | `-108.1667` | `-108.1667` | `0.76 ms` |
| `SciPy Nelder-Mead` | 1 | `0.0%` (0/1) | `-108.1667` | `-108.1667` | `0.42 ms` |
| `SciPy Basin-Hopping` | 5 | `80.0%` (4/5) | `-146.6995` | `-146.6995` | `88.40 ms` |
| `SciPy Dual Annealing` | 5 | `100.0%` (5/5) | `-146.6995` | `-146.6995` | `17.69 ms` |
| `SciPy Diff. Evolution` | 5 | `80.0%` (4/5) | `-146.6995` | `-146.6995` | `9.11 ms` |

**Honest Timing Breakdown:** Classical `Dual Annealing` (`17.7 ms`) and `Basin-Hopping` (`88.4 ms`) are faster in raw scalar wall-clock time on low-dimensional unconstrained surfaces because `StrataCogSolver.solve()` runs the full 4-stage pipeline (`Stage 1 P-Graph + Hebbian 20% lesion + L|C|R stack` + `Stage 2 GD + 4-level escape` + `Stage 3 SAM C2` + `Stage 4 GENESIS cross-substrate + null control`) on every call (`429 ms` total across all 4 stages).

### Benchmark B — Three-Bar Truss (Ray & Saini, 2001) Constrained Safety Invariant

Minimizing structural mass $f(x_1, x_2) = (2\sqrt{2} x_1 + x_2) \cdot 100$ (`f* = 263.8958`) under three nonlinear stress constraints `g1, g2, g3 <= 0`:

| Method | Final `f` | Error vs Exact | Final `max(g)` | Accepted Infeasible Trajectory States |
| :--- | ---: | ---: | ---: | :---: |
| **StrataCog (`Ray-Backoff`)** | **`263.9280`** | **`+0.0122%`** | `0.0` | **`0`** (`626` unsafe line probes blocked before commit) |
| `SciPy SLSQP` | `263.8958` | `0.0%` | `0.0` | **`23`** infeasible iterates evaluated during search |
| `SciPy trust-constr` | `263.8958` | `0.0%` | `0.0` | **`9`** infeasible iterates evaluated |
| `SciPy COBYLA` | `263.8958` | `0.0%` | `0.0` | **`38`** infeasible iterates evaluated |
| `SciPy Diff. Evolution` | `263.8958` | `0.0%` | `0.0` | **`6`** infeasible iterates evaluated |

**Why this matters for physics & hardware-in-the-loop MDO:** Standard SQP, simplex, and evolutionary solvers deliberately sample infeasible states (`g > 0`) during line searches and population trials. When wrapping fragile FEA, MHD equilibrium, or hardware/thermal solvers that crash or yield unphysical `NaN`s inside forbidden regimes, StrataCog's quadratic barrier + ray back-off guarantees **zero accepted infeasible trajectory points** (`+0.0122%` gap from active barrier safety buffer).

### Benchmark C — Compact Fusion Blanket/Shield Sizing under `k_sigma = 3.0` Uncertainty

Trade-off maximizing compactness-adjusted TBR under $q_{TF}$ (`<= 50 W/m3`, 15% relative uncertainty) and 5-FPY VV DPA (`<= 2.75`) cliffs:

| Method | `be_cm` / `shield_cm` | `q_TF` (3-sigma Eff.) | 3-sigma Safety Verdict | VCRM + WORM Audit |
| :--- | :---: | ---: | :---: | :---: |
| **StrataCog (`k=3.0s`)** | `52.18 / 36.27 cm` | **`47.36 W/m3`** | **`PASS` (`5.28%` margin)** | **Yes (`req_sha256` + `provenance.jsonl`)** |
| `SciPy SLSQP (Nominal Mean)` | `60.01 / 28.51 cm` | **`61.42 W/m3`** | **`3-sigma FAIL` (`+22.8%` over)** | No |
| `SciPy SLSQP (Manual 3-sigma)` | `60.00 / 34.81 cm` | **`50.00 W/m3`** | **`3-sigma FAIL`** (0% numerical buffer) | No |
| `SciPy Diff. Evol. (3-sigma)` | `60.00 / 34.82 cm` | `50.00 W/m3` | `PASS` (0% margin buffer) | No |

### Engine Optimization Profile (`v0.1.0 -> v0.3.0`)

| Runtime Metric | v0.1.0 Baseline | v0.3.0 Verified | Factor |
| :--- | :---: | :---: | :---: |
| `SafeExpression` 4,096-pt grid (Müller-Brown / `g1`) | `117.11 ms` / `30.75 ms` | `1.894 ms` / `0.148 ms` | **`61.8x` / `207.8x` faster** |
| Stage 2 Escape evaluations (Müller-Brown) | `33,198` | `16,032` | **`-51.7%` evals** |
| Stage 4 GENESIS peak RAM (`tracemalloc`) | `32.88 MB` | `1.507 MB` | **`21.8x` lower RAM** |
| `d=10` multi-well escape (10 seeds) | `4/10` (med `-2.174`) | `6/10` (med `-8.067`) | **Escapes `d=10` traps** |

---

## 3. Method Family Comparison & Engineering Trade-Offs

| Capability / Dimension | **StrataCog** | Gradient / SQP (`SLSQP`, `IPOPT`) | Evolutionary (`NSGA-II`, `DE`) | Bayesian Opt. (`BoTorch / Ax`) | MBSE (`DOORS / SysML`) | Unconstrained LLM Agent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Escapes Non-Convex Local Basins** | **Yes** (4-level ladder) | No (`0%` from $M_B$) | Yes (population) | Yes (GP + EHVI) | None | Poor / random |
| **Sample Efficiency (Expensive PDE/MHD)** | Moderate (`O(10^2-10^3)`) | **Highest (local)** | Low (`O(10^3-10^4)`) | **Highest (global `<200` evals)** | N/A | Poor |
| **Strict `0` Accepted Cliff Violations** | **Enforced (Ray Back-Off)** | No | No | Surrogate only | N/A | No |
| **Native `k_sigma` Margin Cliffs** | **Built-In (`2.5 -> 3.0s`)** | Manual reformulation | Manual | GP variance (`UCB`) | Text-only | No |
| **Causal Memory + Cognitive Guard (`S1/S3`)** | **Yes (read-only + breaker)** | None | None | None | Manual | Unbounded drift |
| **Online Bifurcation Detection (`GENESIS`)** | **Yes (`C1 ∩ C2` + null rej.)** | None | None | None | None | No |
| **VCRM `SUSPECT` Audit + WORM Ledger** | **Native (SHA-256 chain)** | None | None | None | Partial (`DOORS` SUSPECT) | None |
| **Direct Safety-Class Actuation (`SIL-3`)** | **No (`SIC-2 Advisory Only`)** | No | No | No | Doc-only | Prohibited |

### Honest Trade-Offs & Recommended Hybrid Architecture
1. **When NOT to use StrataCog alone:** For ultra-expensive outer-loop shape optimization (e.g., 10+ minute 3D free-boundary VMEC/DESC or OpenMC transport runs during CDR `< 150` evaluations), **Multi-Objective Bayesian Optimization (`BoTorch / Ax MOBO`)** or adjoint gradient solvers find initial Pareto candidates in fewer expensive physics calls. Similarly, on smooth convex QP/NLP problems with thousands of variables, `IPOPT / SLSQP` converges quadratically in milliseconds.
2. **Recommended Fusion V-Cycle Pipeline:**
   - **CDR (`30%`):** Run `BoTorch/Ax MOBO` over reduced physics to chart the multi-objective Pareto front, then hand candidate points into **StrataCog** to lock baseline choices inside `2.5-sigma` cliffs.
   - **PDR (`60%`) -> FDR (`90%`) -> ORR (`100%`):** Execute **StrataCog** via `CallableObjective` / `CallableCliff` hooks (`k = 3.0 sigma`) to enforce `0` cliff violations, detect telemetry emergence, audit full-history `SUSPECT` closures, and seal WORM `provenance.jsonl` evidence packages — remaining strictly **`Non-SIC / SIC-2 Advisory`** outside deterministic `2oo3 SIL-3` hardware trip loops.

---

## 4. Reproducing All Benchmarks

```bash
python3 scripts/benchmark_vs_baselines.py
# Inspect machine-readable table + plot:
cat docs/assets/benchmark_vs_baselines.json
```
