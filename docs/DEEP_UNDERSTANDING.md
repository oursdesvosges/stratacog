# Deep Understanding of the 4-Stage `stratacog` Architecture

This document explains **why** each of the 4 stratified stages exists, **how** their underlying equations work, **how** they interact in a closed loop, and **how** to formulate any real-world problem into a `stratacog` configuration file.

---

## 0. Theoretical Lineage — Paul Jorion's Foundational Work

`stratacog` builds upon the conceptual architecture introduced by **Paul Jorion**:

- ***Principes des systèmes intelligents* (Masson, 1989) & ANELLA (*Associative Network with Emergent Logical and Learning Abilities*, BT *Connex*):** Demonstrated that logical chaining and syllogistic reasoning can emerge from an associative word universe governed by affective tension ($V_{\text{affect}}$), explicit distinction between content signifiers and syncategorems, and the dual **P-graph** topology where relation cell bodies enforce a single-signifier invariant and devalue traversed pathways after enunciation (**Stage 1**).
- **GENESIS Emergence Framework ([pauljorion.com](https://www.pauljorion.com)):** Explored the formal intersection $C_1 \cap C_2$ combining structural compression with cross-substrate coherence to identify emergent dynamical order prior to full stabilization (**Stage 4**).

`stratacog` couples these Jorion-inspired associative and emergence layers with a continuous constrained escape engine (**Stage 2**) and a read-only reflexive safety monitor (**Stage 3**).

---

## 1. Why Four Stratified Stages?

Single-paradigm solvers fail in predictable ways on real-world engineering, clinical, and dynamical systems:

1. **Pure symbolic graphs tunnel into loops** when a primary action saturates or repeats.
2. **Pure gradient descent gets trapped** in suboptimal local basins, oscillates across anisotropic saddle ridges, or steps into unsafe regions during aggressive restarts.
3. **Unmonitored autonomous loops drift or repeat indefinitely** under adversarial inputs, stress, or identical failing proposals.
4. **Pure statistical monitors mistake white noise for structure** or wait until steady-state stabilization before flagging a regime transition.

`stratacog` resolves these four failure modes by coupling four specialized layers with strict mathematical invariants between them.

```mermaid
flowchart LR
    CFG["YAML / TOML / JSON Config\n(Safe AST Expressions + Bounds)"] --> S1
    CFG --> S2
    CFG --> S3
    CFG --> S4

    S1["Stage 1: Memory (C1)\nDual P-Graph + Hebbian + L|C|R Stack"] -->|"Activation Vector\n& Causal Traces"| S3
    S2["Stage 2: Energy & Escape\nBasins + Saddles + Hard Cliffs"] -->|"Escaped Optimum\n& Trajectory"| S3
    S3["Stage 3: SAM Monitor (C2)\nRead-Only Bus + Cone + Breaker"] -->|"Loop-Break Recharge\n& Threshold Delta"| S1
    S1 --> S4
    S2 --> S4
    S3 --> S4["Stage 4: GENESIS (C1 ∩ C2)\nLZMA MDL + 7D Topology"]
    S4 --> OUT["5 Illustrations + report.md\n+ results.json + provenance.jsonl"]
```

---

## 2. Stage 1 — Associative Memory, Causal Routing & Fault-Tolerant Stack (`C1`)

Implemented in `stratacog/stages/stage1_memory.py`.

### 2.1 Dual P-Graph Topology & 1-Signifier Invariant
`DualPGraphANELLA` models **neuronal cell bodies (`RelationNode`)** whose outgoing axonal branches all carry the **exact same primary content signifier** (`carried_signifier`). Attempting to attach a second distinct signifier to the same cell body raises `DualTopologyConstraintError`.

- **Lexical Separation:** Tokens are partitioned into `CONTENT` words (carrying dynamic affective charge $q_w \in [0, 1]$) and `SYNCATEGOREM` connectors (`is`, `then`, `and`, `or`, `donc`, `implique`, etc., carrying zero affective charge and modulating structural compatibility $w_{\text{sync}} \in (0, 1]$).
- **Routing Law ($\arg\min V_{\text{affect}}$):** Each directed edge $i \to j$ has effective affective tension:
  $$V_{\text{affect}}^{(i \to j)} = \frac{T_{\text{base}}^{(i \to j)}}{\max(0.2,\, w_{\text{sync}})} + \bigl(1 - q_{\text{target}}\bigr) + P_{\text{discharge}}^{(i \to j)} + P_{\text{nonfunc}}$$
  where $P_{\text{nonfunc}} = 1.5$ if `is_functional == False`, else $0$. At each hop, winner-take-all selects $\arg\min_{j \notin \text{visited}} V_{\text{affect}}^{(i \to j)}$.
- **Post-Utterance Affect Devaluation:** Every traversed content word and edge is immediately discharged:
  $$q_w \leftarrow \max(0,\, q_w - r_{\text{discharge}}), \qquad P_{\text{discharge}}^{(i \to j)} \leftarrow P_{\text{discharge}}^{(i \to j)} + \Delta P_{\text{edge}}$$
  Consequently, a second stimulus on the same root concept automatically avoids the exhausted primary branch and **reroutes** through the lowest-tension adjacent fallback branch.
- **Selective Pruning & Degree Ceiling:** Non-functional or noisy edges (`utility_score < min_utility` or `base_tension > max_base_tension`) are pruned, and each node enforces `len(outgoing) <= max_out_degree`.

### 2.2 Three-Term Hebbian Assemblies & Global Threshold Regulation
`HebbianAssemblyNetwork` stores sparse $k$-of-$N$ binary patterns $x \in \{0, 1\}^N$ using the asymmetric 3-term correlation rule:
$$\Delta W = w_1 (x x^\top) - w_2 (x (1-x)^\top) - w_3 ((1-x) x^\top), \qquad \text{diag}(\Delta W) = 0, \quad w_1 > w_2, w_3 > 0.$$
During retrieval from partial cues, `GlobalThresholdRegulator` computes $\theta = \max\bigl(\theta_0 + g \max(0, n_{\text{prev}} - k),\; \rho \max_i h_i\bigr)$ and caps active neurons at `max_active`, preventing runaway assembly fusion even under 20% neuronal lesions (`lesion_neurons(0.20)`).

### 2.3 Three-Part Pushdown Attractor Store (`L | C | R`)
`PushdownAttractorStore` stores nested symbol sequences (including repeated symbols such as `["CHECK", "DOSE", "MONITOR", "DOSE"]`) in a $3Z$-neuron matrix partitioned into **Left (`r_{k-1}`)**, **Center (`code(X)`)**, and **Right (`r_k`)** zones. There is **no hidden Python stack list**: only the single neural pointer `current_top_r` is retained. Each `pop()` clamps `current_top_r` onto `R`, settles `(L, C)` via iterative inhibitory competition, reads symbol `X` from `C`, and updates `current_top_r <- L`.

---

## 3. Stage 2 — Multidimensional Energy Landscape & 4-Level Stochastic Escape

Implemented in `stratacog/stages/stage2_escape.py`.

### 3.1 Physical-to-Normalized Coordinate Scaling
`CoordinateScaler` maps each bounded physical variable $x_i \in [x_{i,\min}, x_{i,\max}]$ affinely into a canonical normalized cube $z_i \in [-3, +3]$:
$$z_i = 3\,\frac{x_i - m_i}{h_i}, \qquad m_i = \frac{x_{i,\min} + x_{i,\max}}{2}, \quad h_i = \frac{x_{i,\max} - x_{i,\min}}{2}.$$
This ensures universal escape hyperparameters (`lr`, `t_init`, `max_step`) work reliably across arbitrary physical units while objectives and constraints evaluate in true physical coordinates.

### 3.2 Landscape Components & Safe AST Expressions
Total energy at normalized state $z$ (when feasible) is:
$$E(z) = \frac{1}{2} c_{\text{conf}} \|z\|_2^2 + \sum_b E_{\text{basin}}^{(b)}(z) + \sum_s E_{\text{saddle}}^{(s)}(z) + E_{\text{obj}}(z) + \sum_k E_{\text{cliff}}^{(k)}(z)$$
- **Gaussian Basin:** $E_{\text{basin}}(z) = -d \exp\!\bigl(-\|z - c\|^2 / (2 w^2)\bigr)$.
- **Anisotropic Saddle:** $E_{\text{saddle}}(z) = \exp\!\bigl(-\|z - c\|^2 / (2 r^2)\bigr)\bigl(\frac{1}{2}\kappa_+ \|d_\perp\|^2 - \frac{1}{2}\kappa_- d_\parallel^2\bigr)$.
- **Algebraic Objective (`ExpressionObjective`):** Parsed via `ast.parse(..., mode="eval")` in `stratacog/safe_expr.py` (forbidding imports, attributes, lambdas, and non-math calls), evaluated at physical coordinates $x(z)$ with central finite-difference gradients.
- **Hard & Smooth Safety Cliffs (`PenaltyCliff` & `ExpressionCliff`):** Every cliff defines a signed clearance $c(z)$ where $c(z) \le 0$ is **strictly forbidden** ($E = +\infty$). Inside $0 < c(z) < m$ (safety margin), a smooth quadratic repulsive barrier $E_{\text{cliff}} = \frac{1}{2} k_{\text{stiff}} (m - c(z))^2$ pushes trajectories away from the boundary.

### 3.3 The 4-Level Graduated Escape Ladder
`TrappingDetector` inspects a sliding window of recent states for **stagnation** ($\text{Var}(z) < \tau_{\text{var}}$) or **saddle oscillation** (gradient-step reversal ratio $\ge \tau_{\text{flip}}$ or net path efficiency $< \tau_{\text{eff}}$). Noise escalates **only when trapped**:
1. **Level 0 (Deterministic Gradient Descent):** Fast local convergence inside convex regions.
2. **Level 1 (Stochastic Mini-Batch Gradient):** Subsamples non-cliff components while **always retaining 100% of safety cliffs**.
3. **Level 2 (Coordinate Dropout, 20%–50%):** Randomly masks coordinate gradient updates to break saddle symmetry.
4. **Level 3 (Inertial Basin-Hopping Simulated Annealing + Reheats):** Adds temperature-scaled isotropic momentum perturbations, short local relaxation (8 steps), Metropolis acceptance $p = \min(1, e^{-\Delta E / T})$, and geometric cooling with bounded reheats, followed by a **zero-temperature deterministic quench** with ray back-off.

Every proposed step passes through ray-back-off cliff projection, guaranteeing **`cliff_violations == 0`**.

---

## 4. Stage 3 — Reflexive Monitoring & Safety Governance (`SAM C2`)

Implemented in `stratacog/stages/stage3_sam.py`.

1. **Strict Read-Only Isolation:** Stage 1/2 emit immutable `C1Snapshot` records (`c1_activation.setflags(write=False)`).
2. **Quantized `uint8` Hyper-Embeddings:** `ContextualHyperEmbedder` projects `c1_activation`, blake2b-hashed active concepts, and `(user_valence, user_arousal)` through a sigmoid into a `uint8[0..255]` vector.
3. **Singular Identity Cone:** `SAMReflexiveLayer` updates its identity vector (`0.94 * current + 0.06 * delta`) and projects it onto a cone of cosine similarity $\ge 0.92$ around `anchor_identity` (safety cliff triggers if coherence $< 0.85$).
4. **3-Mode Behavioral Circuit Breaker:** Halts exact repeats (`A -> A -> A`), 2-turn ping-pongs (`A -> B -> A -> B`), and hyper-embedding stagnation ($\text{sim}_{\text{uint8}} \ge 0.96$) paired with concept lock, while blocking regex `SafetyPenaltyCliff` violations and triggering Stage 1 affect recharges (`pgraph.recharge_affect(0.65)`).

---

## 5. Stage 4 — GENESIS Emergence Supervisor ($C_1 \cap C_2$)

Implemented in `stratacog/stages/stage4_genesis.py`.

GENESIS enforces **5 mandatory priors** (`GenesisPriors`): generative exploration, bidirectional coupling, structural compression ($C_1$), energetic attractor preference, and cross-substrate validation.

- **Operational $C_1$ (LZMA Minimum Description Length):**
  $$C_1 = \max\!\left(0,\, 1 - \frac{|\text{LZMA}(\text{raw})|}{|\text{LZMA}(\text{shuffled})|}\right)$$
- **Operational $C_2$ (7D Scale-, Coordinate-, and Sign-Flip-Invariant Signature):** Extracts 7 dimensionless `[0, 1]` invariants from normalized $\text{PC1}$ and $\Delta \text{PC1}$: `lobe_persistence`, `bistable_balance`, `quadrant_persistence`, `rotational_circulation`, `transition_predictability`, `spectral_coherence`, and `outer_mass`.
- **Strict Timeout & Cross-Substrate Validation:** Terminates strictly within `max_iterations` (`TIMEOUT_NO_EMERGENCE` on noise), transfers the extracted `SymbolicKernel` to an independent second dynamical substrate (`Lorenz -> Duffing`, `Van der Pol -> Stuart-Landau`), and falsifies against white-noise null controls.

---

## 6. Problem Formulation Cookbook

Create a `.yaml`, `.toml`, or `.json` file with 6 blocks (`problem`, `variables`, `stage1`, `stage2`, `stage3`, `stage4`, `acceptance_criteria`) or generate a starter template directly:

```bash
stratacog init my_problem.yaml --template optimization
stratacog validate my_problem.yaml
stratacog solve my_problem.yaml --output-dir ./my_run
```
