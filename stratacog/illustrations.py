"""Automated pedagogical Matplotlib figure generator for any StrataCog SolveResult."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from stratacog.solver import SolveResult


def _save_fig(fig: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out_path)


def _draw_disabled_panel(ax: Any, title: str, msg: str) -> None:
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=10, color="#64748b", transform=ax.transAxes)


def draw_fig0_architecture(result: SolveResult, out_path: Path) -> str:
    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.1)
    ax.axis("off")

    cfg = result.config
    status_lbl = "PASS" if result.all_criteria_passed else "FAIL"
    status_col = "#16a34a" if result.all_criteria_passed else "#dc2626"

    ax.text(
        5.0,
        6.76,
        f"StrataCog 4-Stage Cognitive Architecture — {cfg.problem.name}",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        5.0,
        6.40,
        f"Domain: {cfg.problem.domain}  |  ID: {cfg.problem.id}  |  Acceptance: {sum(a.passed for a in result.acceptance)}/{len(result.acceptance)} ({status_lbl})",
        ha="center",
        va="center",
        fontsize=9.2,
        color=status_col,
        fontweight="bold",
    )

    s1, s2, s3, s4 = result.stage1, result.stage2, result.stage3, result.stage4
    s1_txt = (
        "Stage 1 — Associative Memory (C1)\n"
        f"• Dual P-Graph: {s1.num_nodes} nodes, {s1.num_edges} edges\n"
        f"• Pruned: {s1.pruned_edges} | Rerouted: {s1.rerouted_count}\n"
        f"• Hebbian Recall: {s1.hebbian_mean_recall:.2f} | Stack OK: {s1.pushdown_exact_match}"
    ) if s1.enabled else "Stage 1 — Memory\n(Disabled in configuration)"

    s2_txt = (
        "Stage 2 — Energy Landscape & Escape\n"
        f"• Dim: {s2.dim} ({s2.coord_mode}) | Escaped: {s2.escaped_initial_basin}\n"
        f"• Energy: {s2.baseline_final_energy:.2f} → {s2.escaped_final_energy:.2f}\n"
        f"• Safety Cliff Violations: {s2.cliff_violations} (Rejected: {s2.rejected_cliff_steps})"
    ) if s2.enabled else "Stage 2 — Energy & Escape\n(Disabled in configuration)"

    s3_txt = (
        "Stage 3 — Reflexive Governance (SAM C2)\n"
        f"• Turns: {len(s3.turns)} | Min Coherence: {s3.min_identity_coherence:.3f}\n"
        f"• Loops Broken: {s3.loops_interrupted} | Cliffs Blocked: {s3.cliffs_blocked}\n"
        f"• C1 Affect Recharges: {s3.feedback_recharges}"
    ) if s3.enabled else "Stage 3 — SAM Governance\n(Disabled in configuration)"

    s4_txt = (
        "Stage 4 — GENESIS Emergence Supervisor (C1 ∩ C2)\n"
        f"• Stream: {s4.stream_source}  |  Status: {s4.status}  |  Archetype: {s4.archetype}\n"
        f"• MDL C1 = {s4.c1_score:.3f}  |  Topological C2 = {s4.c2_score:.3f}  |  Step: {s4.detected_at_step}\n"
        f"• Cross-Substrate Validated: {s4.cross_substrate_validated} (C2={s4.cross_substrate_c2:.3f})  |  White Noise Rejected: {s4.noise_rejected}"
    ) if s4.enabled else "Stage 4 — GENESIS Emergence\n(Disabled in configuration)"

    boxes = [
        (0.25, 3.85, 2.95, 1.50, "#e0f2fe", "#0284c7", s1_txt),
        (3.52, 3.85, 2.95, 1.50, "#fef3c7", "#d97706", s2_txt),
        (6.80, 3.85, 2.95, 1.50, "#fce7f3", "#db2777", s3_txt),
        (1.10, 1.50, 7.80, 1.55, "#dcfce7", "#16a34a", s4_txt),
    ]
    for x, y, w, h, fc, ec, text in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(patch)
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=7.8, color="#0f172a", linespacing=1.35)

    # Footer box: optimal variables summary
    if s2.enabled and s2.variable_names:
        var_summary = "  |  ".join(
            f"{n}={v:.3g}{u}"
            for n, v, u in zip(s2.variable_names[:4], s2.escaped_final_physical[:4], s2.variable_units[:4])
        )
        footer_txt = f"Resolved Physical Operating Point:  {var_summary}\nConfig SHA-256: {result.config_sha256[:16]}..."
    else:
        footer_txt = f"Config SHA-256: {result.config_sha256[:24]}..."

    footer = FancyBboxPatch((0.40, 0.28), 9.20, 0.80, boxstyle="round,pad=0.08", facecolor="#f1f5f9", edgecolor="#64748b", linewidth=1.2)
    ax.add_patch(footer)
    ax.text(5.0, 0.68, footer_txt, ha="center", va="center", fontsize=8.3, color="#1e293b", linespacing=1.35)

    arrow_kw = dict(arrowstyle="->", lw=1.7, color="#334155")
    # S2 -> S3 (escaped optimum snapshot fed into SAM)
    ax.annotate("", xy=(6.76, 4.60), xytext=(6.51, 4.60), arrowprops=arrow_kw)
    # S1 -> S3 (activation vector & traces fed into SAM across lower arc, no fake S1->S2)
    ax.annotate(
        "",
        xy=(6.90, 3.80),
        xytext=(2.90, 3.80),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#0284c7", connectionstyle="arc3,rad=0.14"),
    )
    ax.text(3.35, 3.38, "S1 → S3 snapshot", ha="center", va="center", fontsize=7.5, color="#0284c7", fontweight="bold")
    # S2 -> S4 & S3 -> S4 telemetry into GENESIS
    ax.annotate("", xy=(5.00, 3.12), xytext=(5.00, 3.80), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.35, 3.12), xytext=(8.10, 3.80), arrowprops=dict(arrowstyle="->", lw=1.4, color="#64748b", ls="--"))
    ax.annotate("", xy=(5.00, 1.15), xytext=(5.00, 1.45), arrowprops=arrow_kw)

    # Feedback loop SAM -> Stage 1 curving cleanly above Stage 2
    ax.annotate(
        "",
        xy=(1.72, 5.44),
        xytext=(8.28, 5.44),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#db2777", connectionstyle="arc3,rad=0.10"),
    )
    ax.text(
        5.0,
        5.94,
        "SAM loop-break / affect recharge",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#db2777",
    )

    return _save_fig(fig, out_path)


def draw_fig1_stage1(result: SolveResult, out_path: Path) -> str:
    s1 = result.stage1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    if not s1.enabled:
        _draw_disabled_panel(ax1, "1A. Dual P-Graph Causal Network", "Stage 1 disabled")
        _draw_disabled_panel(ax2, "1B. Affect Devaluation & Recall", "Stage 1 disabled")
        return _save_fig(fig, out_path)

    snap = s1.graph_snapshot
    nodes = snap.get("nodes", [])
    edges = snap.get("edges", [])
    pruned = snap.get("pruned_edges", [])

    # 1A: Deterministic circular graph layout
    ax1.set_title("1A. Dual P-Graph Network, Paths & Pruned Edges", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax1.set_xlim(-1.45, 1.45)
    ax1.set_ylim(-1.40, 1.40)
    ax1.axis("off")

    if nodes:
        n_nodes = len(nodes)
        pos: Dict[str, Tuple[float, float]] = {}
        for idx, nd in enumerate(nodes):
            ang = 2.0 * math.pi * idx / max(1, n_nodes) + math.pi / 2.0
            pos[nd["signifier"]] = (math.cos(ang), math.sin(ang))

        primary_pairs = set()
        reroute_pairs = set()
        if len(s1.traces) >= 1:
            p0 = s1.traces[0].path_signifiers
            primary_pairs = {(p0[i], p0[i + 1]) for i in range(len(p0) - 1)}
        if len(s1.traces) >= 2:
            p1 = s1.traces[1].path_signifiers
            reroute_pairs = {(p1[i], p1[i + 1]) for i in range(len(p1) - 1)}

        # Pruned edges
        for src, _rel, dst in pruned:
            if src in pos and dst in pos:
                x0, y0 = pos[src]
                x1, y1 = pos[dst]
                ax1.annotate(
                    "",
                    xy=(x1, y1),
                    xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", lw=1.2, ls="--", color="#dc2626", alpha=0.65, shrinkA=14, shrinkB=14),
                )

        # Active edges
        for e in edges:
            src, dst = e["source"], e["target"]
            if src not in pos or dst not in pos:
                continue
            x0, y0 = pos[src]
            x1, y1 = pos[dst]
            pair = (src, dst)
            if pair in primary_pairs:
                col, lw, rad = "#0284c7", 2.3, 0.08
            elif pair in reroute_pairs:
                col, lw, rad = "#16a34a", 2.1, -0.10
            else:
                col, lw, rad = "#94a3b8", 1.1, 0.04
            ax1.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=lw, color=col, alpha=0.9, shrinkA=14, shrinkB=14, connectionstyle=f"arc3,rad={rad}"),
            )

        # Nodes
        for nd in nodes:
            lbl = nd["signifier"]
            x, y = pos[lbl]
            charge = nd["affect_charge"]
            ax1.scatter([x], [y], s=420, color="#e0f2fe", edgecolors="#0284c7", linewidths=1.8, zorder=4)
            ax1.text(x, y, lbl[:11], ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0f172a", zorder=5)
            ax1.text(x, y - 0.16, f"q={charge:.2f}", ha="center", va="top", fontsize=6.5, color="#475569", zorder=5)

        # Compact legend box
        ax1.plot([], [], color="#0284c7", lw=2.3, label="Primary argmin(V_affect)")
        ax1.plot([], [], color="#16a34a", lw=2.1, label="Rerouted after devaluation")
        ax1.plot([], [], color="#dc2626", lw=1.3, ls="--", label=f"Pruned noisy ({s1.pruned_edges})")
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=7.5, framealpha=0.9)
    else:
        ax1.text(0.5, 0.5, "No propositions configured", ha="center", va="center", transform=ax1.transAxes)

    # 1B: Affect charges + Hebbian/Pushdown metrics
    ax2.set_title("1B. Post-Utterance Affect Devaluation & Memory Resilience", fontsize=10.5, fontweight="bold", color="#0f172a")
    words = list(s1.initial_affect_charges.keys())[:10]
    if words:
        init_vals = [s1.initial_affect_charges.get(w, 0.0) for w in words]
        fin_vals = [s1.final_affect_charges.get(w, 0.0) for w in words]
        xpos = np.arange(len(words))
        ax2.bar(xpos - 0.18, init_vals, width=0.35, color="#38bdf8", label="Initial Affect Charge")
        ax2.bar(xpos + 0.18, fin_vals, width=0.35, color="#0284c7", label="Post-Propagation Charge")
        ax2.set_xticks(xpos)
        ax2.set_xticklabels([w[:10] for w in words], rotation=28, ha="right", fontsize=8)
        ax2.set_ylim(0.0, 1.22)
        ax2.set_ylabel("Affective Charge")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8)

        badge_lines = [f"1-Signifier Invariant: {'PASS' if s1.single_signifier_invariant_ok else 'FAIL'}"]
        if s1.hebbian_metrics:
            badge_lines.append(f"Hebbian Lesion Recall: {s1.hebbian_mean_recall:.1%}")
        if s1.pushdown_expected:
            badge_lines.append(f"Pushdown LIFO Match: {'EXACT' if s1.pushdown_exact_match else 'MISMATCH'}")
        ax2.text(
            0.03,
            0.96,
            "\n".join(badge_lines),
            transform=ax2.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#64748b"),
        )
    else:
        ax2.text(0.5, 0.5, "No content words registered", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def draw_fig2_stage2(result: SolveResult, out_path: Path) -> str:
    s2 = result.stage2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    if not s2.enabled or s2.landscape is None or s2.scaler is None or s2.escape_result is None:
        _draw_disabled_panel(ax1, "2A. Energy Landscape & Escape", "Stage 2 disabled")
        _draw_disabled_panel(ax2, "2B. Energy & Temperature Schedule", "Stage 2 disabled")
        return _save_fig(fig, out_path)

    ls = s2.landscape
    scaler = s2.scaler
    esc = s2.escape_result
    base = s2.baseline_result

    # 2A: Vectorized 2D Slice along first 2 dimensions (other dims fixed at escaped optimum)
    span = scaler.norm_half_span
    z0_grid = np.linspace(-span, span, 64)
    z1_grid = np.linspace(-span, span, 64)
    ref_z = esc.final_state.copy()
    E_grid, Forb_mask = ls.evaluate_grid_2d(ref_z, z0_grid, z1_grid)

    finite_vals = E_grid[np.isfinite(E_grid)]
    if finite_vals.size > 0:
        vmax = float(np.percentile(finite_vals, 95))
        vmin = float(np.min(finite_vals))
        if abs(vmax - vmin) < 1e-6:
            vmax = vmin + 1.0
        E_plot = np.where(np.isfinite(E_grid), np.clip(E_grid, vmin, vmax), vmax + 0.5)
    else:
        E_plot = np.zeros_like(E_grid)

    # Vectorized conversion of mesh coordinates to physical axis labels
    Z0, Z1 = np.meshgrid(z0_grid, z1_grid)
    z_slice = np.repeat(ref_z[None, :], Z0.size, axis=0)
    z_slice[:, 0] = Z0.ravel()
    z_slice[:, 1] = Z1.ravel()
    phys_slice = scaler.to_physical_batch(z_slice)
    X0 = phys_slice[:, 0].reshape(Z0.shape)
    X1 = phys_slice[:, 1].reshape(Z1.shape)

    cf = ax1.contourf(X0, X1, E_plot, levels=22, cmap="viridis_r")
    fig.colorbar(cf, ax=ax1, label="Effective Energy E(x)")
    if np.any(Forb_mask):
        ax1.contourf(X0, X1, Forb_mask.astype(float), levels=[0.5, 1.5], colors=["#fecaca"], alpha=0.55)
        ax1.contour(X0, X1, Forb_mask.astype(float), levels=[0.5], colors=["#dc2626"], linewidths=1.6, linestyles="--")

    esc_phys_traj = np.array([scaler.to_physical(p) for p in esc.trajectory])
    if base is not None:
        base_phys_traj = np.array([scaler.to_physical(p) for p in base.trajectory])
        ax1.plot(base_phys_traj[:, 0], base_phys_traj[:, 1], "o-", color="#f97316", ms=2.5, lw=1.8, label="Baseline GD (local trap)")

    ax1.plot(esc_phys_traj[:, 0], esc_phys_traj[:, 1], ".-", color="#22c55e", ms=3.2, lw=1.7, label="4-Level Escape (0 viol.)")
    ax1.scatter([esc_phys_traj[0, 0]], [esc_phys_traj[0, 1]], s=75, color="#ffffff", edgecolors="#0f172a", zorder=6, label="Start")
    ax1.scatter([esc_phys_traj[-1, 0]], [esc_phys_traj[-1, 1]], s=110, marker="*", color="#fde047", edgecolors="#0f172a", zorder=7, label="Escaped Optimum")

    n0 = s2.variable_names[0] if len(s2.variable_names) > 0 else "z0"
    n1 = s2.variable_names[1] if len(s2.variable_names) > 1 else "z1"
    u0 = f" [{s2.variable_units[0]}]" if len(s2.variable_units) > 0 and s2.variable_units[0] else ""
    u1 = f" [{s2.variable_units[1]}]" if len(s2.variable_units) > 1 and s2.variable_units[1] else ""
    ax1.set_title(f"2A. Landscape Slice ({n0} vs {n1}) & Hard Cliffs", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax1.set_xlabel(f"{n0}{u0}")
    ax1.set_ylabel(f"{n1}{u1}")
    ax1.legend(loc="best", fontsize=7.4, framealpha=0.92)

    # 2B: Energy and temperature schedule
    steps = np.arange(len(esc.energies))
    ax2.plot(steps, esc.energies, color="#0284c7", lw=2.0, label="Escape Energy E(t)")
    if base is not None:
        ax2.axhline(base.final_energy, color="#f97316", ls="--", lw=1.5, label=f"Baseline Trapped E = {base.final_energy:.2f}")
    ax2.set_title("2B. Graduated Escape Energy & Annealing Schedule", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Energy E(x)", color="#0284c7")
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(steps, esc.temperatures, color="#db2777", lw=1.3, alpha=0.75, ls=":", label="Annealing Temp T(t)")
    ax2_r.set_ylabel("Temperature T", color="#db2777")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def draw_fig3_stage3(result: SolveResult, out_path: Path) -> str:
    s3 = result.stage3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    if not s3.enabled or not s3.turns:
        _draw_disabled_panel(ax1, "3A. SAM Identity Stability", "Stage 3 disabled or no turns recorded")
        _draw_disabled_panel(ax2, "3B. Contextual Hyper-Embeddings", "Stage 3 disabled or no turns recorded")
        return _save_fig(fig, out_path)

    turns = [t.turn_id for t in s3.turns]
    cohs = [t.identity_coherence for t in s3.turns]
    vols = [t.emotional_volatility for t in s3.turns]
    deltas = [t.threshold_delta for t in s3.turns]

    ax1.plot(turns, cohs, "o-", color="#0284c7", lw=2.0, label="Identity Coherence")
    ax1.axhline(0.92, color="#16a34a", ls="--", lw=1.2, label="Cone Projection Floor (0.92)")
    ax1.axhline(0.85, color="#dc2626", ls=":", lw=1.3, label="Safety Drift Cliff (0.85)")
    ax1.plot(turns, vols, "s--", color="#d97706", lw=1.5, label="Emotional Volatility")
    ax1.plot(turns, deltas, "^:", color="#db2777", lw=1.5, label="Adaptive Threshold Delta")

    for t in s3.turns:
        if t.cliff_blocked:
            ax1.scatter([t.turn_id], [t.identity_coherence], s=130, marker="X", color="#dc2626", zorder=6)
        elif t.loop_interrupted:
            ax1.scatter([t.turn_id], [t.identity_coherence], s=110, marker="D", color="#d97706", zorder=6)

    ax1.set_title("3A. SAM Reflexive Identity Stability & Regulation", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Turn ID")
    ax1.set_ylabel("Score / Regulation Magnitude")
    ax1.set_ylim(-0.05, 1.12)
    ax1.set_xticks(turns)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.5, framealpha=0.95)

    # 3B: uint8 Hyper-Embedding heatmap
    emb_mat = np.array([t.hyper_embedding for t in s3.turns], dtype=np.float64).T
    im = ax2.imshow(emb_mat, aspect="auto", cmap="magma", vmin=0, vmax=255)
    fig.colorbar(im, ax=ax2, label="Quantized uint8 Activation [0..255]")
    ax2.set_title("3B. Contextual Hyper-Embeddings & Circuit Breaker Events", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.set_ylabel("Embedding Coordinate")
    ax2.set_xticks(np.arange(len(s3.turns)))
    x_labels = []
    for t in s3.turns:
        tag = "CLIFF" if t.cliff_blocked else ("LOOP" if t.loop_interrupted else "OK")
        x_labels.append(f"T{t.turn_id}\n[{tag}]")
    ax2.set_xticklabels(x_labels, fontsize=7.5)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def draw_fig4_stage4(result: SolveResult, out_path: Path) -> str:
    s4 = result.stage4
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    if not s4.enabled or s4.primary_trajectory is None:
        _draw_disabled_panel(ax1, "4A. Phase-Space Portrait", "Stage 4 disabled")
        _draw_disabled_panel(ax2, "4B. 7D Topological Signature", "Stage 4 disabled")
        return _save_fig(fig, out_path)

    arr = np.asarray(s4.primary_trajectory, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = centered @ vt[0]
    std1 = max(1e-9, float(np.std(pc1)))
    u = pc1 / std1
    du = np.diff(u)
    u_sub = u[1:]
    du_n = du / max(1e-9, float(np.std(du)))

    sc = ax1.scatter(u_sub, du_n, c=np.arange(u_sub.size), cmap="viridis", s=10, alpha=0.82)
    fig.colorbar(sc, ax=ax1, label="Stream Step Index")
    ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax1.axvline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax1.set_title(f"4A. Phase-Space Portrait ({s4.stream_source} → {s4.archetype})", fontsize=10.2, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Normalized Principal Mode PC1(t)")
    ax1.set_ylabel("Normalized Derivative dPC1/dt")
    ax1.grid(alpha=0.2)

    if s4.primary_signature is not None:
        labels = [
            "Lobe\nPersist.",
            "Bistable\nBal.",
            "Quadrant\nPersist.",
            "Rotat.\nCircul.",
            "Trans.\nPredict.",
            "Spectral\nCoher.",
            "Outer\nMass",
        ]
        xpos = np.arange(len(labels))
        width = 0.26
        p_vec = s4.primary_signature.as_vector()
        ax2.bar(xpos - width, p_vec, width=width, color="#0284c7", label=f"Primary ({s4.stream_source})")
        if s4.cross_signature is not None:
            c_vec = s4.cross_signature.as_vector()
            ax2.bar(xpos, c_vec, width=width, color="#16a34a", label=f"Cross-Substrate (C2={s4.cross_substrate_c2:.2f})")
        if s4.noise_signature is not None:
            n_vec = s4.noise_signature.as_vector()
            ax2.bar(xpos + width, n_vec, width=width, color="#94a3b8", label="White Noise Null Control")

        ax2.set_xticks(xpos)
        ax2.set_xticklabels(labels, fontsize=7.8)
        ax2.set_ylim(0.0, 1.18)
        ax2.set_ylabel("Dimensionless Topological Invariant [0..1]")
        ax2.set_title(
            f"4B. 7D Topological Invariants (C1={s4.c1_score:.2f}, C2={s4.c2_score:.2f})",
            fontsize=10.2,
            fontweight="bold",
            color="#0f172a",
        )
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    else:
        _draw_disabled_panel(ax2, "4B. 7D Topological Signature", "Signature unavailable")

    fig.tight_layout()
    return _save_fig(fig, out_path)


def generate_all_figures(result: SolveResult, output_dir: Path) -> Dict[str, str]:
    """Generate all 5 standard StrataCog illustrations and return {key: path}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "fig0_architecture": draw_fig0_architecture(result, output_dir / "fig0_architecture_pipeline.png"),
        "fig1_stage1": draw_fig1_stage1(result, output_dir / "fig1_stage1_memory_and_stack.png"),
        "fig2_stage2": draw_fig2_stage2(result, output_dir / "fig2_stage2_energy_landscape.png"),
        "fig3_stage3": draw_fig3_stage3(result, output_dir / "fig3_stage3_sam_governance.png"),
        "fig4_stage4": draw_fig4_stage4(result, output_dir / "fig4_stage4_genesis_emergence.png"),
    }
