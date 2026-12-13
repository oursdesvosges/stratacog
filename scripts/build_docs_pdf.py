"""Build publication-grade PDF documentation from StrataCog Markdown files."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import List, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"

_MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n.*?\n```", re.DOTALL)
_CODE_OR_MATH_RE = re.compile(r"(```[\s\S]*?```|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|`[^`\n]+`)")

_BENCHMARK_APPENDIX = """
---

## 7. Published Benchmark Illustrations

![Muller-Brown (1979) Local Trap Escape](docs/assets/fig2_muller_brown_1979.png){ width=96% }

![Three-Bar Truss (Ray & Saini, 2001) Constrained Optimum](docs/assets/fig2_three_bar_truss_2001.png){ width=96% }
"""


def _sanitize_math_segment(seg: str) -> str:
    return (
        seg.replace("∩", r"\cap ")
        .replace("→", r"\rightarrow ")
        .replace("≥", r"\ge ")
        .replace("≤", r"\le ")
        .replace("×", r"\times ")
        .replace("σ", r"\sigma ")
        .replace("γ", r"\gamma ")
        .replace("µ", r"\mu ")
        .replace("μ", r"\mu ")
    )


def _sanitize_code_segment(seg: str) -> str:
    return (
        seg.replace("∩", "intersect")
        .replace("→", "->")
        .replace("≥", ">=")
        .replace("≤", "<=")
        .replace("—", "--")
        .replace("–", "-")
        .replace("σ", "sigma")
        .replace("γ", "gamma")
        .replace("µ", "u")
        .replace("μ", "u")
    )


def _sanitize_prose_segment(seg: str) -> str:
    return (
        seg.replace("∩", r"$\cap$")
        .replace("→", r"$\rightarrow$")
        .replace("≥", r"$\ge$")
        .replace("≤", r"$\le$")
        .replace("×", r"$\times$")
        .replace("σ", r"$\sigma$")
        .replace("γ", r"$\gamma$")
        .replace("µ", r"$\mu$")
        .replace("μ", r"$\mu$")
        .replace("—", "---")
        .replace("–", "--")
    )


def _preprocess_markdown(md_text: str, append_benchmarks: bool = False) -> Tuple[str, str]:
    """Extract H1 title and convert Markdown safely for pdflatex."""
    lines = md_text.splitlines()
    title = "StrataCog Documentation"
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip().replace("`", "")
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines.pop(0)
    body = "\n".join(lines) + "\n"

    body = _MERMAID_BLOCK_RE.sub(
        "![StrataCog 4-Stage Closed-Loop Architecture](docs/assets/fig0_architecture_pipeline.png){ width=96% }",
        body,
    )
    if append_benchmarks:
        body = body.rstrip() + "\n\n" + _BENCHMARK_APPENDIX.lstrip()

    parts: List[str] = []
    last_idx = 0
    for match in _CODE_OR_MATH_RE.finditer(body):
        if match.start() > last_idx:
            parts.append(_sanitize_prose_segment(body[last_idx : match.start()]))
        tok = match.group(0)
        if tok.startswith("$"):
            parts.append(_sanitize_math_segment(tok))
        else:
            parts.append(_sanitize_code_segment(tok))
        last_idx = match.end()
    if last_idx < len(body):
        parts.append(_sanitize_prose_segment(body[last_idx:]))

    return title, "".join(parts)


def build_pdf(
    src_md: Path,
    out_pdf: Path,
    append_benchmarks: bool = False,
    toc: bool = True,
) -> Path:
    """Compile a single Markdown file to PDF sequentially via pandoc + pdflatex."""
    if shutil.which("pandoc") is None or shutil.which("pdflatex") is None:
        raise RuntimeError("Both 'pandoc' and 'pdflatex' are required to build PDF docs.")

    title, processed = _preprocess_markdown(
        src_md.read_text(encoding="utf-8"),
        append_benchmarks=append_benchmarks,
    )

    with tempfile.TemporaryDirectory(prefix="stratacog_pdf_") as tmp_dir:
        staged_md = Path(tmp_dir) / src_md.name
        staged_md.write_text(processed, encoding="utf-8")

        cmd = [
            "pandoc",
            str(staged_md),
            "--from=markdown+tex_math_dollars+pipe_tables+fenced_code_blocks",
            "--pdf-engine=pdflatex",
            f"--resource-path={REPO_ROOT}:{DOCS_DIR}",
            "-M",
            f"title={title}",
            "-M",
            "author=StrataCog Contributors",
            "-M",
            "date=2026-12-12",
            "-V",
            "documentclass=article",
            "-V",
            "fontsize=10pt",
            "-V",
            "geometry:margin=2.2cm",
            "-V",
            "colorlinks=true",
            "-V",
            "linkcolor=blue",
            "-V",
            "urlcolor=blue",
            "-o",
            str(out_pdf),
        ]
        if toc:
            cmd.insert(3, "--toc")

        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))

    return out_pdf


def build_motivation_pdf(out_pdf: Path) -> Path:
    """Compile a 3-page publication-grade executive Motivation PDF directly via pdflatex."""
    assets = DOCS_DIR / "assets"
    tex_src = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[a4paper,margin=1.35cm,top=1.65cm,bottom=1.45cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{tabularx}
\usepackage{booktabs}
\usepackage{enumitem}
\usepackage{tcolorbox}
\usepackage{fancyhdr}
\tcbuselibrary{skins}
\definecolor{scnavy}{HTML}{0F172A}
\definecolor{scblue}{HTML}{1D4ED8}
\definecolor{scslate}{HTML}{334155}
\definecolor{scbg}{HTML}{F8FAFC}
\definecolor{scgreen}{HTML}{166534}
\definecolor{scred}{HTML}{B91C1C}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\scriptsize\color{scslate}\textbf{STRATACOG -- MOTIVATION, VISION \& DESIGN PHILOSOPHY}}
\fancyhead[R]{\scriptsize\color{scnavy}\textbf{v0.3.0 EXECUTIVE BRIEF}}
\fancyfoot[L]{\scriptsize\color{scslate}Cognitive Optimization, Reflexive Governance \& Nuclear V-Cycle Assurance}
\fancyfoot[R]{\scriptsize\color{scslate}Page \thepage\ of 3}
\renewcommand{\headrulewidth}{0.4pt}
\begin{document}

\begin{tcolorbox}[colback=scnavy,colframe=scnavy,arc=2pt,left=8pt,right=8pt,top=6pt,bottom=6pt]
{\Large\color{white}\textbf{WHY STRATACOG EXISTS: MOTIVATION \& VISION}}\\[2pt]
{\footnotesize\color{cyan!30!white}Bridging Paul Jorion's Associative Cognitive Architectures, Safe Constrained Escape, and Tamper-Evident Nuclear V-Cycle Verification}
\end{tcolorbox}\vspace{5pt}

\noindent\begin{tabularx}{\textwidth}{@{}XXXX@{}}
\begin{tcolorbox}[colback=scbg,colframe=scnavy,boxrule=0.8pt,arc=2pt,left=4pt,right=4pt,top=4pt,bottom=4pt,equal height group=mkpi]
\raggedright{\scriptsize\color{scslate}\textbf{Global Basin Escape}}\\[2pt]
{\normalsize\color{scnavy}\textbf{100\% (5/5 Seeds)}}\\[1pt]
{\tiny\color{scgreen}\textbf{M-B 1979 vs 0\% L-BFGS-B/SLSQP}}
\end{tcolorbox} &
\begin{tcolorbox}[colback=scbg,colframe=scnavy,boxrule=0.8pt,arc=2pt,left=4pt,right=4pt,top=4pt,bottom=4pt,equal height group=mkpi]
\raggedright{\scriptsize\color{scslate}\textbf{Hard Cliff Invariant}}\\[2pt]
{\normalsize\color{scnavy}\textbf{0 Unsafe States}}\\[1pt]
{\tiny\color{scgreen}\textbf{Ray Back-Off vs 6--38 SciPy Probes}}
\end{tcolorbox} &
\begin{tcolorbox}[colback=scbg,colframe=scnavy,boxrule=0.8pt,arc=2pt,left=4pt,right=4pt,top=4pt,bottom=4pt,equal height group=mkpi]
\raggedright{\scriptsize\color{scslate}\textbf{VCRM \& WORM Ledger}}\\[2pt]
{\normalsize\color{scnavy}\textbf{26/26 (0 Suspects)}}\\[1pt]
{\tiny\color{scgreen}\textbf{SHA-256 Chain | 0.0 ORR Drift}}
\end{tcolorbox} &
\begin{tcolorbox}[colback=scbg,colframe=scnavy,boxrule=0.8pt,arc=2pt,left=4pt,right=4pt,top=4pt,bottom=4pt,equal height group=mkpi]
\raggedright{\scriptsize\color{scslate}\textbf{Licensing Boundary}}\\[2pt]
{\normalsize\color{scnavy}\textbf{SIC-2 Advisory Only}}\\[1pt]
{\tiny\color{scgreen}\textbf{Air-Gapped from 2oo3 SIL-3 RPS}}
\end{tcolorbox}
\end{tabularx}\vspace{5pt}

\section*{1. The Core Engineering Chasm That Motivated StrataCog}
High-stakes engineering---from commercial nuclear fusion reactors to grid microgrids and clinical decision support---suffers from a widening chasm between \textbf{how designs are optimized} and \textbf{how safety authorities certify them}. Four structural failures repeat across real-world programs:
\begin{itemize}[leftmargin=1.4em,itemsep=2.5pt]
\item \textbf{Nominal-Mean Optimism Collapses Under $3\sigma$ Tolerances:} Standard SQP/quasi-Newton solvers push right onto deterministic constraint corners. Once machining scatter, OpenMC Monte Carlo noise, or $3\sigma$ material variability is enforced at PDR/FDR, margins invert overnight (e.g., \texttt{SLSQP Nominal Mean} hit \texttt{61.42 W/m$^3$ \textgreater{} 50 W/m$^3$} on our $3\sigma$ fusion blanket benchmark).
\item \textbf{Trapped Explorers \& Unsafe Intermediate States:} Local gradient solvers trap permanently in shallow minima (\texttt{0\%} hit rate on M\"uller \& Brown from $M_B$), whereas evolutionary and SQP solvers step directly into infeasible states (\texttt{6--38} unsafe probes on Three-Bar Truss) that crash brittle FEA, MHD, or thermal kernels.
\item \textbf{Stale VCRM Sign-Offs \& Broken Pedigree:} Across multi-year V-cycles (\texttt{CDR -> PDR -> FDR -> ORR}), green checkmarks copied past changed requirements create untraceable \texttt{SUSPECT} closures and drifting CAD/BOM/safety tables.
\item \textbf{The AI Certification Paradox:} Nuclear standards (\texttt{ASNR}, \texttt{BASE}, \texttt{KTA 3501}, \texttt{IEC 61513}) ban stochastic or neural logic inside Safety-Important Class 1 (\texttt{SIC-1}) trip paths---requiring any cognitive framework to stay strictly \textbf{air-gapped} outside deterministic hardware protection.
\end{itemize}

\begin{center}
\includegraphics[width=0.95\textwidth,height=9.2cm,keepaspectratio]{__FIG0__}\\[3pt]
{\scriptsize\textit{Figure 1: Stratified 4-Stage Architecture uniting Paul Jorion's associative P-graph and GENESIS emergence with constrained escape, reflexive SAM governance, and SHA-256 WORM provenance.}}
\end{center}

\newpage
\section*{2. Intellectual Lineage \& Stratified Architecture}
Rather than forcing one monolithic solver to handle symbolic routing, non-convex constrained escape, reflexive safety, and regime discovery, StrataCog draws upon \textbf{Paul Jorion} (\textit{Principes des syst\`emes intelligents}, 1989; \textbf{ANELLA / P-graph}; \textbf{GENESIS}), \textbf{Pulverm\"uller et al.} (Hebbian cell assemblies), and \textbf{Wales \& Doye} (Basin-Hopping) across strictly coupled invariants:

\begingroup\scriptsize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}
\noindent\begin{tabularx}{\textwidth}{|p{2.4cm}|>{\raggedright\arraybackslash}p{4.3cm}|>{\raggedright\arraybackslash}X|}
\hline
\rowcolor{scnavy!12} \textbf{Layer} & \textbf{Intellectual Lineage} & \textbf{Enforced Mathematical / Safety Invariant} \\ \hline
\textbf{Stage 1 (\texttt{C1})} & Jorion ANELLA dual P-graph; Pulverm\"uller Hebbian \& \texttt{L|C|R} stack & \texttt{1}-signifier-per-cell-body; post-utterance affect devaluation forces fallback routing; \texttt{100\%} recall under \texttt{20\%} lesion. \\ \hline
\textbf{Stage 2 (Escape)} & Normalized Basin-Hopping + quadratic barrier + ray back-off & \textbf{\texttt{cliff\_violations == 0}} ($\alpha \in \{0.5, 0.25, 0.1\}$); $61.8\times$--$207.8\times$ vectorized AST math; native $k_\sigma$ (\texttt{2.5 -> 3.0}) cliffs. \\ \hline
\textbf{Stage 3 (\texttt{SAM C2})} & Second-order cybernetics \& reflexive oversight & Read-only \texttt{C1Snapshot}; identity cone $\ge 0.92$; 3-mode loop/ping-pong circuit breaker + Stage 1 affect recharge. \\ \hline
\textbf{Stage 4 (\texttt{GENESIS})} & Jorion $C_1 \cap C_2$ emergence prior to steady-state stabilization & LZMA2 MDL compression ($C_1$) $\cap$ 7D scale/sign-invariant topology ($C_2$) + cross-substrate transfer \& white-noise rejection. \\ \hline
\textbf{Governance} & Nuclear V-cycle Configuration Control & Tamper-evident \texttt{provenance.jsonl} (\texttt{os.fsync()} SHA-256 chain) + full-history \texttt{audit\_suspect\_closures()}. \\ \hline
\end{tabularx}
\endgroup\vspace{6pt}

\section*{3. Empirical Proof vs. Classical \& Global Optimizers}
Head-to-head comparison via \texttt{scripts/benchmark\_vs\_baselines.py} (\texttt{docs/assets/benchmark\_vs\_baselines.json}):
\begin{itemize}[leftmargin=1.4em,itemsep=2pt]
\item \textbf{Non-Convex Escape (M\"uller--Brown 1979):} \textbf{100\%} global hit rate (\texttt{5/5} seeds, $V = -146.6995$) vs.\ \textbf{0\%} (\texttt{L-BFGS-B/SLSQP/Nelder-Mead}) and \textbf{80\%} (\texttt{Basin-Hopping/Diff. Evolution}); honest trade-off: \texttt{429 ms} full 4-stage pipeline vs.\ \texttt{17.7 ms} pure scalar \texttt{Dual Annealing}.
\item \textbf{Feasibility Under Tight Constraints (Three-Bar Truss 2001):} \textbf{0 accepted infeasible states} (\texttt{626} unsafe line probes blocked before commit, $f = 263.9280$, $+0.0122\%$ vs.\ exact \texttt{263.8958}) compared to \texttt{23} (\texttt{SLSQP}), \texttt{9} (\texttt{trust-constr}), \texttt{38} (\texttt{COBYLA}), and \texttt{6} (\texttt{Diff. Evolution}) infeasible evaluations.
\item \textbf{Compact $3\sigma$ Fusion Margin:} Holds $q_{TF,3\sigma} = 47.36 \le 50.0$~W/m$^3$ (\texttt{5.28\%} active buffer + VCRM/WORM), whereas nominal \texttt{SLSQP} hits \texttt{61.42 W/m$^3$} (FAIL) and manual $3\sigma$ \texttt{SLSQP} rides the exact \texttt{50.00} numerical edge (\texttt{0\%} buffer, FAIL).
\end{itemize}

\begin{center}
\includegraphics[width=0.98\textwidth,height=6.7cm,keepaspectratio]{__FIG_BM__}\\[3pt]
{\scriptsize\textit{Figure 2: Reproducible benchmarks across non-convex global escape (A), strict feasible state invariant (B), and $3\sigma$ fusion cliff robustness (C).}}
\end{center}

\newpage
\section*{4. Validation in Full Nuclear Fusion V-Cycles \& Future Vision}
StrataCog has been stress-tested end-to-end across two complete reactor V-cycle dossiers (\texttt{CDR -> PDR -> FDR -> Frozen ORR}) paired with 3D B-Rep STEP CAD, 3D tetrahedral FEA, 10-PIE nuclear safety cases, and zero-delta BOM/radwaste reconciliation:
\begin{itemize}[leftmargin=1.4em,itemsep=2pt]
\item \textbf{Renaissance Fusion Stellarator Rev 2.0 (French \texttt{ASNR / INB / ESPN / ANDRA}):} Caught CDR \texttt{316LN} HTS stress overshoot and sparse \texttt{0}-tally neutronics; locked ORR at $R_0=8.813$~m, $B_0=8.630$~T, \texttt{992.6 MWe} ($Q_{\text{eng}}=7.00$, CAPEX \texttt{6.655 B EUR}), closing \texttt{26/26} VCRM rows (\texttt{0} Suspects, \texttt{0.0} drift), \texttt{10/10} PIEs (\texttt{0.352 <= 1.0 mSv}), \texttt{SIL-3} $\text{PFD} \le 5.13\times 10^{-6}$, and \texttt{0.0 t} ANDRA free clearance.
\item \textbf{Proxima Fusion Stellaris (German \texttt{AtG / BASE / KTA / BGE Konrad}, Gundremmingen):} Remediated CDR \texttt{64}-cassette crane overload (\texttt{158--180 t > 80 t}) into \texttt{160} WCLL cassettes ($\le 64.7$~t mean / \texttt{70.55 t <= 80 t}), coupled $(n,\gamma)$ heating (\texttt{11.88 W/m$^3$}), and \texttt{COIL\_19} \texttt{NCR-PF-2026-041} ($K_t=1.0405$, peak \texttt{310.15 <= 780 MPa}); locked ORR at $R_0=12.524$~m, $B_0=8.989$~T, \texttt{896.9 MWe} ($Q_{\text{eng}}=4.59$, CAPEX \texttt{12.446 B EUR}), \texttt{26/26} VCRM (\texttt{0} Suspects, \texttt{0.0} drift), \texttt{10/10} PIEs (\texttt{0.371 <= 1.0 mSv}), \texttt{8/8} \texttt{2oo3 SIL-3} ($\text{PFD}\le 4.55\times 10^{-6}$), and \texttt{28,272.8 t} NI (\texttt{0.0 t} clearance).
\end{itemize}

\noindent\begin{tabularx}{\textwidth}{@{}XX@{}}
\includegraphics[width=\linewidth,height=6.2cm,keepaspectratio]{__FIG_EV__} &
\includegraphics[width=\linewidth,height=6.2cm,keepaspectratio]{__FIG_SF__}
\end{tabularx}
\begin{center}
{\scriptsize\textit{Figure 3: Proxima Fusion Stellaris V-cycle progression (\texttt{CDR -> ORR}, left) and AtG/BASE 10-PIE, SIL-3 isolation \& BGE Konrad inventory (right).}}
\end{center}

\section*{5. Ecosystem Role: Hybrid Workflow Vision}
\begin{tcolorbox}[colback=scbg,colframe=scblue,boxrule=0.8pt,arc=2pt,left=6pt,right=6pt,top=5pt,bottom=5pt]
\textbf{Where StrataCog Fits Best:} StrataCog is built to \emph{complement}, never replace, specialized tools:
\begin{enumerate}[leftmargin=1.4em,itemsep=2pt]
\item \textbf{CDR Frontier Discovery (\texttt{<150} heavy PDE runs):} Use \texttt{BoTorch / Ax MOBO} or adjoint solvers to map Pareto frontiers, then hand candidate operating points into StrataCog for \texttt{2.5 sigma} constraint locking.
\item \textbf{PDR $\to$ FDR $\to$ ORR Internal Gatekeeper:} Execute StrataCog via \texttt{CallableObjective} / \texttt{CallableCliff} hooks (\texttt{OpenMC}, \texttt{gmsh}, laser-tracker metrology) to guarantee \texttt{0} accepted violations, detect emergent telemetry transitions, audit \texttt{SUSPECT} closures, and seal WORM \texttt{provenance.jsonl} dossiers --- strictly \textbf{\texttt{Non-SIC / SIC-2 Advisory Only}} outside deterministic \texttt{2oo3 SIL-3} hardware safety loops.
\end{enumerate}
\textbf{Quickstart:} \texttt{git clone https://github.com/oursdesvosges/stratacog \&\& pip install -e ".[dev]" \&\& stratacog examples --run-all}
\end{tcolorbox}

\end{document}
"""
    tex_src = (
        tex_src.replace("__FIG0__", (assets / "fig0_architecture_pipeline.png").as_posix())
        .replace("__FIG_BM__", (assets / "fig_benchmark_vs_baselines.png").as_posix())
        .replace("__FIG_EV__", (assets / "fig_vcycle_internal_review_evolution.png").as_posix())
        .replace("__FIG_SF__", (assets / "fig_vcycle_safety_and_sil3_isolation.png").as_posix())
    )
    if "\u20ac" in tex_src:
        raise RuntimeError("Raw UTF-8 EUR glyph not permitted in LaTeX source.")
    with tempfile.TemporaryDirectory(prefix="stratacog_motivation_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        (tmp_p / "motivation.tex").write_text(tex_src, encoding="utf-8")
        for _ in range(2):
            res = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "motivation.tex"],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                tail = "\n".join(res.stdout.splitlines()[-35:])
                raise RuntimeError(f"pdflatex failed for MOTIVATION.pdf:\n{tail}")
        shutil.copy2(tmp_p / "motivation.pdf", out_pdf)
    return out_pdf


def main() -> int:
    targets = [
        (DOCS_DIR / "DEEP_UNDERSTANDING.md", DOCS_DIR / "DEEP_UNDERSTANDING.pdf", True, True),
        (DOCS_DIR / "MECHANISMS_AND_BENCHMARKS.md", DOCS_DIR / "MECHANISMS_AND_BENCHMARKS.pdf", False, True),
        (DOCS_DIR / "INTERNAL_REVIEW_VCYCLE_ASSURANCE.md", DOCS_DIR / "INTERNAL_REVIEW_VCYCLE_ASSURANCE.pdf", False, True),
        (DOCS_DIR / "PUBLISHING_TO_GITHUB.md", DOCS_DIR / "PUBLISHING_TO_GITHUB.pdf", False, False),
    ]
    for src_md, out_pdf, append_bm, use_toc in targets:
        built = build_pdf(src_md, out_pdf, append_benchmarks=append_bm, toc=use_toc)
        print(f"Built {built} ({built.stat().st_size} bytes)")
    mot_pdf = build_motivation_pdf(DOCS_DIR / "MOTIVATION.pdf")
    print(f"Built {mot_pdf} ({mot_pdf.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
