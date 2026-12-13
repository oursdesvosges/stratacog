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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
