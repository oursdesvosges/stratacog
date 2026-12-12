"""Tests for AST-whitelisted SafeExpression and YAML/TOML/JSON configuration loading."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from stratacog.config import (
    ConfigValidationError,
    load_config,
    render_starter_config,
)
from stratacog.safe_expr import ExpressionSecurityError, SafeExpression


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('ls')",
        "x.__class__.__mro__",
        "(lambda z: z + 1)(x)",
        "open('/etc/passwd')",
        "[i for i in range(3)]",
        "x ** 100",
        "unknown_var + 1.0",
        "True + x",
        "min()",
    ],
)
def test_safe_expression_rejects_unsafe_or_disallowed(bad_expr: str) -> None:
    if bad_expr == "x ** 100":
        expr = SafeExpression(bad_expr, allowed_vars={"x"})
        with pytest.raises(ValueError):
            expr.evaluate({"x": 2.0})
    else:
        with pytest.raises(ExpressionSecurityError):
            SafeExpression(bad_expr, allowed_vars={"x", "y"})


def test_safe_expression_evaluates_valid_math() -> None:
    expr = SafeExpression("2.0*sin(pi*x/4.0) + sqrt(y + 1.0) - log(e)", allowed_vars={"x", "y"})
    val = expr.evaluate({"x": 2.0, "y": 3.0})
    assert pytest.approx(val, abs=1e-9) == 2.0 * 1.0 + 2.0 - 1.0


def test_safe_expression_domain_errors() -> None:
    expr = SafeExpression("log(x) + 1.0 / y", allowed_vars={"x", "y"})
    with pytest.raises(ValueError):
        expr.evaluate({"x": -1.0, "y": 1.0})
    with pytest.raises(ValueError):
        expr.evaluate({"x": 1.0, "y": 0.0})


@pytest.mark.parametrize("tpl", ["generic", "optimization", "safety", "emergence"])
@pytest.mark.parametrize("fmt", ["yaml", "toml", "json"])
def test_render_starter_config_roundtrip(tmp_path: Path, tpl: str, fmt: str) -> None:
    txt = render_starter_config(template=tpl, fmt=fmt)
    p = tmp_path / f"starter_{tpl}.{fmt}"
    p.write_text(txt, encoding="utf-8")
    cfg = load_config(p)
    assert cfg.problem.id == f"starter_{tpl}"
    assert len(cfg.canonical_sha256()) == 64


def test_config_validation_rejects_bad_variable_bounds(tmp_path: Path) -> None:
    bad = {
        "problem": {"id": "bad", "name": "Bad"},
        "variables": [{"name": "x", "min": 10.0, "max": 5.0, "initial": 6.0}],
    }
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(p)
