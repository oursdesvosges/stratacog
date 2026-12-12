"""Safe AST-whitelisted mathematical expression evaluator for stratacog configs."""

from __future__ import annotations

import ast
import math
from typing import FrozenSet, Mapping, Set

MAX_EXPR_LENGTH = 1024
MAX_AST_NODES = 384
MAX_EXPONENT_ABS = 20.0

ALLOWED_FUNCTIONS: FrozenSet[str] = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "log10",
        "sqrt",
        "abs",
        "tanh",
        "sinh",
        "cosh",
        "min",
        "max",
    }
)

ALLOWED_CONSTANTS: Mapping[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_FUNC_IMPL = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "tanh": math.tanh,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "min": min,
    "max": max,
}


class ExpressionSecurityError(ValueError):
    """Raised when a mathematical expression violates AST safety whitelists."""


class SafeExpression:
    """Compile and evaluate a mathematical expression safely without eval/exec."""

    def __init__(self, source: str, allowed_vars: FrozenSet[str] | Set[str] | tuple[str, ...] = ()) -> None:
        if not isinstance(source, str) or not source.strip():
            raise ExpressionSecurityError("Expression must be a non-empty string.")
        if len(source) > MAX_EXPR_LENGTH:
            raise ExpressionSecurityError(
                f"Expression exceeds max length {MAX_EXPR_LENGTH} characters."
            )
        self.source = source.strip()
        self.allowed_vars: FrozenSet[str] = frozenset(str(v) for v in allowed_vars)

        try:
            tree = ast.parse(self.source, mode="eval")
        except SyntaxError as exc:
            raise ExpressionSecurityError(f"Invalid expression syntax: {exc}") from exc

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > MAX_AST_NODES:
            raise ExpressionSecurityError(
                f"Expression AST exceeds max {MAX_AST_NODES} nodes ({node_count})."
            )

        self._validate_node(tree)
        self._tree = tree

    def _validate_node(self, node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            self._validate_node(node.body)
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(
                node.op,
                (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod),
            ):
                raise ExpressionSecurityError(
                    f"Disallowed binary operator: {type(node.op).__name__}"
                )
            self._validate_node(node.left)
            self._validate_node(node.right)
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ExpressionSecurityError(
                    f"Disallowed unary operator: {type(node.op).__name__}"
                )
            self._validate_node(node.operand)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExpressionSecurityError(
                    "Only bare mathematical function calls are permitted."
                )
            if node.func.id not in ALLOWED_FUNCTIONS:
                raise ExpressionSecurityError(
                    f"Disallowed function '{node.func.id}'. Allowed: {sorted(ALLOWED_FUNCTIONS)}"
                )
            if node.keywords:
                raise ExpressionSecurityError("Keyword arguments are not allowed in expressions.")
            if node.func.id in ("min", "max"):
                if len(node.args) < 1:
                    raise ExpressionSecurityError(f"{node.func.id} requires at least 1 argument.")
            elif len(node.args) != 1:
                raise ExpressionSecurityError(
                    f"Function '{node.func.id}' requires exactly 1 positional argument."
                )
            for arg in node.args:
                self._validate_node(arg)
            return

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_CONSTANTS or node.id in self.allowed_vars:
                return
            raise ExpressionSecurityError(
                f"Unknown or disallowed identifier '{node.id}'. Allowed vars: {sorted(self.allowed_vars)}"
            )

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ExpressionSecurityError(
                    f"Only numeric constants are allowed, got {type(node.value).__name__}."
                )
            if not math.isfinite(float(node.value)):
                raise ExpressionSecurityError("Non-finite numeric constants are disallowed.")
            return

        raise ExpressionSecurityError(
            f"Disallowed AST construct: {type(node).__name__}"
        )

    def evaluate(self, variables: Mapping[str, float]) -> float:
        """Evaluate the validated AST cleanly against `variables`."""
        val = float(self._eval_node(self._tree.body, variables))
        if not math.isfinite(val):
            raise ValueError(f"Expression '{self.source}' produced non-finite value {val}.")
        return val

    def _eval_node(self, node: ast.AST, variables: Mapping[str, float]) -> float:
        if isinstance(node, ast.Constant):
            return float(node.value)

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_CONSTANTS:
                return ALLOWED_CONSTANTS[node.id]
            if node.id not in variables:
                raise ValueError(f"Missing variable '{node.id}' for expression '{self.source}'.")
            v = float(variables[node.id])
            if not math.isfinite(v):
                raise ValueError(f"Variable '{node.id}' is not finite: {v}")
            return v

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, variables)
            return operand if isinstance(node.op, ast.UAdd) else -operand

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, variables)
            right = self._eval_node(node.right, variables)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if abs(right) < 1e-15:
                    raise ValueError(f"Division by zero in expression '{self.source}'.")
                return left / right
            if isinstance(node.op, ast.Mod):
                if abs(right) < 1e-15:
                    raise ValueError(f"Modulo by zero in expression '{self.source}'.")
                return left % right
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT_ABS:
                    raise ValueError(
                        f"Exponent {right} exceeds safety bound [-{MAX_EXPONENT_ABS}, {MAX_EXPONENT_ABS}]."
                    )
                if left < 0.0 and not right.is_integer():
                    raise ValueError(
                        f"Fractional power of negative base {left}**{right} in '{self.source}'."
                    )
                try:
                    return float(left ** right)
                except OverflowError as exc:
                    raise ValueError(f"Power overflow in '{self.source}': {exc}") from exc

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fname = node.func.id
            args = [self._eval_node(arg, variables) for arg in node.args]
            if fname in ("log", "log10") and args[0] <= 0.0:
                raise ValueError(f"Domain error in {fname}({args[0]}) <= 0.")
            if fname == "sqrt" and args[0] < 0.0:
                raise ValueError(f"Domain error in sqrt({args[0]}) < 0.")
            try:
                res = _FUNC_IMPL[fname](*args)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Math evaluation error in {fname}: {exc}") from exc
            return float(res)

        raise ExpressionSecurityError(f"Unexpected AST node during evaluation: {type(node).__name__}")
