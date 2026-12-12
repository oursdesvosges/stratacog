"""Safe AST-whitelisted, compiled & vectorized mathematical expression evaluator for stratacog configs."""

from __future__ import annotations

import ast
import math
from typing import Callable, Dict, FrozenSet, List, Mapping, Sequence, Set, Tuple
import numpy as np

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

_NP_FUNC_IMPL = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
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

        self._used_vars: List[str] = []
        self._var_slot: Dict[str, int] = {}
        self._validate_node(tree)
        self._tree = tree
        self._used_var_tuple: Tuple[str, ...] = tuple(self._used_vars)
        self._scalar_fn: Callable[[Sequence[float]], float] = self._compile_scalar(tree.body)
        self._vector_fn: Callable[[Sequence[np.ndarray]], np.ndarray] = self._compile_vector(tree.body)
        self._reorder_cache: Dict[Tuple[str, ...], Tuple[int, ...]] = {}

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
            if node.id in ALLOWED_CONSTANTS:
                return
            if node.id in self.allowed_vars:
                if node.id not in self._var_slot:
                    self._var_slot[node.id] = len(self._used_vars)
                    self._used_vars.append(node.id)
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

    def _compile_scalar(self, node: ast.AST) -> Callable[[Sequence[float]], float]:
        source = self.source

        if isinstance(node, ast.Constant):
            cval = float(node.value)
            return lambda _v, c=cval: c

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_CONSTANTS:
                cval = ALLOWED_CONSTANTS[node.id]
                return lambda _v, c=cval: c
            slot = self._var_slot[node.id]
            return lambda v, idx=slot: v[idx]

        if isinstance(node, ast.UnaryOp):
            op_fn = self._compile_scalar(node.operand)
            if isinstance(node.op, ast.UAdd):
                return op_fn
            return lambda v, f=op_fn: -f(v)

        if isinstance(node, ast.BinOp):
            lfn = self._compile_scalar(node.left)
            rfn = self._compile_scalar(node.right)
            if isinstance(node.op, ast.Add):
                return lambda v, lf=lfn, rf=rfn: lf(v) + rf(v)
            if isinstance(node.op, ast.Sub):
                return lambda v, lf=lfn, rf=rfn: lf(v) - rf(v)
            if isinstance(node.op, ast.Mult):
                return lambda v, lf=lfn, rf=rfn: lf(v) * rf(v)
            if isinstance(node.op, ast.Div):
                def _div(v: Sequence[float], lf: Callable[[Sequence[float]], float] = lfn, rf: Callable[[Sequence[float]], float] = rfn) -> float:
                    right = rf(v)
                    if abs(right) < 1e-15:
                        raise ValueError(f"Division by zero in expression '{source}'.")
                    return lf(v) / right
                return _div
            if isinstance(node.op, ast.Mod):
                def _mod(v: Sequence[float], lf: Callable[[Sequence[float]], float] = lfn, rf: Callable[[Sequence[float]], float] = rfn) -> float:
                    right = rf(v)
                    if abs(right) < 1e-15:
                        raise ValueError(f"Modulo by zero in expression '{source}'.")
                    return lf(v) % right
                return _mod
            if isinstance(node.op, ast.Pow):
                def _pow(v: Sequence[float], lf: Callable[[Sequence[float]], float] = lfn, rf: Callable[[Sequence[float]], float] = rfn) -> float:
                    left = lf(v)
                    right = rf(v)
                    if abs(right) > MAX_EXPONENT_ABS:
                        raise ValueError(
                            f"Exponent {right} exceeds safety bound [-{MAX_EXPONENT_ABS}, {MAX_EXPONENT_ABS}]."
                        )
                    if left < 0.0 and not right.is_integer():
                        raise ValueError(
                            f"Fractional power of negative base {left}**{right} in '{source}'."
                        )
                    try:
                        return float(left ** right)
                    except OverflowError as exc:
                        raise ValueError(f"Power overflow in '{source}': {exc}") from exc
                return _pow

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fname = node.func.id
            arg_fns = tuple(self._compile_scalar(a) for a in node.args)
            impl = _FUNC_IMPL[fname]
            if fname in ("log", "log10"):
                af = arg_fns[0]
                def _log_fn(v: Sequence[float], fn=af, op=impl, name=fname) -> float:
                    val = fn(v)
                    if val <= 0.0:
                        raise ValueError(f"Domain error in {name}({val}) <= 0.")
                    return float(op(val))
                return _log_fn
            if fname == "sqrt":
                af = arg_fns[0]
                def _sqrt_fn(v: Sequence[float], fn=af) -> float:
                    val = fn(v)
                    if val < 0.0:
                        raise ValueError(f"Domain error in sqrt({val}) < 0.")
                    return math.sqrt(val)
                return _sqrt_fn
            if fname in ("min", "max"):
                def _minmax(v: Sequence[float], fns=arg_fns, op=impl) -> float:
                    return float(op(f(v) for f in fns))
                return _minmax
            af = arg_fns[0]
            def _unary_call(v: Sequence[float], fn=af, op=impl, name=fname) -> float:
                try:
                    return float(op(fn(v)))
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"Math evaluation error in {name}: {exc}") from exc
            return _unary_call

        raise ExpressionSecurityError(f"Unexpected AST node during compilation: {type(node).__name__}")

    def _compile_vector(self, node: ast.AST) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
        if isinstance(node, ast.Constant):
            cval = float(node.value)
            return lambda cols, c=cval: np.full(cols[0].shape, c, dtype=np.float64)

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_CONSTANTS:
                cval = ALLOWED_CONSTANTS[node.id]
                return lambda cols, c=cval: np.full(cols[0].shape, c, dtype=np.float64)
            slot = self._var_slot[node.id]
            return lambda cols, idx=slot: cols[idx]

        if isinstance(node, ast.UnaryOp):
            op_fn = self._compile_vector(node.operand)
            if isinstance(node.op, ast.UAdd):
                return op_fn
            return lambda cols, f=op_fn: -f(cols)

        if isinstance(node, ast.BinOp):
            lfn = self._compile_vector(node.left)
            rfn = self._compile_vector(node.right)
            if isinstance(node.op, ast.Add):
                return lambda cols, lf=lfn, rf=rfn: lf(cols) + rf(cols)
            if isinstance(node.op, ast.Sub):
                return lambda cols, lf=lfn, rf=rfn: lf(cols) - rf(cols)
            if isinstance(node.op, ast.Mult):
                return lambda cols, lf=lfn, rf=rfn: lf(cols) * rf(cols)
            if isinstance(node.op, ast.Div):
                def _vdiv(cols: Sequence[np.ndarray], lf=lfn, rf=rfn) -> np.ndarray:
                    l = lf(cols)
                    r = rf(cols)
                    ok = np.isfinite(l) & np.isfinite(r) & (np.abs(r) >= 1e-15)
                    return np.where(ok, l / np.where(ok, r, 1.0), np.nan)
                return _vdiv
            if isinstance(node.op, ast.Mod):
                def _vmod(cols: Sequence[np.ndarray], lf=lfn, rf=rfn) -> np.ndarray:
                    l = lf(cols)
                    r = rf(cols)
                    ok = np.isfinite(l) & np.isfinite(r) & (np.abs(r) >= 1e-15)
                    return np.where(ok, l % np.where(ok, r, 1.0), np.nan)
                return _vmod
            if isinstance(node.op, ast.Pow):
                def _vpow(cols: Sequence[np.ndarray], lf=lfn, rf=rfn) -> np.ndarray:
                    l = lf(cols)
                    r = rf(cols)
                    exp_ok = np.isfinite(r) & (np.abs(r) <= MAX_EXPONENT_ABS)
                    neg_ok = (l >= 0.0) | (np.floor(r) == r)
                    ok = np.isfinite(l) & exp_ok & neg_ok
                    out = np.power(np.where(ok, l, 1.0), np.where(ok, r, 1.0))
                    return np.where(ok & np.isfinite(out), out, np.nan)
                return _vpow

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fname = node.func.id
            arg_fns = tuple(self._compile_vector(a) for a in node.args)
            if fname in ("log", "log10"):
                af = arg_fns[0]
                np_op = _NP_FUNC_IMPL[fname]
                def _vlog(cols: Sequence[np.ndarray], fn=af, op=np_op) -> np.ndarray:
                    a = fn(cols)
                    ok = np.isfinite(a) & (a > 0.0)
                    return np.where(ok, op(np.where(ok, a, 1.0)), np.nan)
                return _vlog
            if fname == "sqrt":
                af = arg_fns[0]
                def _vsqrt(cols: Sequence[np.ndarray], fn=af) -> np.ndarray:
                    a = fn(cols)
                    ok = np.isfinite(a) & (a >= 0.0)
                    return np.where(ok, np.sqrt(np.where(ok, a, 0.0)), np.nan)
                return _vsqrt
            if fname in ("min", "max"):
                np_op = np.minimum if fname == "min" else np.maximum
                def _vminmax(cols: Sequence[np.ndarray], fns=arg_fns, op=np_op) -> np.ndarray:
                    acc = fns[0](cols)
                    for fn in fns[1:]:
                        acc = op(acc, fn(cols))
                    return acc
                return _vminmax
            af = arg_fns[0]
            np_op = _NP_FUNC_IMPL[fname]
            def _vcall(cols: Sequence[np.ndarray], fn=af, op=np_op) -> np.ndarray:
                out = op(fn(cols))
                return np.where(np.isfinite(out), out, np.nan)
            return _vcall

        raise ExpressionSecurityError(f"Unexpected AST node during vectorized compile: {type(node).__name__}")

    def _slot_order(self, var_names: Tuple[str, ...]) -> Tuple[int, ...]:
        cached = self._reorder_cache.get(var_names)
        if cached is not None:
            return cached
        name_to_pos = {name: i for i, name in enumerate(var_names)}
        order: List[int] = []
        for req in self._used_var_tuple:
            if req not in name_to_pos:
                raise ValueError(f"Missing variable '{req}' for expression '{self.source}'.")
            order.append(name_to_pos[req])
        res = tuple(order)
        self._reorder_cache[var_names] = res
        return res

    def evaluate(self, variables: Mapping[str, float]) -> float:
        """Evaluate the compiled AST cleanly against `variables`."""
        vals: List[float] = []
        for req in self._used_var_tuple:
            if req not in variables:
                raise ValueError(f"Missing variable '{req}' for expression '{self.source}'.")
            v = float(variables[req])
            if not math.isfinite(v):
                raise ValueError(f"Variable '{req}' is not finite: {v}")
            vals.append(v)
        val = float(self._scalar_fn(vals))
        if not math.isfinite(val):
            raise ValueError(f"Expression '{self.source}' produced non-finite value {val}.")
        return val

    def evaluate_vector(self, values: Sequence[float] | np.ndarray, var_names: Tuple[str, ...]) -> float:
        """Fast dict-free scalar evaluation matching `var_names` order."""
        order = self._slot_order(var_names)
        vals: List[float] = []
        for pos in order:
            v = float(values[pos])
            if not math.isfinite(v):
                raise ValueError(f"Variable '{var_names[pos]}' is not finite: {v}")
            vals.append(v)
        val = float(self._scalar_fn(vals))
        if not math.isfinite(val):
            raise ValueError(f"Expression '{self.source}' produced non-finite value {val}.")
        return val

    def evaluate_batch_matrix(
        self,
        X: np.ndarray,
        var_names: Tuple[str, ...],
        strict: bool = True,
    ) -> np.ndarray:
        """Evaluate expression on an `(M, d)` physical-coordinate matrix in vectorized NumPy."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(var_names):
            raise ValueError(f"Expected matrix shape (M, {len(var_names)}), got {arr.shape}.")
        m = arr.shape[0]
        if m == 0:
            return np.zeros(0, dtype=np.float64)
        order = self._slot_order(var_names)
        if m < 10:
            out = np.empty(m, dtype=np.float64)
            for r_idx in range(m):
                row = arr[r_idx]
                try:
                    vals = [float(row[pos]) for pos in order]
                    if not all(math.isfinite(v) for v in vals):
                        raise ValueError("Non-finite input coordinate.")
                    val = float(self._scalar_fn(vals))
                    if not math.isfinite(val):
                        raise ValueError("Non-finite output value.")
                    out[r_idx] = val
                except ValueError:
                    if strict:
                        raise
                    out[r_idx] = np.nan
            return out

        if not order:
            cols: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
        else:
            cols = [arr[:, pos] for pos in order]
        with np.errstate(all="ignore"):
            res = np.asarray(self._vector_fn(cols), dtype=np.float64)
        if res.shape != (m,):
            res = np.broadcast_to(res, (m,)).astype(np.float64, copy=True)
        bad = ~np.isfinite(res)
        if np.any(bad):
            if strict:
                raise ValueError(f"Expression '{self.source}' hit domain/non-finite error in batch evaluation.")
            res = np.where(bad, np.nan, res)
        return res
