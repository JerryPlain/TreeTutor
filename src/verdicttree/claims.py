"""The tool: test claims such as ``binomial(6, 2) * 4 == 60`` with SymPy.

A language model writes the claims, so they are never executed as Python. They are parsed, every piece is checked
against a short list of allowed operations, and SymPy objects are built from what is left.
"""

from __future__ import annotations

import ast
import operator
import re

MAX_LENGTH = 400

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}  # fmt: skip
_RELATIONS = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
}  # fmt: skip
_CONSTANTS = {"pi": "pi", "E": "E", "I": "I", "oo": "oo"}
_FUNCTIONS = {
    "sqrt": "sqrt", "cbrt": "cbrt", "root": "root", "Rational": "Rational", "Abs": "Abs", "abs": "Abs",
    "floor": "floor", "ceiling": "ceiling", "exp": "exp", "log": "log", "ln": "log",
    "sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin", "acos": "acos", "atan": "atan", "rad": "rad",
    "factorial": "factorial", "binomial": "binomial", "gcd": "gcd", "lcm": "lcm", "Mod": "Mod",
    "isprime": "isprime", "divisors": "divisors", "totient": "totient",
    "Max": "Max", "max": "Max", "Min": "Min", "min": "Min",
    "expand": "expand", "factor": "factor", "simplify": "simplify", "solve": "solve",
    "diff": "diff", "integrate": "integrate", "limit": "limit", "Sum": "Sum", "Product": "Product",
    "Matrix": "Matrix",
}  # fmt: skip


class NotAllowed(ValueError):
    """The claim uses something outside the allowed operations."""


def _build(node: ast.AST):
    """Turn a checked syntax tree into a SymPy object, or into a list or tuple of them."""
    import sympy

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return sympy.Integer(node.value) if isinstance(node.value, int) else sympy.Float(repr(node.value))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return getattr(sympy, _CONSTANTS[node.id])
        if node.id in _FUNCTIONS or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,2}(_[A-Za-z0-9]{1,3})?", node.id):
            raise NotAllowed(f"name {node.id!r}")
        return sympy.Symbol(node.id)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_build(node.left), _build(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_build(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
        if node.keywords:
            raise NotAllowed("keyword arguments")
        result = getattr(sympy, _FUNCTIONS[node.func.id])(*[_build(argument) for argument in node.args])
        return result.doit() if hasattr(result, "doit") else result
    if isinstance(node, (ast.List, ast.Set)):
        return [_build(element) for element in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_build(element) for element in node.elts)
    raise NotAllowed(type(node).__name__)


def _tolerance(node: ast.AST, source: str) -> float:
    """How far off a value written as a decimal may be: half a unit of its last digit."""
    while isinstance(node, ast.UnaryOp):
        node = node.operand
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        decimals = re.search(r"\.(\d+)$", ast.get_source_segment(source, node) or "")
        if decimals:
            return 0.5000001 * 10.0 ** -len(decimals.group(1))
    return 1e-9


def _equal(left, right, tolerance: float) -> bool | None:
    """True, False, or None if SymPy cannot tell."""
    import sympy

    ordered = isinstance(left, tuple) and isinstance(right, tuple)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        left = list(left) if isinstance(left, (list, tuple)) else [left]
        right = list(right) if isinstance(right, (list, tuple)) else [right]
        if len(left) != len(right):
            return False
        if ordered:
            results = [_equal(a, b, tolerance) for a, b in zip(left, right)]
            return False if False in results else None if None in results else True
        unsure = False
        for a in left:  # solutions come in any order
            results = [_equal(a, b, tolerance) for b in right]
            if True in results:
                right.pop(results.index(True))
            elif None in results:
                unsure = True
            else:
                return False
        return None if unsure else True
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, sympy.MatrixBase) or isinstance(right, sympy.MatrixBase):
        if getattr(left, "shape", None) != getattr(right, "shape", None):
            return False
        return _equal(tuple(left), tuple(right), tolerance)
    difference = sympy.simplify(left - right)
    if difference == 0:
        return True
    if difference.is_number:
        value = complex(difference.evalf(30))
        return None if value != value else abs(value) <= tolerance  # not equal to itself: nan
    return difference.equals(0)


def test_claim(claim: str) -> tuple[bool | None, str]:
    """Test one claim; return True, False or None (undecided) and a line that says what SymPy found."""
    claim = claim.strip().strip("`").replace("^", "**")
    if len(claim) > MAX_LENGTH:
        return None, "claim too long to test"
    try:
        tree = ast.parse(claim, mode="eval").body
        if not (isinstance(tree, ast.Compare) and len(tree.ops) == 1 and type(tree.ops[0]) in _RELATIONS):
            raise NotAllowed("not a single comparison")
        left_node, right_node = tree.left, tree.comparators[0]
        if ast.dump(left_node) == ast.dump(right_node) or all(
            isinstance(node, ast.Constant) for node in (left_node, right_node)
        ):
            return None, f"{claim}: says nothing, both sides are written out"
        left, right = _build(left_node), _build(right_node)
    except (SyntaxError, NotAllowed) as error:
        return None, f"{claim}: not testable ({error})"

    symbols = [
        set().union(
            *(getattr(part, "free_symbols", set()) for part in (side if isinstance(side, (list, tuple)) else [side]))
        )
        for side in (left, right)
    ]
    relation = _RELATIONS[type(tree.ops[0])]
    if relation in ("==", "!="):
        tolerance = max(_tolerance(left_node, claim), _tolerance(right_node, claim))
        truth = _equal(left, right, tolerance)
        # "x**2 == 4*x" is an equation to solve, not a false identity: with symbols left, a mismatch only counts
        # when one side asks for an operation, as in "expand((x + 1)**2) == x**2 + 1".
        asks = any(isinstance(node, ast.Call) for node in (left_node, right_node))
        if truth is False and any(symbols) and not (asks and symbols[0] == symbols[1]):
            truth = None
        if truth is not None and relation == "!=":
            truth = not truth
    else:
        import sympy

        outcome = {"<": sympy.Lt, "<=": sympy.Le, ">": sympy.Gt, ">=": sympy.Ge}[relation](left, right)
        truth = bool(outcome) if outcome in (sympy.true, sympy.false) else None

    if truth is None:
        return None, f"{claim}: could not be decided"
    if truth:
        return True, f"{claim}: true"
    return False, f"{claim}: FALSE, the left side is {str(left)[:200]}"


def test_claims(claims: list[str]) -> tuple[str, list[str]]:
    """Test several claims. The status is "refuted" if one is false, "confirmed" if some are true, else "unknown"."""
    results = []
    for claim in claims:
        try:
            results.append(test_claim(claim))
        except Exception as error:  # SymPy raises many kinds; an untestable claim is not a wrong step
            results.append((None, f"{claim}: SymPy could not evaluate it ({type(error).__name__})"))
    truths = [truth for truth, _ in results]
    status = "refuted" if False in truths else "confirmed" if True in truths else "unknown"
    return status, [line for _, line in results]
