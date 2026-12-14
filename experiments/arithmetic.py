"""Bounded arithmetic for programmatic Countdown generation and scoring."""

import ast
import operator

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}


def arithmetic(text):
    if len(text) > 256:
        raise ValueError("Expression too long")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 120:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            x, y = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(y) > 16 or int(y) != y):
                raise ValueError("Exponent outside verifier bounds")
            result = OPS[type(node.op)](x, y)
            if abs(result) > 10**12:
                raise ValueError("Intermediate value outside verifier bounds")
            return result
        raise ValueError("Unsupported expression")

    return visit(ast.parse(text, mode="eval").body)
