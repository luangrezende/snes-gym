"""Expressões curtas sobre os sinais lidos da RAM, como `(lap - 128) * 30 + checkpoint` ou `surface == 84`.

A definição do jogo é editada pelo usuário e roda dentro do treino, então a árvore é interpretada aqui (sem `eval`):
só números, sinais, aritmética, comparação, lógica, bits, `x if c else y` e abs/min/max.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

_BINARY: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: lambda a, b: int(a) & int(b),
    ast.BitOr: lambda a, b: int(a) | int(b),
    ast.BitXor: lambda a, b: int(a) ^ int(b),
    ast.LShift: lambda a, b: int(a) << int(b),
    ast.RShift: lambda a, b: int(a) >> int(b),
}
_UNARY: dict[type, Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
    ast.Invert: lambda a: ~int(a),
}
_COMPARE: dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_FUNCTIONS: dict[str, Callable[..., Any]] = {"abs": abs, "min": min, "max": max}


class ExpressionError(ValueError):
    pass


def _check(node: ast.AST, source: str, names: set[str]) -> None:
    match node:
        case ast.Constant(value=v) if isinstance(v, int | float):
            pass
        case ast.Name(id=name):
            names.add(name)
        case ast.BinOp(left=a, op=op, right=b) if type(op) in _BINARY:
            _check(a, source, names)
            _check(b, source, names)
        case ast.UnaryOp(op=op, operand=a) if type(op) in _UNARY:
            _check(a, source, names)
        case ast.BoolOp(values=values):
            for v in values:
                _check(v, source, names)
        case ast.Compare(left=a, ops=ops, comparators=rest) if all(type(o) in _COMPARE for o in ops):
            for v in (a, *rest):
                _check(v, source, names)
        case ast.Tuple(elts=items) | ast.List(elts=items):
            for v in items:
                _check(v, source, names)
        case ast.IfExp(test=t, body=a, orelse=b):
            for v in (t, a, b):
                _check(v, source, names)
        case ast.Call(func=ast.Name(id=fn), args=args, keywords=[]) if fn in _FUNCTIONS:
            for v in args:
                _check(v, source, names)
        case _:
            raise ExpressionError(f"'{source}': {type(node).__name__} não é permitido")


Evaluator = Callable[[Mapping[str, float]], Any]


def _build(node: ast.AST) -> Evaluator:
    # Montada uma vez: percorrer a AST a cada passo segurava o GIL do treino mais que o resto do ambiente.
    match node:
        case ast.Constant(value=v):
            return lambda _values: v
        case ast.Name(id=name):

            def read(values: Mapping[str, float]) -> Any:
                try:
                    return values[name]
                except KeyError:
                    raise ExpressionError(f"sinal sem valor: {name}") from None

            return read
        case ast.BinOp(left=a, op=op, right=b):
            fn, left, right = _BINARY[type(op)], _build(a), _build(b)
            return lambda values: fn(left(values), right(values))
        case ast.UnaryOp(op=op, operand=a):
            fn, inner = _UNARY[type(op)], _build(a)
            return lambda values: fn(inner(values))
        case ast.BoolOp(op=ast.And(), values=items):
            parts = tuple(_build(v) for v in items)
            return lambda values: all(p(values) for p in parts)
        case ast.BoolOp(values=items):
            parts = tuple(_build(v) for v in items)
            return lambda values: any(p(values) for p in parts)
        case ast.Compare(left=a, ops=ops, comparators=rest):
            first = _build(a)
            chain = tuple((_COMPARE[type(op)], _build(item)) for op, item in zip(ops, rest, strict=True))

            def compare(values: Mapping[str, float]) -> bool:
                left = first(values)
                for fn, item in chain:
                    right = item(values)
                    if not fn(left, right):
                        return False
                    left = right
                return True

            return compare
        case ast.Tuple(elts=items) | ast.List(elts=items):
            parts = tuple(_build(v) for v in items)
            return lambda values: tuple(p(values) for p in parts)
        case ast.IfExp(test=t, body=a, orelse=b):
            test, yes, no = _build(t), _build(a), _build(b)
            return lambda values: yes(values) if test(values) else no(values)
        case ast.Call(func=ast.Name(id=fn), args=args):
            call, parts = _FUNCTIONS[fn], tuple(_build(v) for v in args)
            return lambda values: call(*(p(values) for p in parts))
    raise ExpressionError(f"nó inesperado: {type(node).__name__}")


class Expr:
    def __init__(self, source: str) -> None:
        self.source = source.strip()
        if not self.source:
            raise ExpressionError("expressão vazia")
        try:
            tree = ast.parse(self.source, mode="eval")
        except SyntaxError as exc:
            raise ExpressionError(f"'{self.source}': {exc.msg}") from exc
        names: set[str] = set()
        _check(tree.body, self.source, names)
        self.names = frozenset(names)
        self._eval = _build(tree.body)

    def check_names(self, known: set[str]) -> None:
        missing = sorted(self.names - known)
        if missing:
            raise ExpressionError(f"'{self.source}': sinal desconhecido {', '.join(missing)}")

    def __call__(self, values: Mapping[str, float]) -> float:
        try:
            return float(self._eval(values))
        except ZeroDivisionError:
            return 0.0
        except TypeError as exc:
            raise ExpressionError(f"'{self.source}': {exc}") from exc
