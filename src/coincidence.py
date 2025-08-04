from typing import Any, List, Set, Union

import numpy as np
from sympy import (
    Add,
    E,
    EulerGamma,
    GoldenRatio,
    Mul,
    Number,
    Pow,
    count_ops,
    ln,
    oo,
    pi,
    simplify,
    sin,
    symbols,
)
from sympy.core.function import FunctionClass
from timeout_decorator import TimeoutError, timeout

PHYSICS = True
EVALUATE = False
a, b, c, e, k, p, v = symbols("a b c e k p v")
constants_subs = {
    a: Number(6.02214076 * 10e23),
    b: Number(1.380649 * 10e-23),
    c: Number(299_792_458),
    e: Number(1.602176634 * 10e-19),
    k: Number(683),
    p: Number(6.62607015 * 10e-34),
    v: Number(9_192_631_770),
}
numbers = list(map(Number, range(11)))
n_1 = Number("-1")
constants = [a, b, c, e, k, p, v]
elements = list(map(str, range(3))) + constants
elements = list(map(str, range(13))) + ["GoldenRatio"]
elements = list(map(str, range(13))) + [c]
default_elements = numbers[:3] + [EulerGamma, GoldenRatio, E, pi]


class Generator:
    def __init__(
        self,
        depth=2,
        expr_base: Set[Number] | None = None,
        filepath: str | None = None,
        physics=False,
        skip_integer=True,
        write=False,
        threshold=1e-4,
    ):
        self.depth = depth
        self.expr_base: Set[Union[Number, Add, Pow, Mul, Any]] = set(
            expr_base or default_elements
        )
        self.expr_set: Set[Union[Number, Add, Pow, Mul, Any]] = (
            set()
        )  # self.expr_base.copy()
        self.expr_last = set()
        self.expr_values = set()
        self.expr_set_str: Set[str] = set()
        self.expr_dict = {}
        self.filepath = f"{filepath}.csv"
        self.operations: List[str] = ["+", "-", "*", "/", "**"]  # , "**"
        self.functions: List[FunctionClass] = [sin, ln]  # ["sin", "ln"]
        self.physics = physics
        self.skip_integer = skip_integer
        self.write = write
        self.threshold = threshold

    def loop(self):
        """Generator over all expression in expr_set + expr_base"""
        # first loop is obvious, return element from base
        if len(self.expr_set) == 0:
            for expr in self.expr_base:
                yield expr

        for expr1 in self.expr_set:
            for expr2 in self.expr_last:
                for op in self.operations:
                    if self.rule_op_zero(expr1, op, expr2) or self.rule_op_one(
                        expr1, op, expr2
                    ):
                        continue
                    if op == "+":
                        expr = Add(expr1, expr2, evaluate=EVALUATE)
                    elif op == "-":
                        expr = Add(expr1, Mul(expr2, n_1), evaluate=EVALUATE)
                    elif op == "*":
                        expr = Mul(expr1, expr2, evaluate=EVALUATE)
                    elif op == "/":
                        expr = Mul(expr1, Pow(expr2, -1), evaluate=EVALUATE)
                    elif op == "**":
                        expr = Pow(expr1, expr2, evaluate=EVALUATE)
                    else:
                        raise ValueError(f"operator unknown : {op}")
                    yield expr
                    # repeat for non commutative operator
                    if op in ["**", "-", "/"]:
                        if op == "-":
                            expr = Add(expr2, Mul(expr1, n_1), evaluate=EVALUATE)
                        elif op == "**":
                            expr = Pow(expr2, expr1, evaluate=EVALUATE)
                        elif op == "/":
                            expr = Mul(expr2, Pow(expr1, -1), evaluate=EVALUATE)
                        else:
                            raise ValueError(f"operator unknown : {op}")
                        yield expr

            for f in self.functions:
                expr = f(expr1)
                yield expr

    def feed(self, raw_expr):
        """Check all rules before adding expr in list"""
        try:
            expr = simplify(raw_expr, ratio=oo)

            if (
                self.rule_a(expr)
                or self.rule_b(expr, raw_expr)
                or self.rule_c(expr)
                or self.rule_d(expr)
                or self.rule_e(expr)
                or self.rule_f(expr)
            ):
                return

            value = self.timeout_eval(expr)
            value = float(value) if self.skip_integer else int(value)

            if self.rule_v(value):
                return

            self.expr_last.add(expr)
            self.expr_values.add(value)
            self.expr_set_str.add(str(expr))
            expr_count = count_ops(expr)
            self.expr_dict[str(expr)] = (value, expr_count)

            if self.filepath:
                self.file.write(f"{str(expr)},{value},{expr_count}\n")

        except (ValueError, ZeroDivisionError, TypeError):
            return

    def run(self):
        """Compute all irreductible expr for all depth level recursively"""
        if self.filepath:
            self.file = open(self.filepath, "w")
            self.file.write("str,val,cnt\n")

        for depth in range(1, self.depth + 1):
            # self.expr_last
            print("depth", depth)
            for i, expr in enumerate(self.loop()):
                self.feed(expr)
                if i % 1000 == 0:
                    print("\t", i, "/", len(self.expr_set.union(self.expr_base)))
            self.expr_set.update(self.expr_last)
            print("total", "unique", len(self.expr_set))

        if self.filepath:
            self.file.close()

    def rule_a(self, expr):
        """in case simplification gone wrong"""
        return expr is None

    def rule_b(self, expr, raw_expr):
        """skip on any reduction found"""
        return expr == raw_expr and str(expr) in self.expr_set_str

    def rule_c(self, expr):
        """integer values are skipped"""
        if self.skip_integer:
            return expr.is_integer
        return False

    def rule_d(self, expr):  # TODO rewrite with Mul
        """Fraction of big integer create uninteresting approximation"""
        return False
        if expr.func == Mul:
            left, right = expr.args  # always 2 argument in this context
            # if left > 1000 or right >
            return True
        return False

    def rule_e(self, expr):
        """Big number combined with small number produce fake coincidence"""
        if expr.func == Pow:
            base, exp = expr.args
            return self.almost(exp, 0) or self.almost(exp, 1) or self.almost(base, 1)
        return False

    def rule_f(self, expr):
        """Big number combined with small number produce fake coincidence"""
        if expr.func == Add:
            M, m = max(expr.args), min(expr.args)
            return m == 0 or self.almost(m / M, 0)
        return False

    def rule_v(self, value):
        """none and nan value are skipped"""
        # skipped redundant value but different expression. Keep from "re finding" identity
        # if value in expr_values:
        #     continue
        return value is None or np.isnan(value)

    def rule_op_zero(self, expr1, op, expr2):
        """Skip obvious result with zero operand"""
        return (expr1 == "0" or expr2 == "0") and op in [
            "**",
            "+",
            "*",
            "/",
        ]

    def rule_op_one(self, expr1, op, expr2):
        """Skip obvious result with one operand"""
        return (expr1 == "1" or expr2 == "1") and op in ["**", "*"]

    def almost(self, value, expected):
        return 0 < abs(value - expected) <= self.threshold

    @timeout(0.01)
    def timeout_eval(self, expr):
        try:
            if self.physics:
                return expr.subs(constants_subs).evalf()
            else:
                return expr.evalf()
        except TimeoutError:
            print("eval failed ", expr)
            return "nan"


# Example usage
# gen = Generator(depth=3)
# gen.run()
# print(len(gen.expr_set))
