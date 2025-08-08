from math import log
from typing import Any, List, Set, Tuple, Union

import numpy as np
from sympy import (
    Add,
    E,
    EulerGamma,
    GoldenRatio,
    Mul,
    Number,
    Pow,
    Rational,
    cancel,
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


def transform_constant(mantis, exponent):
    return mantis * exponent
    return mantis
    return ln(mantis)


EVALUATE = False
a, b, c, e, k, p, v = symbols("a b c e k p v")
constants_subs = {
    a: Number(transform_constant(6.02214076, 1e23)),
    b: Number(transform_constant(1.380649, 1e-23)),
    c: Number(transform_constant(2.99792458, 1e8)),
    e: Number(transform_constant(1.602176634, 1e-19)),
    k: Number(transform_constant(6.83, 1e2)),
    p: Number(transform_constant(6.62607015, 1e-34)),
    v: Number(transform_constant(9.192631770, 1e9)),
}
numbers = list(map(Number, range(30)))
n_1 = Number("-1")
constants = [a, b, c, e, k, p, v]
elements = numbers[:13] + ["GoldenRatio"]
elements = numbers[:8]
elements = numbers[:5] + [EulerGamma, GoldenRatio, E, pi]
elements = [pi]
elements = numbers[:3] + constants

default_elements = elements
UnionExpr = Union[Number, Add, Pow, Mul, Any]
# l = Function("l")


class Generator:
    def __init__(
        self,
        depth=2,
        expr_base: Set[Number] | None = None,
        filepath: str | None = None,
        physics=False,
        skip_integer=True,
        threshold=1e-4,
    ):
        self.depth = depth
        self.expr_base: Set[UnionExpr] = set(expr_base or default_elements)
        self.expr_base.update(set(numbers[:1]))  # always need at least one and 0

        self.expr_set: Set[UnionExpr] = set()  # total set as sympy object
        self.expr_last = set()  # last set of expressions by depth
        self.expr_current = set()  # growing set of expressions
        self.expr_values = set()  # values of expressions
        self.expr_set_str: Set[str] = set()  # string of expressions
        self.expr_list: List[Tuple[Any, float, float]] = []  #
        self.filepath = filepath
        self.operations: List[str] = ["+", "-", "*", "/", "**"]  # , "**"
        self.functions: List[FunctionClass] = [sin, ln]  # ["sin", "ln"]
        self.physics = physics
        self.subs = constants_subs if self.physics else {}
        self.skip_integer = skip_integer
        self.threshold = threshold
        self.upper_bound = 1e5

    def loop(self):
        """Generator over all expression in expr_set + expr_base"""
        # first loop is obvious, return element from base
        if len(self.expr_set) == 0:
            for expr in self.expr_base:
                yield expr

        for expr1 in self.expr_set:  # 4*n*m-
            for expr2 in (
                self.expr_last
            ):  # second loop over last depth expressions to avoid redundancy
                for op in self.operations:
                    if (
                        self.rule_op_zero(expr1, op, expr2)
                        or self.rule_op_one(expr1, op, expr2)
                        or self.rule_op_same(expr1, op, expr2)
                    ):
                        continue
                    if op == "+":
                        expr = Add(expr1, expr2, evaluate=EVALUATE)
                    elif op == "-":
                        expr = Add(expr1, Mul(expr2, n_1), evaluate=EVALUATE)
                        yield expr
                        expr = Add(expr2, Mul(expr1, n_1), evaluate=EVALUATE)
                    elif op == "*":
                        expr = Mul(expr1, expr2, evaluate=EVALUATE)
                    elif op == "/":
                        expr = Mul(
                            expr1, Pow(expr2, -1, evaluate=EVALUATE), evaluate=EVALUATE
                        )
                        yield expr
                        expr = Mul(
                            expr2,
                            Pow(expr1, -1, evaluate=EVALUATE),
                            evaluate=EVALUATE,
                        )
                    elif op == "**":
                        expr = Pow(expr1, expr2, evaluate=EVALUATE)
                        yield expr
                        expr = Pow(expr2, expr1, evaluate=EVALUATE)
                    else:
                        raise ValueError(f"operator unknown : {op}")
                    yield expr
                    # repeat for non commutative operator

            for f in self.functions:
                expr = f(expr1)
                yield expr

    def feed(self, raw_expr: UnionExpr, depth: int):
        """Check all rules before adding expr in list"""
        if depth > 1:
            try:
                if (
                    self.rule_integer(raw_expr)
                    or self.rule_d(raw_expr)
                    or self.rule_e(raw_expr)
                    or self.rule_too_big(raw_expr)
                    or self.rule_f(raw_expr)
                ):
                    return

                value = self.timeout_eval(raw_expr)
                value = float(value)  # if self.skip_integer else int(value)

                if self.rule_v(value):
                    return

                expr = cancel(raw_expr)
                if self.rule_reduction(expr, raw_expr):
                    return

            except (ValueError, ZeroDivisionError, TypeError):
                return
        else:  # include expr without rules on first turn
            expr = cancel(raw_expr)
            value = self.timeout_eval(expr)
            value = float(value)

        self.expr_current.add(expr)
        self.expr_values.add(value)
        self.expr_set_str.add(str(expr))
        expr_count = count_ops(expr)
        self.expr_list.append((expr, value, expr_count))

        if self.filepath:
            self.file.write(f"{str(expr)},{value},{expr_count}\n")

    def export(self):
        if self.filepath:
            with open(self.filepath) as file:
                file.write("str,val,cnt\n")
                for expr in self.expr_set:
                    s = str(expr)
                    v = self.timeout_eval(expr)
                    c = count_ops(expr)
                    file.write(f"{s},{v},{c}\n")

    def run(self):
        """Compute all irreductible expr for all depth level recursively"""
        if self.filepath:
            self.file = open(self.filepath, "w")
            self.file.write("str,val,cnt\n")

        for depth in range(1, self.depth + 1):
            self.expr_current = set()
            i = 0
            for i, expr in enumerate(self.loop()):
                self.feed(expr, depth)
            self.expr_set.update(self.expr_current)
            self.expr_last = self.expr_current
            print(
                "depth",
                depth,
                "parsed",
                str(i + 1),
                "added",
                len(self.expr_current),
                "total",
                len(self.expr_set),
            )

        if self.filepath:
            self.file.close()
            # self.filter_coincidence_redundancy()

    def rule_reduction(self, expr, raw_expr):
        """skip on any reduction found"""
        return expr == raw_expr and str(expr) in self.expr_set_str

    def rule_integer(self, expr):
        """integer values are skipped"""
        if self.skip_integer:
            return expr.is_integer
        return False

    def rule_d(self, expr):  # TODO rewrite with Mul
        """Fraction of big integer create uninteresting approximation"""
        if expr.func == Mul:
            left, right = expr.args  # always 2 argument in this context
            if left.is_integer and right.func == Pow:
                base, exp = right.args
                if base.is_integer and exp == -1:
                    return (
                        abs(base).subs(self.subs) > self.upper_bound
                        or abs(left).subs(self.subs) > self.upper_bound
                    )

        if expr.func == Rational:
            left, right = (
                expr.numerator,
                expr.denominator,
            )  # always 2 argument in this context
            return (
                abs(left).subs(self.subs) > self.upper_bound
                or abs(right).subs(self.subs) > self.upper_bound
            )

        if expr.func == Pow:
            base, exp = expr.args
            if base.is_integer and exp == -1:
                return abs(base).subs(self.subs) > self.upper_bound
        return False

    def rule_e(self, expr):
        """Big number combined with small number produce fake coincidence"""
        if expr.func == Pow:
            base, exp = expr.args
            return self.almost(exp, 0) or self.almost(exp, 1) or self.almost(base, 1)
        return False

    def rule_too_big(self, expr):
        if expr.func == Pow:
            base, exp = expr.args
            # https://www.desmos.com/calculator/2gdk8nfek9
            return (exp.subs(self.subs) * log(base.subs(self.subs))) > self.upper_bound
        return False

    def rule_f(self, expr):
        """Big number combined with small number produce fake coincidence"""
        if expr.func == Add:
            a, b = expr.args
            m = a if (a <= b).subs(self.subs) else b  # min
            if m == 0:
                return True
            M = a if (a > b).subs(self.subs) else b  # max
            if M == 0:
                return False
            return self.almost(m / M, 0)
        return False

    def rule_v(self, value):
        """none and nan value are skipped"""
        # skipped redundant value but different expression. Keep from "re finding" identity
        return (
            value > self.upper_bound
            or value is None
            or np.isnan(value)
            or value in self.expr_values
        )

    def rule_op_zero(self, expr1, op, expr2):
        """
        Skip results with operand zero
        x**0=1, 0**x=0, 0**0=u, x+0=x, 0+x=x, 0+0=0, 0*x=0, x*0=0, 0*0=0, 0/x=0, x/0=u, 0/0=u, x-0=x
        """
        return (
            (expr1 == 0 or expr2 == 0)
            and op
            in [
                "**",
                "+",
                "*",
                "/",
            ]
            or expr2 == 0
            and op == "-"
        )

    def rule_op_same(self, expr1, op, expr2):
        """Skip results on cancelling operations"""
        return expr1 == expr2 and op in ["-", "/"]

    def rule_op_one(self, expr1, op, expr2):
        """Skip results with operand 1"""
        return (expr1 == 1 or expr2 == 1) and op in ["**", "*"]

    def almost(self, value, expected):
        return 0 < abs(value - expected).subs(self.subs) <= self.threshold

    @timeout(0.1)
    def timeout_eval(self, expr):
        try:
            if self.physics:
                return expr.subs(constants_subs).evalf()
            else:
                return expr.evalf()
        except TimeoutError:
            print("eval failed ", expr)
            return "nan"

    def filter_coincidence_redundancy(self):
        def compute_diff(a: float, b: float):
            M, m = max(a, b), min(a, b)
            if m == 0:
                return 0
            return abs(M / m - 1)

        # sort by value
        self.expr_list = sorted(self.expr_list, key=lambda x: x[1])

        # Compute difference between 2 consecutive valued expression
        expr_compare_diff = []
        size = len(self.expr_list) - 1
        for i in range(size):
            expr1, value1, count1 = self.expr_list[i]
            expr2, value2, count2 = self.expr_list[i + 1]
            expr_compare_diff.append(
                [
                    expr1,
                    expr2,
                    value1,
                    value2,
                    count1 + count2,
                    compute_diff(value1, value2),
                ]
            )

        # sort by difference
        expr_compare_diff = sorted(expr_compare_diff, key=lambda x: x[2])

        # record unique expressions
        size = len(expr_compare_diff) - 1
        expr_compare_diff2 = []
        if self.filepath:
            self.file2 = open(self.filepath, "w")

        if self.filepath:
            self.file2.write("eq,val1,val2,diff,cpx\n")
        i = 0
        flag = False
        row1: List = []
        while i < size:
            e1, e2, v1, v2, c, d = expr_compare_diff[i] if not flag else row1
            eq1 = e1 - e2
            e3, e4, _, _, _, _ = expr_compare_diff[i + 1]
            eq2 = e3 - e4
            e_simp = simplify(eq1 - eq2)
            if e_simp == 0:
                if not flag:
                    s = f"{str(e1)}={str(e2)}"
                    if self.filepath:
                        self.file2.write(f"{s},{v1},{v2},{d},{c}\n")
                    expr_compare_diff2.append([s, v1, v2, d, c])
                    flag = True  # compare next strings with same equation
                    row1 = expr_compare_diff[i]
            else:
                flag = False
                s = f"{str(e1)}={str(e2)}"
                if self.filepath:
                    self.file2.write(f"{s},{v1},{v2},{d},{c}\n")
                expr_compare_diff2.append([s, v1, v2, d, c])
            i += 1
        return expr_compare_diff2


# Example usage
# gen = Generator(depth=3)
# gen.run()
# print(len(gen.expr_set))
