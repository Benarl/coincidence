# from math import floor, log10

from sympy import (
    Add,
    E,
    EulerGamma,
    Mul,
    Number,
    Pow,
    Rational,
    count_ops,
    log,
    pi,
    simplify,
    sin,
)

# from src.custom.generation import Generator
# from src.custom.node import BinaryOp, F, Function, Number, Op
# from src.custom.score import c_score
from src.coincidence import Generator

n0 = Number("0")
n1 = Number("1")
n2 = Number("2")
n3 = Number("3")
n4 = Number("4")
n_1 = Number("-1")
epsilon = Number("10e-12")


def test_generator_loop():
    gen = Generator(expr_base={n1, n2}, depth=1)
    expr_set = set(gen.loop())

    diff = expr_set.symmetric_difference(
        {
            n0,
            n1,
            n2,
        }
    )
    assert len(diff) == 0

    gen = Generator(expr_base={n1, n2}, depth=1)
    gen.run()
    expr_set = set(gen.loop())
    diff = expr_set.symmetric_difference(
        {
            n0,
            Add(n1, n1, evaluate=False),
            Add(n2, n1, evaluate=False),
            Add(n1, n2, evaluate=False),
            Add(n2, n2, evaluate=False),
            Add(n1, Mul(n1, n_1), evaluate=False),
            Add(n2, Mul(n1, n_1), evaluate=False),
            Add(n1, Mul(n2, n_1), evaluate=False),
            Add(n2, Mul(n2, n_1), evaluate=False),
            Pow(n1, n1, evaluate=False),
            Pow(n1, n2, evaluate=False),
            Pow(n2, n1, evaluate=False),
            Pow(n2, n2, evaluate=False),
            Mul(n1, n1, evaluate=False),
            Mul(n1, n2, evaluate=False),
            Mul(n2, n1, evaluate=False),
            Mul(n2, n2, evaluate=False),
            log(n1),
            log(n2),
            sin(n1),
            sin(n2),
            Mul(n1, Pow(n2, -1), evaluate=False),
            Mul(n2, Pow(n2, -1), evaluate=False),
        }
    )
    assert len(diff) == 0


def test_generator_set_skip_integer():
    gen = Generator(depth=2, expr_base={n1, n2})
    gen.run()  # missing sin(2) and log(2)
    diff = set(gen.expr_set).symmetric_difference(
        {
            n0,
            n1,
            n2,
            log(n2),
            sin(n1),
            sin(n2),
            Rational(n1, n2),
        }
    )
    assert len(diff) == 0


def test_generator_set_with_integer():
    gen = Generator(depth=2, expr_base={n1, n2}, skip_integer=False)
    gen.run()
    diff = set(gen.expr_set).symmetric_difference(
        {
            Number("-2"),
            n_1,
            n0,
            n1,
            n2,
            n3,
            n4,
            log(n2),
            sin(n1),
            sin(n2),
            Rational(n1, n2),
        }
    )
    assert len(diff) == 0


def test_generator_add_gap():
    gen = Generator(depth=1, expr_base={n1, n2}, skip_integer=True)
    add_gap = Add(n1, epsilon, evaluate=False)
    assert gen.rule_f(add_gap)

    add_gap2 = Add(n1, Number("10000"), evaluate=False)
    assert gen.rule_f(add_gap2)

    add_gap3 = Add(n1, Number("9999"), evaluate=False)
    assert not gen.rule_f(add_gap3)

    add_gap4 = Add(n1, Number("0"), evaluate=False)
    assert gen.rule_f(add_gap4)


def test_generator_pow_gap():
    gen = Generator(depth=1, expr_base={n1, n2}, skip_integer=True)
    pow_gap = Pow(n3, Add(n1, epsilon), evaluate=False)
    assert gen.rule_e(pow_gap)


def test_sympy():
    expr = Mul(Add(n1, n2), Pow(3, n_1, evaluate=False), evaluate=False)
    a1, a2 = expr.args


def test_generator_big_fraction():
    expr = Mul(Number("1024"), Pow(Number("8"), n_1, evaluate=False), evaluate=False)
    gen = Generator(depth=1, expr_base={n1, n2}, skip_integer=True)
    assert gen.rule_d(expr)
    expr = Mul(
        Number("279936"), Pow(Number("78125"), n_1, evaluate=False), evaluate=False
    )
    assert gen.rule_d(expr)


def test_redundant_coincidence():
    expr_base = n1 + E - EulerGamma - pi
    expr_red1 = n1 - pi - EulerGamma + E  # redundancy
    expr_red2 = E - EulerGamma + n1 - pi  # redundancy
    expr_nred3 = E - EulerGamma + n1 + pi  # different
    expr_ored4 = -expr_base  # opposite redundancy
    expr_comp1 = simplify(expr_base - expr_red1)
    expr_comp2 = simplify(expr_base - expr_red2)
    expr_comp3 = simplify(expr_base - expr_nred3)
    expr_comp4 = simplify(expr_base + expr_ored4)
    assert expr_comp1 == 0
    assert expr_comp2 == 0
    assert expr_comp3 != 0
    assert expr_comp4 == 0
    e1 = n1 + E
    e2 = EulerGamma + pi
    e3 = n1 - pi
    e4 = EulerGamma - E
    e5 = E - EulerGamma
    e6 = -n1 - pi
    e7 = -n1 + pi
    gen = Generator(filepath="test.csv")
    expr_set = {e1, e2, e3, e4, e5, e6, e7}
    gen.expr_set = expr_set
    expr_list = []
    for e in expr_set:
        expr_list.append((e, float(gen.timeout_eval(e)), count_ops(e)))
    gen.expr_list = expr_list
    gen.filter_coincidence_redundancy()


# def test_redundant_coincidence():
#     s1, s2 = "-143/12", "-131/11"
#     s3, s4 = "143/12", "131/11"
#     expr1 = simplify(f"{s1} - {s2}")
#     expr2 = simplify(f"{s3} - {s4}")
#     assert str(expr2 + expr1) == "0"


# def score(x: float, y: float):
#     x = pi
#     dec = []
#     for i in range(10):
#         dec.append(floor(x))
#         x = x % 1
#         x *= 10
#     return dec


# def test_score_2():
#     x = 1 / 7
#     y_list = [1e-1, 4e-2, 2e-3, 8e-4, 5e-5, 7e-6]
#     y = sum(y_list)
#     diff = x - y
#     log_diff = log10(diff)
#     score(0, 0)
#     print(x, y, diff, log_diff)


# def test_score():
#     test = [
#         [0.478, 0.456],
#         [1, 0],
#         [156.8, 156.4],
#         [10e-20, 0],
#         [1 / 3, 0.333],
#         [1 / 7, 0.1428],
#     ]
#     for a, b in test:
#         print(a, "\t", b, "\t", c_score(a, b))


# def test_class():
#     n=Number("1")
#     assert n.T == Number


def test_dummy():
    numbers = list(map(str, range(10))) + ["e", "pi"]
    assert sorted(numbers) == [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "e",
        "pi",
    ]


# def test_node():
#     # check simple order, compilation, evaluation, reduction
#     node = BinaryOp(Op.add, Number("5"), Function(F.sin, Number("5")))
#     assert node.compile() == "(sin(5)+5)"
#     assert node.eval() == sin(5) + 5
#     assert not node.reduce()

#     # check reduction True on sin(pi)
#     node = BinaryOp(Op.mul, Function(F.log, Number("2")), Function(F.sin, Number("pi")))
#     assert node.compile() == "(sin(pi)*log(2))"
#     assert node.reduce()


# def test_reduction():
#     # check reduction on multiplication
#     node = BinaryOp(Op.mul, Number("1"), Number("pi"))
#     assert node.compile() == "(pi*1)"
#     assert node.reduce()

#     node = BinaryOp(Op.mul, Number("pi"), Number("0"))
#     assert node.compile() == "(pi*0)"
#     assert node.reduce()

#     node = BinaryOp(Op.div, Number("0"), Number("e"))
#     assert node.compile() == "(0/e)"
#     assert node.reduce()

#     node = BinaryOp(Op.div, Number("e"), Number("0"))
#     assert node.compile() == "(e/0)"
#     assert node.reduce()

#     node = BinaryOp(Op.div, Number("e"), Number("1"))
#     assert node.compile() == "(e/1)"
#     assert node.reduce()

#     node = BinaryOp(Op.add, Number("0"), Function(F.sin, Number("3")))
#     assert node.compile() == "(sin(3)+0)"
#     assert node.reduce()

#     node = BinaryOp(Op.add, Function(F.sin, Number("3")), Number("0"))
#     assert node.compile() == "(sin(3)+0)"
#     assert node.reduce()

#     node = BinaryOp(Op.sub, Function(F.sin, Number("3")), Number("0"))
#     assert node.compile() == "(sin(3)-0)"
#     assert node.reduce()

#     node = BinaryOp(
#         Op.div,
#         BinaryOp(Op.mul, Number("pi"), Number("2")),
#         BinaryOp(Op.mul, Number("e"), Number("2")),
#     )
#     assert node.compile() == "((pi*2)/(e*2))"
#     assert node.reduce()

#     node = BinaryOp(Op.div, BinaryOp(Op.add, Number("5"), Number("1")), Number("3"))
#     assert node.compile() == "((5+1)/3)"
#     # assert node.reduce()


# def test_generation():
#     gen = Generator()
#     node = Number("1")
#     nodes = gen.expand(node)
#     reduced_nodes = gen.reduce(nodes)
#     reduce_test = [
#         "sin(1)",
#         "(9+1)",
#         "(e+1)",
#         "(pi+1)",
#         "(1/2)",
#         "(1/3)",
#         "(1/4)",
#         "(1/5)",
#         "(1/6)",
#         "(1/7)",
#         "(1/8)",
#         "(1/9)",
#         "(1/-2)",
#         "(1/-3)",
#         "(1/-4)",
#         "(1/-5)",
#         "(1/-6)",
#         "(1/-7)",
#         "(1/-8)",
#         "(1/-9)",
#         "(1/e)",
#         "(1/pi)",
#         "(1--9)",
#         "(-9-1)",
#         "(1-e)",
#         "(e-1)",
#         "(1-pi)",
#         "(pi-1)",
#     ]
#     print(list(map(str, reduced_nodes)))
#     assert reduce_test == list(map(str, reduced_nodes))
#     assert len(reduce_test) == 28


# def test_generation_2():
#     gen = Generator()
#     node = Number("2")
#     nodes = gen.expand(node)
#     reduced_nodes = gen.reduce(nodes)
#     reduce_test = [
#         "(-9-2)",
#         "(1/2)",
#         "(2--8)",
#         "(2--9)",
#         "(2-e)",
#         "(2-pi)",
#         "(2/-1)",
#         "(2/-2)",
#         "(2/-3)",
#         "(2/-4)",
#         "(2/-5)",
#         "(2/-6)",
#         "(2/-7)",
#         "(2/-8)",
#         "(2/-9)",
#         "(2/3)",
#         "(2/4)",
#         "(2/5)",
#         "(2/6)",
#         "(2/7)",
#         "(2/8)",
#         "(2/9)",
#         "(2/e)",
#         "(2/pi)",
#         "(8+2)",
#         "(9+2)",
#         "(e-2)",
#         "(e+2)",
#         "(pi-2)",
#         "(pi+2)",
#         "log(2)",
#         "sin(2)",
#     ]
#     print(list(map(str, reduced_nodes)))
#     assert reduce_test == list(map(str, reduced_nodes))
#     assert len(reduce_test) == 29
