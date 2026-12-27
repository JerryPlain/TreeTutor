import pytest

from verdicttree.claims import test_claim as check_claim
from verdicttree.claims import test_claims as check_claims


@pytest.mark.parametrize(
    "claim",
    [
        "binomial(6, 2) * 4 == 60",
        "1/3 + 1/6 == 1/2",
        "expand((x + 1)^2) == x^2 + 2*x + 1",
        "solve(x**2 - 5*x + 6, x) == [3, 2]",
        "solve(2*x + 4 - 10, x) == 3",
        "sqrt(2) == 1.41",
        "sqrt(50) == 5*sqrt(2)",
        "gcd(180, 168) == 12",
        "7 % 3 == 1",
        "3/7 < 1/2",
        "isprime(97) == isprime(89)",
        "Matrix([[1, 2], [3, 4]]) * Matrix([[1], [1]]) == Matrix([[3], [7]])",
    ],
)
def test_true_claims(claim):
    assert check_claim(claim)[0] is True


@pytest.mark.parametrize(
    "claim",
    [
        "17 * 23 == 381",
        "sqrt(2) == 1.42",
        "expand((x + 1)**2) == x**2 + 1",
        "solve(x**2 - 4, x) == [2]",
        "gcd(180, 168) == 252",
        "1/2 < 3/7",
    ],
)
def test_false_claims(claim):
    truth, line = check_claim(claim)
    assert truth is False and "FALSE" in line


@pytest.mark.parametrize(
    "claim",
    [
        "x == 5",  # says what x is; there is nothing to compute
        "x**2 == 4*x",  # an equation, not an identity
        "y == 2*x + 1",
        "60 == 60",
        "3 == 4",
        "the area is 12",
        "",
    ],
)
def test_undecided_claims(claim):
    assert check_claim(claim)[0] is None


@pytest.mark.parametrize(
    "claim",
    [
        "__import__('os').system('true') == 0",
        "().__class__ == 1",
        "open('x') == 1",
        "(lambda: 1)() == 1",
        "[a for a in (1, 2)] == 1",
        "'a' * 3 == 1",
    ],
)
def test_code_is_not_executed(claim):
    truth, line = check_claim(claim)
    assert truth is None and "not testable" in line


def test_one_false_claim_refutes_the_step():
    assert check_claims(["2 + 2 == 4", "2 * 3 == 7"])[0] == "refuted"
    assert check_claims(["2 + 2 == 4", "x == 5"])[0] == "confirmed"
    assert check_claims(["x == 5"])[0] == "unknown"
    assert check_claims([])[0] == "unknown"
