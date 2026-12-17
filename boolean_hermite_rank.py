"""Exact value-and-gradient rank for low-degree polynomials on Boolean masks."""
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt, prod
from typing import Iterable, Sequence

Exponent = tuple[int, ...]


@dataclass(frozen=True)
class Audit:
    monomials: tuple[Exponent, ...]
    rank: int
    kernel: tuple[Fraction, ...] | None

    @property
    def unisolvent(self) -> bool:
        return self.rank == len(self.monomials)


def _nonnegative(value: int, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


def monomials(dimension: int, degree: int = 3) -> tuple[Exponent, ...]:
    """Every exponent tuple of total degree at most degree, in lexical order."""
    _nonnegative(dimension, "dimension")
    _nonnegative(degree, "degree")

    def walk(i: int, remaining: int):
        if i == dimension:
            yield ()
            return
        for a in range(remaining + 1):
            for tail in walk(i + 1, remaining - a):
                yield (a,) + tail

    return tuple(walk(0, degree))


def matrix(dimension: int, masks: Iterable[int], degree: int = 3):
    """Return (monomials, rows); each distinct mask supplies value then gradient."""
    basis = monomials(dimension, degree)
    nodes = set()
    for s in masks:
        _nonnegative(s, "mask")
        if s.bit_length() > dimension:
            raise ValueError("mask contains a bit outside the dimension")
        nodes.add(s)
    supports = [sum(1 << i for i, a in enumerate(b) if a) for b in basis]
    rows = []
    for node in sorted(nodes):
        rows.append(tuple(int(s & ~node == 0) for s in supports))
        for i in range(dimension):
            bit = 1 << i
            rows.append(tuple(b[i] if ((s ^ bit if b[i] == 1 else s) & ~node == 0) else 0
                              for s, b in zip(supports, basis)))
    return basis, tuple(rows)


def analyze(dimension: int, masks: Iterable[int], degree: int = 3) -> Audit:
    """Compute exact rational rank and a nonzero invisible polynomial if any."""
    basis, M = matrix(dimension, masks, degree)
    A = [list(map(Fraction, row)) for row in M]
    pivots = []
    for j in range(len(basis)):
        r = len(pivots)
        z = next((u for u in range(r, len(A)) if A[u][j]), None)
        if z is None:
            continue
        A[r], A[z] = A[z], A[r]
        for u in range(r + 1, len(A)):
            if A[u][j]:
                v = A[u][j] / A[r][j]
                for c in range(j, len(basis)):
                    A[u][c] -= v * A[r][c]
        pivots.append(j)
    r = len(pivots)
    if r == len(basis):
        return Audit(basis, r, None)
    pivotset = set(pivots)
    free = next(j for j in range(len(basis)) if j not in pivotset)
    coef = [Fraction(0) for _ in basis]
    coef[free] = Fraction(1)
    for i, j in reversed(list(enumerate(pivots))):
        coef[j] = -sum((A[i][c] * coef[c] for c in range(j+1, len(basis))), Fraction(0)) / A[i][j]
    return Audit(basis, r, tuple(coef))


def modular_rank(dimension: int, masks: Iterable[int], degree: int = 3,
                 prime: int = 1009) -> int:
    """Return a certified rational-rank lower bound via an exact prime field."""
    if type(prime) is not int or prime < 2 or any(prime % p == 0 for p in range(2, isqrt(prime) + 1)):
        raise ValueError("modulus must be prime")
    basis, M = matrix(dimension, masks, degree)
    A = [[x % prime for x in row] for row in M]
    r = 0
    for j in range(len(basis)):
        z = next((u for u in range(r, len(A)) if A[u][j]), None)
        if z is None:
            continue
        A[r], A[z] = A[z], A[r]
        inv = pow(A[r][j], -1, prime)
        for u in range(r + 1, len(A)):
            v = (A[u][j] * inv) % prime
            if v:
                for c in range(j, len(basis)):
                    A[u][c] = (A[u][c] - v * A[r][c]) % prime
        r += 1
    return r


def value_gradient(basis: Sequence[Exponent], coefficients: Sequence[Fraction],
                   point: Sequence[int | Fraction]) -> tuple[Fraction, tuple[Fraction, ...]]:
    """Independently evaluate a polynomial and its gradient at a rational point."""
    if len(basis) != len(coefficients) or any(len(b) != len(point) for b in basis):
        raise ValueError("inconsistent coefficient/point dimensions")
    point = tuple(map(Fraction, point))
    value = Fraction(0)
    gradient = [Fraction(0) for _ in point]
    for b, c in zip(basis, coefficients):
        if not c:
            continue
        value += c * prod(x**a for x, a in zip(point, b))
        for i, a in enumerate(b):
            if a:
                gradient[i] += c * a * prod(x**(power - (j == i))
                                           for j, (x, power) in enumerate(zip(point, b)))
    return value, tuple(gradient)
