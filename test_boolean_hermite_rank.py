import math
import random
import unittest
from fractions import Fraction
from itertools import combinations, product

from boolean_hermite_rank import analyze, matrix, modular_rank, monomials, value_gradient


class ExactTests(unittest.TestCase):
    def test_dimension_and_basis(self):
        for n in range(5):
            for d in range(5):
                b = monomials(n, d)
                self.assertEqual(len(b), math.comb(n+d, d))
                self.assertEqual(set(b), {p for p in product(range(d+1), repeat=n) if sum(p) <= d})

    def test_known_sets(self):
        self.assertTrue(analyze(0, [0]).unisolvent)
        self.assertFalse(analyze(0, []).unisolvent)
        self.assertTrue(analyze(2, range(4)).unisolvent)
        self.assertTrue(analyze(4, range(15)).unisolvent)
        self.assertEqual(analyze(2, range(3)).rank, 9)
        self.assertFalse(analyze(1, [0, 1], 4).unisolvent)

    def test_matrix_differential(self):
        rnd = random.Random(1267)
        for _ in range(150):
            n = rnd.randrange(5)
            d = rnd.randrange(5)
            nodes = [m for m in range(1 << n) if rnd.randrange(2)]
            B, M = matrix(n, nodes + nodes, d)
            rows = []
            for m in nodes:
                pt = [(m >> i) & 1 for i in range(n)]
                row = lambda j: tuple(
                    math.prod(x**a for x,a in zip(pt,b)) if j is None else
                    b[j] * math.prod(x**(a-(j == i)) for i,(x,a) in enumerate(zip(pt,b)))
                    if b[j]>0 else 0 for b in B)
                rows.extend(row(j) for j in [None] + list(range(n)))
            self.assertEqual(M,tuple(rows))

    def test_exact_certificate(self):
        for n in range(1,4):
            for nodes in combinations(range(1<<n), min(4,(1<<n)-1)):
                a = analyze(n,nodes)
                lower = modular_rank(n,nodes)
                self.assertLessEqual(lower,a.rank)
                if a.kernel is None:
                    self.assertTrue(a.unisolvent)
                    self.assertEqual(lower,len(a.monomials))
                else:
                    self.assertTrue(any(a.kernel))
                    for m in nodes:
                        pt = [(m>>i)&1 for i in range(n)]
                        self.assertEqual(value_gradient(a.monomials,a.kernel,pt), (0,(0,)*n))

    def test_arbitrary_rational_points(self):
        root = Fraction(1,3)
        v,g = value_gradient([(0,),(2,),(3,)], [Fraction(2),Fraction(1),Fraction(-1)], [root])
        self.assertEqual((v,g), (2+root**2-root**3,(2*root-3*root**2,)))

    def test_validation(self):
        for n,s in [(-1,[0]),(2,[4]),(2,[-1]),(True,[0]),(2,[True])]:
            with self.assertRaises(ValueError):
                analyze(n,s)
        with self.assertRaises(ValueError):
            modular_rank(2,[0], prime=25)
        with self.assertRaises(ValueError):
            value_gradient([(0,1)], [Fraction(1)], [0])

if __name__ == "__main__":
    unittest.main()
