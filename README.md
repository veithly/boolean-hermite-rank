# Boolean Hermite Rank

Determine whether values and first partial derivatives at a collection of Boolean points uniquely determine a multivariate polynomial of bounded total degree. Coordinates are indexed by bits of an integer mask. The exact rational analyzer also returns a nonzero polynomial invisible to every supplied measurement when uniqueness fails.

    >>> from boolean_hermite_rank import analyze, modular_rank, value_gradient
    >>> audit = analyze(2, [0, 1, 2, 3])
    >>> audit.unisolvent
    True
    >>> audit = analyze(2, [0, 1, 2])
    >>> audit.unisolvent
    False
    >>> value_gradient(audit.monomials, audit.kernel, [0, 1])
    (Fraction(0, 1), (Fraction(0, 1), Fraction(0, 1)))
    >>> modular_rank(2, [0, 1, 2, 3])
    10

The measurement matrix uses coefficients in the monomial basis. A full rank modulo a prime certifies full rank over the rationals; a lower modular rank is not evidence of nonuniqueness. Rational elimination supplies the exact rank and a checkable kernel vector. This small-matrix tool uses dense Gaussian elimination and does not scale to high dimension and degree simultaneously.

Pure Python 3.10+ standard library. Run tests with `python -B -m unittest -q` and examples with `python -B -m doctest README.md`. MIT licensed.
