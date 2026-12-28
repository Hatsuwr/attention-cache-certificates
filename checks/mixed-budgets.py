"""Exact checks for heterogeneous budgets."""
from fractions import Fraction as F
from itertools import product
from math import factorial

if not __debug__:
    raise RuntimeError('Enable assertions')


def multiply(a, b):
    return [sum(x*y for i, x in enumerate(a)
                for j, y in enumerate(b) if i+j == k)
            for k in range(len(a) + len(b) - 1)]


# Check the hyperbolic comparison through order 64 and the polynomial
# identity used on (0, 8/9].
cosh = [F(0) if i % 2 else F(1, factorial(i)) for i in range(65)]
sinh = [F(1, factorial(i)) if i % 2 else F(0) for i in range(65)]
series = [a-b for a, b in zip(multiply([2, -1], cosh),
                               multiply([0, F(5, 4)], sinh))]
P = [2, -1, -F(1, 4), -F(1, 2)]
assert series[:4] == P and all(c < 0 for c in series[4:65])
square = multiply(P, P)
assert square[:3] == [4, -4, 0]
gap = [-a for a in square[3:]]
assert gap == [F(3, 2), -F(17, 16), -F(1, 4), -F(1, 4)]
end = sum(c*F(8, 9)**j for j, c in enumerate(gap))
assert end > 0
print('Cubic comparison through order 64. Gap bracket at 8/9:', end)
