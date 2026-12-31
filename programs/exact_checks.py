"""Exact checks (rational arithmetic, standard library only) of algebraic formulas in the paper
"The late fate of the quantum mixmaster universe with a fluid clock depends on the boundary condition at zero volume".
Each part has a control: a false version of the statement that has to be rejected. The theorems are not tested.
The program prints one line per part and one RESULT line at the end.
"""
from fractions import Fraction as Q
from itertools import product

ok = True


def report(name, good, control):
    global ok
    ok = ok and good and control
    print(f"{name}: {'ok' if good else 'FAILED'}; control {'rejected' if control else 'FAILED (accepted)'}")


# ---------------------------------------------------------------- 1. Phi^2 - |grad Phi|^2/4 = -W, Delta Phi = 16 Phi
# g_i = exp(4 n_i.beta) with n_i.n_i = 1, n_i.n_j = -1/2, so g1 g2 g3 = 1. A polynomial in the g_i is a dictionary
# {exponents: coefficient}, and exponents are reduced with g1 g2 g3 = 1.
def red(m):
    k = min(m)
    return tuple(x - k for x in m)


def mul(A, B, f=lambda a, b: 1):
    R = {}
    for a, x in A.items():
        for b, y in B.items():
            c = red(tuple(p + q for p, q in zip(a, b)))
            R[c] = R.get(c, 0) + x * y * f(a, b)
    return {k: v for k, v in R.items() if v}


def add(*terms):
    R = {}
    for c, A in terms:
        for k, v in A.items():
            R[k] = R.get(k, 0) + c * v
    return {k: v for k, v in R.items() if v}


def dot(a, b):
    """grad(g^a).grad(g^b) = dot(a,b) g^(a+b)"""
    return 16 * sum(Q(a[i] * b[j]) * (1 if i == j else Q(-1, 2)) for i in range(3) for j in range(3))


g = [{(1, 0, 0): Q(1)}, {(0, 1, 0): Q(1)}, {(0, 0, 1): Q(1)}]


def W(sign):
    """sign = 1: type IX, sign = -1: type VIII"""
    return add(*[(3, mul(x, x)) for x in g], (-6, mul(g[0], g[1])), (-6 * sign, mul(g[0], g[2])), (-6 * sign, mul(g[1], g[2])))


Phi = add((1, g[0]), (1, g[1]), (1, g[2]))
diff = lambda sign: add((1, mul(Phi, Phi)), (Q(-1, 4), mul(Phi, Phi, dot)), (1, W(sign)))
lap = {k: v * (dot(k, k) - 16) for k, v in Phi.items() if dot(k, k) != 16}
report("1 identity of the exponent Phi (type IX), control type VIII", diff(1) == {} and lap == {}, diff(-1) != {})


# ---------------------------------------------------------------- 2. the operator O = 12 + 9 xi.grad - Delta/4 on polynomials
def O(p):
    R = {}
    for (i, j), v in p.items():
        R[(i, j)] = R.get((i, j), 0) + (12 + 9 * (i + j)) * v
        if i > 1:
            R[(i - 2, j)] = R.get((i - 2, j), 0) - Q(i * (i - 1), 4) * v
        if j > 1:
            R[(i, j - 2)] = R.get((i, j - 2), 0) - Q(j * (j - 1), 4) * v
    return {k: v for k, v in R.items() if v}


def eigenpolynomial(i, j):
    """solves O h = (12+9k) h with the leading term x^i y^j, k = i+j, from the top degree downwards"""
    k = i + j
    h, new = {(i, j): Q(1)}, {(i, j): Q(1)}
    while new:
        low = {}
        for (a, b), v in new.items():
            for c, d, f in ((a - 2, b, a * (a - 1)), (a, b - 2, b * (b - 1))):
                if f:
                    # ((12+9(c+d)) - (12+9k)) h_cd = (f/4) v
                    low[(c, d)] = low.get((c, d), 0) + Q(f, 4) * v / (9 * (c + d) - 9 * k)
        new = {m: v for m, v in low.items() if v}
        for m, v in new.items():
            h[m] = h.get(m, 0) + v
    return h


good, control = True, True
for i, j in product(range(5), range(5)):
    h, k = eigenpolynomial(i, j), i + j
    good &= O(h) == {m: (12 + 9 * k) * v for m, v in h.items()} and 6 * (2 + Q(3 * k, 2)) == 12 + 9 * k
    if max(i, j) > 1:                                               # x, y and xy are harmonic and are eigenvectors
        control &= O({(i, j): Q(1)}) != {(i, j): Q(12 + 9 * k)}    # the bare monomial is not an eigenvector
report("2 eigenpolynomials of O with eigenvalues 12+9k, power 2+3k/2, control bare monomials", good, control)

# ---------------------------------------------------------------- 3. the field c = (1/2, -(sqrt3/4) tanh theta) for type VIII
# with S = sinh theta, Ch = cosh theta at rational points S = (q^2-1)/(2q), Ch = (q^2+1)/(2q)
good, control = True, False
for q, M, e3 in product(range(1, 14), (Q(1, 7), Q(1), Q(11, 2), Q(30)), (Q(1, 5), Q(2), Q(9))):
    S, Ch = Q(q * q - 1, 2 * q), Q(q * q + 1, 2 * q)
    d_plus = 48 * M * M * S * S - 24 * M * e3 * Ch - 24 * e3 * e3
    d_minus = 24 * M * M * S * Ch + 12 * M * e3 * S                 # derivative in theta; d/dbeta_- = 2 sqrt3 d/dtheta
    w = 12 * M * M * S * S + 12 * M * e3 * Ch + 3 * e3 * e3
    cgrad = Q(1, 2) * d_plus - Q(3, 2) * (S / Ch) * d_minus         # (sqrt3/4)(2 sqrt3) = 3/2
    good &= cgrad + w == -18 * M * e3 * S * S / Ch - 9 * e3 * e3 and cgrad <= -w
    control |= Q(1, 2) * d_plus > -w                                # constant field (1/2, 0)
report("3 c.grad W <= -W for type VIII, control constant field (1/2,0)", good, control)


# ---------------------------------------------------------------- 4. the quadratic form of the energy estimate
def minors(s, r, tau):
    """matrix ((r-mu, r c+, r c-), (r c+, R, 0), (r c-, 0, R - 3(1-tau^2))), c+ = 1/2, c-^2 = 3 tau^2/16"""
    R = max(Q(3), s)
    mu = R - r
    A, B, D = r - mu, R, R - 3 * (1 - tau * tau)
    p, m = r * r / 4, r * r * 3 * tau * tau / 16
    return A, D, A * B - p, A * D - m, A * B * D - p * D - m * B


taus = [Q(k, 60) for k in range(61)]
values = [Q(12, 7), Q(9, 5), Q(2), Q(5, 2), Q(3), Q(10, 3), Q(4), Q(5), Q(6)]
good = all(min(minors(s, Q(12, 7) if s <= 3 else s, t)) >= 0 for s in values for t in taus)
control = any(min(minors(Q(2), Q(17, 10), t)) < 0 for t in taus)
report("4 the quadratic form is not negative for r = 12/7 (s <= 3) and r = s (s > 3), control r = 17/10", good, control)


# ---------------------------------------------------------------- 5. the block S_z, Gaussian rationals (pairs)
class G:
    def __init__(s, a, b=0):
        s.a, s.b = Q(a), Q(b)

    def __add__(s, o):
        return G(s.a + o.a, s.b + o.b)

    def __mul__(s, o):
        return G(s.a * o.a - s.b * o.b, s.a * o.b + s.b * o.a)

    def conj(s):
        return G(s.a, -s.b)

    def __eq__(s, o):
        return s.a == o.a and s.b == o.b


def matmul(A, B):
    n = len(A)
    out = [[G(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                out[i][j] = out[i][j] + A[i][k] * B[k][j]
    return out


def S(z, c, sg, corner):
    """on F + F' + N'' (one dimension each)"""
    o = G(0)
    return [[G(c), z * G(sg), o], [z * G(sg), corner(z, c), o], [o, o, z]]


one = [[G(1 if i == j else 0) for j in range(3)] for i in range(3)]
adj = lambda A: [[A[j][i].conj() for j in range(3)] for i in range(3)]
good, control = True, True
for (p, q), (c, sg) in product(((1, 0), (2, 1), (3, 2), (1, 4), (5, 2)), ((Q(3, 5), Q(4, 5)), (Q(12, 13), Q(5, 13)))):
    n = p * p + q * q
    z = G(Q(p * p - q * q, n), Q(2 * p * q, n))                     # a point of the unit circle
    A = S(z, c, sg, lambda z, c: z * z * G(-c))
    good &= matmul(adj(A), A) == one and all(A[i][j] == A[j][i] for i in range(3) for j in range(3))
    # |(S_z - 1) f|^2 = 2 - 2c for the unit vector f of F
    good &= (c - 1) ** 2 + sg ** 2 == 2 - 2 * c
    if (p, q) != (1, 0):
        A = S(z, c, sg, lambda z, c: z * G(-c))                     # wrong corner: z in place of z^2
        control &= matmul(adj(A), A) != one
report("5 the block S_z is unitary and symmetric, control: corner -zc in place of -z^2 c", good, control)

print("RESULT ALL CHECKS PASSED" if ok else "RESULT SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
