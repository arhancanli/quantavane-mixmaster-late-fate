"""Floating-point checks (numpy) of formulas in the paper
"The late fate of the quantum mixmaster universe with a fluid clock depends on the boundary condition at zero volume".
Seven parts. Each part has a control: a false version of the formula that has to be rejected. The theorems are not tested.
An identity counts as confirmed if its relative error is below 1e-6, a false version as rejected if it misses by more than 1e-2.
The program prints one line per part and one RESULT line at the end.
"""
import numpy as np

ok = True
GOOD, BAD = 1e-6, 1e-2
rng = np.random.default_rng(20261231)
r3 = 3 ** 0.5
n = np.array([[.5, r3 / 2], [.5, -r3 / 2], [-1., 0.]])


def report(name, good, control, text):
    global ok
    ok = ok and bool(good) and bool(control)
    print(f"{name}: {'ok' if good else 'FAILED'}; control {'rejected' if control else 'FAILED (accepted)'}; {text}")


def W_gradW(b, sign):
    """curvature potential and gradient at the points b (last axis 2); sign = 1: type IX, -1: type VIII"""
    x = np.exp(4 * b @ n.T)
    w = 3 * (x ** 2).sum(-1) - 6 * (x[..., 0] * x[..., 1] + sign * x[..., 2] * (x[..., 0] + x[..., 1]))
    # derivative with respect to log x_i
    d = np.stack([6 * x[..., 0] ** 2 - 6 * x[..., 0] * (x[..., 1] + sign * x[..., 2]),
                  6 * x[..., 1] ** 2 - 6 * x[..., 1] * (x[..., 0] + sign * x[..., 2]),
                  6 * x[..., 2] ** 2 - 6 * sign * x[..., 2] * (x[..., 0] + x[..., 1])], -1)
    return w, 4 * d @ n


def diff1(f, x, h):
    return (8 * (f(x + h) - f(x - h)) - (f(x + 2 * h) - f(x - 2 * h))) / (12 * h)


def diff2(f, x, h):
    return (-f(x + 2 * h) + 16 * f(x + h) - 30 * f(x) + 16 * f(x - h) - f(x - 2 * h)) / (12 * h * h)


# ---- 1. new time t = exp(2a)/2, u = (2t)^(-1/2) v:  u'' = (2t)^(-1/2) (4 t^2 v_tt + v)
v = lambda t: np.sin(t) * t * t + 1
vtt = lambda t: 2 * np.sin(t) + 4 * t * np.cos(t) - t * t * np.sin(t)
a0 = np.array([-.4, .1, .37, .6])
t0 = np.exp(2 * a0) / 2
lhs = diff2(lambda a: v(np.exp(2 * a) / 2) * np.exp(-a), a0, 1e-3)
rhs = np.exp(-a0) * (4 * t0 ** 2 * vtt(t0) + v(t0))
e1, c1 = np.max(abs(lhs - rhs)), np.max(abs(lhs - rhs + np.exp(-a0) * v(t0)))
report("1 change of variables", e1 < GOOD, c1 > BAD, f"error {e1:.1e}, without the term v {c1:.2f}")

# ---- 2. decaying waves of type IX: t |K_E v| / |v| for v = exp(-t Phi + theta) t^(2+3k/2) h(xi), s = 3 (dust), E = 2
s, E, nu = 3., 2., .3
om = lambda t: (2 * t) ** ((s - 4) / 2)
xg, wg = np.polynomial.legendre.leggauss(40)


def theta(t, t0):
    x = t0 + (t - t0) * (xg + 1) / 2
    return (t - t0) / 2 * np.sum(wg * (3 - np.sqrt(9 - E * om(x))))


ax = np.linspace(-3, 3, 121)
XI = np.stack(np.meshgrid(ax, ax, indexing='ij'), -1).reshape(-1, 2)


def residual(w, t):
    b = XI / np.sqrt(t)
    f = lambda tt, x: np.exp(-(tt * np.exp(4 * x @ n.T).sum(-1) - 3 * t) + theta(tt, t)) * w(tt, x)
    h, k = 2e-3, 2e-3 / np.sqrt(t)
    f0, e = f(t, b), np.eye(2) * k
    ftt = (f(t + h, b) - 2 * f0 + f(t - h, b)) / h ** 2
    lap = sum((f(t, b + e[i]) - 2 * f0 + f(t, b - e[i])) / k ** 2 for i in range(2))
    r = -ftt + lap / (4 * t * t) - (W_gradW(b, 1)[0] + E * om(t) + (1 - nu ** 2) / (4 * t * t)) * f0
    return t * np.sqrt((r ** 2).sum() / (f0 ** 2).sum())


T = (20., 80., 320.)
r0 = [residual(lambda t, x: t ** 2 * np.ones(len(x)), t) for t in T]
r1 = [residual(lambda t, x: t ** 4 * x[:, 0], t) for t in T]            # t^(7/2) xi_1 = t^4 beta_+
rc = [residual(lambda t, x: t ** 3 * np.ones(len(x)), t) for t in T]    # wrong power
good = r0[2] < .6 * r0[1] < .36 * r0[0] * 1.2 and r1[2] < .6 * r1[1] < .36 * r1[0] * 1.2
report("2 decaying waves, k = 0 and 1", good, rc[2] > .9 * rc[1] > .8 * rc[0],
       "t|K_E v|/|v| at t = 20, 80, 320: " + "; ".join(" ".join(f"{x:.3f}" for x in r) for r in (r0, r1)) + "; wrong power: " + " ".join(f"{x:.2f}" for x in rc))

# ---- 3. t^2 Y^2 + Y^2 t^2 = 2 Y t^2 Y - 2 Y'(P)^2 for Y = 1/(1+P^2/N^2), as integral kernels
N = 3.
r = np.linspace(-14, 16, 600001)
dr = r[1] - r[0]
kY = lambda x: N / 2 * np.exp(-N * abs(x))
kY2 = lambda x: N / 4 * (1 + N * abs(x)) * np.exp(-N * abs(x))
P = np.linspace(-3000, 3000, 3000001)
Yp2 = (2 * P / N ** 2 / (1 + P ** 2 / N ** 2) ** 2) ** 2
e3, c3 = 0., 9.
for t, tp in ((1., 1.3), (.7, 2.), (.5, .6)):
    left = (t * t + tp * tp) * kY2(t - tp)
    first = 2 * np.sum(kY(t - r) * r ** 2 * kY(r - tp)) * dr
    second = 2 * np.sum(Yp2 * np.cos(P * (t - tp))) * (P[1] - P[0]) / (2 * np.pi)
    e3, c3 = max(e3, abs(left - first + second) / left), min(c3, abs(left - first) / left)
report("3 operator identity for low momenta", e3 < GOOD, c3 > BAD, f"error {e3:.1e}, without Y'^2 {c3:.3f}")

# ---- 4. 4W + c.grad W <= 13 d W + small terms far out, field c = -(1-d) beta/(l^2+|beta|^2)^(1/2), d = 1/8, both types
d, l = 1 / 8, 64.
worst, half = -9., 9.
for sign in (1, -1):
    for rad in (400., 1000., 4000., 16000.):
        an = np.concatenate([np.linspace(0, 2 * np.pi, 72001)] + [z + q * 10. ** np.linspace(-12, -1, 2000) for z in (0, 2 * np.pi / 3, 4 * np.pi / 3) for q in (1, -1)])
        b = rad * np.stack([np.cos(an), np.sin(an)], -1)
        y = 4 * b @ n.T
        x = np.exp(y - y.max(-1, keepdims=True))                         # scaled: the largest exponential is 1
        w = 3 * (x ** 2).sum(-1) - 6 * (x[:, 0] * x[:, 1] + sign * x[:, 2] * (x[:, 0] + x[:, 1]))
        D = np.stack([6 * x[:, 0] ** 2 - 6 * x[:, 0] * (x[:, 1] + sign * x[:, 2]), 6 * x[:, 1] ** 2 - 6 * x[:, 1] * (x[:, 0] + sign * x[:, 2]),
                      6 * x[:, 2] ** 2 - 6 * sign * x[:, 2] * (x[:, 0] + x[:, 1])], -1)
        rate = (b * (4 * D @ n)).sum(-1) / np.sqrt(l * l + rad * rad)
        worst = max(worst, (4 * w - (1 - d) * rate - 13 * d * w).max())
        half = min(half, (4 * w - .5 * rate - 13 * d * w).max())
report("4 inward field, |beta| = 400 to 16000", worst < 1e-9, half > BAD, f"maximum {worst:.1e}, half the speed {half:.2f}")

# ---- quadrature in beta for test functions exp(-6|beta|^2) (A + B beta_+ + C beta_-^2); they are narrow, so that the potential,
# which grows like exp(8|beta|), does not hide the other terms (with exp(-2|beta|^2) the false versions of parts 5, 6 were not seen)
ax = np.linspace(-2.6, 2.6, 337)
X, Yb = np.meshgrid(ax, ax, indexing='ij')
B2 = np.stack([X, Yb], -1)
da = (ax[1] - ax[0]) ** 2
gauss = np.exp(-6 * (X ** 2 + Yb ** 2))
integral = lambda f: float(np.real(np.sum(f)) * da)


def shape(A, B, C):
    p = A + B * X + C * Yb ** 2
    f = gauss * p
    fx, fy = gauss * (B - 12 * X * p), gauss * (2 * C * Yb - 12 * Yb * p)
    lap = gauss * (2 * C - 24 * (B * X + 2 * C * Yb ** 2) + (144 * (X ** 2 + Yb ** 2) - 24) * p)
    return f, fx, fy, lap


coef = (lambda t: (np.exp(1j * t), .4 * t - .3j, .5 + .2j * np.sin(t)),
        lambda t: (1j * np.exp(1j * t), .4 + 0j, .2j * np.cos(t)),
        lambda t: (-np.exp(1j * t), 0j, -.2j * np.sin(t)))

# ---- 5. the two identities of Section 3 for an arbitrary function v(t,beta), with R := -v_tt - M v, type IX
m0 = lambda t: .7 / t ** 2 + .3 * t ** .5
m0p = lambda t: -1.4 / t ** 3 + .15 * t ** -.5
WIX = W_gradW(B2, 1)[0]


def energy(t):
    f, fx, fy, _ = shape(*coef[0](t))
    ft = shape(*coef[1](t))[0]
    kin = integral(abs(fx) ** 2 + abs(fy) ** 2)
    return integral(abs(ft) ** 2) + kin / (4 * t * t) + integral((WIX + m0(t)) * abs(f) ** 2)


mass = lambda t: integral(abs(shape(*coef[0](t))[0]) ** 2)
e5, c5 = 0., 9.
for t in (1.1, 1.9, 3.2):
    f, fx, fy, lap = shape(*coef[0](t))
    ft, ftt = shape(*coef[1](t))[0], shape(*coef[2](t))[0]
    R = -ftt - (-lap / (4 * t * t) + (WIX + m0(t)) * f)
    kin = integral(abs(fx) ** 2 + abs(fy) ** 2)
    d1, d2 = diff1(energy, t, 1e-3), diff2(mass, t, 2e-3)
    work = -2 * integral(np.conj(ft) * R)
    rhs1 = work - kin / (2 * t ** 3) + m0p(t) * mass(t)
    common = -2 * energy(t) - 2 * integral(np.conj(f) * R)
    rhs2 = 4 * integral(abs(ft) ** 2) + common
    e5 = max(e5, abs(d1 - rhs1) / (1 + abs(d1)), abs(d2 - rhs2) / (1 + abs(d2)))
    c5 = min(c5, abs(d1 - work) / (1 + abs(d1)), abs(d2 - 2 * integral(abs(ft) ** 2) - common) / (1 + abs(d2)))
report("5 energy and virial identity in the time t", e5 < GOOD, c5 > BAD, f"error {e5:.1e}, false versions {c5:.3f}")

# ---- 6. the energy identity with a field that depends on the shape, type VIII, s = 2, lambda = 1.3, nu = 0.4
s, lam, nu, mu = 2., 1.3, .4, 3 - 12 / 7
W8, G8 = W_gradW(B2, -1)
tau = np.tanh(2 * r3 * Yb)
cx, cy = .5 + 0 * tau, -(r3 / 4) * tau
div = -1.5 * (1 - tau ** 2)
# second derivative of div in beta_-: d/dy = 2 sqrt3 (1-tau^2) d/dtau
lapdiv = -1.5 * 12 * (1 - tau ** 2) * (-2 * (1 - tau ** 2) + 4 * tau ** 2)
Qa = lambda a: np.exp(4 * a) * W8 + lam * np.exp(s * a) - nu ** 2


def EK(a):
    f, fx, fy, _ = shape(*coef[0](a))
    fa = shape(*coef[1](a))[0]
    e = .5 * abs(fa) ** 2 + np.real(np.conj(fa) * (cx * fx + cy * fy)) + .5 * (abs(fx) ** 2 + abs(fy) ** 2) + .5 * Qa(a) * abs(f) ** 2
    return integral(e + .5 * np.real((div + mu) * np.conj(f) * fa))


e6, c6 = 0., 9.
for a in (-1.2, -.8, -.4):                                             # small volumes, where the potential does not hide the last term
    f, fx, fy, lap = shape(*coef[0](a))
    fa, faa = shape(*coef[1](a))[0], shape(*coef[2](a))[0]
    Gs = faa - lap + Qa(a) * f
    ZQ = np.exp(4 * a) * (4 * W8 + cx * G8[..., 0] + cy * G8[..., 1]) + s * lam * np.exp(s * a)
    Zf = fa + cx * fx + cy * fy
    last = .25 * integral(lapdiv * abs(f) ** 2)
    rhs = integral(.5 * (ZQ - mu * Qa(a)) * abs(f) ** 2 + .5 * mu * (abs(fa) ** 2 - abs(fx) ** 2 - abs(fy) ** 2) - div * abs(fy) ** 2
                   + np.conj(Gs) * (Zf + .5 * (div + mu) * f)) + last
    lhs = diff1(EK, a, 1e-3)
    e6, c6 = max(e6, abs(lhs - rhs) / (1 + abs(lhs))), min(c6, abs(lhs - rhs + last) / (1 + abs(lhs)))
report("6 energy identity with a shape-dependent field", e6 < GOOD, c6 > BAD, f"error {e6:.1e}, without the last term {c6:.3f}")

# ---- 7. the polynomials p_n(z) = <x, C_z^n x> in a finite-dimensional model: R_+ has dimension 5, N dimension 6
unitary = lambda k: np.linalg.qr(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))[0]
C1, x = unitary(11), rng.normal(size=11) + 1j * rng.normal(size=11)
x /= np.linalg.norm(x)
PN = np.diag([0.] * 5 + [1.] * 6)


def family(vectors):
    """basis of N whose first two vectors span F; returns z -> C_z and B"""
    M = np.linalg.qr(np.column_stack(vectors + [PN @ (rng.normal(size=11) + 1j * rng.normal(size=11)) for _ in range(4)]))[0]
    c, sg = np.cos(.3), np.sin(.3)

    def Cz(z):
        S = np.zeros((6, 6), complex)
        S[0, 0] = S[1, 1] = c
        S[2, 0] = S[3, 1] = S[0, 2] = S[1, 3] = z * sg
        S[2, 2] = S[3, 3] = -z * z * c
        S[4, 4] = S[5, 5] = z
        return C1 @ (np.eye(11) - PN + M @ S @ M.conj().T)

    return Cz


zs = np.exp(2j * np.pi * np.arange(41) / 41)
power = np.linalg.matrix_power
Cz = family([PN @ x, PN @ C1.conj().T @ x])
p1 = np.array([np.vdot(x, Cz(z) @ x) for z in zs])
B = Cz(0)
mean = max(abs(np.mean([np.vdot(x, power(Cz(z), k) @ x) for z in zs]) - np.vdot(x, power(B, k) @ x)) for k in (1, 3, 8, 20))
e7 = max(np.ptp(p1.real), np.ptp(p1.imag), mean, max(np.linalg.norm(Cz(z).conj().T @ Cz(z) - np.eye(11)) for z in zs))
wrong = family([PN @ x, PN @ (rng.normal(size=11) + 0j)])
q1 = np.array([np.vdot(x, wrong(z) @ x) for z in zs])
decay = np.linalg.norm(power(B, 4000) @ x)
report("7 polynomials p_n, p_1 constant, p_n(0) = <x,B^n x>", e7 < GOOD and decay < BAD, np.ptp(q1.real) + np.ptp(q1.imag) > BAD,
       f"error {e7:.1e}, |B^4000 x| = {decay:.1e}, F without the second vector {np.ptp(q1.real) + np.ptp(q1.imag):.3f}")

print("RESULT ALL CHECKS PASSED" if ok else "RESULT SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
