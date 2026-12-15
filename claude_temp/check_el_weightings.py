"""Sympy check of the Euler-Lagrange reduction for the velocity-KL rate under the weightings (training.typ)."""
import sympy as sp
from sympy.calculus.euler import euler_equations

r, t, x, mu_p, sig_p, m2, C = sp.symbols("r t x mu_p sigma_p m2 C", real=True)
mu, sig, p, s = (sp.Function(n)(r) for n in ("mu", "sigma", "p", "s"))
tau = s.diff(r)  # path tangent
k = (1 - t) / (1 - r) ** 2
g = (t - r) / (1 - r)

# 1. g' = -k
print("g' + k == 0:", sp.simplify(g.diff(r) + k) == 0)

a = k * (mu - s) + g * (tau - mu.diff(r))
B = k * sig - g * sig.diff(r)
KL = sp.log(sig_p / B) + (B ** 2 + (a + x - mu_p) ** 2) / (2 * sig_p ** 2) - sp.Rational(1, 2)  # nats, B > 0
G_a = (a + x - mu_p) / sig_p ** 2
G_B = B / sig_p ** 2 - 1 / B

weights = {"unweighted": sp.Integer(1), "(b)(c)(d)": (1 - r) ** 2, "(a)": m2 * (1 - r) ** 2}
for name, W in weights.items():
    L = p * W * KL
    el_mu, el_sig = (e.lhs for e in euler_equations(L, [mu, sig], r))  # dL/dmu - d/dr dL/dmu'
    # 2. EL reduces to g d/dr[p W G]  (dL/dmu - d/dr dL/dmu' = p W k G + d/dr(p W g G))
    red_mu = sp.simplify(el_mu - g * (p * W * G_a).diff(r))
    red_sig = sp.simplify(el_sig - g * (p * W * G_B).diff(r))
    print(f"{name}: EL_mu == g (pWG_a)':", red_mu == 0, "| EL_sigma == g (pWG_B)':", red_sig == 0)
    # 3. boundary coefficient dL/dmu' = -p W g G_a, vanishes at r = t
    bdy = sp.simplify(L.diff(mu.diff(r)) + p * W * g * G_a)
    print(f"{name}: dL/dmu' == -pWgG_a:", bdy == 0, "| g(t) =", g.subs(r, t))

# 4. homogeneous solution G = C / (p W) satisfies g (pWG)' = 0; G = 0 is the case C = 0
for name, W in weights.items():
    print(f"{name}: (p W * C/(p W))' == 0:", sp.simplify((p * W * (C / (p * W))).diff(r)) == 0)
