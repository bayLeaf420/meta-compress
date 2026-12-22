"""Sympy check of the Euler-Lagrange reduction when the decoder input is y = V + x = a + x + B xi (notes, gradient vanishes)."""
import sympy as sp
from sympy.calculus.euler import euler_equations

r, t, x, mu_p, sig_p, lam, m2 = sp.symbols("r t x mu_p sigma_p lambda m2", real=True)
k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)
mu, sig, p, s, W = (sp.Function(n)(r) for n in ("mu", "sigma", "p", "s", "W"))
A, Bs = sp.symbols("A B_")
a = k * (mu - s) + g * (s.diff(r) - mu.diff(r))
B = k * sig - g * sig.diff(r)
KL = sp.log(sig_p / B) + (B ** 2 + (a + x - mu_p) ** 2) / (2 * sig_p ** 2)
Dd = sp.Function("Dd")  # averaged weighted distortion as a function of (a, B), its own time weights included
L = p * (W * KL + Dd(a, B))
el_mu, el_sig = (e.lhs for e in euler_equations(L, [mu, sig], r))
G_a, G_B = (a + x - mu_p) / sig_p ** 2, B / sig_p ** 2 - 1 / B
D_a = sp.Subs(sp.Derivative(Dd(A, Bs), A), (A, Bs), (a, B)).doit()
D_B = sp.Subs(sp.Derivative(Dd(A, Bs), Bs), (A, Bs), (a, B)).doit()
psi_a, psi_b = W * G_a + D_a, W * G_B + D_B
print("EL_mu == g (p (W G_a + D_a))':", sp.simplify((el_mu - g * (p * psi_a).diff(r)).doit()) == 0)
print("EL_sigma == g (p (W G_B + D_B))':", sp.simplify((el_sig - g * (p * psi_b).diff(r)).doit()) == 0)
bdy = sp.simplify((L.diff(mu.diff(r)) + p * g * psi_a).doit())
print("boundary coefficient dL/dmu' == -p g (W G_a + D_a):", bdy == 0)

# balance G_a = -D_a / W per option, D_a = lam * c_opt * E, with E = EE[2 t_d rho h] (P) or EE[2 rho h / t_d] (Q)
P, Q = sp.symbols("P Q")
opts = {"unweighted": (1, lam * Q, -lam * Q), "(a)": (m2 * (1 - r) ** 2, lam * (1 - r) ** 2 * P, -lam * P / m2),
        "(b)": ((1 - r) ** 2, lam * P, -lam * P / (1 - r) ** 2), "(c)": ((1 - r) ** 2, lam * Q, -lam * Q / (1 - r) ** 2),
        "(d)": ((1 - r) ** 2, lam * (1 - r) ** 2 * P, -lam * P)}
Ga = sp.Symbol("Ga")
for name, (Wo, Da, expect) in opts.items():
    print(f"{name}: G_a == table:", sp.simplify(sp.solve(Wo * Ga + Da, Ga)[0] - expect) == 0)
