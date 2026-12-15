"""Sympy check of the explicit mu(r), sigma(r) that solve G_a = given, G_B = given along the encoder path (appendix A.11)."""
import sympy as sp

r, t, x, mu_p, u = sp.symbols("r t x mu_p u", real=True)
sig_p = sp.Symbol("sigma_p", positive=True)  # A.0: sigma_p > 0
k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)
s, Ga, Bf = sp.Function("s")(r), sp.Function("G_a"), sp.Function("B")

# identity used: g mu' - k mu = (g mu)'
m = sp.Function("m")(r)
print("(g m)' == g m' - k m:", sp.simplify((g * m).diff(r) - (g * m.diff(r) - k * m)) == 0)

# mu(r) = s + (1/g) int_r^t (mu_p - x + sigma_p^2 G_a(u)) du solves a + x - mu_p == sigma_p^2 G_a
mu = s + sp.Integral(mu_p - x + sig_p ** 2 * Ga(u), (u, r, t)) / g
a = k * (mu - s) + g * (s.diff(r) - mu.diff(r))
print("mu solves G_a equation:", sp.simplify((a + x - mu_p - sig_p ** 2 * Ga(r)).doit()) == 0)

# sigma(r) = (1/g) int_r^t B(u) du solves k sigma - g sigma' == B(r)
sig = sp.Integral(Bf(u), (u, r, t)) / g
print("sigma solves B equation:", sp.simplify((k * sig - g * sig.diff(r) - Bf(r)).doit()) == 0)

# rate only (G_a = 0, B = sigma_p): mu = s + (1 - r)(mu_p - x), sigma = (1 - r) sigma_p
mu0 = (s + sp.integrate(mu_p - x, (u, r, t)) / g)
sig0 = sp.integrate(sig_p, (u, r, t)) / g
print("rate-only mu == s + (1-r)(mu_p - x):", sp.simplify(mu0 - (s + (1 - r) * (mu_p - x))) == 0)
print("rate-only sigma == (1-r) sigma_p:", sp.simplify(sig0 - (1 - r) * sig_p) == 0)

# B from G_B: B/sigma_p^2 - 1/B = G_B, positive root
GB = sp.Symbol("G_B", real=True)
Broot = (sig_p ** 2 * GB + sp.sqrt(sig_p ** 4 * GB ** 2 + 4 * sig_p ** 2)) / 2
print("B root solves G_B:", sp.simplify(Broot / sig_p ** 2 - 1 / Broot - GB) == 0, "| B(G_B=0) == sigma_p:", sp.simplify(Broot.subs(GB, 0) - sig_p) == 0)
