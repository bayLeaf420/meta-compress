"""Sympy check of the appendix steps not covered by the earlier checks (A.3 S3, A.5 Step 16, N1, N8, N9, N11, N12)."""
import sympy as sp
from sympy.calculus.euler import euler_equations

r, t, x, y, rd, lam, mu_p, sig_p = sp.symbols("r t x y r_d lambda mu_p sigma_p", real=True)
k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)

# A.8 S3: full EL derivative minus the case S field (p W k G_a) equals the dropped term (p W g G_a)'
mu, p, s, W = (sp.Function(n)(r) for n in ("mu", "p", "s", "W"))
a = k * (mu - s) + g * (s.diff(r) - mu.diff(r))
G_a = (a + x - mu_p) / sig_p ** 2
KLa = (a + x - mu_p) ** 2 / (2 * sig_p ** 2)  # the part of the KL that depends on mu
el = euler_equations(p * W * KLa, [mu], r)[0].lhs
print("S3: EL - pWkG_a == (pWgG_a)':", sp.simplify(el - p * W * k * G_a - (p * W * g * G_a).diff(r)) == 0)

# A.5 Step 16: P(r) = -int_0^r F/g du satisfies g P' + F = 0 and P(0) = 0
F, u = sp.Function("F"), sp.Symbol("u")
P = -sp.Integral(F(u) / g.subs(r, u), (u, 0, r))
print("Step 16: g P' + F == 0:", sp.simplify(g * P.diff(r) + F(r)) == 0, "| P(0) == 0:", P.subs(r, 0).doit() == 0)

# A.9 with a concrete decoder D(z, t), z = t y + (1 - t) x, v = y - x
tt = sp.Symbol("tau", positive=True)
Z, T = sp.symbols("Z T")
Dc = sp.sin(Z * T) + Z ** 3 * T ** 2 + sp.exp(T) * Z
z, v = tt * y + (1 - tt) * x, y - x
sub = {Z: z, T: tt}
xphi, h, Dt = Dc.subs(sub), Dc.diff(Z).subs(sub), Dc.diff(T).subs(sub)
Dzz, Dtz = Dc.diff(Z, 2).subs(sub), Dc.diff(Z, T).subs(sub)
e = xphi - x
u_ = (z - xphi) / tt
J = u_.diff(tt)
print("N1: u == v - e/t:", sp.simplify(u_ - (v - e / tt)) == 0, "| J == -e'/t + e/t^2:", sp.simplify(J - (-e.diff(tt) / tt + e / tt ** 2)) == 0)
print("N9: J == -(h v + D_t)/t + e/t^2:", sp.simplify(J - (-(h * v + Dt) / tt + e / tt ** 2)) == 0)
V = u_ + (tt - rd) * J
LD = (V - v) ** 2
rho = e - tt * (tt - rd) * J
Q = h + (tt - rd) * (Dzz * v + Dtz)
print("N11: V - v == -rho/t:", sp.simplify(V - v + rho / tt) == 0, "| dL/dy == 2 rho Q / t:", sp.simplify(LD.diff(y) - 2 * rho * Q / tt) == 0)
# N12: forcing per option, lam W_D S dL/dy
opts = {"unw/(c)": (1, 1, 2 * lam * rho * Q / tt), "(b)": (tt ** 2, 1, 2 * lam * tt * rho * Q),
        "(a)": ((1 - r) ** 2 * tt ** 2, 1, 2 * lam * (1 - r) ** 2 * tt * rho * Q), "(d)": (tt ** 2, (1 - r) ** 2, 2 * lam * (1 - r) ** 2 * tt * rho * Q)}
for name, (WD, S, expect) in opts.items():
    print(f"N12 {name}: forcing matches:", sp.simplify(lam * WD * S * LD.diff(y) - expect) == 0)

# N8: integration-by-parts identity behind the transport equation, with PA = rho A, PM = rho M, H = delta D
zs, ts = sp.symbols("z t_")
PA, PM, H = (sp.Function(n)(zs, ts) for n in ("PA", "PM", "H"))
lhs = PA * (rd / ts) * H + (ts - rd) * PA * H.diff(ts) + (ts - rd) * PM * H.diff(zs)
rhs = -(ts - rd) * H * (PA.diff(ts) + PM.diff(zs) + PA / ts) + ((ts - rd) * PA * H).diff(ts) + ((ts - rd) * PM * H).diff(zs)
print("N8: first variation == -(t-r) H [transport] + divergence:", sp.simplify(lhs - rhs) == 0)
# N8: the first variation of c R^2 with R = (r/t) e + (t - r) e'
c_, E, Ep, dE, dEp = sp.symbols("c e ep de dep")
R = (rd / ts) * E + (ts - rd) * Ep
var = sp.diff(c_ * R ** 2, E) * dE + sp.diff(c_ * R ** 2, Ep) * dEp
print("N8: delta(c R^2) == 2 c R [(r/t) de + (t-r) de']:", sp.simplify(var - 2 * c_ * R * ((rd / ts) * dE + (ts - rd) * dEp)) == 0)
