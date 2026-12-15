"""Sympy check of case S (both JVPs stop-gradient) and case N (no stop-gradient) for the appendix of training notes."""
import sympy as sp

r, t, x, y, rd, lam, C, K, m2 = sp.symbols("r t x y r_d lambda C K m2", real=True)
F0, F2 = sp.symbols("Q0 Q2", real=True)  # EE[2 rho h / t_d], EE[2 t_d rho h]
k = (1 - t) / (1 - r) ** 2

# --- case S: pointwise encoder condition W k G_a + F = 0  ->  G_a = -F / (W k)
cases = {"unweighted": (1, lam * F0), "(a)": (m2 * (1 - r) ** 2, lam * (1 - r) ** 2 * F2),
         "(b)": ((1 - r) ** 2, lam * F2), "(c)": ((1 - r) ** 2, lam * F0), "(d)": ((1 - r) ** 2, lam * (1 - r) ** 2 * F2)}
expect = {"unweighted": -lam * F0 * (1 - r) ** 2 / (1 - t), "(a)": -lam * F2 * (1 - r) ** 2 / (m2 * (1 - t)),
          "(b)": -lam * F2 / (1 - t), "(c)": -lam * F0 / (1 - t), "(d)": -lam * F2 * (1 - r) ** 2 / (1 - t)}
Ga = sp.Symbol("G_a")
for name, (W, F) in cases.items():
    sol = sp.solve(W * k * Ga + F, Ga)[0]
    print(f"S {name}: G_a == table:", sp.simplify(sol - expect[name]) == 0)

# --- case N, decoder: residual along one path, z = t y + (1 - t) x, x_phi = D(z, t)
tt = sp.Symbol("tau", positive=True)
D = sp.Function("D")
z = tt * y + (1 - tt) * x
v = y - x
xphi = D(z, tt)
e = xphi - x
u = (z - xphi) / tt
J = u.diff(tt)  # total derivative along the path, no stop-gradient
V = u + (tt - rd) * J
R = (rd / tt) * e + (tt - rd) * e.diff(tt)
print("N residual: V - v == -R / t:", sp.simplify(V - v + R / tt) == 0)

# --- case N, encoder: dJ/dy == -(D_zz v + D_tz), so dL/dy = (2 rho / t)[h + (t - r_d)(D_zz v + D_tz)]
# a concrete decoder, so mixed partials compare cleanly (sympy keeps Subs objects for an abstract D)
Z, T = sp.symbols("Z T")
Dc = sp.sin(Z * T) + Z ** 3 * T ** 2 + sp.exp(T) * Z
Jc = ((z - Dc.subs({Z: z, T: tt})) / tt).diff(tt)
Dzz, Dtz = Dc.diff(Z, 2).subs({Z: z, T: tt}), Dc.diff(Z, T).subs({Z: z, T: tt})
print("N encoder: dJ/dy == -(D_zz v + D_tz):", sp.simplify(Jc.diff(y) + Dzz * v + Dtz) == 0)

# --- case N, single path: EL d/dt(f b R) = f a R with f = qW/t^2, a = r/t, b = t - r; claim R = C t / (q W)
q, W = sp.Function("q")(tt), sp.Function("W")(tt)
f, a, b = q * W / tt ** 2, rd / tt, tt - rd
Rs = C * tt / (q * W)
print("N EL: R = C t/(qW) solves d/dt(f b R) = f a R:", sp.simplify((f * b * Rs).diff(tt) - f * a * Rs) == 0)
# homogeneous e = K t / (t - r) solves (r/t) e + (t - r) e' = 0
eh = K * tt / (tt - rd)
print("N homogeneous e = K t/(t - r_d):", sp.simplify(a * eh + b * eh.diff(tt)) == 0)
# particular e = t/(t - r) * C * int_r^t ds/(qW) solves (r/t) e + (t - r) e' = C t /(qW)
s = sp.Symbol("s")
ep = tt / (tt - rd) * C * sp.Integral(1 / (q.subs(tt, s) * W.subs(tt, s)), (s, rd, tt))
print("N particular solution:", sp.simplify((a * ep + b * ep.diff(tt)).doit() - Rs) == 0)
