"""Sympy check of the distortion forcing table, decoder targets and weight identities (training.typ, gradient vanishes)."""
import sympy as sp

r, t, td, rd, lam, J, x, mu, sig, xi, m2, xphi = sp.symbols("r t t_d r_d lambda J x mu sigma xi m2 x_phi", real=True)
D = sp.Function("D")  # decoder output as a function of z
c_d = td * (td - rd)

# 1. forcing: d/dmu of lam W_D Ddist through eps_hat = mu + sigma xi, with eps_dec = w eps_hat + (1 - w) sg(eps_hat)
sg = sp.Symbol("sg_eps")  # stop-gradient copy, constant for differentiation
eps_hat = mu + sig * xi
z_of = lambda w: td * (w * eps_hat + (1 - w) * sg) + (1 - td) * x
z0 = td * eps_hat + (1 - td) * x
rho = D(z0) - x - c_d * J
zz = sp.Symbol("zz")
h = sp.Subs(sp.Derivative(D(zz), zz), zz, z0)  # decoder Jacobian dx_phi/dz at z0
cases = {  # name: (W_D, S, expected forcing per unit p, before E)
    "unweighted": (1, 1, 2 * lam * rho * h / td),
    "(a)": ((1 - r) ** 2 * td ** 2, 1, 2 * lam * (1 - r) ** 2 * td * rho * h),
    "(b)": (td ** 2, 1, 2 * lam * td * rho * h),
    "(c)": (1, 1, 2 * lam * rho * h / td),
    "(d)": (td ** 2, (1 - r) ** 2, 2 * lam * (1 - r) ** 2 * td * rho * h),
}
for name, (WD, S, expect) in cases.items():
    loss = lam * WD * ((D(z_of(S)) - x - c_d * J) / td) ** 2
    grad = loss.diff(mu).subs(sg, eps_hat).doit()
    print(f"forcing {name}: d/dmu matches table:", sp.simplify(grad - expect.doit()) == 0)
    grad_s = loss.diff(sig).subs(sg, eps_hat).doit()
    print(f"forcing {name}: d/dsigma == xi * d/dmu:", sp.simplify(grad_s - xi * expect.doit()) == 0)

# 2. decoder targets: two images x1, x2 sharing z, posterior q1, q2, encoder weights w1 = (1-r1)^2, w2 = (1-r2)^2
x1, x2, q1, q2, w1, w2 = sp.symbols("x1 x2 q1 q2 w1 w2", positive=True)
for name, (a1, a2) in {"plain": (1, 1), "(a) tilted": (w1, w2)}.items():
    obj = q1 * a1 * (xphi - x1 - c_d * J) ** 2 + q2 * a2 * (xphi - x2 - c_d * J) ** 2
    sol = sp.solve(obj.diff(xphi), xphi)[0]
    expect = (q1 * a1 * x1 + q2 * a2 * x2) / (q1 * a1 + q2 * a2) + c_d * J
    print(f"decoder {name}: x_phi == weighted posterior mean + c_d J:", sp.simplify(sol - expect) == 0)

# 3. weight inside d/dr: g (p (1-r)^2 G)' / (1-r)^2 == g [(p G)' - 2 p G / (1-r)]
p, G = sp.Function("p")(r), sp.Function("G")(r)
g = (t - r) / (1 - r)
lhs = g * (p * (1 - r) ** 2 * G).diff(r) / (1 - r) ** 2
print("weight identity:", sp.simplify(lhs - g * ((p * G).diff(r) - 2 * p * G / (1 - r))) == 0)

# 4. (a) == (d) with lam -> lam / m2: (a)'s equation equals m2 times (d)'s
Fd = lambda l: 2 * l * p * (1 - r) ** 2 * sp.Symbol("E")  # E = EE[t_d rho h]
eq_a = g * (p * m2 * (1 - r) ** 2 * G).diff(r) + Fd(lam)
eq_d = g * (p * (1 - r) ** 2 * G).diff(r) + Fd(lam / m2)
print("(a) == m2 * (d) with lam/m2:", sp.simplify(eq_a - m2 * eq_d) == 0)
