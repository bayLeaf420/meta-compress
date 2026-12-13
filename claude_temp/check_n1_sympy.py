"""Symbolic check of the velocity-KL algebra in training.typ: Step 2, Step 5, and the single jump (0, 1)."""
import sympy as sp

r, t, x, eps, xi, mu_p = sp.symbols("r t x epsilon xi mu_p", real=True)
sigma_p = sp.symbols("sigma_p", positive=True)
mu_f, sig_f = sp.Function("mu")(r), sp.Function("sigma")(r)  # encoder outputs as functions of r along the path
m, s, dm, ds = sp.symbols("mu sigma mu' sigma'", real=True)  # values and tangents at the point
s = sp.Symbol("sigma", positive=True)

# Step 1 from scratch: zeta_r on the straight path, u affine in xi, V = u - (t - r) du/dr
zeta = (1 - r) * x + r * eps
u = (mu_f - zeta) / (1 - r) + xi * sig_f / (1 - r)
V = sp.expand(u - (t - r) * sp.diff(u, r))
subs = {sp.Derivative(mu_f, r): dm, sp.Derivative(sig_f, r): ds, mu_f: m, sig_f: s}
V = V.subs(subs)
a, B = sp.simplify(V.coeff(xi, 0)), sp.simplify(V.coeff(xi, 1))

# Step 2: closed form with k, g
k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)
print("Step 2 a:", sp.simplify(a - (m - x + (k - 1) * (m - eps) - g * dm)) == 0)
print("Step 2 B:", sp.simplify(B - (k * s - g * ds)) == 0)

# Step 4 per element (nats); Step 5 split into Gaussian codelength + correction. B^2 avoids |B| (log|B| = log(B^2)/2)
kl4 = sp.log(sigma_p) - sp.log(B ** 2) / 2 + (B ** 2 + (a + x - mu_p) ** 2) / (2 * sigma_p ** 2) - sp.Rational(1, 2)
D = (k - 1) * (m - eps) - g * dm
gauss = sp.log(sigma_p / s) + (s ** 2 + (m - mu_p) ** 2) / (2 * sigma_p ** 2) - sp.Rational(1, 2)
corr = (-sp.log((k - g * ds / s) ** 2) / 2
        + ((k ** 2 - 1) * s ** 2 - 2 * k * g * s * ds + g ** 2 * ds ** 2) / (2 * sigma_p ** 2)
        + (2 * (m - mu_p) * D + D ** 2) / (2 * sigma_p ** 2))
print("Step 5 = Step 4:", sp.simplify(sp.expand_log(kl4 - (gauss + corr), force=True)) == 0)

# Single jump (r, t) = (0, 1)
a1, B1 = sp.simplify(a.subs({r: 0, t: 1})), sp.simplify(B.subs({r: 0, t: 1}))
print("a + x at (0, 1):", sp.simplify(a1 + x), "| B at (0, 1):", B1)
kl1 = sp.simplify(kl4.subs({r: 0, t: 1}))
print("KL at (0, 1):", kl1)
print("free symbols:", sorted(map(str, kl1.free_symbols)))
print("d KL / d mu    =", sp.simplify(sp.diff(kl1, m)))
print("d KL / d sigma =", sp.simplify(sp.diff(kl1, s)))
claimed = sp.log(sigma_p) - sp.log(ds ** 2) / 2 + (ds ** 2 + (eps - dm - mu_p) ** 2) / (2 * sigma_p ** 2) - sp.Rational(1, 2)
print("matches the written single-jump codelength:", sp.simplify(kl1 - claimed) == 0)

# Step 5 numerically at random points (symbolic log simplification can fail to close)
import random
random.seed(0)
diff = sp.lambdify((r, t, x, eps, mu_p, sigma_p, m, s, dm, ds), kl4 - (gauss + corr))
vals = [diff(rr, rr + (1 - rr) * random.random(), random.random(), random.gauss(0, 1), random.gauss(0, 1),
             0.5 + random.random(), random.gauss(0, 1), 0.1 + random.random(), random.gauss(0, 1), random.gauss(0, 1))
        for rr in (random.random() * 0.9 for _ in range(200))]
print("Step 5 - Step 4 at 200 random points: max |diff| =", max(abs(v) for v in vals))
