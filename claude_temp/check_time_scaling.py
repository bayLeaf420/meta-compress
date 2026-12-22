"""Sympy check of how the KL and decoder terms scale with r, t, t_d, r_d (notes: how the losses scale with time)."""
import sympy as sp

r, t, x, eps, d, sig, mup, rd, td, e, ep = sp.symbols("r t x epsilon delta sigma mu_p r_d t_d e ep", real=True)
k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)

# encoder at jump 1: s = r eps + (1 - r) x, tau = eps - x, mu = eps + delta (delta = endpoint error), mu' = m1
m1 = sp.Symbol("m1", real=True)
s, tau, mu = r * eps + (1 - r) * x, eps - x, eps + d
a = k * (mu - s) + g * (tau - m1)
split = (1 - t) / (1 - r) * (eps - x) + k * d + g * (eps - x - m1)
print("a == (1-t)/(1-r) (eps-x) + k delta + g (eps-x-mu'):", sp.simplify(a - split) == 0)
print("k <= 1/(1-r): (1-r) k == (1-t)/(1-r):", sp.simplify((1 - r) * k - (1 - t) / (1 - r)) == 0)
# weighted: (1-r) a has coefficients (1-t)/(1-r) on delta and (1-r) g = t - r on the tangent part
print("(1-r) a == (1-t)(eps-x) + (1-t)/(1-r) delta + (t-r)(eps-x-mu'):",
      sp.simplify((1 - r) * a - ((1 - t) * (eps - x) + (1 - t) / (1 - r) * d + (t - r) * (eps - x - m1))) == 0)

# decoder: rho = (r_d/t_d) e + (t_d - r_d) e', L_D = (rho / t_d)^2
rho = (rd / td) * e + (td - rd) * ep
LD = sp.expand((rho / td) ** 2)
print("L_D terms:", sp.collect(LD, [e, ep], evaluate=True))
print("t_d^2 L_D == rho^2:", sp.simplify(td ** 2 * (rho / td) ** 2 - rho ** 2) == 0)

# encoder's gradient from the distortion through y: (W_D S / t_d) * k  (times 2 rho h), per option
for name, (WD, S) in {"unweighted": (1, 1), "(a)": ((1 - r) ** 2 * td ** 2, 1), "(b)": (td ** 2, 1),
                      "(c)": (1, 1), "(d)": (td ** 2, (1 - r) ** 2)}.items():
    print(f"encoder distortion factor {name}:", sp.factor(sp.simplify(WD * S / td * k)))
# encoder's gradient from the rate: W_R k, averaged over t_d (m2 = E[t_d^2] for (a))
m2 = sp.Symbol("m2")
for name, W in {"unweighted": 1, "(a)": m2 * (1 - r) ** 2, "(b)/(c)/(d)": (1 - r) ** 2}.items():
    print(f"encoder rate factor {name}:", sp.factor(sp.simplify(W * k)))
