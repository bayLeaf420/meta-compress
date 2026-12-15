"""Sympy check of the algebraic bounds used in the numerical-stability section (cases S and N, options a-d)."""
import sympy as sp

r, t, rd, tau, e, ep, B = sp.symbols("r t r_d tau e ep B", real=True)
delta = sp.Symbol("delta", positive=True)
k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)

# rate weights: (1-r)^2 k = 1 - t; (1-r)^2 k^2 = ((1-t)/(1-r))^2, which is <= 1 when r <= t < 1
print("(1-r)^2 k == 1 - t:", sp.simplify((1 - r) ** 2 * k - (1 - t)) == 0)
print("(1-r)^2 k^2 == ((1-t)/(1-r))^2:", sp.simplify((1 - r) ** 2 * k ** 2 - ((1 - t) / (1 - r)) ** 2) == 0)
ratio = (1 - t) / (1 - r)
print("(1-t)/(1-r) at t = r:", ratio.subs(t, r), "| d/dt == -1/(1-r):", sp.simplify(ratio.diff(t) + 1 / (1 - r)) == 0)
print("(1-r)^2 g == (1-r)(t-r):", sp.simplify((1 - r) ** 2 * g - (1 - r) * (t - r)) == 0)

# rho with the VALUE of J: J = -e'/tau + e/tau^2  ->  rho = (r_d/tau) e + (tau - r_d) e'  (= R of case N)
J = -ep / tau + e / tau ** 2
rho = e - tau * (tau - rd) * J
R = (rd / tau) * e + (tau - rd) * ep
print("rho == (r_d/tau) e + (tau - r_d) e':", sp.simplify(rho - R) == 0)
print("tau^2 L_D == rho^2 (no 1/tau left):", sp.simplify(tau ** 2 * (rho / tau) ** 2 - R ** 2) == 0)

# gradient to x_phi: W_D * 2 rho / tau^2 * d rho/d x_phi; d rho/d e = r_d/tau (+ e' part through the network)
for name, WD in {"(a)": (1 - r) ** 2 * tau ** 2, "(b)/(d)": tau ** 2, "(c)": 1}.items():
    print(f"decoder d/de {name} == W_D 2 r_d rho / tau^3:", sp.simplify(WD * sp.diff((rho / tau) ** 2, e) - WD * 2 * rd * R / tau ** 3) == 0)

# encoder forcing factor W_D S / tau (times 2 rho h): a, d -> (1-r)^2 tau; b -> tau; c -> 1/tau
for name, (WD, S) in {"(a)": ((1 - r) ** 2 * tau ** 2, 1), "(b)": (tau ** 2, 1), "(c)": (1, 1), "(d)": (tau ** 2, (1 - r) ** 2)}.items():
    print(f"encoder forcing factor {name}:", sp.simplify(WD * S / tau))

# floored log term: d/dB [-ln sqrt(B^2 + delta^2)] = -B/(B^2 + delta^2); its largest size is 1/(2 delta) at B = delta
f = B / (B ** 2 + delta ** 2)
crit = sp.solve(f.diff(B), B)
print("max of B/(B^2+delta^2):", [sp.simplify(f.subs(B, c)) for c in crit])

# E[1/t_d^2] for t_d uniform on [0.05, 1]
x = sp.Symbol("x", positive=True)
print("E[1/t_d^2], t_d ~ U[0.05, 1]:", sp.nsimplify(sp.integrate(1 / x ** 2, (x, sp.Rational(1, 20), 1)) / sp.Rational(19, 20)))

# case S: J is a constant in the backward pass, so d/dx_phi of W_D (rho/tau)^2 is W_D 2 rho / tau^2 with rho = R in value
Jc = sp.Symbol("Jc")
rho_s = e - tau * (tau - rd) * Jc
for name, WD in {"(a)": (1 - r) ** 2 * tau ** 2, "(b)/(d)": tau ** 2, "(c)": 1}.items():
    print(f"case S decoder d/de {name}:", sp.simplify((WD * sp.diff((rho_s / tau) ** 2, e)).subs(Jc, J) - WD * 2 * R / tau ** 2) == 0)
