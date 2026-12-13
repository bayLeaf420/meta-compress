# Numeric check of the identities in .reports/notes/content/training.typ, "The loss terms with an MSE kernel".
# Convention: x at time 0, eps at time 1, r <= t. Toy smooth E(zeta, r, t) and D(z, r, t); tangents are the
# interpolation velocities; derivatives by torch.func.jvp. Expected output: every line ends with "True".
import torch
from torch.func import jvp

torch.manual_seed(0)
n, r, t = 5, torch.tensor(0.3, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
x, eps, eps_hat = (torch.randn(n, dtype=torch.float64) for _ in range(3))
W1, W2 = torch.randn(n, n, dtype=torch.float64) * 0.3, torch.randn(n, n, dtype=torch.float64) * 0.3
E = lambda z, r, t: torch.tanh(W1 @ z) * (1 + t) + r * z ** 2 * 0.1
D = lambda z, r, t: torch.sin(W2 @ z) * (1 + r) + t * z * 0.5

# encoder: u as a function of the input time r, input sliding along zeta_r = r eps + (1 - r) x
zeta_of = lambda r_: r_ * eps + (1 - r_) * x
u_enc = lambda r_: (E(zeta_of(r_), r_, t) - zeta_of(r_)) / (1 - r_)
zeta_r = zeta_of(r)
u_th, J_th = jvp(u_enc, (r,), (torch.ones_like(r),))
v_enc, delta = eps - x, E(zeta_r, r, t) - eps
print("u_th = v_enc + delta/(1-r):", torch.allclose(u_th, v_enc + delta / (1 - r)))
tau = eps - x
dEdz_tau = jvp(lambda z: E(z, r, t), (zeta_r,), (tau,))[1]
dEdr = jvp(lambda r_: E(zeta_r, r_, t), (r,), (torch.ones_like(r),))[1]
print("J_th expansion:", torch.allclose(J_th, (dEdz_tau + dEdr - tau + u_th) / (1 - r)))
V_th = u_th - (t - r) * J_th
L = ((V_th - v_enc) ** 2).sum()
L_exp = (delta ** 2).sum() / (1 - r) ** 2 - 2 * (t - r) / (1 - r) * (delta * J_th).sum() \
    + (t - r) ** 2 * (J_th ** 2).sum()
print("L_enc expansion:", torch.allclose(L, L_exp))
print("L_enc zero at effective target:", torch.allclose(delta / (1 - r) - (t - r) * J_th,
                                                        (delta - (1 - r) * (t - r) * J_th) / (1 - r)))

# decoder: u as a function of the input time t, input sliding along z_t = t eps_hat + (1 - t) x
z_of = lambda t_: t_ * eps_hat + (1 - t_) * x
u_dec = lambda t_: (z_of(t_) - D(z_of(t_), r, t_)) / t_
z_t = z_of(t)
u_ph, J_ph = jvp(u_dec, (t,), (torch.ones_like(t),))
v_dec, e = eps_hat - x, D(z_t, r, t) - x
print("u_ph = v_dec - e/t:", torch.allclose(u_ph, v_dec - e / t))
tau = eps_hat - x
dDdz_tau = jvp(lambda z: D(z, r, t), (z_t,), (tau,))[1]
dDdt = jvp(lambda t_: D(z_t, r, t_), (t,), (torch.ones_like(t),))[1]
print("J_ph expansion:", torch.allclose(J_ph, (tau - dDdz_tau - dDdt - u_ph) / t))
V_ph = u_ph + (t - r) * J_ph
L = ((V_ph - v_dec) ** 2).sum()
L_exp = (e ** 2).sum() / t ** 2 - 2 * (t - r) / t * (e * J_ph).sum() + (t - r) ** 2 * (J_ph ** 2).sum()
print("L_dec expansion:", torch.allclose(L, L_exp))
