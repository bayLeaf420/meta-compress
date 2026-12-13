# Numeric check of the Gaussian sections of .reports/notes/content/training.typ
# ("Gaussian encoder with a KL codelength" and "The full loss"). Convention: x at time 0, eps at time 1, r <= t.
# Toy smooth encoder heads mu(zeta, r, t), sigma(zeta, r, t).
# Expected output: every line ends with "True".
import math
import torch
from torch.distributions import Normal, kl_divergence
from torch.func import jvp

torch.manual_seed(0)
f64 = dict(dtype=torch.float64)
n, r, t = 5, torch.tensor(0.3, **f64), torch.tensor(0.7, **f64)
x, eps = torch.randn(n, **f64), torch.randn(n, **f64)
W1, W2 = torch.randn(n, n, **f64) * 0.3, torch.randn(n, n, **f64) * 0.3
mu_f = lambda z, r_: torch.tanh(W1 @ z) * (1 + t) + r_ * z ** 2 * 0.1
sig_f = lambda z, r_: torch.nn.functional.softplus(W2 @ z + r_)
z_of = lambda r_: r_ * eps + (1 - r_) * x
one = torch.ones_like(r)

# 1. KL codelength in bits against torch's closed form
mu, sig, mu_p, sig_p = mu_f(z_of(r), r), sig_f(z_of(r), r), 0.2, 1.5
kl_doc = (torch.log(sig_p / sig) + (sig ** 2 + (mu - mu_p) ** 2) / (2 * sig_p ** 2) - 0.5).sum() / math.log(2)
kl_ref = kl_divergence(Normal(mu, sig), Normal(torch.tensor(mu_p, **f64), torch.tensor(sig_p, **f64))).sum() / math.log(2)
print("KL formula:", torch.allclose(kl_doc, kl_ref))

# 2. JVP split J = J^mu + xi * J^sigma, for one fixed xi
u_of = lambda xi: (lambda r_: (mu_f(z_of(r_), r_) + sig_f(z_of(r_), r_) * xi - z_of(r_)) / (1 - r_))
xi0 = torch.randn(n, **f64)
J = jvp(u_of(xi0), (r,), (one,))[1]
J_mu = jvp(lambda r_: (mu_f(z_of(r_), r_) - z_of(r_)) / (1 - r_), (r,), (one,))[1]
J_sig = jvp(lambda r_: sig_f(z_of(r_), r_) / (1 - r_), (r,), (one,))[1]
print("J split:", torch.allclose(J, J_mu + xi0 * J_sig))

# 3. E_xi[L_enc] against the doc's closed form. L_enc is quadratic in xi, so averaging over the 2n points
# +-sqrt(n) e_i (zero mean, identity covariance) gives the expectation exactly.
v_enc, m = eps - x, mu - eps
L_enc = lambda xi: ((mu + sig * xi - eps) / (1 - r) - (t - r) * (J_mu + xi * J_sig)).pow(2).sum()
pts = math.sqrt(n) * torch.cat([torch.eye(n, **f64), -torch.eye(n, **f64)])
E_L = torch.stack([L_enc(p) for p in pts]).mean()
E_doc = ((m ** 2).sum() + (sig ** 2).sum()) / (1 - r) ** 2 - 2 * (t - r) / (1 - r) * ((m * J_mu).sum() + (sig * J_sig).sum()) \
    + (t - r) ** 2 * ((J_mu ** 2).sum() + (J_sig ** 2).sum())
print("E_xi[L_enc] formula:", torch.allclose(E_L, E_doc))
V = (mu + sig * xi0 - z_of(r)) / (1 - r) - (t - r) * J  # u_theta from the sampled endpoint, plus the JVP correction
print("single-sample L_enc = ||V - v_enc||^2:", torch.allclose(L_enc(xi0), (V - v_enc).pow(2).sum()))

# 4. sigma optimum of f(sigma) = (1/ln2)(-ln s + s^2/(2 sig_p^2)) + lam*beta*s^2/(1-r)^2
lam_beta = 3.0
f = lambda s: (-torch.log(s) + s ** 2 / (2 * sig_p ** 2)) / math.log(2) + lam_beta * s ** 2 / (1 - r) ** 2
s_star = torch.sqrt(sig_p ** 2 / (1 + 2 * math.log(2) * lam_beta * sig_p ** 2 / (1 - r) ** 2)).requires_grad_()
grad = torch.autograd.grad(f(s_star), s_star)[0]
print("f'(sigma*) = 0:", abs(grad.item()) < 1e-10)
print("sigma* is a minimum:", bool(f(s_star) < f(s_star * 0.99)) and bool(f(s_star) < f(s_star * 1.01)))
