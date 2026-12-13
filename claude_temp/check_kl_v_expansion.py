"""Check that a, B from the JVP of u match the closed forms a = mu - x + (k-1)(mu - eps) - g mu', B = k sigma - g sigma'."""
import torch
from torch.func import jvp

torch.manual_seed(0)
d = 5
W1, W2, w1, w2 = torch.randn(d, d), torch.randn(d, d), torch.randn(d), torch.randn(d)


def net(z: torch.Tensor, r: torch.Tensor):
    """Toy encoder: nonlinear in (zeta_r, r), returns (mu, sigma)."""
    return torch.tanh(z @ W1 + r * w1), torch.nn.functional.softplus(z @ W2 + r * w2)


x, eps, xi = torch.randn(d), torch.randn(d), torch.randn(d)
for r0, t0 in [(0.0, 0.0), (0.0, 0.7), (0.3, 0.3), (0.2, 0.9), (0.6, 0.8)]:
    r, t = torch.tensor(r0), torch.tensor(t0)
    zeta = r * eps + (1 - r) * x

    def u_parts(z, r_):
        mu, sigma = net(z, r_)
        return (mu - z) / (1 - r_), sigma / (1 - r_), mu, sigma  # m_u, s_u, mu, sigma

    (m_u, s_u, mu, sigma), (dm, ds, mu_p, sig_p) = jvp(u_parts, (zeta, r), (eps - x, torch.ones(())))
    a_jvp, B_jvp = m_u - (t - r) * dm, s_u - (t - r) * ds  # V = u - (t - r) du/dr, split into mean and std
    k, g = (1 - t) / (1 - r) ** 2, (t - r) / (1 - r)
    a_cf = mu - x + (k - 1) * (mu - eps) - g * mu_p
    B_cf = k * sigma - g * sig_p
    V_jvp = a_jvp + B_jvp * xi  # one sample V = a + B xi
    print(f"r={r0} t={t0}  max|a diff|={(a_jvp - a_cf).abs().max():.2e}  max|B diff|={(B_jvp - B_cf).abs().max():.2e}"
          f"  max|V diff|={(V_jvp - (a_cf + B_cf * xi)).abs().max():.2e}")
