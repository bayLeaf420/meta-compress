== The full loss

This collects the Gaussian-encoder case with an MSE kernel. The encoder and decoder times are written apart, $(t_e, r_e)$ and $(t_d, r_d)$, since they are sampled separately. For one image and one noise sample $bold(xi)$, the quantities are
$ bold(epsilon) = A(tilde(E)_theta (bold(x))), quad (bold(mu)_theta, bold(sigma)_theta) = E_theta (r_e bold(x) + (1 - r_e) bold(epsilon), t_e, r_e, lambda), quad hat(bold(epsilon))_theta = bold(mu)_theta + bold(sigma)_theta dot.o bold(xi), $
$ bold(e)_phi = D_phi (t_d bold(x) + (1 - t_d) hat(bold(epsilon))_theta, t_d, r_d, lambda) - bold(x), quad bold(J)_theta = (d bold(u)_theta) / (d r_e), quad bold(J)_phi = (d bold(u)_phi) / (d t_d), $
and the loss $cal(L) = cal(L)_"codelength" + lambda cal(L)_"dec_dist" + lambda beta cal(L)_"enc_dist"$ expands to
$ cal(L) = & underbrace(1 / (ln 2) sum_(i=1)^d [ln sigma_p / sigma_(theta,i) + (sigma_(theta,i)^2 + (mu_(theta,i) - mu_p)^2) / (2 sigma_p^2) - 1/2], "rate") \
  & + lambda underbrace([1 / (1 - t_d)^2 norm(bold(e)_phi)^2 + (2 (r_d - t_d)) / (1 - t_d) chevron.l bold(e)_phi\, "sg"(bold(J)_phi) chevron.r + (r_d - t_d)^2 norm("sg"(bold(J)_phi))^2], "decoder distortion") \
  & + lambda beta underbrace([1 / r_e^2 norm(bold(mu)_theta - bold(epsilon) + bold(sigma)_theta dot.o bold(xi))^2 + (2 (r_e - t_e)) / r_e chevron.l bold(mu)_theta - bold(epsilon) + bold(sigma)_theta dot.o bold(xi)\, "sg"(bold(J)_theta) chevron.r + (r_e - t_e)^2 norm("sg"(bold(J)_theta))^2], "encoder distortion"). $

*Averaged over $bold(xi)$.* Using the encoder result above, and writing the squared norms as sums so all three parts run over the same elements:
$ EE_bold(xi) [cal(L)] = sum_(i=1)^d [ & 1 / (ln 2) (ln sigma_p / sigma_(theta,i) + (sigma_(theta,i)^2 + (mu_(theta,i) - mu_p)^2) / (2 sigma_p^2) - 1/2) \
  & + lambda beta (((mu_(theta,i) - epsilon_i)^2 + sigma_(theta,i)^2) / r_e^2 + (2 (r_e - t_e)) / r_e ((mu_(theta,i) - epsilon_i) "sg"(J_(theta,i)^mu) + sigma_(theta,i) "sg"(J_(theta,i)^sigma)))] \
  & + lambda EE_bold(xi) [1 / (1 - t_d)^2 norm(bold(e)_phi)^2 + (2 (r_d - t_d)) / (1 - t_d) chevron.l bold(e)_phi\, "sg"(bold(J)_phi) chevron.r] + "const", $
where "const" collects the two $(r - t)^2 norm("sg"(bold(J)))^2$ terms, which carry no gradient. The decoder part stays inside an expectation because $bold(e)_phi$ depends on $bold(xi)$ through the decoder, which is nonlinear.

*What sets $sigma_(theta,i)$.* Collecting the terms of the first bracket that contain $sigma_(theta,i)$ and ignoring the $"sg"(J^sigma)$ correction (exact when $r_e = t_e$):
$ f(sigma) = 1 / (ln 2) (-ln sigma + sigma^2 / (2 sigma_p^2)) + lambda beta sigma^2 / r_e^2, quad f'(sigma) = 0 quad arrow.r.double quad sigma^2 = sigma_p^2 / (1 + 2 ln 2 dot lambda beta sigma_p^2 \/ r_e^2). $
So the rate alone sets $sigma_(theta,i) = sigma_p$, and the encoder distortion shrinks it by a factor that grows with $lambda beta$ and with $1 \/ r_e^2$. The decoder distortion shrinks it further, by an amount that depends on how sensitive $D_phi$ is to its input. That amount has no closed form.
