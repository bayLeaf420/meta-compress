== Gaussian encoder with a KL codelength

The encoder now outputs a mean and a standard deviation for its endpoint. Every loss uses the reparameterised sample in place of $bold(epsilon)_theta$ and $Q(bold(epsilon)_theta)$, and the codelength becomes a KL divergence to the prior $cal(N)(mu_p, sigma_p^2)$, with $mu_p, sigma_p$ shared by all $d = H W C$ elements. Only the encoder pass changes:

#pseudocode-list([
  + $(t, r) arrow.l (t_"enc", r_"enc")$, #h(0.5em) $bold(epsilon) arrow.l A(tilde(E)_theta (bold(x)))$, #h(0.5em) $bold(v)_"enc" arrow.l bold(epsilon) - bold(x)$, #h(0.5em) $bold(z)_r arrow.l r bold(x) + (1 - r) bold(epsilon)$
  + $(bold(mu)_theta, bold(sigma)_theta) arrow.l E_theta (bold(z)_r, t, r, lambda)$
  + $bold(xi) tilde cal(N)(bold(0), bold(I))$, #h(0.5em) $hat(bold(epsilon))_theta arrow.l bold(mu)_theta + bold(sigma)_theta dot.o bold(xi)$
  + $bold(u)_theta arrow.l frac(1, r) (hat(bold(epsilon))_theta - bold(z)_r)$, #h(0.5em) $bold(V)_theta arrow.l bold(u)_theta + (r - t) "sg"((d bold(u)_theta) / (d r))$, #h(0.5em) $cal(L)_"enc_dist" arrow.l norm(bold(V)_theta - bold(v)_"enc")^2$
  + $cal(L)_"codelength" arrow.l "KL"(cal(N)(bold(mu)_theta, "diag"(bold(sigma)_theta^2)) parallel cal(N)(mu_p bold(1), sigma_p^2 bold(I)))$
])

The decoder pass is unchanged and receives the sampled $hat(bold(epsilon))_theta$.

=== Codelength

The KL of two diagonal Gaussians is a sum over elements, so take one element with $q = cal(N)(mu, sigma^2)$ and $p = cal(N)(mu_p, sigma_p^2)$.

*Step 1.* By definition, $"KL"(q parallel p) = EE_q [ln q(epsilon) - ln p(epsilon)]$, with $ln q(epsilon) = -1/2 ln(2 pi sigma^2) - (epsilon - mu)^2 \/ (2 sigma^2)$ and likewise for $p$.

*Step 2.* Under $q$, $EE_q [(epsilon - mu)^2] = sigma^2$ and $EE_q [(epsilon - mu_p)^2] = sigma^2 + (mu - mu_p)^2$ (variance plus squared bias), so
$ EE_q [ln q] = -1/2 ln(2 pi sigma^2) - 1/2, quad EE_q [ln p] = -1/2 ln(2 pi sigma_p^2) - (sigma^2 + (mu - mu_p)^2) / (2 sigma_p^2). $

*Step 3.* Subtracting, summing over elements and dividing by $ln 2$ for bits,
$ cal(L)_"codelength" = 1 / (ln 2) sum_(i=1)^d [ln sigma_p / sigma_(theta,i) + (sigma_(theta,i)^2 + (mu_(theta,i) - mu_p)^2) / (2 sigma_p^2) - 1/2]. $

The middle term pulls the means towards $mu_p$. The variance terms are minimised at $sigma_(theta,i) = sigma_p$, so the rate alone pushes every $sigma_(theta,i)$ up to the prior's width: a noisier latent is cheaper to send. The KL is the expected cost of sending a sample of $q$ when $p$ is shared, as in bits-back or relative-entropy coding (from memory); it is not the cost of a quantised symbol.

=== Encoder distortion

Write $bold(m)_theta = bold(mu)_theta - bold(epsilon)$, so the endpoint error is $bold(delta)_theta = bold(m)_theta + bold(sigma)_theta dot.o bold(xi)$. Steps 1–4 of the deterministic case hold unchanged with this $bold(delta)_theta$. Since $bold(xi)$ does not depend on $r$, the JVP splits as $bold(J)_theta = bold(J)_theta^mu + bold(xi) dot.o bold(J)_theta^sigma$, with $bold(J)_theta^mu = (d \/ d r)((bold(mu)_theta - bold(z)_r) \/ r)$ and $bold(J)_theta^sigma = (d \/ d r)(bold(sigma)_theta \/ r)$.

*Step 5, the expectation over $bold(xi)$.* With $EE[bold(xi)] = bold(0)$ and $EE[xi_i xi_j] = delta_(i j)$, every term linear in $bold(xi)$ vanishes and every $xi_i^2$ becomes 1:
$ EE_bold(xi) [cal(L)_"enc_dist"] = 1 / r^2 (norm(bold(m)_theta)^2 + norm(bold(sigma)_theta)^2) + (2 (r - t)) / r (chevron.l bold(m)_theta, "sg"(bold(J)_theta^mu) chevron.r + chevron.l bold(sigma)_theta, "sg"(bold(J)_theta^sigma) chevron.r) + (r - t)^2 EE_bold(xi) norm("sg"(bold(J)_theta))^2. $

Training uses one sample of $bold(xi)$ per step; the expectation is what that sample estimates. The new $norm(bold(sigma)_theta)^2 \/ r^2$ term pulls the standard deviations towards zero, against the codelength's pull towards $sigma_p$.

=== Decoder distortion

Steps 1–5 of the deterministic case hold unchanged: $hat(bold(epsilon))_theta$ still cancels between $bold(u)_phi$ and $bold(v)_"dec"$. The encoder now reaches $cal(L)_"dec_dist"$ through $bold(zeta)_t = t bold(x) + (1 - t)(bold(mu)_theta + bold(sigma)_theta dot.o bold(xi))$, so a large $bold(sigma)_theta$ hides the latent from the decoder, most strongly near $t = 0$. The balance between the codelength's pull on $bold(sigma)_theta$ and the two distortions' pull, set by $lambda$ and $beta$, is the usual rate–distortion trade-off of a VAE.
