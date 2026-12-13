=== Encoder distortion

*Step 1, the input relative to the target.* Since $bold(v)_"enc" = bold(epsilon) - bold(x)$,
$ bold(z)_r = r bold(x) + (1 - r) bold(epsilon) = bold(epsilon) - r (bold(epsilon) - bold(x)) = bold(epsilon) - r bold(v)_"enc". $

*Step 2, the average velocity.* Substituting step 1 into $bold(u)_theta$,
$ bold(u)_theta = (bold(epsilon)_theta - bold(z)_r) / r = (bold(epsilon)_theta - bold(epsilon) + r bold(v)_"enc") / r = bold(v)_"enc" + bold(delta)_theta / r. $

*Step 3, the residual.* Using step 2 in $bold(V)_theta$,
$ bold(V)_theta - bold(v)_"enc" = bold(u)_theta + (r - t) "sg"(bold(J)_theta) - bold(v)_"enc" = bold(delta)_theta / r + (r - t) "sg"(bold(J)_theta). $

*Step 4, the square.* With $norm(bold(a) + bold(b))^2 = norm(bold(a))^2 + 2 chevron.l bold(a), bold(b) chevron.r + norm(bold(b))^2$, $bold(a) = bold(delta)_theta \/ r$ and $bold(b) = (r - t) "sg"(bold(J)_theta)$,
$ cal(L)_"enc_dist" = underbrace(1 / r^2 norm(bold(delta)_theta)^2, "(i)") + underbrace((2 (r - t)) / r chevron.l bold(delta)_theta, "sg"(bold(J)_theta) chevron.r, "(ii)") + underbrace((r - t)^2 norm("sg"(bold(J)_theta))^2, "(iii)"). $

*Step 5, the effective target.* $bold(b)$ is a constant under $"sg"$, so the gradient vanishes where $bold(a) = -bold(b)$, i.e. $bold(delta)_theta = -r (r - t) "sg"(bold(J)_theta)$:
$ bold(epsilon)_theta arrow.r bold(epsilon) - r (r - t) "sg"(bold(J)_theta). $

- *(i)* regresses the encoder's endpoint onto the teacher target $A(tilde(E)_theta (bold(x)))$. It is the whole loss when $r = t$, where the step is flow matching in endpoint form. Its weight $1 \/ r^2$ grows without bound as the input approaches $bold(epsilon)$; pMF clips the divisor at 0.05, which is not adopted here.
- *(ii)* is the mean-flow correction: by step 5 it shifts the target so that a jump of length $r - t$ follows the average velocity over the interval, not the velocity at its start.
- *(iii)* carries no gradient and only offsets the reported value.

*The JVP.* Write $bold(u)_theta = bold(N)_theta \/ r$ with $bold(N)_theta = E_theta (bold(z)_r, t, r) - bold(z)_r$ and tangent $bold(tau)_theta = (d bold(z)_r) \/ (d r)$. The quotient rule, then the chain rule on $E_theta$, give
$ bold(J)_theta = 1 / r (d bold(N)_theta) / (d r) - bold(N)_theta / r^2
  = 1 / r ((partial E_theta) / (partial bold(z)) bold(tau)_theta + (partial E_theta) / (partial r) - bold(tau)_theta) - bold(u)_theta / r. $
The first two parts say how the predicted endpoint moves when the input slides along its path and when its time label changes; the last two come from the parameterisation. The tangent is either $bold(x) - bold(epsilon)$ (original MeanFlow) or $-hat(bold(v))$ from a velocity prediction (pMF); this is not decided yet.

=== Decoder distortion

*Step 1.* Since $bold(v)_"dec" = hat(bold(epsilon))_theta - bold(x)$,
$ bold(zeta)_t = t bold(x) + (1 - t) hat(bold(epsilon))_theta = bold(x) + (1 - t) bold(v)_"dec". $

*Step 2.* Substituting step 1 and $bold(x)_phi = bold(x) + bold(e)_phi$ into $bold(u)_phi$,
$ bold(u)_phi = (bold(zeta)_t - bold(x)_phi) / (1 - t) = ((1 - t) bold(v)_"dec" - bold(e)_phi) / (1 - t) = bold(v)_"dec" - bold(e)_phi / (1 - t). $

*Step 3.* $ bold(V)_phi - bold(v)_"dec" = bold(u)_phi - (r - t) "sg"(bold(J)_phi) - bold(v)_"dec" = -bold(e)_phi / (1 - t) - (r - t) "sg"(bold(J)_phi). $

*Step 4.* With $bold(a) = -bold(e)_phi \/ (1 - t)$ and $bold(b) = -(r - t) "sg"(bold(J)_phi)$, the two minus signs cancel in $chevron.l bold(a), bold(b) chevron.r$:
$ cal(L)_"dec_dist" = underbrace(1 / (1 - t)^2 norm(bold(e)_phi)^2, "(i)") + underbrace((2 (r - t)) / (1 - t) chevron.l bold(e)_phi, "sg"(bold(J)_phi) chevron.r, "(ii)") + underbrace((r - t)^2 norm("sg"(bold(J)_phi))^2, "(iii)"). $

*Step 5.* The gradient vanishes at $bold(e)_phi = -(1 - t)(r - t) "sg"(bold(J)_phi)$:
$ bold(x)_phi arrow.r bold(x) - (1 - t)(r - t) "sg"(bold(J)_phi). $

- *(i)* is the reconstruction MSE between the decoder's endpoint and the image. By step 2, $hat(bold(epsilon))_theta$ enters $bold(u)_phi$ and $bold(v)_"dec"$ identically and cancels, so the quantisation error does not appear. Its weight $1 \/ (1 - t)^2$ grows without bound as the input approaches the image.
- *(ii)* is the mean-flow correction, shifting the target as in step 5.
- *(iii)* carries no gradient.

*The JVP.* With $bold(N)_phi = bold(zeta)_t - D_phi (bold(zeta)_t, t, r)$ and $bold(tau)_phi = (d bold(zeta)_t) \/ (d t)$, the quotient rule on $bold(N)_phi \/ (1 - t)$ gives
$ bold(J)_phi = 1 / (1 - t) (d bold(N)_phi) / (d t) + bold(N)_phi / (1 - t)^2
  = 1 / (1 - t) (bold(tau)_phi - (partial D_phi) / (partial bold(zeta)) bold(tau)_phi - (partial D_phi) / (partial t)) + bold(u)_phi / (1 - t), $
with the same open choice of tangent.

