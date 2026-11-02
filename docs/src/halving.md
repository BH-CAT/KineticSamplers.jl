```@meta
CurrentModule = KineticSamplers
```

# Step halving in MCLMC

[`MCLMC`](@ref) with `max_step_halvings > 0` redoes a step whose energy error is too large as
``2^k`` smaller steps covering the same time. The number of halvings ``k`` depends on the state,
and that dependence is not symmetric under time reversal, so the chain loses the reversibility
of a fixed-step MCLMC step. This page analyzes what that costs in the bias of the stationary
distribution of the draws.

Each result is a numbered claim with its assumptions and one of four labels:

- **Cited**: proved in the literature, under that paper's assumptions.
- **Proven**: proved here under the stated assumptions. Where a constant comes from a standard
  local-error estimate that is not written out for the isokinetic equations, the claim says so.
- **Formal**: an order-by-order expansion whose remainder is not controlled.
- **Heuristic**: a scaling argument.

## Summary

1. With a fixed number of steps, the stationary bias is ``O(h^2)``. The formal expansion has only
   even powers of ``h``, and the vanishing of the ``h^3`` term is where the time reversibility of
   the integrator is used.
2. Halving keeps each fixed-``k`` map reversible and second order. Only the choice of ``k`` fails
   to commute with reversal, and the states where the step map is no longer reversible lie in thin
   shells around the surfaces where the chosen ``k`` changes.
3. The ``O(h^2)`` bound does not depend on reversibility. It needs only local accuracy and
   contraction of the exact chain, so halving cannot create an ``O(h)`` term (Claim 4). The loss
   of reversibility first appears as an ``h^3`` term carried by the switching surfaces (Claim 8),
   which the fixed-step chain does not have.
4. With `max_error` fixed and ``h \to 0``, halving triggers on a set whose probability decays
   faster than any power of ``h``, and never triggers once the energy error is uniformly small
   (Claim 7).
5. Where halving fires in practice, at stiff states, no statement about the order holds. The
   available bounds say halving can only lower the bias bound relative to the divergence rule,
   without fixing the sign of the change for a given quantity (Claim 9).
6. An adjusted sampler such as [`MAMS`](@ref) would lose exactness if it halved steps without a
   reversal check. GIST and WALNUTS restore exactness by including the choice of the step count
   in the acceptance ratio (Claim 10).

## Setting and notation

The sampler is [`MCLMC`](@ref) with `max_step_halvings > 0`.

- ``z = (x, u) \in \mathbb R^d \times S^{d-1}``. The target is
  ``\mu(dx\,du) \propto e^{-S(x)}\,dx\,\sigma(du)``, with ``\sigma`` uniform on the sphere.
- ``F(x, u) = (x, -u)``. ``\varphi_t`` is the exact isokinetic flow, with vector field
  ``V_D(z) = (u,\ P(u) f(x))``, ``P(u) = I - u u^T``, ``f = -\nabla S / (d - 1)``, and generator
  ``L_D = V_D \cdot \nabla``.
- ``\mathcal R`` is the half refresh (time ``h/2``). Its Markov operator is
  ``O = e^{(h/2) L_O}``, where ``L_O`` generates Brownian motion on the sphere; ``L = L_O + L_D``.
- Both ``\mathcal R`` and ``\varphi_t`` preserve ``\mu``, so the exact chain
  ``P_\star = O\,e^{h L_D}\,O`` preserves ``\mu`` exactly, although it is not ``e^{hL}``
  (Robnik and Seljak, Theorem 3).
- ``\Psi_\delta`` is one symmetric splitting step (leapfrog or McLachlan's scheme). For
  ``k = 0, \dots, K`` define ``\Psi_k := (\Psi_{h/2^k})^{2^k}``, which always covers time ``h``,
  and ``G_k := F \Psi_k``.
- ``\Delta E_k(z) := -\log\big[\mu(\Psi_k z)\,|\det D\Psi_k(z)| / \mu(z)\big]``, with densities
  taken with respect to ``dx\,\sigma(du)``. This is the `energy_error` of the code.
- ``c := \varepsilon \sqrt d`` with ``\varepsilon`` = `max_error`. The choice of ``k`` is
  ``k(z) := \min\{k \le K : |\Delta E_k(z)| \le c\}``, with ``k(z) = K`` if no ``k`` passes. The
  halving map is ``\tilde\Psi(z) := \Psi_{k(z)}(z)``, and ``\tilde G := F \tilde\Psi``.
- ``H_k := \{k(z) = k\}``, and the switching surfaces are ``\Sigma_j := \{|\Delta E_j| = c\}``.
- Kernels, with ``k`` chosen at the half-refreshed state:
  - fixed step: ``P_k = O D_k O`` with ``D_k \phi = \phi \circ \Psi_k``;
  - halving: ``\tilde P = O\,\tilde S\,O`` with ``\tilde S = \sum_k \mathbf 1_{H_k} D_k``.

  ``\mu_h`` and ``\tilde\mu`` denote their invariant distributions.

The divergence rule (keep ``x``, draw a new ``u``) is set aside until
[The divergence rule](@ref). It acts only where even ``\Psi_K`` fails the threshold
``\delta \sqrt d``, with ``\delta`` = `divergence_threshold`.

**Standard facts.**

- (F1) Each sub-flow satisfies ``F \varphi_t F = \varphi_{-t}``, so each palindromic composition
  ``\Psi_k`` is reversible: ``F \Psi_k F = \Psi_k^{-1}``. Hence ``G_k`` is an involution, and
  ``\Delta E_k \circ G_k = -\Delta E_k`` because ``\mu \circ F = \mu``.
- (F2) A consistent symmetric one-step method has even order (Hairer, Lubich and Wanner 2006,
  Theorem II.3.2). So ``\Psi_\delta`` is second order, and for the Koopman operators
  ``\log D_k = h L_D + h^3 4^{-k} C + O(h^5)``, with odd powers only. ``C`` is the leading error
  generator of one step relative to ``e^{h L_D}``.
- (A1) ``S`` is smooth with bounded derivatives of order at most 5 (not the minimum), and
  ``h\,\omega_{\max} \ll 1`` for the frequencies that matter. Then
  ```math
  |\Psi_k z - \varphi_h z| \le C_1(z)\,h^3 4^{-k},\qquad
  |\Delta E_k(z)| \le C_2(z)\,h^3 4^{-k},\qquad
  |\nabla \Delta E_k(z)| \le C_3(z)\,h^3 4^{-k}.
  ```
  These are the standard local-error bounds for a second-order method over ``2^k`` steps of size
  ``h / 2^k``. Their constants are not written out here for the isokinetic equations.

## Fixed step

**Claim 1 (cited for kinetic Langevin; formal for MCLMC).** For fixed ``k``,
```math
\mu_h(\phi) = \mu(\phi) + h^2\,\mu(f_2 \phi) + O(h^4),\qquad
\mu(f_2\,L\psi) = -\mu(C\psi)\ \text{ for all } \psi .
```

- For kinetic Langevin, Leimkuhler, Matthews and Stoltz (2016, Theorem 2.8) prove the ``h^2``
  expansion with an ``O(h^4)`` remainder for the symmetric (Strang) splittings, OBABO among them,
  on a compact (periodic) position space. They note that no ``\Delta t^3`` term appears and that a
  finer treatment gives only even powers. The method goes back to Talay and Tubaro (1990); see also
  Leimkuhler and Matthews (2013), Debussche and Faou (2012) and Abdulle, Vilmart and Zygalakis
  (2014). Mattingly, Stuart and Tretyakov (2010) prove that weak order ``p`` implies an
  invariant-measure error of ``O(h^p)``.
- For MCLMC, the literature cited here has no rigorous result on the order of the stationary bias.
  Robnik, Cohn-Gordon and Seljak (arXiv:2412.08876) bound it by the energy error for Gaussian
  targets and check other targets numerically. The formal computation below applies because the
  chain has the same palindromic structure.
- Because ``\mathcal R`` and ``\varphi_h`` each preserve ``\mu``, the source term involves only
  ``C``, the error of the deterministic step: splitting the refresh adds no stationary bias.
  Bou-Rabee and Owhadi (2010) make the same observation for geometric Langevin algorithms, as do
  Robnik and Seljak for MCLMC.

*Derivation.* Write
``P_k = P_\star + h^3 4^{-k}\,O C O + h^4 4^{-k}\,O \tfrac{L_D C + C L_D}{2} O + O(h^5)``. With
``O = I + \tfrac h2 L_O + \dots``, the ``h^4`` term becomes ``4^{-k}(LC + CL)/2``. Insert
``\mu_h = \mu(1 + h^2 f_2 + h^3 f_3 + \dots)`` into ``\mu_h(P_k\phi - \phi) = 0``, and use
``\mu(P_\star\phi - \phi) = 0`` and ``\mu(L\psi) = 0``:

- at ``h^3``: ``\mu(f_2 L\phi) + 4^{-k}\mu(C\phi) = 0``;
- at ``h^4``:
  ``\mu(f_3 L\phi) + \tfrac12 \mu(f_2 L^2\phi) + \tfrac{4^{-k}}{2}\big[\mu(LC\phi) + \mu(CL\phi)\big] = 0``.

Here ``\mu(LC\phi) = 0``, and the ``h^3`` equation applied to ``L\phi`` gives
``4^{-k}\mu(CL\phi) = -\mu(f_2 L^2\phi)``. The bracket cancels the ``f_2`` term, so
``\mu(f_3 L\phi) = 0`` for all ``\phi``, and ``f_3 = 0`` by ergodicity and normalization.

**Claim 2 (proven).** The time reversibility of ``\Psi_h`` enters the fixed-step analysis in
these places:

1. Consistency and symmetry give second order (F2).
2. The ``h^4`` coefficient of ``D_k`` is ``(L_D C + C L_D)/2`` with no extra term, because
   ``\log D_k`` has no ``h^4`` term. This is what removes ``f_3`` in Claim 1, and by the same
   mechanism every odd order. A second-order method that is not symmetric generally adds a source
   at ``h^4`` and has ``f_3 \ne 0``.
3. ``G_k`` is an involution with ``\Delta E_k \circ G_k = -\Delta E_k``, so the generalized-HMC
   kernel of Horowitz (1991) preserves ``\mu`` exactly: propose ``G_k z``, accept with probability
   ``\min(1, e^{-\Delta E_k})``, otherwise stay; then apply ``F`` and refresh. Claim 3 uses this
   kernel, ``P^{\rm adj}_k``.

The ``O(h^2)`` bound itself (Claim 4) does not use reversibility.

**Claim 3 (proven, assuming ``\tau(P) := \sum_{n \ge 0} \beta(P^n) < \infty`` with ``\beta`` the
Dobrushin coefficient).** For any kernel ``\tilde P`` with invariant distribution ``\tilde\mu``
and any ``\mu``-invariant ``P``,
```math
\tilde\mu - \mu = \sum_{n \ge 0} \tilde\mu(\tilde P - P) P^n,\qquad
\|\tilde\mu - \mu\|_{TV} \le \tau(P)\ \mathbb E_{\tilde\mu}\|\tilde P(z,\cdot) - P(z,\cdot)\|_{TV}.
```
The identity telescopes because ``\tilde\mu(\tilde P - P)`` has zero mass. With
``P = P^{\rm adj}_k``,
``\|P_k(z,\cdot) - P^{\rm adj}_k(z,\cdot)\|_{TV} \le \mathbb E_{\mathcal R}\big(1 - e^{-\Delta E_k}\big)_+``,
which is ``O(h^3)`` per step; with ``\tau \sim T_{\rm rel}/h`` this gives ``O(h^2)``. The bound
is crude in high dimension: ``\mathbb E|\Delta E|`` grows like ``\sqrt d``, and uniform ergodicity
rarely holds on ``\mathbb R^d``, so a weighted-norm version would be needed. Mitrophanov (2005)
gives the sup-norm version.

**Claim 4 (proven under (A1), (A2) and (A3)).** Assume

- (A2) contraction of the exact chain in the Lipschitz seminorm:
  ``\mathrm{Lip}(O P_\star^n \phi) \le K (1 - \gamma h)^n\,\mathrm{Lip}(\phi)``;
- (A3) ``\sup_h \mathbb E_{\tilde\mu\mathcal R}[C_1] < \infty``.

Then for any measurable choice of ``k(\cdot)``, halving included,
```math
|\tilde\mu(\phi) - \mu(\phi)|
\le \frac{K\,\mathrm{Lip}(\phi)}{\gamma h}\ \mathbb E_{z \sim \tilde\mu\mathcal R}\,|\tilde\Psi z - \varphi_h z|
\le \frac{K\,\mathrm{Lip}(\phi)}{\gamma}\,h^2\ \mathbb E\big[C_1(z)\,4^{-k(z)}\big].
```

*Proof.* Let ``\psi = \sum_n P_\star^n(\phi - \mu\phi)``. Then
``\tilde\mu(\phi) - \mu(\phi) = \tilde\mu\big((I - P_\star)\psi\big) = \tilde\mu\big((\tilde P - P_\star)\psi\big)``,
with
``(\tilde P - P_\star)\psi(z) = \mathbb E\big[(O\psi)(\tilde\Psi \mathcal R z) - (O\psi)(\varphi_h \mathcal R z)\big]``
and ``\mathrm{Lip}(O\psi) \le K\,\mathrm{Lip}(\phi)/(\gamma h)``.

This is the Poisson-equation argument of Mattingly, Stuart and Tretyakov in the Lipschitz form used
for Wasserstein bias bounds (Rudolf and Schweizer 2018; Durmus and Eberle, arXiv:2108.00682).

- It is pointwise in ``z``, so neither the discontinuity of ``k(z)`` nor the loss of
  reversibility enters.
- Under (A2), halving cannot produce an ``O(h)`` or boundary-layer term larger than ``O(h^2)``.
- (A2) is an assumption: the literature cited here has no contraction result for the exact MCLMC
  chain beyond special cases, and it is doubtful for funnel-like targets.

## Where halving breaks reversibility

**Claim 5 (proven).** Let ``k = k(z)`` and ``z' = G_k z``. Then:

1. ``k(z') \le k``.
2. ``\tilde G(z') = z`` if ``k(z') = k``. If ``k(z') = j < k``, then
   ``\tilde G(z') = G_j G_k z``, which equals ``z`` only when ``\Psi_j z = \Psi_k z``.
3. ``\Delta E_j(z') = -\Delta E_j(y_j)`` with ``y_j := \Psi_j^{-1} \Psi_k z``.

Hence the set where ``\tilde G`` is not an involution is
```math
N = \{z : \exists\, j < k(z),\ |\Delta E_j(y_j(z))| \le c\}
\subset \bigcup_{j < K} \big\{c < |\Delta E_j(z)| \le c + \beta_j(z)\big\},\qquad
\beta_j := |\Delta E_j(z) - \Delta E_j(y_j)|.
```

*Proof.* (1) ``|\Delta E_k(z')| = |\Delta E_k(z)| \le c`` by (F1). (2) follows from
``G_k^2 = I``. (3) ``G_j z' = F \Psi_j F \Psi_k z = \Psi_j^{-1} \Psi_k z = y_j``, so
``z' = G_j y_j``; apply (F1). For ``j < k(z)``, ``|\Delta E_j(z)| > c``, which gives the inclusion.

Part (1) is the analog of Lemma 1 of the WALNUTS paper (Bou-Rabee et al., arXiv:2506.18746). That
lemma uses the spread of the energy over the micro trajectory; the endpoint criterion used here
satisfies the same inequality because ``|\Delta E_k|`` is invariant under ``G_k``.

**Claim 6 (proven under (A1); the measure bounds also need (A4)).** Assume

- (A4) in regime (b) below, for each ``j < K``, the distribution of ``|\Delta E_j|/h^3`` under
  ``\mu`` has a bounded density near the threshold ``\kappa = c/h^3``.

Then:

1. *Width of the shells.*
   ``|y_j - z| \le \mathrm{Lip}(\Psi_j^{-1})\,|\Psi_k z - \Psi_j z| \le 2 C_1 h^3 4^{-j}(1 + O(h))``,
   so ``\beta_j \le 2 C_1 C_3\,h^6\,4^{-2j}``: the reversal defect of ``\Delta E_j`` is ``O(h^3)``
   relative to ``\Delta E_j`` itself. This uses the fact that ``\Psi_j`` and ``\Psi_k`` cover the
   same time, so their end points differ only by local error.
2. *Regime (a), ``c`` fixed.* ``N \subset H_{\ge 1}``, so ``\mu(N) \le \mu(H_{\ge 1})``
   (see Claim 7).
3. *Regime (b), ``c = \kappa h^3``, so a fixed fraction of steps halve.*
   ``\mu(N) \le C h^3``, and generically of this order.
4. *The map is not one-to-one.* Near ``\Sigma_j``, points on one side move by ``\Psi_j`` and
   points on the other by ``\Psi_{j+1}``. On ``\Sigma_j`` these maps differ by ``O(h^3)``, so their
   images overlap, or leave a gap, in a sliver of width ``O(h^3)`` along ``\Psi_j(\Sigma_j)``. With
   ``n(y) = \#\tilde\Psi^{-1}(y)``, exactly
   ```math
   \mathbb E_\mu\big[e^{-\Delta E_{k(z)}(z)}\big] = \int n\,d\mu = 1 + \mu(n = 2) - \mu(n = 0),
   ```
   whereas ``\mathbb E_\mu[e^{-\Delta E_k}] = 1`` for each one-to-one ``\Psi_k``. The defect is
   ``O(h^3)`` in regime (b).
5. *Stiff regime* (``h\omega \gtrsim 1``, where halving fires in practice with
   ``\varepsilon = \delta``). There ``\Psi_0`` and ``\Psi_1`` differ by ``O(1)`` and
   ``\beta_j \sim c``, so ``N`` is not a thin shell and can be a large fraction of
   ``H_{\ge 1}``. The only bound is ``\mu(N) \le \mu(H_{\ge 1})``.

## Effect on the stationary bias

Write ``\kappa(h) := c/h^3 = \varepsilon\sqrt d / h^3``. Under (A1),
``\Delta E_j = h^3 4^{-j} e(z) + O(h^4)``, so ``H_{\ge 1} \approx \{|e| > \kappa\}``.

**Claim 7 (proven under (A1), (A3) and ``\tau(P_0) < \infty``). Regime (a): ``\varepsilon``
fixed, ``h \to 0``.**

- If ``\sup_z |\Delta E_0(z)| \le C_E h^3`` (for example when the derivatives of ``S`` of orders 1
  to 4 are bounded), halving never triggers for ``h < (\varepsilon\sqrt d / C_E)^{1/3}``; then
  ``\tilde P = P_0`` and ``\tilde\mu = \mu_h`` exactly.
- Otherwise, by Markov's inequality,
  ``\tilde\mu(H_{\ge 1}) \le \mathbb E_{\tilde\mu}|e_0|^m\,(h^3 / \varepsilon\sqrt d)^m`` with
  ``e_0 := \Delta E_0 / h^3``, for every ``m`` with a uniformly bounded moment.
- By Claim 3 with ``P = P_0``, ``\|\tilde\mu - \mu_h\|_{TV} \le \tau(P_0)\,\tilde\mu(H_{\ge 1})``.
  With ``\tau(P_0) \sim T_{\rm rel}/h`` and ``m = 2`` this is ``O(h^5 / \varepsilon^2 d)``, far
  below the ``O(h^2)`` bias. If every moment of ``e_0`` is finite, as for Gaussian targets, the
  difference is smaller than any power of ``h``.

Halving then changes neither the order nor the leading coefficient. A stiff target with unbounded
curvature, such as a funnel, has heavy tails in ``e_0``, which slows this decay but does not change
the conclusion.

**Claim 8 (formal). Regime (b): ``\kappa`` fixed, so a fixed fraction of steps halve.** Let
``\hat W(z) := 4^{-k(z)}``, and repeat the derivation of Claim 1 with
``\tilde P = P_\star + h^3\,O \hat W C\,O + h^4\,O \hat W \tfrac{L_D C + C L_D}{2} O + O(h^5)``.
The ``h^4`` coefficient is now
```math
\tfrac12\big(L \hat W C + \hat W C L\big) - \tfrac12 [L_D, \hat W]\,C,
```
where ``[L_D, \hat W]`` is multiplication by ``V_D \cdot \nabla \hat W``. ``L_O`` does not appear
in the extra term because ``k`` is chosen between the two half refreshes. The symmetric part
cancels as before, leaving
```math
\tilde\mu = \mu\,\big(1 + h^2 \tilde f_2 + h^3 \tilde f_3 + O(h^4)\big),\qquad
\mu(\tilde f_2 L\phi) = -\mu(\hat W_0\,C\phi),\qquad
\mu(\tilde f_3 L\phi) = \tfrac12\,\mu\big((V_D \cdot \nabla \hat W_0)\,C\phi\big) - \mu(\hat W_1 C\phi).
```
Here ``\hat W_0 = \lim_{h \to 0} \hat W``, and ``\hat W_1`` is the weak ``O(h)`` correction from
the shift of the switching surfaces by the ``h^4`` term of ``\Delta E``.

- ``V_D \cdot \nabla \hat W_0 = \sum_j (4^{-(j+1)} - 4^{-j})(V_D \cdot n_j)\,\delta_{\Sigma_j}``
  is a surface measure: the flux of the deterministic flow through each switching surface, times the
  jump in the local-error weight. ``\hat W_1`` is likewise a surface layer.
- In weak form, ``\mu((V_D \cdot \nabla \hat W_0) g) = -\mu(\hat W_0 L_D g)`` because ``L_D`` is
  antisymmetric with respect to ``\mu``, so the expression makes sense with ``\hat W_0``
  discontinuous.
- The leading order stays ``h^2``. Its source is the fixed-step source weighted by ``4^{-k(z)}``,
  which is smaller pointwise. The bias of a quantity,
  ``\tilde b_2(\phi) = -\mu(\hat W_0\,C\chi)`` with ``L\chi = \phi - \mu\phi``, is an integral of a
  signed function, so reducing the weight on ``H_{\ge 1}`` can increase ``|\tilde b_2|`` for a
  particular quantity.
- An ``h^3`` term appears that the fixed-step chain does not have. It is carried by the switching
  surfaces and is generically nonzero; no parity argument removing it for position-only quantities
  is known, and no worked example has been checked. Its size relative to the ``h^2`` term is about
  ``h`` times the flux through the surfaces divided by the bulk source. It vanishes as
  ``\kappa \to \infty`` (the surfaces leave the support of ``\mu``) and as ``\kappa \to 0`` with
  ``K`` fixed (almost every step uses ``k = K``, and the surfaces near ``\{e = 0\}`` come in pairs
  with opposite normals).
- The remainder is not controlled, and ``\tilde\mu`` can have ``O(h^3)`` slivers of extra or
  missing mass (Claim 6.4), so it is not smooth. Claim 4 independently gives a rigorous but
  conditional ``O(h^2)`` bound in this regime, consistent with the expansion.

**Claim 9 (heuristic). The stiff regime**, where halving fires only at states with
``h\omega \gtrsim 1``, as with the default `max_error = divergence_threshold`.

- No expansion applies. ``\tilde P`` and the fixed-step chain with the divergence rule differ only
  on ``H_{\ge 1}``, so Claim 3 bounds the change by ``\tau \cdot \tilde\mu(H_{\ge 1})``. The
  halving frequency is observable, but with ``\tau`` of hundreds to thousands of steps the bound is
  usually vacuous.
- In Claim 4, the integrand on ``H_{\ge 1}`` is the local error of ``\Psi_k``. For the divergence
  rule it is ``|\varphi_h z - z| \approx h``, which is much larger, so under (A2) halving lowers
  the upper bound.
- The loss of reversibility has no separate cost in that bound, and nothing above determines the
  sign or size of its weak effect.

## The divergence rule

On ``D = \{|\Delta E_{k(z)}| > \delta \sqrt d\}`` the chain keeps ``x`` and draws a new ``u``.
This is a second modification that is not reversible.

- With ``\delta \ge \varepsilon``, ``D \subset H_K``.
- In regime (a), ``D`` is empty for small ``h`` under the uniform bound of Claim 7.
- In regime (b) with ``\delta`` fixed, ``D`` is also eventually empty, so halving does not interact
  with the divergence rule as ``h \to 0``.

## Adjusted samplers

**Claim 10 (proven; the description of WALNUTS is cited).**

- *MAMS without a check.* MAMS (Robnik, Cohn-Gordon and Seljak, arXiv:2503.01707) is exact because
  ``z \mapsto F \Psi_h^n z`` is an involution and ``e^{-\Delta E}`` is the Metropolis–Hastings
  ratio for it (Tierney 1998; Neklyudov et al. 2020). With halving in each step and no check, the
  proposal map is ``F \tilde\Psi^{(n)}``, which by Claim 5 is not an involution on
  ``N_{\rm traj}``, the set where some step's reversed choice of ``k`` differs, and is not
  one-to-one on the slivers of Claim 6. So ``\mu`` is no longer invariant. By Claim 3 the bias is
  at most ``\tau_{\rm MAMS}\,\mu(N_{\rm traj})``, with
  ``\mu(N_{\rm traj}) \lesssim (L/h)\,\mu(N)``. The Metropolis step no longer controls this error:
  lowering the acceptance target does not remove it, and it sits in the stiff regions where halving
  fires, where ``\mu(N)`` is comparable to the halving frequency (Claim 6.5).
- *Restoring exactness (GIST).* Treat ``k`` as an auxiliary variable drawn from ``p(k \mid z)``
  and use the involution ``(z, k) \mapsto (G_k z, k)``. The acceptance ratio gains the factor
  ``p(k \mid G_k z) / p(k \mid z)`` (Bou-Rabee, Carpenter and Marsden, arXiv:2404.15253, Theorem 1;
  the same idea appears in autoMALA, Biron-Lattes et al. 2024, and AutoStep, Liu et al.,
  arXiv:2410.18929). For the deterministic rule ``p(k \mid z) = \mathbf 1[k = k(z)]`` the factor
  is ``\mathbf 1[k(G_k z) = k]``: reject if a coarser ``j < k`` passes from the reversed end point.
  This costs ``2^k - 1`` extra micro steps on a halved step.
- *WALNUTS* (Bou-Rabee, Carpenter, Kleppe and Liu, arXiv:2506.18746) does the same on a fixed grid
  of macro steps.
  - Each macro step draws its micro-step count from a two-point distribution on the smallest
    passing count and the next finer one. The paper weights the two equally;
    `WALNUTS(; step_selection = RandomizedSelection())` in this package uses 2/3 and 1/3.
  - Orbit points are weighted by the ratio of backward to forward probabilities (equations 16–17),
    and reversibility follows from GIST (Theorem 3).
  - By Lemma 1 the backward smallest count is at most the forward one, so the randomization turns
    many reversal mismatches into finite weights instead of rejections. The deterministic variant,
    `step_selection = DeterministicSelection()`, instead fails the macro step when a coarser
    count passes from the reversed end.
  - Remark 3 of the paper notes that refining within the same macro interval makes reversal
    failures rarer. MCLMC halving has this property, since ``\Psi_k`` always covers time ``h``,
    which is what makes ``\beta_j`` small in Claim 6.1.
- *An unadjusted chain with a check (heuristic).* The same check gives a reversible deterministic
  map: if it fails, keep ``x`` and reverse ``u``. That map is an involution, so the ``\mu(N)`` term
  drops out of the Claim 3 bound. By Claims 4 and 8 this would not change the order, and it costs
  extra gradients and a velocity reversal on ``N``.

## Conclusion

Under smoothness (A1) and contraction of the exact chain (A2), halving triggered by the energy error
does not make the stationary bias of MCLMC worse in kind:

- **Order.** The bias stays ``O(h^2)``, with a bound no larger than for a fixed step (Claim 4). This
  does not use reversibility.
- **Where the loss of reversibility shows.** It appears in the formal expansion as an ``h^3`` term
  carried by the switching surfaces (Claim 8), one order below the leading term. The fixed-step
  chain has no such term, and there is no ``O(h)`` or boundary-layer term.
- **Fixed `max_error`.** Halving disappears as ``h \to 0`` (Claim 7).
- **`max_error` proportional to ``h^3``.** The leading coefficient changes, generally downward in
  its source but not for every quantity.
- **Stiff regime.** Where halving fires in practice, no statement about the order holds. The bound
  by the halving frequency times the mixing time, and the Claim 4 bound with the smaller local
  error, both say halving can only lower the bias bound relative to the divergence rule. Neither
  gives the sign of the change for a given quantity.
- **Adjusted samplers.** Halving without a reversal check like that of GIST or WALNUTS would break
  the exactness of MAMS. The check matters for MAMS, not for MCLMC.

## References

- Abdulle, A., Vilmart, G., Zygalakis, K. C. (2014). High order numerical approximation of the
  invariant measure of ergodic SDEs. *SIAM J. Numer. Anal.* 52(4), 1600–1622.
- Biron-Lattes, M., Surjanovic, N., Syed, S., Campbell, T., Bouchard-Côté, A. (2024). autoMALA:
  Locally adaptive Metropolis-adjusted Langevin algorithm. *AISTATS*, PMLR 238.
- Bou-Rabee, N., Carpenter, B., Kleppe, T. S., Liu, S. (2025). The within-orbit adaptive leapfrog
  no-U-turn sampler. arXiv:2506.18746.
- Bou-Rabee, N., Carpenter, B., Marsden, M. (2024). GIST: Gibbs self-tuning for locally adaptive
  Hamiltonian Monte Carlo. arXiv:2404.15253.
- Bou-Rabee, N., Owhadi, H. (2010). Long-run accuracy of variational integrators in the stochastic
  context. *SIAM J. Numer. Anal.* 48(1), 278–297.
- Debussche, A., Faou, E. (2012). Weak backward error analysis for SDEs. *SIAM J. Numer. Anal.*
  50(3), 1735–1752.
- Durmus, A., Eberle, A. Asymptotic bias of inexact Markov chain Monte Carlo methods in high
  dimension. arXiv:2108.00682.
- Hairer, E., Lubich, C., Wanner, G. (2006). *Geometric Numerical Integration*, 2nd ed. Springer.
- Horowitz, A. M. (1991). A generalized guided Monte Carlo algorithm. *Phys. Lett. B* 268, 247–252.
- Leimkuhler, B., Matthews, C. (2013). Rational construction of stochastic numerical methods for
  molecular sampling. *AMRX* 2013(1), 34–56.
- Leimkuhler, B., Matthews, C., Stoltz, G. (2016). The computation of averages from equilibrium and
  nonequilibrium Langevin molecular dynamics. *IMA J. Numer. Anal.* 36(1), 13–79. arXiv:1308.5814.
- Liu, T., Surjanovic, N., Biron-Lattes, M., Bouchard-Côté, A., Campbell, T. (2024). AutoStep:
  Locally adaptive involutive MCMC. arXiv:2410.18929.
- Mattingly, J. C., Stuart, A. M., Tretyakov, M. V. (2010). Convergence of numerical time-averaging
  and stationary measures via Poisson equations. *SIAM J. Numer. Anal.* 48(2), 552–577.
- Mitrophanov, A. Yu. (2005). Sensitivity and convergence of uniformly ergodic Markov chains.
  *J. Appl. Probab.* 42(4), 1003–1014.
- Neklyudov, K., Welling, M., Egorov, E., Vetrov, D. (2020). Involutive MCMC: a unifying framework.
  *ICML*.
- Robnik, J., Cohn-Gordon, R., Seljak, U. Practical and scalable Hamiltonian Monte Carlo without the
  Metropolis test. arXiv:2412.08876.
- Robnik, J., Cohn-Gordon, R., Seljak, U. (2025). Metropolis adjusted microcanonical Hamiltonian
  Monte Carlo. arXiv:2503.01707.
- Robnik, J., Seljak, U. Fluctuation without dissipation: Microcanonical Langevin Monte Carlo.
  arXiv:2303.18221.
- Rudolf, D., Schweizer, N. (2018). Perturbation theory for Markov chains via Wasserstein distance.
  *Bernoulli* 24(4A), 2610–2639.
- Talay, D., Tubaro, L. (1990). Expansion of the global error for numerical schemes solving
  stochastic differential equations. *Stoch. Anal. Appl.* 8(4), 483–509.
- Tierney, L. (1998). A note on Metropolis–Hastings kernels for general state spaces. *Ann. Appl.
  Probab.* 8(1), 1–9.
