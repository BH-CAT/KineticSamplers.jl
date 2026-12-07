```@meta
CurrentModule = KineticSamplers
```

# Stiff modes in MCLMC

A stiff direction is one where the target's curvature, in the coordinates whitened by the
inverse mass, is far above that of the bulk. This page explains why stiff directions bias
[`MCLMC`](@ref) at step sizes that the energy-error statistic accepts, and what limits the step
size along them. Claims are labeled as on the page on step halving: **Proven**, **Measured**
(by simulation with KineticSamplers), or **Heuristic**.

## The step along one mode

Take a Gaussian target whose whitened Hessian has eigenvalue ``\lambda`` along a direction. In
MCLMC the velocity has unit norm in ``d`` dimensions, so along one direction it is of order
``1/\sqrt d``, and a step of size ``h`` advances the mode by a phase of about

```math
x = h \sqrt{\lambda} / \sqrt d .
```

**Claim 1 (Heuristic).** The bias of MCLMC along a mode depends on ``h`` and ``\lambda`` through
``x`` alone.

## The variance of one mode

On a harmonic mode the integrator's one-step map is linear: ``q' = A q + B p``, with
``p' = C q + D p``. If the velocity along the mode were redrawn from its stationary
distribution before every step, the stationary variance of ``q`` would be the fixed point of
``v = A^2 v + B^2``.

**Claim 2 (Proven).** With a full velocity refresh before every step, the stationary variance
of the mode, relative to the target's, is ``B^2 / (1 - A^2)``, for ``|A| < 1``.

For leapfrog, ``A = 1 - x^2/2`` and ``B = x``, so the factor is ``1/(1 - x^2/4)``. It grows
without bound as ``x \to 2``, the stability limit. For McLachlan's minimal-norm scheme, with
coefficient ``b = 0.19318``, ``A`` and ``B`` come from the product of its five substeps:

| ``x`` | leapfrog | McLachlan |
|---|---|---|
| 0.2 | 1.010 | 1.0001 |
| 0.3 | 1.023 | 1.0002 |
| 0.5 | 1.067 | 1.0003 |
| 1.0 | 1.333 | 0.996 |
| 1.2 | 1.563 | 0.989 |
| 1.5 | 2.286 | 0.965 |
| 1.8 | 5.26 | 0.906 |
| 2.0 | unstable | 0.825 |
| 2.4 | unstable | 0.398 |
| 2.6 | unstable | unstable |

Leapfrog widens a stiff mode and McLachlan narrows it. A bias of at most 1% needs ``x \le 0.2``
for leapfrog and ``x \le 1.2`` for McLachlan. [`mode_phase_for_bias`](@ref) inverts this factor: the largest phase at which a
mode's variance stays within a given bias, which [`PooledAdaptation`](@ref) uses as the phase of
its curvature cap with `max_mode_bias`.

**Claim 3 (Measured).** MCLMC with its partial velocity refresh and no step halving has the
variance factor of Claim 2. On a Gaussian with ``d = 148459`` and groups of 20 coordinates per
curvature, McLachlan gave 0.958, 0.826, 0.669 and 0.310 at ``x = `` 1.55, 2.00, 2.22 and 2.44,
against 0.958, 0.826, 0.658 and 0.310 from Claim 2. Leapfrog gave 1.97 at ``x = 1.42`` and 1.45
at ``x = 1.13``, against 2.01 and 1.47.

## Why the energy error does not see a stiff mode

The MCLMC step-size adaptation controls the energy error variance per dimension,
``\mathrm{Var}(\Delta E)/d``.

**Claim 4 (Heuristic).** A stable mode contributes a bounded amount to ``\mathrm{Var}(\Delta E)``,
so its share of ``\mathrm{Var}(\Delta E)/d`` is of order ``1/d``. A few dozen modes at ``x``
near the stability limit can bias their own variances by tens of percent while changing
``\mathrm{Var}(\Delta E)/d`` by much less than its target.

The step size must therefore also satisfy ``h \le x^\star \sqrt d / \sqrt{\lambda_{\max}}``,
where ``x^\star`` is the largest ``x`` the bias allows and ``\lambda_{\max}`` is the largest
whitened curvature at the positions the chains visit. Alternatively, the inverse mass can be
shrunk along the stiff directions so that ``\lambda_{\max}`` falls to ``(x^\star \sqrt d / h)^2``.
A direction shrunk to that curvature still has a higher frequency than the bulk, so it still
mixes faster than the bulk does. The MCLMC warmup of [`PooledAdaptation`](@ref) applies the cap
with ``\lambda_{\max}`` a high quantile of the largest whitened curvature over visited
positions (see [Pooled adaptation](@ref)).

## The mean energy error

For a deterministic step map ``\Phi`` with Jacobian ``J``, the MAMS acceptance identity gives
``-\Delta E = \log \pi(\Phi(z)) - \log \pi(z) + \log|J(z)|`` on the joint space of position and
velocity.

**Claim 5 (Proven).** For any distribution ``\rho`` of ``z``,
``E_\rho[\Delta E] = \mathrm{KL}(\Phi_\# \rho \,\|\, \pi) - \mathrm{KL}(\rho \,\|\, \pi)``. If ``\rho``
is the stationary distribution of a chain that alternates ``\Phi`` with a ``\pi``-invariant
velocity refresh ``R``, then ``\rho = R_\#(\Phi_\# \rho)``, and the data-processing inequality
gives ``E_\rho[\Delta E] \ge 0``: the mean energy error is the divergence from ``\pi`` that the
refresh removes per step.

The mean energy error can be negative only while the chain is not stationary, for example right
after the inverse mass or the step size changes. It measures the part of the bias that the
refresh has to undo, not the bias of a stiff mode. For a Gaussian target and a linear step map
it is zero.

**Claim 6 (Measured).** With step halving, Claim 5 does not hold, because the step map
depends on the state. On a Gaussian with ``d = 148459``, the mean energy error was
``-7 \times 10^{-5} \pm 0.026`` without halving and about 1.1 with halving triggered at every
step, the same at ``d = 594000``.

## Measuring the bias with coupled runs

The curvature and the phase describe harmonic modes. A target can also be biased along curved
directions, such as a hyperparameter that scales many coordinates, where no harmonic phase
applies. [`measure_bias`](@ref) measures the bias instead of predicting it. It and
[`tune_step_size`](@ref) run on the state of an MCLMC [`KineticSampler`](@ref), typically after
its warmup: `state, rounds = KineticSamplers.tune_step_size(rngs, target, sampler, state, BiasCheck())`.

**Claim 7 (Heuristic).** For a second-order integrator the bias of a moment at the integrator
step ``\epsilon`` is ``c\,\epsilon^2`` to leading order, so the bias with ``n`` substeps is
``\tfrac43`` of the difference between the moments with ``n`` and with ``2n`` substeps. Two runs
from the same states with the same generators draw the same velocity refreshes and stay close,
so their difference has a much smaller variance than either run's moments, and a few thousand
steps resolve a bias that independent runs would need far longer to see.

The substeps keep the time of a step, so the trajectory length and the velocity refresh do not
change. The default tolerances of [`BiasCheck`](@ref) are the Monte Carlo errors of a mean and a
variance at a chosen effective sample size. A few quantities, such as hyperparameters and the
directions of a low-rank inverse mass, can be given a tighter tolerance than the many other
coordinates (`focus`, `focus_ess`): a bias of 0.1 standard deviations is within the noise of
100 draws but six standard errors at 4000.

The check judges each estimate with a margin of standard errors that grows with the number of
estimates in its group, so that the most extreme noise in a group rarely passes for bias. It
rejects a step size when some estimate exceeds its tolerance by more than its margin, and
accepts it when every estimate is within its tolerance and resolved, that is, when its margin
is smaller than its tolerance. A slow coordinate, which moves little in the check's steps, can
stay unresolved. [`tune_step_size`](@ref) reduces a rejected step size by the square root of
the largest excess over a tolerance, at most by a factor of 4 per round, and runs an undecided
round again at the same step size with coupled runs twice as long, up to `max_steps`, where it
accepts the step size with a warning. Over long runs the coupled copies drift apart along slow
directions, and their difference then measures how differently each copy wanders rather than
the integrator's bias; that difference grows as the step size shrinks, so cutting the step size
on it would not converge. On a target whose slow directions have heavy-tailed excursions, such as the neck
of a funnel, the standard errors from blocks understate the noise, and longer rounds keep
finding new excesses; `max_total_steps` bounds what the tuning spends, after which it warns and
continues. The check sees only the bias at the positions
the chains visit; it detects a bias that pushes the chains away from a region only if that shift
shows in the moments of the visited positions.
