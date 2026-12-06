```@meta
CurrentModule = KineticSamplers
```

# Pooled adaptation

[`PooledAdaptation`](@ref) adapts one set of parameters (step size, inverse mass and, for
[`MCLMC`](@ref) and [`MAMS`](@ref), trajectory length) for `K` chains that sample together as
[`Chains`](@ref).
The adaptation runs on the host. Between its updates, all chains take a block of steps in one
compiled run, so the gradients of all chains are evaluated together.

## Running it

```julia
adapt = KineticSamplers.PooledAdaptation(75_000)    # MCLMC steps per chain
rngs = [Random.Xoshiro(k) for k in 1:K]
chains, params, history = KineticSamplers.warmup(rngs, ℓ, adapt, KineticSamplers.MCLMC(), Θ)
```

The budget `num_warmup` and every length of the schedule count steps, calls of
[`KineticSamplers.kernel_step`](@ref) (for MAMS, whole transitions), whatever the number of gradients
each one takes. Where trajectories run long, each step takes more gradients and the warmup keeps
its steps. The history holds both the steps and the gradients per chain after each block, so the
cost of the warmup in gradients can be read from it.

`Θ` holds one starting position per column, on the host. The log density `ℓ` implements
LogDensityProblems with gradients, and runs on the host. To run the chains with Reactant
instead, pass a [`KineticSamplers.Target`](@ref) with the `AutoReactant` backend of ADTypes:

```julia
using ADTypes: AutoReactant
using Reactant: Reactant, ReactantRNG

target = KineticSamplers.Target(ℓ; backend = AutoReactant())
rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
chains, params, history = KineticSamplers.warmup(rngs, target, adapt, KineticSamplers.MCLMC(), Θ)
chains, trace = KineticSamplers.run(rngs, target, KineticSamplers.MCLMC(), params, chains, 1000)
```

The warmup compiles each program the first time it needs it and keeps it in the target: the
chain constructor; two block runs, one for the adaptation and final blocks, which record no
positions, and one for the window blocks, which record only the window's rows (see below); the
Hessian-vector products of the stiff directions; and the curvature computation. A program is
reused for any call with the same algorithm, block length, number of chains and array types and
shapes. The parameters keep the same array shapes at every refit, so the compiled blocks serve
the whole warmup. Sampling afterwards compiles one run, which records the positions, for each
number of steps, such as the 1000 above. Host arrays (the starting positions, the parameters)
move to the device inside the warmup, and the chains it returns are on the device.

The warmup moves the inverse mass to the device once per fit, and each block writes its chain
state and trace into the memory of those of the block before it, so the device memory of the
blocks does not grow with their number. A run for sampling returns a new chain state and trace,
whose device memory is freed when Julia's garbage collector finalizes them. Before repeated
runs, move the parameters to the device once, with
`params = Reactant.to_rarray(params; track_numbers = Number)`, so that each run does not copy
the inverse mass again.

The generators are `ReactantRNG`s with their seeds on the device, as above, or host generators
such as `Random.Xoshiro`, from each of which the warmup draws two numbers at its start to seed a
`ReactantRNG` for its chain (see [`KineticSamplers.backend_rngs`](@ref)). Equal host generators
thus give equal warmups.

`between_blocks(chains, (; phase, block, steps))` is called after every block and returns
the chains to continue with. It is where moves specific to a problem go. `phase` is
`:adaptation`, `:window` or `:final`, and `steps` counts the steps per chain of the
phase so far. With Reactant the next block writes into the memory of the chains it returns, so a
hook that keeps them must keep a copy.

`checkpoint(snapshot, (; phase, block, steps))` is called after `between_blocks`, and
`snapshot()` returns the state of the warmup at the end of that block as a
[`KineticSamplers.WarmupCheckpoint`](@ref), on the host. Serialized, it lets another process
continue the warmup with `warmup(...; resume = checkpoint)`, which gives the same chains,
parameters and history as the warmup it came from:

```julia
using Serialization: serialize, deserialize
function save_every(snapshot, position)
    position.block % 50 == 0 || return nothing
    # Written whole, then renamed: "warmup.jls" never holds a partly written checkpoint.
    serialize("warmup.jls.tmp", snapshot())
    mv("warmup.jls.tmp", "warmup.jls"; force = true)
    return nothing
end
KineticSamplers.warmup(rngs, ℓ, adapt, alg, Θ; checkpoint = save_every)
# In a new process, with generators of the same types:
KineticSamplers.warmup(rngs, ℓ, adapt, alg, Θ; resume = deserialize("warmup.jls"))
```

The checkpoint holds the chains, the window rows and the history.

From the first record to the end of the adaptation, it also holds the records of the
inverse-mass fits: about `2 d` `mass.capacity` numbers of the `store_eltype` of `mass`. The
warmup releases them when the adaptation ends.

[`KineticSamplers.check_resume`](@ref) runs the checks of a resumed warmup without starting
it, for a caller that restores state of its own before the warmup resumes.

## The burn-in

The warmup starts with a burn-in, which stores no records. In it the step-size rule can aim at a
looser target: `burn_in_factor` times `desired_energy_var` for MCLMC, and `burn_in_accept` (if
given and lower than `target_accept`) for MAMS and WALNUTS. By default the burn-in target is the
target. Chains started far from the typical set take energy errors that exceed any of these
targets by orders of magnitude, so the largest step the rule takes per block, and the
divergences, set the step size there; on Gaussian and banana-shaped targets with chains started
10 standard deviations out, targets up to ``10^8`` times looser did not reach the typical set in
fewer steps. It ends once the mean log density of the blocks stops rising (the mean over the
last 5 blocks is at most 2 standard errors above the mean over the 5 before), and at the latest
half way to the first refit, so the first fit, which uses the newer half of the records, has its
records. It does not end after a block in which every chain is stuck, and such a block does not
count toward the mean log densities. The step-size rule then restarts from the current step
size.

## What happens after each block

1. Stuck chains are found. A chain is stuck once its position, compared at the start and end
   of each block, has stayed the same over consecutive blocks of at least 10 steps in all; for
   MCLMC, whose default blocks are at least 10 steps long, that is one block in which every
   step diverged. For MAMS every transition was rejected, and for WALNUTS every draw returned
   its start.
2. The step size is updated from the block's steps of the chains that are not stuck (see
   below), or of all chains if every chain is stuck. A stuck chain's divergences or
   rejections would otherwise keep shrinking the step size for the chains that move, without
   freeing the stuck one. The block's energy statistics over all chains and its mean log
   density are recorded in the history (see [`energy_statistics`](@ref)).
3. Unless every chain is stuck, each stuck chain restarts at the position, log density and
   gradient of a chain that is not stuck: the stuck chains, in chain order, take the chains
   that are not stuck in turn. All chains then restart at their positions with fresh
   velocities, as after a refit. The `restarted` column of the history counts the restarted
   chains of each block. Far from the typical set, where a chain can diverge on every step,
   restarts are expected; a restart after the burn-in points at a problem with the target or
   the step size, and the warmup ends with a warning that gives their number and blocks.
4. After the burn-in, once the dynamics have advanced a time of at least `record_length` since
   the last record, the chains' final positions and gradients are stored as one record. A block
   after which stuck chains restart stores no record, so that no position is in a record twice;
   the next block does. Until the first fit, a record is also stored once `record_steps` steps
   per chain have run since the last one (see below). This continues until the last refit.
5. When the steps per chain pass a fraction in `refits` of the budget, the inverse mass is
   refit from the stored records. The step-size rule then restarts from the current step size,
   and the chains restart at their positions with fresh velocities. A due refit waits until
   the records hold at least `mass.min_draws` draws and at least `min_refit_blocks` blocks
   have run since the last fit; the refits due by then run as one fit. The `refit`
   column of the history shows the blocks after which a fit ran. If the records hold too few
   draws when the last refit falls due, no refit runs, a warning says so, and the inverse mass
   stays the initial one.

The default refits are at 5, 10, 15, 20, 30, 40, 50, 60 and 70% of the budget. After the last
refit the inverse mass is fixed and only the step size adapts.

## Blocks

A block is a number of steps, fixed when the block run is compiled. By default it gives about
300 blocks per warmup. The step-size rules update once per block, and what they need is a number
of blocks, not of steps: a longer block only makes each update less noisy. Refits must be at
least `min_refit_blocks` blocks apart (10 by default), so that the step size settles between
them; [`KineticSamplers.init`](@ref) throws otherwise.

## The inverse mass

A fit uses the estimator of [`HistoryMassAdaptation`](@ref): a diagonal scale, then a low-rank
correction from the geometric mean of the draw covariance and the inverse gradient covariance,
with at most `max_rank = 100` directions, at most `max_wide = 80` of them wider than the
diagonal scale. With `mass.stiff`, the fit also shrinks the inverse mass along stiff directions
(see [`StiffDirections`](@ref)). Their Hessian-vector products are by default those of the
target: of the log density on the host, which must then have them (see
[`KineticSamplers.has_hessian_vector_product`](@ref)), and with Reactant those of the log
density if it has them and otherwise forward-mode differentiation by Enzyme of its gradient,
compiled. `StiffDirections(hvp)` uses `hvp` instead.

After the first fit, records are spaced by the time the dynamics advance, not by blocks. With ``r`` the
`record_length`, by default ``\sqrt d`` (the MCLMC trajectory length during adaptation), and
``s`` the `trajectory_steps`, a record comes every ``r/h`` steps for MCLMC, every
``\lceil r/(s h) \rceil`` transitions for MAMS, and every draw for WALNUTS. Records are taken
at the end of a block, so with blocks shorter than the spacing a record comes every few blocks,
and with longer blocks one comes every block. Before the first fit the step size can be far
below its final value, with the initial inverse mass and the chains far from the typical set,
and records spaced by time would then come only every few hundred steps, holding the first fit
back by several refits. Until the first fit, a record therefore also comes once `record_steps`
steps per chain have run since the last one: by default the steps from the latest end of the
burn-in to the first refit divided by twice the records `mass.min_draws` needs, so that the
first fit has its records when it is due. `record_steps = 0` turns this off. A record holds all `K` chains, and the store
keeps or drops a record as a whole. When the store is full, it drops every other record, so
every chain stays equally represented at every stride. A fit uses at most `max_fit_draws ÷ K`
evenly spaced records from the newer half of the records. The fitted inverse mass has the same
number of columns at every refit, with unit eigenvalues in the unused ones.

Before the first fit a record follows every block. The initial inverse mass can be far from the
target's scales, and the step size it allows can then be small enough that records spaced by
time would come only every hundred blocks or more, which would delay the first fit by as long.
Records from consecutive blocks are strongly correlated, so the first fit is cruder; later fits
use the newer half of the records and replace it.

## The step size

For MCLMC the default rule is [`EnergyNewton`](@ref). With ``\xi`` the mean of
``\min(\Delta E^2/d,\ 100\,\mathrm{target})`` over the steps of the block's chains that are not
stuck, where a step that diverged counts as ``100\,\mathrm{target}`` and a step that was halved
(see [`MCLMC`](@ref)) as ``\min(100\,\mathrm{target},\ \texttt{max\_error}^2)``, it moves the
log step size by

```math
\log h \leftarrow \log h - \mathrm{clamp}\!\left(\frac{\log \xi - \log \mathrm{target}}{6},
    -\log 2, \log 2\right).
```

The energy error variance of a second-order integrator grows as ``h^6`` where the integration
error is small, so this is the step that reaches the target, and it does so in a few blocks from
any start. Counting the divergent steps keeps ``\xi`` from coming only from the steps that did
not diverge, which in a block where many diverge can be small: a fraction ``f`` of divergent
steps makes ``\xi \ge 100 f\,\mathrm{target}``, so the step size shrinks by more the more steps
diverge, by about 1.9 at half of them. A halved step had ``\Delta E^2/d`` above
``\texttt{max\_error}^2`` at the full step size; the error it reaches after halving would hide
that, and the rule would raise the step size while halving redid more and more steps at 2 to 8
times their gradients. A block with a divergence also shrinks the step size by
at least 1.25 for the next block, but does not cap it afterwards, and a block in which every
step diverged, so that no chain moved, shrinks it by 4: a chain started far out whose every step
diverges reaches a step size at which it moves in a few blocks. The limit on each step's
``\Delta E^2/d`` keeps one large error from setting the step size of a block. The adapted step
size is the geometric mean of the step sizes over the newer half of the blocks since the last
refit, which removes the scatter of single blocks. The default `desired_energy_var` is
``2.6 \times 10^{-4}``. Scaling a step size by ``s`` scales the energy error variance by about
``s^6``, so this is close to a target of ``10^{-3}`` with a safety factor of 0.8 on the step
size, where the variance follows ``h^6``.

For MAMS and WALNUTS the statistic is the acceptance probability or acceptance statistic (0 for
a WALNUTS draw whose orbit ended at a failed macro step), which follows no power law of ``h``,
and the rule is [`DualAveraging`](@ref) with `gamma = 0.5`,
starting at the current step size, on the gradient `target_accept` minus the block's mean
(`target_accept` is 0.9 for MAMS and 0.8 for WALNUTS by default). The adapted step size is its
averaged iterate. Stan's `gamma = 0.05`, which starts at ten times the step size, suits one
update per draw; with one update per block it moves the log step size so far per update that the
step size oscillates.

## Monitoring the energy error

[`energy_statistics`](@ref) gives, for the trace of one or more blocks, the energy error
variance per dimension over the steps taken at the full step size, the fractions of divergent
and of halved steps and the mean energy error, pooled over all chains. The warmup history holds
them for every block. Between blocks of sampling, [`check_energy`](@ref) throws when the
variance exceeds 4 times the target or more than 1% of the steps diverge or are halved, so a
run whose step size has become too large where the chains are stops
instead of producing biased draws. An MCLMC [`KineticSamplers.warmup`](@ref) ends with this
check at the adaptation's target, on the blocks of its last phase, which run at the adapted step
size: the final phase if there is one, else the last window, or without a window the adaptation
blocks after the last refit; `check = false` turns it off.

The energy error variance cannot see a few stiff directions (see
[Stiff modes in MCLMC](@ref)), so a run that passes the check can still be biased along them.
More generally, the variance per dimension averages over all ``d`` coordinates, so passing the
check does not rule out a bias concentrated in a few directions: on a banana-shaped target
with ``d = 500``, a step size that passed it biased the variances of the two curved
coordinates by 20 to 50%. The curvature cap (below) limits the step size for this.

Without step halving (`max_step_halvings = 0`; MCLMC halves up to 3 times by default), the mean
energy error is not negative at stationarity and measures the divergence the velocity refresh
removes per step. With halving the step map depends on the state, and the mean energy error
loses that meaning.

## The curvature cap

For MCLMC the warmup also caps the step size by the curvature of the target at the positions
the chains visit. A harmonic mode whose curvature in the coordinates whitened by the inverse
mass is ``\lambda`` advances by a phase ``x = h\sqrt\lambda/\sqrt d`` per step, and its variance
is within 1% of the target's for ``x \le x^\star``, with ``x^\star = 1.2`` for McLachlan's
integrator and ``0.2`` for leapfrog (see [Stiff modes in MCLMC](@ref)). The cap is

```math
h_{\mathrm{cap}} = x^\star \sqrt d / \sqrt{\lambda_q},
```

where ``\lambda_q`` is the `curvature_quantile` quantile (0.99 by default) of the largest
eigenvalue ``\lambda_{\max}(x)`` of the whitened Hessian ``L^\top H(x) L``, with ``H`` the
Hessian of the negative log density and ``L L^\top`` the inverse mass, over
`curvature_positions` positions (200 by default) evenly spaced among the positions of the stored
records. `max_mode_phase` sets ``x^\star``. On a banana-shaped target with ``d = 500``, the
energy rule's step size biased the variances of the two curved coordinates up to five-fold, and
the cap from the 0.99 quantile removed the bias, where a cap from the median did not.

The warmup computes a cap after every refit, at the positions of the records, in the
coordinates the new inverse mass whitens, replacing the cap before it. Before the first fit the
step size is not capped: in the coordinates the initial inverse mass whitens, the curvature can
be orders of magnitude above that after a fit (on a VLBI imaging posterior with
``d = 335\,037``, a cap there was 0.033 and the first cap after a fit 5.4), and the draws
before the first fit are not kept. If no fit ran, it computes one more at the end of
the adaptation from the records, stored over the whole adaptation after the burn-in when there
are no refits. The energy error per dimension averages over all ``d`` directions, so a few
stiff ones among many barely raise it until their integration goes unstable: the energy rule
alone raises the step size until a large share of the steps diverge, and a diverged step keeps
its position. Capping from the first fit keeps the adaptation stable. It finds ``\lambda_{\max}`` at each position by
`curvature_iterations` (12 by default) Lanczos steps with full reorthogonalization, on
Hessian-vector products at `K` positions at a time. The
products are, in order of preference:

- the log density's own, if it defines
  [`KineticSamplers.logdensity_and_hessian_vector_product`](@ref) and
  [`KineticSamplers.has_hessian_vector_product`](@ref), or has the dense Hessian
  (LogDensityProblems capabilities of order 2);
- with Reactant, forward-mode differentiation by Enzyme of the gradient;
- on the host, central differences of the gradient.

With Reactant the Lanczos steps run on the device in one compiled program per `K` positions:
the positions and starting vectors move to the device
once, and only the tridiagonal matrices come back. Each product counts as two gradients, so the
cap from the records costs ``2 \times 12 \times 200 = 4800`` gradients by default, or
``4800/K`` per chain, and the one at the chains' positions ``2 \times 12`` per chain. They are
reported in the history and do not count toward `num_warmup`.

Besides the records store, which holds room for `mass.capacity` positions and as many
gradients from the first record to the end of the adaptation (``2 d \times`` `mass.capacity`
numbers, of the `store_eltype` of `mass`), the cap gathers its at most `curvature_positions`
positions and as many starting vectors into two ``d \times`` `curvature_positions` matrices on
the host, and holds the Lanczos basis of `K` positions, ``d \times`` `curvature_iterations`
``\times K`` numbers, where the products run.

The positions come from the warmup's records, which can under-sample the tails of the target, so
the cap can be somewhat larger than one computed from exact draws of the target: on a
banana-shaped target, up to about 1.4 times larger.

The records come from blocks run at the step size in force when they were stored, which before
a cap can be several times larger than the cap. At such step sizes the chains can stay in
flatter regions than the capped sampler reaches: on a VLBI imaging posterior with
``d \approx 1.5 \times 10^5``, the step size before the cap was 15 to 48, the records gave a
median ``\lambda_{\max}`` of about 1000 and a cap of 7.2, and sampling at 7.2 then reached a
median ``\lambda_{\max}`` of about 7000. A cap after every refit, from records stored under the
cap before it, follows the chains into such regions.

After a cap, every block runs at a step size at most the cap in force: the step-size rule
runs unchanged, but its step size is capped after every update, and the adapted step size is at
most the cap. The windows then run at the capped step size, so the trajectory length follows
from it. The cap binds when the energy rule's step size exceeds it, which happens where the
curvature of a few directions, such as the curved coordinates of a banana or stiff directions
that the inverse mass does not whiten, is far above that of the bulk. Otherwise it leaves the
step size unchanged.

The history returned by [`KineticSamplers.warmup`](@ref) holds the last cap as `curvature`: the
steps per chain when it was measured, the adapted step size before it, the cap, the quantile
``\lambda_q`` it used, the median, 0.9 and 0.99 quantiles and maximum of ``\lambda_{\max}``,
the number of positions, the gradients per chain it cost, and ``\lambda_{\max}`` at each
position, and as `caps` the steps per chain and step-size cap of every cap computed.
`curvature_cap = false` turns the cap off. MAMS and WALNUTS, whose Metropolis correction makes
their draws exact at any step size, do not use it and reject
`curvature_cap = true`.

## The trajectory length

During adaptation the trajectory length is `trajectory_steps` times the step size for MAMS. For
MCLMC it starts at ``\sqrt d``. The slowest directions of a target can have autocorrelation
times of many ``\sqrt d``, and at a trajectory length far below theirs the velocity refreshes
turn the motion along them into a random walk, so an adaptation at ``\sqrt d`` throughout
covers them slowly. With `refit_window` positive (0 by default), after each refit a refit window
of `refit_window` steps per chain therefore runs at the current step size and trajectory length, and the adaptation continues at the trajectory length it
gives, or with `refit_trajectory_step = s` a fraction ``s`` of the way to it on a log scale,
``L^{1-s} L_\mathrm{window}^s``, which damps the scatter of refit windows shorter than the
slowest autocorrelation times. The refit windows do not count toward `num_warmup`, and the history holds each as
`refit_windows`, with the steps per chain of its refit. Then `window_iterations` windows (one by
default) of `window` steps per chain each run at the adapted step size ``h``, the first at the
trajectory length the adaptation ended with and each later one at the length the one before
gave. After the first, each window's autocorrelation times come from the rows recorded over it
and all the windows before it, so the estimates of the slowest times, which a single window
underestimates and scatters most, rest on more steps. Every window, refit windows included, is a phase `:window` for `between_blocks`. A window
records at every step:

- with `window_coordinates = m`, `m` evenly spaced coordinates (by default 1000 for MAMS; MCLMC
  by default records every coordinate as batch means, `window_coordinates = :all`, see below);
- the coordinates of the position, scaled by the diagonal of the inverse mass, along its
  directions whose eigenvalue is not 1. These are the directions
  the fit found to be wide or narrow, and among many coordinates, evenly spaced ones can miss
  them;
- the log density.

The integrated autocorrelation time ``\tau`` of each recorded row is estimated from all chains
together, as in Stan (Vehtari et al. 2021), without rank normalization or splitting; the
history holds the times of each window. With ``\gamma_t`` the mean over chains of the
autocovariance at lag ``t`` of each chain about its own mean, ``W`` the mean of the chains'
variances and ``B/n`` the variance of the chain means over ``n`` steps, the autocorrelation at
lag ``t \ge 1`` is

```math
\rho_t = 1 - \frac{W - \gamma_t}{\widehat{\mathrm{var}}^+}, \qquad
\widehat{\mathrm{var}}^+ = \frac{n - 1}{n} W + \frac{B}{n},
```

and ``\tau = -1 + 2 \sum_k (\rho_{2k} + \rho_{2k+1})`` with ``\rho_0 = 1``, summed over
Geyer's initial positive and monotone sequence of pairs. A window spans only a few times
``\tau`` of the slowest directions, over which each chain's mean along them stays far from the
target's. Centering each chain on its own mean would remove that variation and give a ``\tau``
several times too small; the variance of the chain means keeps it. The coordinates and the
projections enter the trajectory length together, or with `trajectory_rows = :projections` the
projections alone; the log density's time is reported but not used. The many evenly spaced
coordinates of a large model are mostly fast ones, and their mean sets a trajectory length
suited to them; the projections include the slowest directions the fits found, and using them
alone gives the longer trajectory length those directions need. If the fits kept no direction,
so that no projection varies, the warmup warns and uses the coordinates and projections together.
For MCLMC the trajectory length is `trajectory_factor` ``h`` times the `trajectory_quantile`
quantile of ``\tau`` in steps, by default 1 and 1: the ``\tau`` of the slowest row, however few
the slow rows are among the recorded ones. Among many rows with similar times, the largest
estimates are raised by noise, which lengthens the trajectory length; ranking the rows by a
lower bound such as ``\tau - 2\sigma`` would instead drop the slowest rows, whose errors are the
largest. With `trajectory_quantile = :mean` it is `trajectory_factor` ``h`` times their
arithmetic mean, with factor 0.4 by default, as in BlackJAX. For MAMS it is `trajectory_factor` times the
window's trajectory length times the harmonic mean of ``\tau`` in transitions, with factor 0.3,
or 0.23 for [`LangevinRefresh`](@ref), as in Robnik, Cohn-Gordon and Seljak (2025). The
positions are recorded at every step because thinning puts a floor under the
estimated ``\tau``.

With `window_coordinates = :all`, a window keeps no full traces of the coordinates and
projections, and every scaled coordinate and every projection along the inverse mass's
directions whose eigenvalue is not 1 is a row. Each block records the sums of every row and
chain over its steps and the sums of their squares, about the rows' mean over the chains at the
start of the window (see [`RecordMoments`](@ref)). The warmup keeps the batch means of the rows
on the host at batch sizes of 1, 2, 4, … blocks (the blocking method of Flyvbjerg and Petersen
1989), so the memory grows with the logarithm of the window's blocks, not with its steps. At a
batch size of ``b`` steps with ``N`` batches over all chains,

```math
\tau_b = \frac{b S_b^2}{\widehat{\mathrm{var}}^+}, \qquad \hat\tau_b = 2 \tau_{2b} - \tau_b,
```

with ``S_b^2`` the variance of the batch means and ``\widehat{\mathrm{var}}^+`` that of all
steps, both about the mean over all chains, which keeps the spread between the chains as above.
``\tau_b`` approaches ``\tau`` as ``\tau - c/b`` once ``b`` exceeds it, and ``\hat\tau_b``
removes the ``c/b`` term. Each row takes the smallest ``b`` with
``b \ge 1.5 \max(\tau_b, \hat\tau_b)``, and its time is ``\tau_b`` if ``b \ge 25 \tau_b``
and ``\hat\tau_b`` otherwise, with standard errors ``\tau_b \sqrt{2/(N-1)}`` and
``\tau_{2b} \sqrt{5/(N_{2b}-1)}``. For a row with a fast and a slow component, ``\tau_b``
can fall below ``b/1.5`` while the slow component is still far from settled, but
``\hat\tau_b`` does not. The time is resolved if the batch size it is taken at has at least 16
batches. Otherwise the time is not resolved and is the largest ``\tau_b`` over the batch sizes
with at least two batches: ``\hat\tau_b`` from so few batches can fall far below the batch
means, even below zero, and a row with a negative time would drop out of a quantile. The history holds the standard errors and the
resolution of each window's times as `errors` and `resolved`. On AR(1) rows over 10 000 steps
of 4 chains in blocks of 50 steps, with ``\tau`` from 1 to 100, the batch-means times were
within 3% of ``\tau`` on average and scattered by 4–14%, against 2–11% for the full-trace
estimate. At ``\tau`` of a thirtieth and a tenth of the window they were 2% and 3% low on
average, scattered by 37% and 38%, and the rows at a tenth were not resolved.

A window underestimates the ``\tau`` of directions that it spans only a few times, and the
arithmetic mean is dominated by the largest ``\tau``, so for MCLMC the trajectory length grows
with the window length when the slowest directions are slower than the window. The warmup warns
when the ``\tau`` of the row that sets the trajectory length is above a tenth of the window's
steps per chain or is not resolved by the batch means. With `trajectory_quantile = :mean`, it
warns instead when the ``\tau`` above a tenth of the window's steps per chain make up more than
half of their sum; a single slow row among many sets a quantile while making up a small part
of the sum. On a 148 451-dimensional imaging posterior they made up 83–88% of the sum in every run, at
windows of 22 500 and 54 000 steps per chain, and the trajectory length followed the window. The
times of such a window are lower bounds, and so is the trajectory length they give. On a VLBI
imaging posterior with ``d = 335\,037``, the trajectory length from the coordinates and
projections together was ``4.6\sqrt d``, and from the projections alone ``25\sqrt d``; at the
longer one, the effective sample size per gradient of the slowest image hyperparameters was 3
to 25 times higher.

On an ill-conditioned Gaussian with ``d = 500`` and an inverse mass fit by the warmup, the
trajectory length of one window gave 99–100% (MCLMC, at the step size without the curvature
cap) and 85–104% (MAMS) of the smallest effective sample size per gradient of the best length on
a grid from ``0.1\sqrt d`` to ``12.8\sqrt d``. One window is the default.

For MAMS, whose acceptance depends on the trajectory length, a final phase of `final`
steps per chain (10% of `num_warmup` by default; none for MCLMC) then adapts the step size
again at that trajectory length. The windows and the final phase come after the `num_warmup`
steps.

## MAMS chains

[`MAMS`](@ref) with `shared_steps = true` (the default) gives all chains the same number of
integrator steps in each transition, drawn from the first chain's generator. Each chain on its
own is the same Markov chain as with its own numbers of steps, since the number is drawn
independently of the states from the same distribution, and the chains are independent given
the shared numbers. Chains stepped together in one batched program then finish each
transition together, where with separate numbers every pass of the batched loop runs until the
longest transition of any chain ends: with numbers uniform on ``(0, 2\bar n]``, about 62% of
the gradients of 4 chains and 50% of many chains do useful work.

With [`LangevinRefresh`](@ref), MAMS refreshes the velocity partially after every integrator
step instead of drawing the number of steps, and every transition has `round(L / h)` steps, so
the chains need no shared numbers.
