```@meta
CurrentModule = Walnuts
```

# Pooled adaptation

[`PooledAdaptation`](@ref) adapts one set of parameters (step size, inverse mass and, for
[`MCLMC`](@ref), trajectory length) for `K` chains that sample together as [`Chains`](@ref).
The adaptation runs on the host. Between its updates, all chains take a block of steps in one
compiled run, so the gradients of all chains are evaluated together.

## Running it

```julia
adapt = Walnuts.PooledAdaptation(150_000)    # gradients per chain
rngs = [Random.Xoshiro(k) for k in 1:K]
chains, params, history = Walnuts.warmup(rngs, adapt, Walnuts.MCLMC(), ℓ, Θ)
```

`Θ` holds one starting position per column. For a compiled run, pass the compiled block run
as `run`, a compiled chain constructor as `start`, and a function that moves arrays to the
device as `device`. The parameters keep the same array shapes at every refit, so one compiled
block run serves the whole warmup. `between_blocks(chains, (; phase, block, gradients))` is
called after every block and returns the chains to continue with. It is where moves specific to
a problem go.

## What happens after each block

1. The step size is updated from the block's steps of all chains (see below), and the block's
   energy statistics are recorded in the history (see [`energy_statistics`](@ref)).
2. Once the dynamics have advanced a time of at least `record_length` since the last record,
   the chains' final positions and gradients are stored as one record. This continues until
   the last refit.
3. When the gradients per chain pass a fraction in `refits` of the budget, the inverse mass is
   refit from the stored records. The step-size rule then restarts from the current step size,
   and the chains restart at their positions with fresh velocities. A refit whose records hold
   fewer than `mass.min_draws` draws is skipped with a warning that names it.

The default refits are at 5, 10, 15, 20, 30, 40, 50, 60 and 70% of the budget. After the last
refit the inverse mass is fixed and only the step size adapts.

## Blocks

A block is a number of MCLMC steps, MAMS transitions or WALNUTS draws, fixed when the block run
is compiled. By default it gives about 300 blocks per warmup (see [`block_length`](@ref)). The
step-size rules update once per block, and what they need is a number of blocks, not of steps:
a longer block only makes each update less noisy. Refits must be at least `min_refit_blocks`
blocks apart (10 by default), so that the step size settles between them;
[`Walnuts.init`](@ref) throws otherwise.

## The inverse mass

A fit uses the estimator of [`HistoryMassAdaptation`](@ref): a diagonal scale, then a low-rank
correction from the geometric mean of the draw covariance and the inverse gradient covariance,
with at most `max_rank = 100` directions, at most `max_wide = 80` of them wider than the
diagonal scale. With `mass.stiff`, the fit also shrinks the inverse mass along stiff directions
(see [`StiffDirections`](@ref)).

Records are spaced by the time the dynamics advance, not by blocks. With ``r`` the
`record_length`, by default ``\sqrt d`` (the MCLMC trajectory length during adaptation), and
``s`` the `trajectory_steps`, a record comes every ``r/h`` steps for MCLMC, every
``\lceil r/(s h) \rceil`` transitions for MAMS, and every draw for WALNUTS. Records are taken
at the end of a block, so with blocks shorter than the spacing a record comes every few blocks,
and with longer blocks one comes every block. A record holds all `K` chains, and the store
keeps or drops a record as a whole. When the store is full, it drops every other record, so every chain stays
equally represented at every stride. A fit uses at most `max_fit_draws ÷ K` evenly spaced
records from the newer half of the records. The fitted inverse mass has the same number of
columns at every refit, with unit eigenvalues in the unused ones.

## The step size

For MCLMC the default rule is [`EnergyNewton`](@ref). With ``\xi`` the mean of
``\min(\Delta E^2/d,\ 100\,\mathrm{target})`` over the block's steps that did not diverge, it
moves the log step size by

```math
\log h \leftarrow \log h - \mathrm{clamp}\!\left(\frac{\log \xi - \log \mathrm{target}}{6},
    -\log 2, \log 2\right).
```

The energy error variance of a second-order integrator grows as ``h^6`` where the integration
error is small, so this is the step that reaches the target, and it does so in a few blocks from
any start. A block with a divergence also shrinks the step size by 1.25 for the next block, but
does not cap it afterwards. The limit on each step's ``\Delta E^2/d`` keeps one large error
from setting the step size of a block. The adapted step size is the geometric mean of the step
sizes over the newer half of the blocks since the last refit, which removes the scatter of
single blocks. The default `target` is ``2.6 \times 10^{-4}``. Scaling a step size by ``s``
scales the energy error variance by about ``s^6``, so this is close to a target of
``10^{-3}`` with a safety factor of 0.8 on the step size, where the variance follows ``h^6``.

For MAMS and WALNUTS the statistic is the acceptance probability or acceptance statistic, which
follows no power law of ``h``, and the rule is [`DualAveraging`](@ref) with `gamma = 0.5`,
starting at the current step size, on the gradient `target` minus the block's mean (`target` is
0.9 for MAMS and 0.8 for WALNUTS). The adapted step size is its averaged iterate. Stan's
`gamma = 0.05`, which starts at ten times the step size, suits one update per draw; with one
update per block it moves the log step size so far per update that the step size oscillates.

## Monitoring the energy error

[`energy_statistics`](@ref) gives, for the trace of one or more blocks, the energy error
variance per dimension, the fraction of divergent steps and the mean energy error, pooled over
all chains. The warmup history holds them for every block. Between blocks of sampling,
[`check_energy`](@ref) throws when the variance exceeds 4 times the target or more than 1% of
the steps diverge, so a run whose step size has become too large where the chains are stops
instead of producing biased draws. An MCLMC [`Walnuts.warmup`](@ref) ends with this check at the
adaptation's target, on the window's blocks, which run at the adapted step size, or without a
window on the adaptation blocks after the last refit; `check = false` turns it off.

The energy error variance cannot see a few stiff directions (see
[Stiff modes in MCLMC](@ref)), so a run that passes the check can still be biased along them.
The mean energy error is not negative at stationarity and measures the divergence the velocity
refresh removes per step, but only with `max_step_halvings = 0`.

## The trajectory length

For MAMS the trajectory length is `trajectory_steps` times the step size. For MCLMC it is
``\sqrt d`` during adaptation. Then a window of `window` gradients per chain runs at the adapted
step size ``h`` with trajectory length ``\sqrt d``, recording `window_coordinates` evenly spaced
coordinates at every step. The trajectory length is `trajectory_factor` ``h \tau``, where
``\tau`` is the median over chains of the median over the recorded coordinates of the
integrated autocorrelation time in steps (see [`autocorrelation_times`](@ref)). The positions
are recorded at every step because thinning puts a floor under the estimated ``\tau``. At a
thinning of 50 steps, a ``\tau`` of a few thinned draws cannot be told apart from a shorter one.

## MAMS chains

[`MAMS`](@ref) with `shared_steps = true` (the default) gives all chains the same number of
integrator steps in each transition, drawn from the first chain's generator. Each chain on its
own is the same Markov chain as with its own numbers of steps, since the number is drawn
independently of the states from the same distribution, and the chains are independent given
the shared numbers. Chains stepped together in one batched program then finish each
transition together, where with separate numbers every pass of the batched loop runs until the
longest transition of any chain ends: with numbers uniform on ``(0, 2\bar n]``, about 62% of
the gradients of 4 chains and 50% of many chains do useful work.

With `refresh = :langevin`, MAMS refreshes the velocity partially after every integrator step
instead of drawing the number of steps, and every transition has `round(L / h)` steps, so the
chains need no shared numbers.
