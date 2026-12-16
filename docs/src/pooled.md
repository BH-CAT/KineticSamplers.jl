```@meta
CurrentModule = KineticSamplers
```

# Pooled adaptation

[`PooledAdaptation`](@ref) adapts one set of parameters for `K` chains: the step size, the
inverse mass and, for [`MCLMC`](@ref) and [`MAMS`](@ref), the trajectory length. The
adaptation runs on the host between blocks. In a block, all chains take the same number of
steps in one compiled run, so their gradients are evaluated together.

## Running it

The chains are the state from [`KineticSamplers.init`](@ref) for a
[`KineticKernel`](@ref), whose parameters are where the warmup starts.
[`KineticSamplers.init_adaptation`](@ref) builds the adapter, which holds the adaptation's data
between blocks and the kernel of the next block, but no chains. Each
[`KineticSamplers.step_warmup!`](@ref) runs one block of the schedule on all chains and returns
the kernel with the parameters reached so far;
[`KineticSamplers.warmup!`](@ref) loops it until [`KineticSamplers.warmup_done`](@ref). Then
sample from the same state with [`KineticSamplers.step!`](@ref):

```julia
d = size(Θ, 1)
alg = KineticSamplers.MCLMC()
kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(sqrt(d) / 4, sqrt(d), ones(d)))
rngs = [Random.Xoshiro(k) for k in 1:K]
state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, KineticSamplers.PooledAdaptation(75_000), state)
kernel = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
history = KineticSamplers.warmup_history(adapter)

draws = Matrix{Float64}[]
for _ in 1:1000
    KineticSamplers.step!(rngs, state, ℓ, kernel)
    push!(draws, copy(KineticSamplers.getparams(state)))    # d × K
end
```

`Θ` is `d × K`, one starting position per column, and `ℓ` is a LogDensityProblems log density
with gradients.

`num_warmup` and the other lengths of the schedule count steps, not gradients: calls of
[`KineticSamplers.step!`](@ref), or whole transitions for MAMS. The history records both
the steps and the gradients per chain after each block.

To run the chains with Reactant, pass a [`KineticSamplers.Target`](@ref) with the
`AutoReactant` backend of ADTypes:

```julia
using ADTypes: AutoReactant
using Reactant: Reactant, ReactantRNG, @trace

target = KineticSamplers.Target(ℓ; backend = AutoReactant())
rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
state = KineticSamplers.init(rngs, target, kernel, Θ)
adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adapt, state)
kernel = KineticSamplers.warmup!(rngs, adapter, state, target)
```

The warmup runs compiled programs cached in the target, so call it outside
`Reactant.@compile`. [`KineticSamplers.init_adaptation`](@ref) compiles them all before the
first block, so no block waits on a compile: a block run for the adaptation and final blocks,
which record no positions, one for the window blocks, which record only the window's rows, and
programs for restarting stuck chains, for the Hessian-vector products of the stiff directions
and for the curvature cap. The program of [`KineticSamplers.setparams!!`](@ref) compiles on its
first call. A program is reused for calls with the same algorithm, block length, number of
chains, and array types and shapes. The parameters keep their shapes at every refit, so each
block run compiles once. The chains and parameters stay on the device, and each block writes
into the memory of `state`, so device memory does not grow with the number of blocks.

Sampling after the warmup runs [`KineticSamplers.step!`](@ref) inside a function compiled with
`Reactant.@compile`, with the log density itself, in the same program as other work such as a
move of the chains. Pass it the kernel the warmup returned, whose parameters are on the device, and
compile it after the warmup: the inverse mass of that kernel can have another type than the
starting kernel's, such as a [`LowRankInverseMass`](@ref) in place of a vector.

```julia
function iteration!(rngs, state, Θ′, kernel)
    @trace for _ in 1:100
        KineticSamplers.step!(rngs, state, ℓ, kernel)
    end
    KineticSamplers.setparams!!(ℓ, state, Θ′)
    return nothing
end
program = Reactant.@compile iteration!(rngs, state, Θ′, kernel)
program(rngs, state, Θ′, kernel)
```

The steps and the move write into the memory of `state`, which the program does not return, so
each call reuses its buffers.

To record the steps of such a program, make the recorders' buffers with
[`KineticSamplers.init_buffers`](@ref) before compiling, pass them to the program, and call
[`KineticSamplers.record!`](@ref) after each step:

```julia
record = (; positions = KineticSamplers.RecordPositions(), stats = KineticSamplers.RecordStats())
buffers = KineticSamplers.init_buffers(record, state, kernel.alg, 10 * 100)
function iteration!(rngs, state, Θ′, kernel, buffers, offset)
    @trace track_numbers = false for i in 1:100
        info = KineticSamplers.step!(rngs, state, ℓ, kernel)
        KineticSamplers.record!(record, buffers, offset + i, state, info)
    end
    KineticSamplers.setparams!!(ℓ, state, Θ′)
    return nothing
end
program = Reactant.@compile iteration!(rngs, state, Θ′, kernel, buffers, Reactant.ConcreteRNumber(0))
for j in 1:10
    program(rngs, state, Θ′, kernel, buffers, Reactant.ConcreteRNumber(100 * (j - 1)))
end
```

The buffers stay on the device and hold all the steps, whatever the recorders' storage. With
`track_numbers = false` the recorders' number settings, such as `thin`, are constants of the
program, and the offset, a traced number, lets one program record every call's steps.

`rngs` holds one generator per chain: a `ReactantRNG` with its seed on the device, which
advances in place, or a host generator such as `Random.Xoshiro`, from which each block draws
two numbers to seed a `ReactantRNG` (see [`KineticSamplers.backend_rngs`](@ref)). Equal host
generators give equal warmups.

## Between blocks

Code in the caller's loop runs between blocks. [`KineticSamplers.getstats`](@ref)`(adapter)`
reports the phase of the last block (`:adaptation`, `:window` or `:final`), the blocks taken,
the steps per chain in that phase, the step size and trajectory length of the next block, and
the last block's mean energy error variance or acceptance.

To apply a move that leaves the target invariant, such as steps of another sampler, read the
positions with [`KineticSamplers.getparams`](@ref) and write the new ones with
[`KineticSamplers.setparams!!`](@ref), which keeps the velocities:

```julia
while !KineticSamplers.warmup_done(adapter)
    KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
    Θ′ = my_move(copy(KineticSamplers.getparams(state)))    # d × K
    KineticSamplers.setparams!!(ℓ, state, Θ′)
end
```

The next block starts from the moved positions, and so do the rows of a window it starts. The
adapter holds no positions, so it needs no update after a move.

## Recording the warmup

Recorders passed to `init_adaptation` as `record` (see [`KineticSamplers.run!`](@ref)) record
every step of the warmup blocks, per phase, and [`KineticSamplers.recorded`](@ref) reads them.
A buffer holds one block: recorders with `Host()` storage are copied to the host after each
block, and `Device()` ones accumulate over the phase, so they must not record per step:

```julia
record = (;
    positions = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()),
    moments = KineticSamplers.RecordMoments(),
)
adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adapt, state; record)
KineticSamplers.warmup!(rngs, adapter, state, target)
KineticSamplers.recorded(adapter).adaptation.positions    # d × steps × K
```

The recorders change no draw of the warmup, and checkpoints carry what they recorded.

## Checkpoints

A checkpoint is the state and the adapter from [`KineticSamplers.to_host`](@ref), serialized
together with the generators from [`KineticSamplers.saved_generator`](@ref).
[`KineticSamplers.to_backend`](@ref) moves the saved state and adapter back to a target's
backend, in fresh memory, so one checkpoint can be resumed more than once. A warmup resumed
from a checkpoint gives the same chains, kernel parameters and history as one that was not
interrupted:

```julia
using Serialization: serialize, deserialize
while !KineticSamplers.warmup_done(adapter)
    KineticSamplers.step_warmup!(rngs, adapter, state, target)
    KineticSamplers.getstats(adapter).block % 50 == 0 || continue
    saved = (
        KineticSamplers.to_host(state), KineticSamplers.to_host(adapter),
        map(KineticSamplers.saved_generator, rngs),
    )
    # Write, then rename, so that "warmup.jls" is never partly written.
    serialize("warmup.jls.tmp", saved)
    mv("warmup.jls.tmp", "warmup.jls"; force = true)
end
# In a new process, with generators of the same types:
host_state, host_adapter, generators = deserialize("warmup.jls")
foreach(KineticSamplers.restore_generator!, rngs, generators)
state = KineticSamplers.to_backend(target, host_state)
adapter = KineticSamplers.to_backend(target, host_adapter)
```

From the first record to the end of the adaptation, the adapter also holds the records for the
fits of a `HistoryMassAdaptation` `mass`: about `2 d` `mass.capacity` numbers of its
`store_eltype`. With another `mass` rule it holds positions only, for the curvature cap, and
nothing without the cap.

## Retuning after a run

The fits of the warmup are functions that a run's own recorders can feed. This fits the inverse
mass and the trajectory length of an MCLMC or MAMS kernel again from a run of `n` steps in blocks
of `block`, whose draws remain valid draws of the kernel that made them:

```julia
using KineticSamplers: AutocorrelationTrajectory, FixedTrajectory, HistoryMassAdaptation, Host,
    IsokineticParams, KineticKernel, PooledAdaptation, RecordGradients, RecordPositions,
    fit_inverse_mass, fit_trajectory_length, fitted_mass, getparams, init_adaptation,
    init_inverse_mass, recorders, run!, to_host, warmup!

(; alg) = kernel
params = to_host(kernel.params)
Θ = Array(getparams(state))
mass = HistoryMassAdaptation(; max_rank = 100, max_wide = 80)
trajectory = AutocorrelationTrajectory()
window = recorders(trajectory, alg, params, Θ)
record = (;
    draws = RecordPositions(; thin = block, storage = Host()),
    grads = RecordGradients(; thin = block, storage = Host()),
    window...,
)
out = run!(rngs, target, kernel, state, n; record, block)

start = init_inverse_mass(mass, params.inverse_mass, Θ[:, 1])
fit = fit_inverse_mass(mass, target, (; out.draws, out.grads, steps = n), start)
(; trajectory_length) = fit_trajectory_length(
    trajectory, alg, (; window_steps = n, spacing = 1, recorders = out[keys(window)]), params
)
```

`target` is a [`KineticSamplers.Target`](@ref) or a log density. The rules' settings must be
those of the warmup where they set array sizes, such as `max_rank`, and `fit` is `nothing` if the
run holds fewer than `mass.min_draws` draws. The step size suits the old inverse mass, so adapt
it again at the new one, by a short warmup without refits or windows:

```julia
kernel = KineticKernel(
    alg, IsokineticParams(params; inverse_mass = fitted_mass(fit), trajectory_length)
)
adapt = PooledAdaptation(
    5000; mass, refits = (), trajectory = FixedTrajectory(), trajectory_steps = nothing
)
kernel = warmup!(rngs, init_adaptation(rngs, target, kernel, adapt, state), state, target)
```

For MCLMC this warmup also caps the step size by the curvature (see
[The curvature cap](@ref)). A [`StepSizeTuner`](@ref) in a loop over `run!` adapts the step size
without the cap (see [Writing a warmup](@ref)).

## The burn-in

The warmup starts with a burn-in, which stores no records. During it the step-size rule can aim
at a looser target: `burn_in_factor` times `target_energy_var` for MCLMC, and `burn_in_accept`
(if given and lower than `target_accept`) for MAMS and WALNUTS. By default the burn-in uses
the same target. Chains started far from the typical set have energy errors orders of magnitude
above any of these targets, so there the step size is set by the rule's largest change per
block and by divergences; on Gaussian and banana-shaped targets with chains started 10 standard
deviations out, targets up to ``10^8`` times looser did not shorten the burn-in.

The burn-in ends when the mean log density stops rising (the mean over the last 5 blocks is at
most 2 standard errors above the mean over the 5 before it), and at the latest halfway to the
first refit, so that the first fit, which uses the newer half of the records, has its records.
A block in which every chain is stuck neither ends the burn-in nor counts toward these means.
The step-size rule then restarts from the current step size.

## What happens after each block

1. Stuck chains are found. A chain is stuck once its position has not changed between the
   start and end of consecutive blocks totaling at least 10 steps. For MCLMC, whose default
   blocks have at least 10 steps, that is one block in which every step diverged; for MAMS,
   every transition was rejected; for WALNUTS, every draw returned its start.
2. The step size is updated from the steps of the chains that are not stuck (see below), or of
   all chains if every chain is stuck, so that a stuck chain's divergences or rejections do not
   keep shrinking the step size of the chains that move. The block's energy statistics over all
   chains and its mean log density go into the history (see [`energy_statistics`](@ref)).
3. Unless every chain is stuck, each stuck chain restarts at the position, log density and
   gradient of a chain that is not stuck, taking those chains in turn in chain order. All
   chains then restart at their positions with fresh velocities, as after a refit. The
   `restarted` column of the history counts the restarted chains of each block. Restarts are
   expected far from the typical set, where a chain can diverge on every step. A restart after
   the burn-in points to a problem with the target or the step size, and the warmup ends with a
   warning giving their number and blocks.
4. After the burn-in, once the dynamics have advanced a time of at least `record_length` since
   the last record, the chains' final positions and gradients are stored as one record. A block
   after which stuck chains restart stores no record, so that no position is recorded twice.
   Until the first fit, a record is also stored once `record_steps` steps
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

A block is a fixed number of steps, set when the block run is compiled; by default the warmup
has about 300 blocks. The step-size rules update once per block, so they need enough blocks; a
longer block only makes each update less noisy. Refits must be at least `min_refit_blocks`
blocks apart, and the last one as far from the end of the adaptation (10 by default), so that
the step size settles after each;
[`KineticSamplers.init`](@ref) throws otherwise.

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

Records are spaced by the time the dynamics advance. With ``r`` the `record_length`, by default
``\sqrt d`` (the MCLMC trajectory length during adaptation), and ``s`` the `trajectory_steps`,
a record comes every ``r/h`` steps for MCLMC, every ``\lceil r/(s h) \rceil`` transitions for
MAMS (every ``\lceil r/L \rceil`` with `trajectory_steps = nothing`, at the kernel's trajectory
length ``L``), and every draw for WALNUTS. Records are taken at the end of a block, so with blocks
shorter than the spacing a record comes every few blocks, and with longer blocks every block.
Before the first fit the step size can be far below its final value, and records spaced by time
would come too rarely for the first fit. Until the first fit, a record therefore also comes
once `record_steps` steps per chain have run since the last one: by default the steps from the
latest end of the burn-in to the first refit, divided by twice the records `mass.min_draws`
needs. `record_steps = 0` turns this off. A record holds all `K` chains, and the store keeps or
drops a record as a whole. When the store is full, it drops every other record, so every chain
stays equally represented. A fit uses at most `max_fit_draws ÷ K`
evenly spaced records from the newer half of the records. The fitted inverse mass has the same
number of columns at every refit, with unit eigenvalues in the unused ones.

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
error is small, so this step reaches the target, in a few blocks from any start. Divergent
steps are counted so that ``\xi`` does not come only from the steps that did not diverge: a
fraction ``f`` of divergent steps makes ``\xi \ge 100 f\,\mathrm{target}``, so the step size
shrinks more the more steps diverge, by about 1.9 at half of them. A halved step is counted at
``\texttt{max\_error}^2`` rather than at its error after halving, which would let the rule raise
the step size while halving redoes more and more steps at 2 to 8 times their gradients. A block
with a divergence also shrinks the step size by at least 1.25 for the next block, and a block
in which every step diverged, so that no chain moved, shrinks it by 4. The limit on each step's
``\Delta E^2/d`` keeps one large error from setting the step size of a block. The adapted step
size is the geometric mean of the step sizes over the newer half of the blocks since the last
refit, which removes the scatter of single blocks. The default `target_energy_var` is
``2.6 \times 10^{-4}``. Scaling a step size by ``s`` scales the energy error variance by about
``s^6``, so this is close to a target of ``10^{-3}`` with a safety factor of 0.8 on the step
size, where the variance follows ``h^6``.

For MAMS and WALNUTS the statistic is the acceptance probability or acceptance statistic (0 for
a WALNUTS draw whose orbit ended at a failed macro step), which follows no power law of ``h``.
The rule is [`DualAveraging`](@ref) with `gamma = 0.5`, starting at the current step size, on
the gradient `target_accept` minus the block's mean (`target_accept` is 0.9 for MAMS and 0.8
for WALNUTS by default), and the adapted step size is its averaged iterate. Stan's
`gamma = 0.05` suits one update per draw; with one update per block it makes the step size
oscillate.

## Monitoring the energy error

[`energy_statistics`](@ref) gives, pooled over all chains, the energy error variance per
dimension over the steps taken at the full step size, the fractions of divergent and of halved
steps, and the mean energy error. The warmup history holds them for every block. Between
sampling steps, [`check_energy`](@ref)`(state)` throws when the variance of the last block
exceeds 4 times the target or more than 1% of its steps diverge or are halved, so that a run
whose step size is too large where the chains are stops instead of producing biased draws. The
`step_warmup!` that ends an MCLMC warmup runs this check (see [`KineticSamplers.warmup_check`](@ref)) on the blocks of its last phase, which
run at the adapted step size: the final phase if there is one, else the last window, else the
adaptation blocks after the last refit. `init_adaptation(…; check = false)` turns it off.

The energy error variance cannot see a few stiff directions (see
[Stiff modes in MCLMC](@ref)), so a run that passes the check can still be biased along them.
The variance per dimension averages over all ``d`` coordinates, so passing the check does not
rule out a bias concentrated in a few directions: on a banana-shaped target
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
are no refits. Capping from the first fit keeps the adaptation stable: a few stiff directions
among many barely raise the energy error per dimension until their integration goes unstable,
so the energy rule alone raises the step size until many steps diverge.

``\lambda_{\max}`` at each position comes from `curvature_iterations` (12 by default) Lanczos
steps with full reorthogonalization, on Hessian-vector products at `K` positions at a time. The
products are, in order of preference:

- the log density's own, if it defines
  [`KineticSamplers.logdensity_and_hessian_vector_product`](@ref) and
  [`KineticSamplers.has_hessian_vector_product`](@ref), or has the dense Hessian
  (LogDensityProblems capabilities of order 2);
- with Reactant, forward-mode differentiation by Enzyme of the gradient;
- on the host, central differences of the gradient.

With Reactant the Lanczos steps run on the device in one compiled program per `K` positions;
only the tridiagonal matrices come back to the host. Each product counts as two gradients, so the
cap from the records costs ``2 \times 12 \times 200 = 4800`` gradients by default, or
``4800/K`` per chain, and the one at the chains' positions ``2 \times 12`` per chain. They are
reported in the history and do not count toward `num_warmup`.

Besides the records store, which holds room for `mass.capacity` positions and as many
gradients from the first record to the end of the adaptation (``2 d \times`` `mass.capacity`
numbers, of the `store_eltype` of `mass`), the cap gathers its at most `curvature_positions`
positions into a ``d \times`` `curvature_positions` matrix on the host, and holds the Lanczos basis of `K` positions, ``d \times`` `curvature_iterations`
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

After a cap, the step size of every block, and the adapted step size, are at most the cap:
the step-size rule runs unchanged, but its step size is capped after every update. The windows
run at the capped step size, so the trajectory length follows from it. The cap binds where a
few directions, such as the curved coordinates of a banana or stiff directions that the inverse
mass does not whiten, are far more curved than the bulk.

The history from [`KineticSamplers.warmup_history`](@ref) holds the last cap as `curvature`: the
steps per chain when it was measured, the adapted step size before it, the cap, the quantile
``\lambda_q`` it used, the median, 0.9 and 0.99 quantiles and maximum of ``\lambda_{\max}``,
the number of positions, the gradients per chain it cost, and ``\lambda_{\max}`` at each
position, and as `caps` the steps per chain and step-size cap of every cap computed.
`curvature_cap = false` turns the cap off. MAMS and WALNUTS, whose Metropolis correction makes
their draws exact at any step size, reject `curvature_cap = true`.

## The trajectory length

During adaptation the trajectory length is `trajectory_steps` times the step size for MAMS, or
with `trajectory_steps = nothing` the kernel's. For MCLMC it starts at the kernel's, ``\sqrt d``
by default.

The rule `trajectory` sets the trajectory length the warmup ends with.
[`FixedTrajectory`](@ref)`()` runs no window and keeps the trajectory length the adaptation
ran with; with `trajectory_steps = nothing` that is the kernel's, so a warmup with
`refits = ()` and `trajectory = FixedTrajectory()` retunes only the step size of a kernel.
[`AutocorrelationTrajectory`](@ref), the default for MAMS and MCLMC, sets it from the
autocorrelation times of windows, as described below, and any rule with a method of
[`KineticSamplers.fit_trajectory_length`](@ref) sets it from what its own recorders record over
the windows (see [Trajectory rules](@ref)). The windows below run for any rule but
`FixedTrajectory`; the rest of this section describes `AutocorrelationTrajectory`.
 The slowest directions of a target can have autocorrelation
times of many ``\sqrt d``, and at a trajectory length far below theirs the velocity refreshes
turn the motion along them into a random walk, so an adaptation at ``\sqrt d`` throughout
covers them slowly. With `refit_window` positive (0 by default), a refit window of
`refit_window` steps per chain runs after each refit at the current step size and trajectory
length, and the adaptation continues at the trajectory length it gives, or with
`refit_trajectory_step = s` a fraction ``s`` of the way to it on a log scale,
``L^{1-s} L_\mathrm{window}^s``, which damps the scatter of refit windows shorter than the
slowest autocorrelation times. The refit windows do not count toward `num_warmup`; the history
holds each in `refit_windows`, with the steps per chain of its refit.

After the adaptation, `window_iterations` windows (one
by default) of `window` steps per chain each run at the adapted step size ``h``, the first at the
trajectory length the adaptation ended with and each later one at the length the one before
gave. After the first, each window's autocorrelation times come from the rows recorded over it
and all the windows before it, so the estimates of the slowest times, which a single window
underestimates and scatters most, rest on more steps. Every window, refit windows included, is
the phase `:window` in [`KineticSamplers.getstats`](@ref). A window records at every step:

- with `coordinates = m`, `m` evenly spaced coordinates (by default 1000 for MAMS; MCLMC
  by default records every coordinate as batch means, `coordinates = :all`, see below);
- the coordinates of the position, scaled by the diagonal of the inverse mass, along its
  directions whose eigenvalue is not 1: the directions the fit found to be wide or narrow, which
  evenly spaced coordinates can miss;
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
``\tau`` of the slowest directions, so each chain's mean along them stays far from the
target's; the variance of the chain means keeps that variation, which centering each chain on
its own mean would remove, giving a ``\tau`` several times too small. The coordinates and the
projections enter the trajectory length together, or with `rows = :projections` the
projections alone; the log density's time is reported but not used. The many evenly spaced
coordinates of a large model are mostly fast ones, and their mean sets a trajectory length
suited to them; the projections include the slowest directions the fits found, and using them
alone gives the longer trajectory length those directions need. If the fits kept no direction,
so that no projection varies, the warmup warns and uses the coordinates and projections together.
For MCLMC the trajectory length is `factor` ``h`` times the `quantile`
quantile of ``\tau`` in steps, by default 1 and 1: the ``\tau`` of the slowest row. Among many
rows with similar times, noise raises the largest estimates and so lengthens the trajectory; a
lower bound such as ``\tau - 2\sigma`` is not used because it would drop the slowest rows,
whose errors are the largest.
With `quantile = :mean` it is `factor` ``h`` times their
arithmetic mean, with factor 0.4 by default, as in BlackJAX.
For MAMS it is `factor` times the
window's trajectory length times the harmonic mean of ``\tau`` in transitions, with factor 0.3,
or 0.23 for [`LangevinRefresh`](@ref), as in Robnik, Cohn-Gordon and Seljak (2025). Positions
are recorded at every step because thinning puts a floor under the estimated ``\tau``.

With `coordinates = :all`, a window keeps no full traces of the coordinates and
projections, and every scaled coordinate and every projection along the inverse mass's
directions whose eigenvalue is not 1 is a row. Each block records the sums of every row and
chain over its steps and the sums of their squares, about the rows' mean over the chains at the
start of the window. The warmup keeps the batch means of the rows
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
with at least two batches, since ``\hat\tau_b`` from so few batches can fall far below the
batch means, even below zero. The history holds the standard errors and the resolution of each
window's times as `errors` and `resolved`. On AR(1) rows over 10 000 steps
of 4 chains in blocks of 50 steps, with ``\tau`` from 1 to 100, the batch-means times were
within 3% of ``\tau`` on average and scattered by 4–14%, against 2–11% for the full-trace
estimate. At ``\tau`` of a thirtieth and a tenth of the window they were 2% and 3% low on
average, scattered by 37% and 38%, and the rows at a tenth were not resolved.

A window underestimates the ``\tau`` of directions that it spans only a few times, and the
arithmetic mean is dominated by the largest ``\tau``, so for MCLMC the trajectory length grows
with the window length when the slowest directions are slower than the window. The warmup warns
when the ``\tau`` of the row that sets the trajectory length is above a tenth of the window's
steps per chain or is not resolved by the batch means. With `quantile = :mean`, it
warns instead when the ``\tau`` above a tenth of the window's steps per chain make up more than
half of their sum. On a 148 451-dimensional imaging posterior they made up 83–88% of the sum
in every run, at windows of 22 500 and 54 000 steps per chain, and the trajectory length
followed the window. The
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
independently of the states, and the chains are independent given the shared numbers. Chains
in one batched program then finish each transition together; with separate numbers, every pass
of the batched loop runs until the longest transition of any chain ends:
with numbers uniform on ``(0, 2\bar n]``, about 62% of
the gradients of 4 chains and 50% of many chains do useful work.

With [`LangevinRefresh`](@ref), MAMS refreshes the velocity partially after every integrator
step instead of drawing the number of steps, and every transition has `round(L / h)` steps, so
the chains need no shared numbers.
