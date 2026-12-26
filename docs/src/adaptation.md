```@meta
CurrentModule = KineticSamplers
```

# The warmup

[`Adaptation`](@ref) tunes the params of a [`KineticKernel`](@ref) for `K` chains: one step
size, inverse mass and, for [`MCLMC`](@ref) and [`MAMS`](@ref), trajectory length, shared by all
chains. It runs a schedule of segments (see [`Segment`](@ref)), each of which adapts some of the
params fields. The warmup runs in blocks: in a block, all chains take the same number of steps
in one compiled run, so their gradients are evaluated together, and the tuners update on the
host between blocks.

## Running it

The chains are the state from [`KineticSamplers.init`](@ref) for a
[`KineticKernel`](@ref), whose params are where the warmup starts.
[`KineticSamplers.init_adaptation`](@ref) builds the adapter, which holds the tuners, the
schedule and the kernel of the next block, but no chains. Each
[`KineticSamplers.step_warmup!`](@ref) runs one block on all chains and returns the kernel with
the params reached so far; [`KineticSamplers.warmup!`](@ref) loops it until
[`KineticSamplers.warmup_done`](@ref). Then sample from the same state with
[`KineticSamplers.step!`](@ref):

```julia
d = size(Θ, 1)
alg = KineticSamplers.MCLMC()
inverse_mass = KineticSamplers.LowRankInverseMass(ones(d); rank = min(d, 100))
kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(sqrt(d) / 4, sqrt(d), inverse_mass))
rngs = [Random.Xoshiro(k) for k in 1:K]
state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, KineticSamplers.Adaptation(75_000), state)
kernel = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
history = KineticSamplers.warmup_history(adapter)

draws = Matrix{Float64}[]
for _ in 1:1000
    KineticSamplers.step!(rngs, state, ℓ, kernel)
    push!(draws, copy(KineticSamplers.getparams(state)))    # d × K
end
```

`Θ` is `d × K`, one starting position per column, and `ℓ` is a LogDensityProblems log density
with gradients. The default warmups fit a [`LowRankInverseMass`](@ref), so the kernel starts
from one, whose rank the fits keep.

The lengths of the schedule count steps per chain, not gradients: calls of
[`KineticSamplers.step!`](@ref), or whole transitions for MAMS.

To run the chains with Reactant, pass a [`KineticSamplers.Target`](@ref) with the
`AutoReactant` backend of ADTypes:

```julia
using ADTypes: AutoReactant
using Reactant: Reactant, ReactantRNG, @trace

target = KineticSamplers.Target(ℓ; backend = AutoReactant())
rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
state = KineticSamplers.init(rngs, target, kernel, Θ)
adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
kernel = KineticSamplers.warmup!(rngs, adapter, state, target)
```

The warmup runs compiled programs cached in the target, so call it outside
`Reactant.@compile`. [`KineticSamplers.init_adaptation`](@ref) compiles them before the first
block, so no block waits on a compile: the block program of each segment (segments that record
the same things share one), the restart of stuck chains and, when the rules need them, the
Lanczos steps of the curvature cap and the Hessian-vector products of the stiff directions. The
program of [`KineticSamplers.setparams!!`](@ref) compiles on its first call. A program is reused
for calls with the same algorithm, block length, number of chains, and array types and shapes.
Every update keeps the type and shape of each params field (`init_adaptation(…; check = true)`
checks this), so each block program compiles once. The chains and params stay on the device,
and each block writes into the memory of `state`, so device memory does not grow with the
number of blocks.

Sampling after the warmup runs [`KineticSamplers.step!`](@ref) inside a function compiled with
`Reactant.@compile`, with the log density itself, in the same program as other work such as a
move of the chains. Pass it the kernel the warmup returned, whose params are on the device, and
compile it after the warmup: the inverse mass of that kernel can have another type than the
starting kernel's.

```julia
function iteration!(rngs, state, Θ′, kernel, ℓ)
    @trace track_numbers = false for _ in 1:100
        KineticSamplers.step!(rngs, state, ℓ, kernel)
    end
    KineticSamplers.setparams!!(ℓ, state, Θ′)
    return nothing
end
program = Reactant.@compile iteration!(rngs, state, Θ′, kernel, ℓ)
program(rngs, state, Θ′, kernel, ℓ)
```

The steps and the move write into the memory of `state`, which the program does not return, so
each call reuses its buffers.

Write such loops with `track_numbers = false`, as the package writes its own, and pass the log
density as an argument of the compiled function rather than reading it from a global. A loop
with `track_numbers = false` carries only traced values from one iteration to the next: a
number that changes inside the loop, such as a counter, must already be traced when the loop
starts, for example a `Reactant.ConcreteRNumber` argument. A plain Julia number is changed only
once, when the loop is traced, and no error is raised.

To record the steps of such a program, make the recorders' buffers with
[`KineticSamplers.init_buffers`](@ref) before compiling, pass them to the program, and call
[`KineticSamplers.record!`](@ref) after each step:

```julia
record = (; positions = KineticSamplers.RecordPositions(), stats = KineticSamplers.RecordStats())
buffers = KineticSamplers.init_buffers(record, state, kernel.alg, 10 * 100)
function iteration!(rngs, state, Θ′, kernel, ℓ, buffers, offset)
    @trace track_numbers = false for i in 1:100
        info = KineticSamplers.step!(rngs, state, ℓ, kernel)
        KineticSamplers.record!(record, buffers, offset + i, state, info)
    end
    KineticSamplers.setparams!!(ℓ, state, Θ′)
    return nothing
end
program = Reactant.@compile iteration!(rngs, state, Θ′, kernel, ℓ, buffers, Reactant.ConcreteRNumber(0))
for j in 1:10
    program(rngs, state, Θ′, kernel, ℓ, buffers, Reactant.ConcreteRNumber(100 * (j - 1)))
end
```

The buffers stay on the device and hold all the steps, whatever the recorders' storage. With
`track_numbers = false` the recorders' number settings, such as `thin`, are constants of the
program, and the offset, a traced number, lets one program record every call's steps.

`rngs` holds one generator per chain: a `ReactantRNG` with its seed on the device, which
advances in place, or a host generator such as `Random.Xoshiro`, from which each block draws
two numbers to seed a `ReactantRNG` (see [`KineticSamplers.backend_rngs`](@ref)). Equal host
generators give equal warmups.

## The schedule

A [`Segment`](@ref) runs a number of steps per chain and adapts the params fields it names. A
field whose tuner updates online, such as the step size, updates after every block; the others
record over the segment and fit at its end, and with `every` also at every `every` steps
within it. A fit changes the kernel, so it restarts the tuners that depend on the fitted field
(the step size after a fit of the inverse mass) and refreshes the chains (see
[`KineticSamplers.refresh_chains!`](@ref)). Each segment's recordings start empty.

`Adaptation(num_warmup)` runs the default schedule of the algorithm (see
[`KineticSamplers.default_adaptation`](@ref)), with `N = num_warmup`:

| Algorithm | Segments | Rules |
|:--------- |:-------- |:----- |
| [`WALNUTS`](@ref) | the refit stage | `StepSize()`, `LowRankMassAdaptation()` |
| [`MCLMC`](@ref) | the refit stage, a trajectory window of `0.15N` steps | `StepSize(; limit = CurvatureCap())`, `LowRankMassAdaptation()`, `AutocorrelationTrajectory()` |
| [`MAMS`](@ref) | the refit stage at 10 steps per trajectory, a trajectory window of `0.15N` steps, `0.1N` steps that adapt the step size | `StepSize()`, `LowRankMassAdaptation()`, `AutocorrelationTrajectory()` |

The refit stage, [`refit_stage`](@ref)`(N)`, adapts the step size over its `N` steps and fits
the inverse mass at 5, 10, 15, 20, 30, 40, 50, 60 and 70% of them. It is five segments: one to
2.5% that adapts only the step size, one to 5% with the first fit, one to 20% with fits every
5%, one to 70% with fits every 10%, and one to 100% that adapts only the step size at the last
fit's inverse mass. Within a segment the fits share one recording, which grows from fit to fit;
the [`LowRankMassAdaptation`](@ref) fit uses its newer half. The windows of
[`trajectory_windows`](@ref) and the last MAMS segment run after the `N` steps of the refit
stage.

Keywords of `Adaptation` replace rules by field, in the default schedule too, and `field =
nothing` removes a field from it:

```julia
KineticSamplers.Adaptation(10_000; inverse_mass = KineticSamplers.VarianceMass())    # diagonal fits
KineticSamplers.Adaptation(10_000; step_size = KineticSamplers.StepSize())           # MCLMC without the cap
KineticSamplers.Adaptation(10_000; inverse_mass = nothing)                           # keep the inverse mass
```

An `Adaptation` of a schedule runs it with the algorithm's default rules, replaced in the same
way. A segment can also run its own rule for a field in place of the adaptation's, for that
segment only, and hands the field back to the adaptation's tuner at its end:

```julia
using KineticSamplers: Adaptation, AutocorrelationTrajectory, CurvatureCap, Segment, StepSize,
    refit_stage, trajectory_windows

schedule = [
    refit_stage(20_000; block = 50);
    trajectory_windows(3000; iterations = 3);
    Segment(1000, :step_size; step_size = StepSize(; limit = CurvatureCap(), target = 1.0e-4))
]
Adaptation(schedule; trajectory_length = AutocorrelationTrajectory(; step = 0.5))
```

[Writing a warmup](@ref) gives the warmups of Stan, BlackJAX, nutpie and walnutpie as schedules.
[`KineticSamplers.init_adaptation`](@ref) throws for a schedule that cannot run, such as a
segment that adapts a field with no rule, and warns for one that ends a segment with a tuner
tuned for an earlier kernel, such as a fit of the inverse mass in the last segment that leaves
the step size unadapted.

A block is a fixed number of steps, set when the block program is compiled. By default a
warmup has about 300 blocks, within the algorithm's block range (see
[`KineticSamplers.block_range`](@ref)): 10 to 1000 steps for MCLMC, 1 to 100 for the others.
`block` must divide every segment's length and `every`; [`refit_stage`](@ref) and the default
schedules round their lengths to whole blocks. The step-size rules update once per block, so
they need enough blocks; a longer block only makes each update less noisy.

## What happens after each block

1. Stuck chains are found. A chain is stuck once its position has not changed between the
   start and end of consecutive blocks totaling at least 10 steps. For MCLMC, whose blocks have
   at least 10 steps, that is one block in which every step diverged; for MAMS, every transition
   was rejected; for WALNUTS, every draw returned its start.
2. Unless every chain is stuck, each stuck chain restarts at the position, log density and
   gradient of a chain that is not stuck, taking those chains in turn in chain order, and all
   chains restart at their positions with fresh velocities. The `restarted` column of the
   history counts the restarted chains of each block. Restarts are expected far from the
   typical set, where a chain can diverge on every step. When no chain has moved for 10 blocks
   and 100 steps, the warmup warns once per segment, with the chains' log densities.
3. The online tuners of the segment, such as the step size, update from the block's statistics
   of the chains that are not stuck, or of all chains if every chain is stuck, so that a stuck
   chain's divergences or rejections do not keep shrinking the step size of the chains that
   move.
4. At every `every` steps of the segment, its other fields fit, in the order the segment lists
   them. With `restart = true` (the default), the tuners that depend on the fitted fields
   restart and the chains are refreshed.
5. At the segment's end, each online tuner that stops tuning writes the value it adapted to
   sample with (for a step size, an average over its recent blocks; see below), the fields fit,
   and the tuners that depend on them restart. The chains are refreshed after the fits.

## Between blocks

Code in the caller's loop runs between blocks. [`KineticSamplers.getstats`](@ref)`(adapter)`
reports the last block's segment, the blocks and steps per chain of the warmup so far, the
stuck and restarted chains, and, by field, what each tuner reports: for a step size, its value
for the next block and the block's acceptance or energy error variance.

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

The next block starts from the moved positions. The adapter holds no positions, so it needs no
update after a move.

## Recording the warmup

Recorders passed to `init_adaptation` as `record` (see [`KineticSamplers.run!`](@ref)) record
every step of the warmup blocks, by segment, and [`KineticSamplers.recorded`](@ref) reads them.
A buffer holds one block: recorders with `Host()` storage are copied to the host after each
block, and `Device()` ones accumulate over the segment, so they must not record per step:

```julia
record = (;
    positions = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()),
    moments = KineticSamplers.RecordMoments(),
)
adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; record)
KineticSamplers.warmup!(rngs, adapter, state, target)
KineticSamplers.recorded(adapter)[end].positions    # d × steps × K of the last segment
```

The recorders change no draw of the warmup, and checkpoints carry what they recorded.

## Checkpoints

A checkpoint is the state and the adapter from [`KineticSamplers.to_host`](@ref), serialized
together with the generators from [`KineticSamplers.saved_generator`](@ref).
[`KineticSamplers.to_backend`](@ref) moves the saved state and adapter back to a target's
backend, in fresh memory, so one checkpoint can be resumed more than once. A warmup resumed
from a checkpoint gives the same chains, kernel params and history as one that was not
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

Besides the params, the adapter holds the tuners' recordings while the warmup runs. In a
segment that fits it, a [`LowRankMassAdaptation`](@ref)'s recording holds on the host the
positions and gradients of at most about `⌈2 max_fit_draws / K⌉` steps per chain, of its
`store_eltype`. With the curvature cap, the step-size tuner's recording holds `⌈positions / K⌉`
block-end positions per chain. The adapter drops each recording when the segments that read it
end, so a finished warmup holds none.

## Retuning after a run

The fits of the warmup are functions that a run's own recorders can feed. This fits the inverse
mass and the trajectory length of an MCLMC or MAMS kernel again from a run of `n` steps in blocks
of `block`, whose draws remain valid draws of the kernel that made them:

```julia
using KineticSamplers: Adaptation, AutocorrelationTrajectory, IsokineticParams, KineticKernel,
    LowRankMassAdaptation, Segment, fit_inverse_mass!!, fit_trajectory_length, fitted_mass,
    getparams, init_adaptation, init_inverse_mass, recorders, run!, to_host, warmup!

(; alg) = kernel
params = to_host(kernel.params)
Θ = Array(getparams(state))
mass = LowRankMassAdaptation(; record_every = block, discard = 0)
trajectory = AutocorrelationTrajectory()
record = (; recorders(mass, alg, params, Θ)..., recorders(trajectory, alg, params, Θ)...)
out = run!(rngs, target, kernel, state, n; record, block)

fit = fit_inverse_mass!!(mass, target, out, init_inverse_mass(mass, params.inverse_mass))
(; trajectory_length) = fit_trajectory_length(trajectory, alg, out, params)
```

`target` is a [`KineticSamplers.Target`](@ref) or a log density. The rules' settings must be
those of the warmup where they set array sizes; the fit keeps the rank of the kernel's
[`LowRankInverseMass`](@ref). If the run has fewer than
`mass.min_draws` draws, `fit` holds the kernel's own inverse mass. The step size suits the old
inverse mass, so adapt it again at the new one, by a short warmup that adapts only the step size:

```julia
kernel = KineticKernel(
    alg, IsokineticParams(params; inverse_mass = fitted_mass(fit), trajectory_length)
)
adapt = Adaptation([Segment(5000, :step_size)]; block)
kernel = warmup!(rngs, init_adaptation(rngs, target, kernel, adapt, state), state, target)
```

For MCLMC this warmup also caps the step size by the curvature (see
[The curvature cap](@ref)). A [`KineticSamplers.StepSize`](@ref) tuner in a loop over `run!`
adapts the step size without the cap (see [Writing a warmup](@ref)).

## Far starts

Chains started far from the typical set have energy errors orders of magnitude above any
step-size target, so there the step size is set by the rule's largest change per block and by
divergences, and stuck chains restart from moving ones. The default WALNUTS warmup leaves such
a start with Euclidean dynamics, its default. Isokinetic dynamics move at a fixed speed,
so a WALNUTS chain with `dynamics = IsokineticDynamics()` started far out at a small step size
moves slowly; run a short warmup with Euclidean dynamics first and start the isokinetic one
where it ends, with its inverse mass:

```julia
using KineticSamplers: Adaptation, IsokineticDynamics, KineticKernel, WALNUTS, WalnutsParams,
    getparams, init, init_adaptation, warmup!

euclidean = KineticKernel(WALNUTS(), WalnutsParams(0.5, inverse_mass))
state = init(rngs, ℓ, euclidean, Θ)
euclidean = warmup!(rngs, init_adaptation(rngs, ℓ, euclidean, Adaptation(300), state), state, ℓ)

isokinetic = KineticKernel(WALNUTS(; dynamics = IsokineticDynamics()), euclidean.params)
state = init(rngs, ℓ, isokinetic, Array(getparams(state)))
isokinetic = warmup!(rngs, init_adaptation(rngs, ℓ, isokinetic, Adaptation(1000), state), state, ℓ)
```

## The step size

[`StepSize`](@ref) tunes the step size after each block. For MCLMC its default rule is
[`EnergyNewton`](@ref). With ``\xi`` the mean of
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
size is the geometric mean of the step sizes over the newer half of the blocks since the rule
last restarted, which removes the scatter of single blocks. The default target is
``2.6 \times 10^{-4}``. Scaling a step size by ``s`` scales the energy error variance by about
``s^6``, so this is close to a target of ``10^{-3}`` with a safety factor of 0.8 on the step
size, where the variance follows ``h^6``.

For MAMS and WALNUTS the statistic is the acceptance probability or acceptance statistic (0 for
a WALNUTS draw whose orbit ended at a failed macro step), which follows no power law of ``h``.
The rule is [`DualAveraging`](@ref) with `gamma = 0.5`, starting at the current step size, on
the gradient of the target minus the block's mean (0.9 for MAMS and 0.8 for WALNUTS by default;
see [`KineticSamplers.step_size_target`](@ref)), and the adapted step size is its averaged
iterate. Stan's `gamma = 0.05` suits one update per draw; with one update per block it makes the
step size oscillate.

With `trajectory_steps = s`, as in the refit stage of MAMS, each step size ``h`` comes with the
trajectory length ``s h``, so that a trajectory keeps ``s`` integrator steps while the step size
moves.

## Monitoring the energy error

[`energy_statistics`](@ref) gives, pooled over all chains, the energy error variance per
dimension over the steps taken at the full step size, the fractions of divergent and of halved
steps, and the mean energy error. Between sampling steps, [`check_energy`](@ref)`(state)` throws
when the variance of the last block exceeds 4 times the target or more than 1% of its steps
diverge or are halved, so that a run whose step size is too large where the chains are stops
instead of producing biased draws. The `step_warmup!` that ends an MCLMC warmup warns by the
same limits about the blocks of the last segment (see [`KineticSamplers.warmup_check`](@ref)).
`init_adaptation(…; check = false)` turns it off.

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

The default MCLMC warmup also caps the step size by the curvature of the target at the
positions the chains visit, with `StepSize(; limit = CurvatureCap())` (see
[`CurvatureCap`](@ref)). A harmonic mode whose curvature in the coordinates whitened by the
inverse mass is ``\lambda`` advances by a phase ``x = h\sqrt\lambda/\sqrt d`` per step, and its
variance is within 1% of the target's for ``x \le x^\star``, with ``x^\star = 1.2`` for
McLachlan's integrator and ``0.2`` for leapfrog (see [Stiff modes in MCLMC](@ref)). The cap is

```math
h_{\mathrm{cap}} = x^\star \sqrt d / \sqrt{\lambda_q},
```

where ``\lambda_q`` is the `quantile` quantile (0.99 by default) of the largest eigenvalue
``\lambda_{\max}(x)`` of the whitened Hessian ``L^\top H(x) L``, with ``H`` the Hessian of the
negative log density and ``L L^\top`` the inverse mass, over the chains' latest block-end
positions, `⌈positions / K⌉` per chain (`positions = 200` by default). `max_mode_phase` sets
``x^\star``. On a banana-shaped target with ``d = 500``, the energy rule's step size biased the
variances of the two curved coordinates up to five-fold, and the cap from the 0.99 quantile
removed the bias, where a cap from the median did not.

The step-size tuner computes a cap whenever it restarts after a fit of the inverse mass, in the
coordinates the new inverse mass whitens, replacing the cap before it, and at the end of its
tuning if it has none. Before the first fit the step size is not capped: in the coordinates
the initial inverse mass whitens, the curvature can be orders of magnitude above that after a
fit (on a VLBI imaging posterior with ``d = 335\,037``, a cap there was 0.033 and the first cap
after a fit 5.4), and the draws before the first fit are not kept. Capping from the first fit
keeps the adaptation stable: a few stiff directions among many barely raise the energy error
per dimension until their integration goes unstable, so the energy rule alone raises the step
size until many steps diverge.

``\lambda_{\max}`` at each position comes from `iterations` (12 by default) Lanczos steps with
full reorthogonalization, on Hessian-vector products at `K` positions at a time. The products
are, in order of preference:

- the log density's own, if it defines
  [`KineticSamplers.logdensity_and_hessian_vector_product`](@ref) and
  [`KineticSamplers.has_hessian_vector_product`](@ref), or has the dense Hessian
  (LogDensityProblems capabilities of order 2);
- with Reactant, forward-mode differentiation by Enzyme of the gradient;
- on the host, central differences of the gradient.

With Reactant the Lanczos steps run on the device in one compiled program per `K` positions;
only the tridiagonal matrices come back to the host. Each product counts as two gradients, so a
cap costs ``2 \times 12 \times 200 = 4800`` gradients by default, or ``4800/K`` per chain. They
are reported with each cap and do not count toward the schedule's steps. The cap holds the
Lanczos basis of `K` positions, ``d \times`` `iterations` ``\times K`` numbers, where the
products run.

The positions come from the warmup's blocks, run at the step size in force, which before a cap
can be several times larger than the cap. At such step sizes the chains can stay in flatter
regions than the capped sampler reaches: on a VLBI imaging posterior with
``d \approx 1.5 \times 10^5``, the step size before the cap was 15 to 48, the positions gave a
median ``\lambda_{\max}`` of about 1000 and a cap of 7.2, and sampling at 7.2 then reached a
median ``\lambda_{\max}`` of about 7000. A cap after every fit, from positions reached under
the cap before it, follows the chains into such regions. The positions can also under-sample the
tails of the target, so the cap can be somewhat larger than one computed from exact draws of the
target: on a banana-shaped target, up to about 1.4 times larger.

After a cap, the step size of every block, and the adapted step size, are at most the cap:
the step-size rule runs unchanged, but its step size is capped after every update. The windows
run at the capped step size, so the trajectory length follows from it. The cap binds where a
few directions, such as the curved coordinates of a banana or stiff directions that the inverse
mass does not whiten, are far more curved than the bulk.

`KineticSamplers.warmup_history(adapter).fits.step_size` holds each cap (see
[`KineticSamplers.CapRecord`](@ref)): the steps when it was measured, the step size before it,
the cap, the quantile ``\lambda_q`` it used, the median, 0.9 and 0.99 quantiles and maximum of
``\lambda_{\max}``, the number of positions, the gradients per chain it cost, and
``\lambda_{\max}`` at each position. `Adaptation(N; step_size = StepSize())` runs MCLMC without
the cap. MAMS and WALNUTS, whose Metropolis correction makes their draws exact at any step size,
reject a cap.

## The inverse mass

[`LowRankMassAdaptation`](@ref), the default mass rule, fits a diagonal scale, then a low-rank
correction from the geometric mean of the draw covariance and the inverse gradient covariance,
keeping as many directions as the rank of the kernel's [`LowRankInverseMass`](@ref), at most
`max_wide = 80` of them wider than the diagonal scale. With `stiff`, the fit also shrinks the
inverse mass along stiff directions (see [`StiffDirections`](@ref)). Their Hessian-vector
products are by default those of the target: of the log density on the host, which must then
have them (see [`KineticSamplers.has_hessian_vector_product`](@ref)), and with Reactant those of
the log density if it has them and otherwise forward-mode differentiation by Enzyme of its
gradient, compiled. `StiffDirections(hvp)` uses `hvp` instead.

The rule records the positions and gradients of evenly spaced steps on the host, spaced so that
a segment's recording holds about `⌈2 max_fit_draws / K⌉` steps per chain (see
[`LowRankMassAdaptation`](@ref) for the spacing, and `record_every` to set it). A fit uses at
most `max_fit_draws ÷ K` evenly spaced steps from the newer share `1 - discard` (by default
half) of the recording, all `K` chains at each, and keeps the inverse mass it starts from with
fewer than `min_draws` draws. The fitted inverse mass has the same number of columns at every
fit, with unit eigenvalues in the unused ones.

[`DiagonalMassAdaptation`](@ref), walnutpie's estimate from discounted moments, and
[`VarianceMass`](@ref), Stan's regularized variances, fit a diagonal inverse mass and record on
the chains' backend.

## The trajectory length

In the refit stage the trajectory length of MCLMC is the kernel's, and that of MAMS is 10 step
sizes. A trajectory window, from [`trajectory_windows`](@ref), is a segment that adapts only the
trajectory length, at the adapted step size and inverse mass, and fits it at its end. With
`iterations` above 1 it fits every `steps` steps, each window running at the length the one
before gave, and each fit uses the rows recorded over it and all the windows before it, so the
estimates of the slowest times, which a single window underestimates and scatters most, rest on
more steps. With `step` below 1, [`AutocorrelationTrajectory`](@ref) moves the trajectory length
only part of the way to each fit, on a log scale, which damps the scatter of windows shorter
than the slowest autocorrelation times. The slowest directions of a target can have
autocorrelation times of many ``\sqrt d``, and at a trajectory length far below theirs the
velocity refreshes turn the motion along them into a random walk; listing `:trajectory_length`
in the segments of the refit stage fits it there too, so that those segments cover such
directions faster.

[`AutocorrelationTrajectory`](@ref), the default, sets the trajectory length from the
autocorrelation times of a window; [`VarianceTrajectory`](@ref) sets it from the variances of
the draws, as BlackJAX does; and any rule with a method of
[`KineticSamplers.fit_trajectory_length`](@ref) sets it from what its own recorders record over
the window (see [Trajectory rules](@ref)). The rest of this section describes
`AutocorrelationTrajectory`, whose window records at every step:

- with `coordinates = m`, `m` evenly spaced coordinates (by default 1000 for MAMS; MCLMC
  by default records every coordinate as batch means, `coordinates = :all`, see below);
- the coordinates of the position, scaled by the diagonal of the inverse mass, along its
  directions whose eigenvalue is not 1: the directions the fit found to be wide or narrow, which
  evenly spaced coordinates can miss;
- the log density.

The integrated autocorrelation time ``\tau`` of each recorded row is estimated from all chains
together, as in Stan (Vehtari et al. 2021), without rank normalization or splitting; the
history holds the times of each window under `fits`. With ``\gamma_t`` the mean over chains of the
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

For MAMS, whose acceptance depends on the trajectory length, the default schedule ends with a
segment of `0.1N` steps that adapts the step size again at that trajectory length.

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
