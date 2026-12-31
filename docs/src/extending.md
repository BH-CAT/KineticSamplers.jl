```@meta
CurrentModule = KineticSamplers
```

# Adding an algorithm

An algorithm is a subtype of [`AbstractKineticAlgorithm`](@ref) together with methods of the
functions below. None of them are exported, so extend them by qualified name, as in
`KineticSamplers.step_single!(...) = ...`. The methods of [`WALNUTS`](@ref) (src/kernel.jl) and
of [`MAMS`](@ref) and [`MCLMC`](@ref) (src/isokinetic.jl) are worked examples.

## Values the package takes apart

`K` chains and the Reactant extension stack, batch and rebuild an algorithm's state, its
kernel parameters and, for a looped step, the step in progress, field by
field: each must be an array, a number, or a struct, tuple or named tuple of these, and a struct
must be constructible from its fields in order (the default constructor). The state is a subtype of
[`KineticSamplers.AbstractKineticState`](@ref) and also needs:

- fields `θ` (the position), `logp` (its log density, a 0-dimensional array in the state of
  one chain that [`KineticSamplers.init`](@ref) returns, a number in the state a looped step
  receives) and `grad` (its gradient), which traces and [`KineticSamplers.setparams!!`](@ref) use;
- `Base.copy`, which copies its arrays.

## Positions made of several arrays

A position may be any array whose single-chain operations are array operations:
broadcasting, `similar`, `copy`, `fill!`, `copyto!`, `dot`, `norm`, `sum` and `randn!`. An
algorithm acts on positions with these alone, as on vectors. To stack `K` chains, batch them
under Reactant, and keep momentum draws and trajectory levels, the package takes a position
apart into the arrays of [`arrays`](@ref) and adds a trailing dimension to each; it puts the
arrays back together with [`array_layout`](@ref) and [`from_arrays`](@ref). An ordinary array
is one array. The RecursiveArrayTools extension defines these functions for `ArrayPartition`
and `NamedArrayPartition`, so the chains of a `NamedArrayPartition` position are a
`NamedArrayPartition` whose arrays have a trailing chain dimension, each keeping its own
shape and, under Reactant, its sharding. Compiling steps for these two types needs a version of
Reactant that has a RecursiveArrayTools extension. Positions sharded over several devices need
Reactant's IFRT runtime: set `xla_runtime = "IFRT"` under `[Reactant]` in
`LocalPreferences.toml` and restart Julia. The inverse mass of a [`WalnutsParams`](@ref) or
[`IsokineticParams`](@ref) is then a position like the chains' positions, or a
[`LowRankInverseMass`](@ref) whose directions are such positions,
`LowRankInverseMass(diagonal; rank)` for a position `diagonal`. An
[`AutocorrelationTrajectory`](@ref) with a number of `coordinates` needs positions that are one
array.

```@docs
arrays
array_layout
from_arrays
```

## Stepping: `step_single!`

[`KineticSamplers.step!`](@ref), [`KineticSamplers.run!`](@ref) and the warmup blocks of an
[`Adaptation`](@ref) all step an algorithm one chain at a time. An algorithm defines
[`KineticSamplers.init`](@ref), [`info_prototype`](@ref), and either a method of
`step_single!(rng, state, ℓ, kernel::KineticKernel{<:MyAlg})` or, with
[`SplitStep`](@ref) as its [`stepping_style`](@ref), the five functions of the loop. Under
Reactant the `K` chains' steps are batched, and a step whose loop runs a different number of
times on each chain must be `SplitStep` (see [`stepping_style`](@ref)). It may
define [`metropolis_adjusted`](@ref). `K` chains under Reactant also need
[`draws_per_step`](@ref). An algorithm draws its random values with
[`draw_momentum`](@ref), [`draw_direction`](@ref) and [`draw_uniform`](@ref) on the source it is
given, not with `rand`, so that the same code runs on an `AbstractRNG`, on the pre-drawn values
of a `ScriptedDraws` and under Reactant.

```@docs
step_single!
stepping_style
WholeStep
SplitStep
start_step
may_advance
advancing
advance_step
finish_step
info_prototype
metropolis_adjusted
draws_per_step
draw_momentum
draw_direction
draw_uniform
```

## Adaptations

The warmup of [`Adaptation`](@ref) runs any algorithm. Its scope: the params change only
between blocks, their fields keep the types and shapes [`KineticSamplers.tuner`](@ref) gives
them, the schedule is fixed at init, and all chains share one set of params. An adaptation
outside that scope, such as a warmup whose length is decided while it runs, updates inside a
transition, a change of the number of chains or of array shapes, or params per chain or per
group of chains, is a loop over [`KineticSamplers.run!`](@ref) or
[`KineticSamplers.step!`](@ref) with the tuners, as in [Writing a warmup](@ref).

### Sampler hooks

The driver calls these for every algorithm; each has a default:

| Function | Default |
|:-------- |:------- |
| [`default_adaptation`](@ref) | one segment, no rules |
| [`block_range`](@ref) | blocks of 1 to 100 steps |
| [`warmup_check`](@ref) | no check at the end of the warmup |
| [`refresh_chains!`](@ref) | after a fit, every chain restarts at its position |

Built-in rules read these, and an algorithm defines them to use that rule:

| Function | Read by |
|:-------- |:------- |
| [`step_size_target`](@ref) | [`StepSize`](@ref) without a `target` |
| [`step_size_statistic`](@ref) | [`StepSize`](@ref) |
| [`max_energy_error`](@ref) | [`EnergyNewton`](@ref), for an algorithm that reports `step_halvings` |
| [`default_mode_phase`](@ref) | [`CurvatureCap`](@ref) without `max_mode_phase` or `max_mode_bias` |
| [`window_factor`](@ref), [`window_trajectory_length`](@ref) | [`AutocorrelationTrajectory`](@ref) |

[`StepSize`](@ref) reads these fields of the step `info`, depending on
[`metropolis_adjusted`](@ref):

| `metropolis_adjusted(alg)` | Fields read | Read when present |
|:-------------------------- |:----------- |:----------------- |
| `true` | `accept_prob` | |
| `false` | `energy_error`, `diverged` | `step_halvings` |

[`WALNUTS`](@ref) reports `accept_stat` in place of `accept_prob` and has its own method of
[`step_size_statistic`](@ref). The rules check at init for the methods they need.

```@docs
default_adaptation
block_range
warmup_check
refresh_chains!
step_size_target
step_size_statistic
max_energy_error
default_mode_phase
window_factor
window_trajectory_length
```

### Rules and tuners

A rule is the setting for one params field, given to `Adaptation` under that field's name.
[`KineticSamplers.tuner`](@ref) makes a tuner of it, which holds what it learns between blocks.
For `inverse_mass` and `trajectory_length` a rule needs no tuner of its own: a mass rule defines
[`fit_inverse_mass!!`](@ref) and a trajectory rule [`fit_trajectory_length`](@ref), each with
its [`recorders`](@ref), and the package makes an [`InverseMassTuner`](@ref) or a
[`TrajectoryTuner`](@ref) of it (see below). For another field, or for a field that updates
after every block, write a tuner: a method of [`KineticSamplers.tuner`](@ref) for the rule, and
of [`online`](@ref) and the other functions of the protocol for the tuner it returns.
[`MicroSteps`](@ref) in src/tuners.jl is a short worked example.

An online tuner updates in [`tune!!`](@ref) from the block's statistics, as
[`RecordStats`](@ref) records them, on the host. A tuner that needs other statistics of the
block, such as moments of the positions kept on the device, is a fit tuner that records them
and fits after every block: put it in a segment with `every = block` and `restart = false`.

A tuner holds no recording. Its [`recording`](@ref) method makes one, and the driver keeps it
and passes it to [`fit!!`](@ref), [`restart!!`](@ref) and [`adapted`](@ref):

| Tuner | Recording made | Recording dropped |
|:----- |:-------------- |:----------------- |
| fitting | at the start of each segment that fits its field | at that segment's end |
| online | with the tuner | at the end of the warmup, or of the segment whose own rule made the tuner |

A fit thus reads only its segment's blocks.

The driver calls [`restart!!`](@ref) on two occasions:

| When | `changed` | Which tuners |
|:---- |:--------- |:------------ |
| after a fit at a segment's end, or every `every` steps with `restart = true` | the fitted fields | those for which [`restarts`](@ref) is true |
| at the end of a segment with its own rule for a field | that field | the adaptation's tuner of the field, which takes over from the segment's |

An online tuner that the next segment also runs carries on across the segments' boundary
without [`adapted`](@ref) or a restart.

```@docs
tuner
online
tune!!
StepSizeTuner
recording
fit!!
restart!!
adapted
restarts
report
fits
```

### Mass rules

!!! warning "Experimental"
    The interface for new mass rules may change in a minor release: the functions a rule defines,
    what its recorders' results look like, and the requirements on its fits. The rules of the
    package, such as [`LowRankMassAdaptation`](@ref), are not experimental, except for the
    keyword `hessian`.

A mass rule is any value with a method of [`fit_inverse_mass!!`](@ref), such as
[`LowRankMassAdaptation`](@ref), the default, and fits the inverse mass at each fit of a segment
that adapts `inverse_mass`. The rule names what it needs with its own
recorders (see [`recorders`](@ref)), which record every step of the segment's blocks since its
start, and reads their results under their names, as [`KineticSamplers.run!`](@ref) returns
them. [`init_inverse_mass`](@ref) gives the fit the warmup starts from; every fit has its type
and array sizes, so that the warmup's programs compile once.

The `ShrunkVariance` of [Writing a warmup](@ref) is such a rule, and serves here too:

```julia
Adaptation(5000; inverse_mass = ShrunkVariance())
```

It computes with running sums where the chains are. A rule that needs every step records it on
the host, with `RecordPositions(; storage = Host())`.

```@docs
init_inverse_mass
fit_inverse_mass!!
fitted_mass
recorders
InverseMassTuner
```

### Trajectory rules

A trajectory rule sets the trajectory length of MAMS and MCLMC: [`AutocorrelationTrajectory`](@ref),
the default, [`VarianceTrajectory`](@ref), or any value with a method of
[`fit_trajectory_length`](@ref). The rule's recorders (see [`recorders`](@ref)) are made at the
start of each segment that adapts `trajectory_length`, from the params and the chains' positions
there, and record every step of the segment; at each fit the rule fits the trajectory length
from their results. A rule that sets the MCLMC trajectory length to the square root of the
summed variances of the coordinates, the initial value of BlackJAX, from running sums on the
chains' backend:

```julia
using Statistics: mean

struct SpreadTrajectory end

KineticSamplers.recorders(::SpreadTrajectory, alg, params, Θ) =
    (; moments = RecordMoments(; center = vec(mean(Θ; dims = 2))))

function KineticSamplers.fit_trajectory_length(::SpreadTrajectory, alg, recorded, params)
    (; moments) = recorded
    sums, squares = Array(moments.sums), Array(moments.square_sums)
    N = sum(moments.steps)
    means = vec(sum(sums; dims = 2)) ./ N
    variances = vec(sum(squares; dims = 2)) ./ N .- means .^ 2
    return (; trajectory_length = sqrt(sum(variances)), variances)
end

Adaptation(5000; trajectory_length = SpreadTrajectory())
```

The fields other than `trajectory_length` are kept with each fit, with the fitted length as
`estimate`, in `warmup_history(adapter).fits.trajectory_length`, here as `variances`.

```@docs
fit_trajectory_length
TrajectoryTuner
```

## Recorders

A recorder says what [`KineticSamplers.run!`](@ref) keeps of each step. It is a value with a
method of [`KineticSamplers.init_buffer`](@ref), which allocates its buffer on the backend of
the state, and of [`KineticSamplers.record!`](@ref), which writes step `i` into it; under
Reactant `record!` runs inside the compiled block and follows the same rules as a log density
that Reactant traces. A recorder whose buffer has a steps dimension may set
[`KineticSamplers.storage`](@ref) to [`KineticSamplers.Host`](@ref)`()`, and then defines
[`KineticSamplers.start_buffer!`](@ref) if a block must not start from the last one's values.
[`KineticSamplers.steps_buffer`](@ref) and [`KineticSamplers.record_step!`](@ref) handle the
layout of one chain and of `K` chains alike. The running maximum of the log density:

```julia
struct MaxLogp end

KineticSamplers.init_buffer(::MaxLogp, state, info, capacity) =
    fill!(similar(state.logp), -Inf)

function KineticSamplers.record!(::MaxLogp, buffer, i, state, info)
    buffer .= max.(buffer, state.logp)
    return nothing
end

KineticSamplers.run!(rngs, ℓ, kernel, state, 1000; record = (; maximum = MaxLogp()))
```

A recorder is correct when a run in several blocks records what one block records, when a
second run with the same recorder records the same into new memory, and when `record!` returns
`nothing`; the package's `test/test_recorders.jl` checks these with `test_recorder`, which a
recorder's tests can copy.
