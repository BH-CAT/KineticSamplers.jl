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
must be constructible from its fields in order (the default constructor). The state also needs:

- fields `θ` (the position), `logp` (its log density, a 0-dimensional array in the state of
  one chain that [`KineticSamplers.init`](@ref) returns, a number in the state a looped step
  receives) and `grad` (its gradient), which traces and [`KineticSamplers.setparams!!`](@ref) use;
- `Base.copy`, which copies its arrays.

## Stepping: `step_single!`

[`KineticSamplers.step!`](@ref), [`KineticSamplers.run!`](@ref) and the warmup blocks of a
[`PooledAdaptation`](@ref) all step an algorithm one chain at a time. An algorithm defines
[`KineticSamplers.init`](@ref), [`info_vectors`](@ref), and either a method of
`step_single!(rng, state, ℓ, kernel::KineticKernel{<:MyAlg})` or, with
[`LoopedStep`](@ref) as its [`stepping_style`](@ref), the five functions of the loop. It may
define [`metropolis_adjusted`](@ref). `K` chains under Reactant also need
[`draws_per_step`](@ref). An algorithm draws its random values with
[`draw_momentum`](@ref), [`draw_direction`](@ref) and [`draw_uniform`](@ref) on the source it is
given, not with `rand`, so that the same code runs on an `AbstractRNG`, on the pre-drawn values
of a `ScriptedDraws` and under Reactant.

```@docs
step_single!
stepping_style
OnePieceStep
LoopedStep
start_step
may_advance
advancing
advance_step
finish_step
info_vectors
metropolis_adjusted
draws_per_step
draw_momentum
draw_direction
draw_uniform
```

## Adaptations

The functions in this section are not public and may change without notice. Each adaptation
reads these fields of the step `info`, depending on [`metropolis_adjusted`](@ref):

| `metropolis_adjusted(alg)` | Fields read | Read when present |
|:-------------------------- |:----------- |:----------------- |
| `true` | `num_grads`, `accept_prob`, `accepted` | `energy_error` |
| `false` | `num_grads`, `energy_error`, `diverged` | `step_halvings` |

An unadjusted algorithm that reports `step_halvings` also defines [`max_energy_error`](@ref).
[`WALNUTS`](@ref) reports `accept_stat` in place of `accept_prob` and has its own methods of the
functions that read it. [`WalnutsAdaptation`](@ref) adapts [`WALNUTS`](@ref) only.

```@docs
max_energy_error
default_step_size
```

### `PooledAdaptation`

[`PooledAdaptation`](@ref) adapts any algorithm that defines [`kernel_params`](@ref), whose result
has the fields `step_size` and `inverse_mass` that the warmup starts from. A method of
[`step_size_target`](@ref) gives the step-size rule a default target; without one, the
adaptation must set `target_accept` or `target_energy_var`. [`block_time`](@ref), [`has_window`](@ref),
[`sampler_parameters`](@ref) and [`warmup_check`](@ref) have defaults: a record every block,
no window, the parameters from [`kernel_params`](@ref), and no check at the end of the warmup.
With a window it also needs [`window_parameters`](@ref), and with
[`AutocorrelationTrajectory`](@ref) [`window_factor`](@ref) and
[`window_trajectory_length`](@ref); with the curvature cap (by default for unadjusted
algorithms) and no `max_mode_phase`, [`default_mode_phase`](@ref). `init` checks these, since the warmup
first calls them partway through. [`default_final_length`](@ref) and [`block_range`](@ref) are
optional.

```@docs
kernel_params
step_size_target
block_range
block_time
has_window
sampler_parameters
PooledState
window_parameters
window_factor
window_trajectory_length
default_mode_phase
default_final_length
```

### Mass rules

The `mass` of a [`PooledAdaptation`](@ref) is a rule that fits the inverse mass at each refit:
[`HistoryMassAdaptation`](@ref) by default, or any value with a method of
[`fit_inverse_mass`](@ref). The rule reads the chains' positions and gradients that the schedule
records at the ends of blocks, as `recorded.draws` and `recorded.grads` (`d × n × K`, as
[`RecordPositions`](@ref) and [`RecordGradients`](@ref) record them), and the results of its
own recorders (see [`recorders`](@ref)) as `recorded.recorders`, which record every step of
the adaptation blocks since the end of the burn-in or the last fit.
[`init_inverse_mass`](@ref) gives the fit the warmup starts from; every fit has its type and
array sizes, so that the warmup's programs compile once. A rule that fits a diagonal inverse
mass from the positions of the steps, pooled over the chains (`d × steps × K`, kept on the
host):

```julia
using Statistics: var

struct DiagonalMass end

KineticSamplers.recorders(::DiagonalMass, alg) =
    (; positions = RecordPositions(; storage = Host()))

function KineticSamplers.fit_inverse_mass(::DiagonalMass, target, recorded, previous)
    (; positions) = recorded.recorders
    X = reshape(positions, size(positions, 1), :)
    size(X, 2) < 2 && return nothing
    return vec(var(X; dims = 2))
end

PooledAdaptation(5000; mass = DiagonalMass())
```

A recorder with `Device()` storage, such as `RecordMoments()`, keeps running sums on the
chains' backend instead of every step.

```@docs
init_inverse_mass
fit_inverse_mass
recorders
```

### Trajectory rules

The `trajectory` of a [`PooledAdaptation`](@ref) sets the trajectory length of MAMS and MCLMC:
[`FixedTrajectory`](@ref), which runs no window, [`AutocorrelationTrajectory`](@ref), the
default, or any value with a method of [`fit_trajectory_length`](@ref). The rule's recorders
(see [`recorders`](@ref)) are made at the start of each refit window and of the window stage,
from the window's parameters and the chains' positions there, and record every step of the
window (in the window stage, of all its windows); at the window's end the rule fits the
trajectory length from their results, `recorded.recorders`. A rule that sets the MCLMC
trajectory length to the square root of the summed variances of the coordinates, the initial
value of BlackJAX, from running sums on the chains' backend:

```julia
using Statistics: mean

struct SpreadTrajectory end

KineticSamplers.recorders(::SpreadTrajectory, alg, params, Θ) =
    (; moments = RecordMoments(; center = vec(mean(Θ; dims = 2))))

function KineticSamplers.fit_trajectory_length(::SpreadTrajectory, alg, recorded, params)
    (; moments) = recorded.recorders
    sums, squares = Array(moments.sums), Array(moments.square_sums)
    N = recorded.window_steps * size(sums, 2)
    means = vec(sum(sums; dims = 2)) ./ N
    variances = vec(sum(squares; dims = 2)) ./ N .- means .^ 2
    return (; trajectory_length = sqrt(sum(variances)), variances)
end

PooledAdaptation(5000; trajectory = SpreadTrajectory())
```

The fields other than `trajectory_length` are kept with the window as `reported` in
[`warmup_history`](@ref), here `window.reported.variances`.

```@docs
fit_trajectory_length
```

### `IsokineticAdaptation`

[`IsokineticAdaptation`](@ref) adapts subtypes of [`AbstractIsokinetic`](@ref), whose
parameters are [`IsokineticParams`](@ref), that define [`initial_trajectory`](@ref) and,
unless given `trajectory` and `step_size`, [`default_trajectory`](@ref) and
[`default_step_size`](@ref). With [`AutocorrelationTrajectory`](@ref) they also define
[`autocorrelation_trajectory_length`](@ref), which `init` checks, and
[`check_window_thinning`](@ref).

```@docs
initial_trajectory
default_trajectory
autocorrelation_trajectory_length
check_window_thinning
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
