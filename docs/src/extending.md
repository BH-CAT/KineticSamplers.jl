```@meta
CurrentModule = KineticSamplers
```

# Adding a sampler

A sampler is a subtype of [`AbstractKineticSampler`](@ref) together with methods of the
functions below, all in the `KineticSamplers` module. None of these functions are exported, so
extend them by qualified name, as in `KineticSamplers.carried_step(...) = ...`. This page lists
what each entry point needs. The methods of [`WALNUTS`](@ref) (src/kernel.jl) and of
[`MAMS`](@ref) and [`MCLMC`](@ref) (src/isokinetic.jl) are worked examples.

## Values the package takes apart

[`Chains`](@ref) and the Reactant extension stack, batch and rebuild a sampler's state, its
parameters, the carry between steps and, for a looped step, the step in progress, field by
field: each must be an array, a number, or a struct, tuple or named tuple of these, and a struct
must be constructible from its fields in order (the default constructor). The state also needs:

- fields `θ` (the position) and `logp` (its log density), which every trace records;
- `Base.copy`, which copies its arrays.

## Stepping: `step`, `run` and `Chains`

[`KineticSamplers.step`](@ref), [`KineticSamplers.run`](@ref) and the methods for
[`Chains`](@ref) all step a sampler through `carried_step`. Required:

- `init(rng, ℓ, alg, θ)`: the state at the position `θ` (see [`KineticSamplers.init`](@ref));
- `stepping_style(alg)`, if not the default `OnePieceStep()`, and the methods that style
  requires (see `carried_step` below);
- `info_vectors(alg, θ, indices)`: a named tuple with one preallocated column per `info` field
  of a step, `similar(θ, T, indices)` for a number of type `T` and
  `similar(θ, (axes(θ, 1), indices))` for a vector like `θ`. Each `info` field must be a number
  or such a vector.

Optional:

- `initial_carry(alg, params, state)`: a value passed from one step to the next besides the
  state; `()` by default. `carried_step` receives it and returns the next one.
- `metropolis_adjusted(alg)`: `true` by default.

[`Chains`](@ref) under Reactant also need `draws_per_step(alg)`: each chain's random values for
a step are drawn before the batched step runs. A sampler must draw its random values through
`draw_momentum`, `draw_direction` and `draw_uniform` (and their masked forms) on the source it
is given, not by calling `rand` on it, so that the same code runs on an `AbstractRNG`, on the
pre-drawn values of a `ScriptedDraws` and under Reactant.

```@docs
carried_step
stepping_style
metropolis_adjusted
draws_per_step
```

## Adaptations

Each adaptation reads fields of the step `info`, depending on [`metropolis_adjusted`](@ref):

| `metropolis_adjusted(alg)` | Fields read | Read when present |
|:-------------------------- |:----------- |:----------------- |
| `true` | `num_grads`, `accept_prob`, `accepted` | `energy_error` |
| `false` | `num_grads`, `energy_error`, `diverged` | `step_halvings` |

An unadjusted sampler that reports `step_halvings` also defines `max_energy_error(alg)`, the
error above which a step is halved. [`WALNUTS`](@ref) reports `accept_stat` in place of
`accept_prob` and has its own methods of the functions that read it.

[`WalnutsAdaptation`](@ref) adapts [`WALNUTS`](@ref) only.

### `PooledAdaptation`

[`PooledAdaptation`](@ref) adapts any sampler. Required:

| Method | Returns |
|:------ |:------- |
| `block_target(adapt, alg)` | the step-size rule's target: an acceptance rate, or the energy error variance per dimension |
| `unit_gradients(adapt, alg)` | the gradients per chain of one step, used to size the blocks |
| `block_time(adapt, alg, h, n)` | the time the dynamics advance in `n` steps of size `h` (`Inf` if not fixed) |
| `has_window(adapt, alg)` | whether the warmup sets the trajectory length from an autocorrelation window |
| `sampler_parameters(adapt, pstate, h, inverse_mass)` | the sampler's parameters, dispatched on `PooledState{<:YourSampler}` |
| `default_step_size(alg, d)` | the first step size in `d` dimensions, unless `step_size` is given |

With a window (`has_window` true): `window_parameters(alg, h, L, inverse_mass)`,
`window_factor(adapt, alg)` and `window_trajectory_length(adapt, alg, τ, h, L, factor)`. With
the curvature cap (by default for unadjusted samplers) and no `max_mode_phase`:
`default_mode_phase(alg)`. `init` checks these, since the warmup first calls them partway
through. Optional: `default_final_length(adapt, alg)`, the gradients of the final phase (0 by
default).

### `IsokineticAdaptation`

[`IsokineticAdaptation`](@ref) adapts subtypes of [`AbstractIsokinetic`](@ref), whose
parameters are [`IsokineticParameters`](@ref). Required:

| Method | Returns |
|:------ |:------- |
| `initial_trajectory(adapt, alg, h, d)` | the main phase's steps per trajectory length (0: not tied to the step size) and first trajectory length |
| `default_trajectory(alg)` | the [`TrajectoryRule`](@ref), unless `trajectory` is given |
| `default_step_size(alg, d)` | as for `PooledAdaptation` |

With [`AutocorrelationTrajectory`](@ref): `autocorrelation_trajectory_length(rule, alg, params,
positions)`, which `init` checks, and `check_window_thinning(alg)`, which throws if `alg`
cannot record the window.
