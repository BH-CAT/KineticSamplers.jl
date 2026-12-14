"""
    KineticSamplers.TrajectoryRule

The supertype of the rules that set the trajectory length an [`IsokineticAdaptation`](@ref)
ends with: [`FixedTrajectory`](@ref) and [`AutocorrelationTrajectory`](@ref). The main phase
runs at the trajectory length tied to the step size (see [`IsokineticAdaptation`](@ref)); a rule
`rule` defines `main_length(rule, adapt, n)`, the main phase's share of the `n` iterations after
the opening, and `after_main(rng, ℓ, adapt, rule, alg, astate, n)`, which runs the rest from the
main phase's adaptation state and returns the sampler state, the parameters to sample with
and a named tuple of the traces of the phases it ran. It may define
`check_trajectory(rule, adapt, alg, n)`, which [`KineticSamplers.warmup`](@ref) calls before any
phase runs.
"""
abstract type TrajectoryRule end

"""
    FixedTrajectory()

The trajectory rule that runs no autocorrelation window and keeps the trajectory length: in an
[`IsokineticAdaptation`](@ref), the main phase's; in a [`PooledAdaptation`](@ref), the one
the adaptation runs with.
"""
struct FixedTrajectory <: TrajectoryRule end

"""
    AutocorrelationTrajectory(; factor=nothing, quantile=nothing, rows=:all, coordinates=nothing)

The trajectory rule that sets the trajectory length from the integrated autocorrelation times
`τ` of draws over a window run at a fixed step size `h` and trajectory length `L`.

In an [`IsokineticAdaptation`](@ref) it takes `factor` only. The trajectory length is `factor`
times `L` times `τ` in transitions, harmonically averaged over coordinates, for MAMS (factor
0.3, and 0.23 with [`LangevinRefresh`](@ref), as in Robnik, Cohn-Gordon and Seljak 2025), and
`factor` times `h` times `τ` in steps, arithmetically averaged, for MCLMC (factor 0.4, as in
BlackJAX); `factor = nothing` takes these values.

In a [`PooledAdaptation`](@ref), each window records at every step the log density and, with
`coordinates = m`, `m` evenly spaced coordinates and the coordinates of the scaled position
along the directions of the inverse mass whose eigenvalue is not 1, which evenly spaced
coordinates can miss when they are few among many. With `coordinates = :all`, a window instead
keeps the batch means of every scaled coordinate and projection over blocks (see
`batch_times`). By default `coordinates` is `:all` for MCLMC and 1000 for MAMS. From the times
`τ` of the coordinates and projections together (of the projections alone with
`rows = :projections`, or with a warning both if no projection varies), each estimated from all
chains together, the MCLMC trajectory length is `factor h` times the `quantile` quantile of `τ`
in steps, by default 1 and 1: the time of the slowest row, however few the slow rows are. With
`quantile = :mean` it is `factor h` times their arithmetic mean, with factor 0.4 by default.
For MAMS it is `factor L` times the harmonic mean of `τ` in transitions, with the factors above.
"""
struct AutocorrelationTrajectory{F, Q} <: TrajectoryRule
    factor::F
    quantile::Q
    rows::Symbol
    coordinates::Union{Int, Symbol, Nothing}
    function AutocorrelationTrajectory{F, Q}(factor, quantile, rows, coordinates) where {F, Q}
        isnothing(factor) || factor > 0 ||
            throw(ArgumentError("factor must be positive or nothing, got $factor"))
        isnothing(quantile) || quantile === :mean || quantile isa Real && 0 <= quantile <= 1 ||
            throw(
            ArgumentError("quantile must be in [0, 1], :mean or nothing, got $(repr(quantile))")
        )
        rows in (:all, :projections) ||
            throw(ArgumentError("rows must be :all or :projections, got $(repr(rows))"))
        isnothing(coordinates) || coordinates === :all ||
            coordinates isa Integer && coordinates >= 1 || throw(
            ArgumentError(
                "coordinates must be a positive integer, :all or nothing, got $(repr(coordinates))"
            )
        )
        return new{F, Q}(factor, quantile, rows, coordinates)
    end
end

function AutocorrelationTrajectory(;
        factor = nothing, quantile = nothing, rows = :all, coordinates = nothing
    )
    quantile = quantile isa Real ? float(quantile) : quantile
    return AutocorrelationTrajectory{typeof(factor), typeof(quantile)}(
        factor, quantile, rows, coordinates
    )
end

"""
    IsokineticAdaptation(num_warmup; opening=75, trajectory=nothing,
                         window_fraction=0.15, final_fraction=0.15, target_accept=0.9,
                         desired_energy_var=5e-4, warmup_steps=2.0,
                         mass=LowRankMassAdaptation(), step_size_rule=DualAveraging(),
                         restart_step_size=false)

Adaptation of [`IsokineticParams`](@ref) for [`MAMS`](@ref) and [`MCLMC`](@ref) over
`num_warmup` iterations, the opening included, run by [`KineticSamplers.warmup`](@ref). The step
size adapts by
- for MAMS, the Optimisers.jl rule `step_size_rule` with gradient
  `target_accept - α`, where `α` is a transition's acceptance probability;
- for MCLMC, the fit of Robnik et al. (2023) that targets an energy-error variance of
  `desired_energy_var` per dimension.
The inverse mass adapts by `mass` as for [`WalnutsAdaptation`](@ref), or stays fixed if `mass`
is an inverse mass. A [`LowRankMassAdaptation`](@ref) or [`HistoryMassAdaptation`](@ref) `mass`
is scheduled for the main phase, whose length depends on the trajectory rule.
With `restart_step_size`, the MAMS step-size adapter restarts from the current step size once
the mass estimate stops changing, as for [`WalnutsAdaptation`](@ref).

First, `opening` iterations of the relaxed WALNUTS opening (see [`WalnutsAdaptation`](@ref))
move a chain started far away to the posterior and give the initial inverse mass; the
isokinetic adaptation starts afresh from there and runs the other `num_warmup - opening`
iterations.

The trajectory length is, during the main phase, `warmup_steps` times the step size for MAMS
(as in BlackJAX) and `√d` for MCLMC. The [`TrajectoryRule`](@ref KineticSamplers.TrajectoryRule)
`trajectory` then sets the trajectory length to sample with: [`FixedTrajectory`](@ref) keeps
it and [`AutocorrelationTrajectory`](@ref) measures it from the draws. `trajectory = nothing` is
`FixedTrajectory()` for MAMS and `AutocorrelationTrajectory()` for MCLMC. With
`AutocorrelationTrajectory`, of the `n` iterations after the opening, a window of
`window_fraction * n` iterations follows the main phase, at the step size and inverse mass
reached and trajectory length `√d` (the initial value of Robnik, Cohn-Gordon and Seljak 2025),
and a final phase of `final_fraction * n` iterations then adapts the step size again at the
trajectory length the window gives and the inverse mass reached.
"""
struct IsokineticAdaptation{T, R, M, J <: Union{TrajectoryRule, Nothing}}
    num_warmup::Int
    opening::Int
    trajectory::J
    window_fraction::T
    final_fraction::T
    target_accept::T
    desired_energy_var::T
    warmup_steps::T
    mass::M
    step_size_rule::R
    restart_step_size::Bool
    function IsokineticAdaptation{T, R, M, J}(
            num_warmup, opening, trajectory, window_fraction, final_fraction, target_accept,
            desired_energy_var, warmup_steps, mass, step_size_rule, restart_step_size
        ) where {T, R, M, J}
        check_target_accept(target_accept)
        check_step_size_rule(step_size_rule)
        check_mass(mass)
        isfinite(desired_energy_var) && desired_energy_var > 0 || throw(
            ArgumentError(
                "desired_energy_var must be finite and positive, got $desired_energy_var"
            )
        )
        isfinite(warmup_steps) && warmup_steps >= 1 || throw(
            ArgumentError("warmup_steps must be finite and at least 1, got $warmup_steps")
        )
        opening >= 0 || throw(ArgumentError("opening must be nonnegative, got $opening"))
        0 <= window_fraction && 0 <= final_fraction && window_fraction + final_fraction < 1 ||
            throw(
            ArgumentError(
                "window_fraction and final_fraction must be nonnegative with a sum below 1, " *
                    "got $window_fraction and $final_fraction"
            )
        )
        trajectory isa AutocorrelationTrajectory && check_single_chain_rule(trajectory)
        adapt = new{T, R, M, J}(
            num_warmup, opening, trajectory, window_fraction, final_fraction, target_accept,
            desired_energy_var, warmup_steps, mass, step_size_rule, restart_step_size
        )
        isnothing(trajectory) || check_main_phase(adapt, trajectory)
        return adapt
    end
end

function IsokineticAdaptation(
        num_warmup::Integer; opening = 75, trajectory::Union{TrajectoryRule, Nothing} = nothing,
        window_fraction = 0.15, final_fraction = 0.15, target_accept = 0.9, desired_energy_var = 5.0e-4, warmup_steps = 2.0,
        mass = LowRankMassAdaptation(), step_size_rule = DualAveraging(),
        restart_step_size = false
    )
    T = float(
        promote_type(
            typeof(target_accept), typeof(desired_energy_var), typeof(warmup_steps),
            typeof(window_fraction), typeof(final_fraction)
        )
    )
    return IsokineticAdaptation{T, typeof(step_size_rule), typeof(mass), typeof(trajectory)}(
        num_warmup, opening, trajectory, window_fraction, final_fraction, target_accept,
        desired_energy_var, warmup_steps, mass, step_size_rule, restart_step_size
    )
end

function check_single_chain_rule(rule::AutocorrelationTrajectory)
    isnothing(rule.quantile) && rule.rows === :all && isnothing(rule.coordinates) || throw(
        ArgumentError(
            "quantile, rows and coordinates of AutocorrelationTrajectory set the windows of " *
                "a PooledAdaptation; an IsokineticAdaptation takes factor only, got $rule"
        )
    )
    return nothing
end

function check_main_phase(adapt::IsokineticAdaptation, rule)
    (; num_warmup, opening) = adapt
    main_length(rule, adapt, num_warmup - opening) >= 1 || throw(
        ArgumentError(
            "num_warmup = $num_warmup leaves no main-phase iterations after the opening " *
                "($opening iterations) and the other phases of $(nameof(typeof(rule)))"
        )
    )
    return nothing
end

trajectory_rule(adapt::IsokineticAdaptation, alg) =
    isnothing(adapt.trajectory) ? default_trajectory(alg) : adapt.trajectory
"""
    default_trajectory(alg)

The [`TrajectoryRule`](@ref) of an [`IsokineticAdaptation`](@ref) of `alg` when `trajectory` is
not given.
"""
default_trajectory(::MAMS) = FixedTrajectory()
default_trajectory(::MCLMC) = AutocorrelationTrajectory()

# The number of main-phase iterations of `adapt` with `alg`.
function main_length(adapt::IsokineticAdaptation, alg)
    rule = trajectory_rule(adapt, alg)
    check_main_phase(adapt, rule)
    return main_length(rule, adapt, adapt.num_warmup - adapt.opening)
end

main_length(::FixedTrajectory, adapt, n) = n
main_length(::AutocorrelationTrajectory, adapt, n) = n - sum(window_final_lengths(adapt, n))

window_final_lengths(adapt::IsokineticAdaptation, n) =
    (round(Int, adapt.window_fraction * n), round(Int, adapt.final_fraction * n))

check_trajectory(rule::TrajectoryRule, adapt, alg, n) = nothing

function check_trajectory(rule::AutocorrelationTrajectory, adapt, alg, n)
    check_window_thinning(alg)
    n_window = first(window_final_lengths(adapt, n))
    n_window >= 2 || throw(
        ArgumentError("the autocorrelation window needs at least 2 iterations, got $n_window")
    )
    return nothing
end

# `adapt.mass` scheduled for the main phase with `alg`.
mass_adaptation(adapt::IsokineticAdaptation, alg) =
    scheduled_mass(adapt.mass, main_length(adapt, alg))

trajectory_factor(rule::AutocorrelationTrajectory, alg::MAMS) =
    something(rule.factor, mams_trajectory_factor(alg))
trajectory_factor(rule::AutocorrelationTrajectory, ::MCLMC) = something(rule.factor, 0.4)

# The constant of Robnik, Cohn-Gordon and Seljak (2025) for the trajectory length from the
# autocorrelation time, for MAMS with and without Langevin noise.
mams_trajectory_factor(alg::MAMS) = mams_trajectory_factor(alg.refresh)
mams_trajectory_factor(::FullRefresh) = 0.3
mams_trajectory_factor(::LangevinRefresh) = 0.23

"""
    EnergyVarianceAdapter

The MCLMC step-size adaptation of Robnik et al. (2023): the step size `h` that makes a
weighted, exponentially discounted fit of `ΔE² / d ∝ h⁶` equal `desired_energy_var`, where
weights favour steps whose energy error is near the target. A diverged step (see
[`MCLMC`](@ref)) enters the fit with zero energy error and caps the step size at 0.8 times
the one it used.
"""
struct EnergyVarianceAdapter{T}
    step_size::T
    weight_total::T
    weighted_ratio::T
    step_size_max::T
    desired_energy_var::T
end

# The fit's discount keeps about 150 effective steps; 1.5 widens the Gaussian weights.
const ENERGY_DECAY = 149 / 151
const ENERGY_TRUST = 1.5

energy_variance_adapter(step_size, desired_energy_var) = EnergyVarianceAdapter(
    traced(step_size), traced(zero(step_size)), traced(zero(step_size)),
    traced(oftype(step_size, Inf)), convert(typeof(step_size), desired_energy_var)
)

step_size(adapter::EnergyVarianceAdapter) = adapter.step_size
adapted_step_size(adapter::EnergyVarianceAdapter) = adapter.step_size

Base.copy(adapter::EnergyVarianceAdapter) = EnergyVarianceAdapter(
    copy(adapter.step_size), copy(adapter.weight_total), copy(adapter.weighted_ratio),
    copy(adapter.step_size_max), adapter.desired_energy_var
)

function update_energy(adapter::EnergyVarianceAdapter, energy_error, d, diverged)
    h = adapter.step_size
    error = ifelse(diverged, zero(energy_error), energy_error)
    ξ = error^2 / (d * adapter.desired_energy_var) + oftype(error, 1.0e-8)
    w = exp(-(log(ξ) / (6 * ENERGY_TRUST))^2 / 2)
    weighted_ratio = ENERGY_DECAY * adapter.weighted_ratio + w * ξ / h^6
    weight_total = ENERGY_DECAY * adapter.weight_total + w
    step_size_max = ifelse(diverged, oftype(h, 0.8) * h, adapter.step_size_max)
    fitted = (weighted_ratio / weight_total)^(-one(h) / 6)
    return EnergyVarianceAdapter(
        min(fitted, step_size_max), weight_total, weighted_ratio, step_size_max,
        adapter.desired_energy_var
    )
end

# The energy fit discounts old steps, so it needs no restart.
restart_at_frozen_mass(adapt, mass, adapter::EnergyVarianceAdapter, iteration) = adapter

update_step_size(alg::AbstractKineticAlgorithm, adapter, info, d) =
    update_step_size(adjustment(alg), adapter, info, d)
update_step_size(::Adjusted, adapter::StepSizeAdapter, info, d) = update(adapter, info.accept_prob)
update_step_size(::Unadjusted, adapter::EnergyVarianceAdapter, info, d) =
    update_energy(adapter, info.energy_error, d, info.diverged)

fresh_step_size(adapt::IsokineticAdaptation, alg::AbstractKineticAlgorithm, h) =
    fresh_step_size(adapt, adjustment(alg), h)
fresh_step_size(adapt::IsokineticAdaptation, ::Adjusted, h) = fresh_step_size(adapt, h)
fresh_step_size(adapt::IsokineticAdaptation, ::Unadjusted, h) =
    energy_variance_adapter(float(h), adapt.desired_energy_var)

"""
    IsokineticAdaptationState

The state of an [`IsokineticAdaptation`](@ref): the sampler state, the step-size adapter, the
mass estimate, the trajectory length, the number of steps per trajectory length that ties the
trajectory length to the step size (0 when the trajectory length is fixed), and the iteration.
"""
struct IsokineticAdaptationState{S, A, M, L, I}
    state::S
    step_size::A
    mass::M
    trajectory_length::L
    steps_per_length::L
    iteration::I
end

chain_state(astate::IsokineticAdaptationState) = chain_state(astate.state)

Base.copy(astate::IsokineticAdaptationState) = IsokineticAdaptationState(
    copy(astate.state), copy(astate.step_size), copy(astate.mass),
    copy(astate.trajectory_length), copy(astate.steps_per_length), copy(astate.iteration)
)

"""
    KineticSamplers.init(rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, θ;
                 step_size=nothing, inverse_mass=nothing)

The adaptation state at `θ` for the main phase of `adapt` (see
[`KineticSamplers.warmup`](@ref)), starting from `step_size` (by default `√d / 5` for MAMS and
`√d / 4` for MCLMC, as in BlackJAX) and `inverse_mass` (ones by default; it must not be given
when the inverse mass is fixed).
"""
function init(
        rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, θ; step_size = nothing,
        inverse_mass = nothing
    )
    check_sampler_methods(adapt, alg)
    state = init(rng, ℓ, alg, θ)
    d = length(θ)
    mass = mass_adaptation(adapt, alg)
    inverse_mass = initial_inverse_mass(mass, inverse_mass, θ)
    h = float(isnothing(step_size) ? default_step_size(alg, d) : step_size)
    steps, L = initial_trajectory(adapt, alg, h, d)
    return IsokineticAdaptationState(
        state, fresh_step_size(adapt, alg, h), fresh_mass(mass, θ, inverse_mass),
        traced(convert(typeof(h), L)), traced(convert(typeof(h), steps)), traced(0)
    )
end

# The trajectory length from the autocorrelation window is computed after the main phase, so
# check its method up front.
function check_sampler_methods(adapt::IsokineticAdaptation, alg)
    rule = trajectory_rule(adapt, alg)
    rule isa AutocorrelationTrajectory && require_method(
        "AutocorrelationTrajectory", alg, autocorrelation_trajectory_length, typeof(rule),
        typeof(alg), Any, Any
    )
    return nothing
end

"""
    initial_trajectory(adapt::IsokineticAdaptation, alg, h, d)

`(steps, L)`: the main phase's steps per trajectory length (0 if the trajectory length is not
tied to the step size) and its first trajectory length, at step size `h` in `d` dimensions.
"""
initial_trajectory(adapt::IsokineticAdaptation, ::MAMS, h, d) =
    (adapt.warmup_steps, adapt.warmup_steps * h)
initial_trajectory(adapt::IsokineticAdaptation, ::MCLMC, h, d) =
    (zero(adapt.warmup_steps), sqrt(oftype(h, d)))

"""
    KineticSamplers.kernel_step(rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, astate)

One adaptation iteration: a [`KineticSamplers.kernel_step`](@ref) of `alg` with the current parameters,
then an update of the step size, the mass estimate and (while it is tied to the step size) the
trajectory length. Returns `(astate′, info)`, where `info` adds the `step_size` and
`trajectory_length` used to the fields of the sampler's `info`.
"""
kernel_step(rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, astate::IsokineticAdaptationState) =
    step_with_mass(rng, ℓ, adapt, alg, mass_adaptation(adapt, alg), astate)

# `mass_adapt` is `mass_adaptation(adapt, alg)`, which `run` schedules once for all its steps.
function step_with_mass(rng, ℓ, adapt, alg, mass_adapt, astate)
    h = step_size(astate.step_size)
    L = astate.trajectory_length
    params = IsokineticParams(h, L, mass_estimate(astate.mass))
    state, info = kernel_step(rng, ℓ, alg, params, astate.state)
    adapter = update_step_size(alg, astate.step_size, info, length(state.θ))
    kept = kept_draw(alg, info)
    mass = observe_mass(mass_adapt, astate.mass, astate.iteration, state.θ, state.grad, kept)
    adapter = restart_at_frozen_mass(adapt, mass_adapt, adapter, astate.iteration)
    astate = IsokineticAdaptationState(
        state, adapter, mass, trajectory_length(astate, step_size(adapter)),
        astate.steps_per_length, astate.iteration + 1
    )
    return astate, merge(info, (; step_size = h, trajectory_length = L))
end

"""
    KineticSamplers.run(rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, astate, n)

`n` adaptation iterations ([`KineticSamplers.kernel_step`](@ref)) in one loop, which is one compiled
program under Reactant. Returns `(astate′, trace)` as for the sampler's
[`KineticSamplers.run`](@ref), with `step_size` and `trajectory_length` vectors added. A
compiled run reuses `astate`'s buffers for `astate′`, so `astate` cannot be used after the call.
"""
function run(
        rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic,
        astate::IsokineticAdaptationState, n::Integer
    )
    trace = adaptation_trace(adapt, alg, astate.state.θ, n)
    mass_adapt = mass_adaptation(adapt, alg)
    advance(astate) = step_with_mass(rng, ℓ, adapt, alg, mass_adapt, astate)
    astate, _ = record_steps!(trace, advance, working_copy(astate), traced(0), n)
    return astate, trace
end

# Whether the mass adaptation observes the step's draw.
kept_draw(alg::AbstractKineticAlgorithm, info) = kept_draw(adjustment(alg), info)
kept_draw(::Adjusted, info) = info.accepted
kept_draw(::Unadjusted, info) = !info.diverged

adaptation_vectors(::IsokineticAdaptation, θ, indices) = (; trajectory_length = similar(θ, indices))

"""
    KineticSamplers.parameters(adapt::IsokineticAdaptation, astate)

The [`IsokineticParams`](@ref) reached: the adapted step size (the averaged iterate for
[`DualAveraging`](@ref)), the trajectory length (tied to that step size during the main phase
of MAMS) and the mass estimate.
"""
function parameters(adapt::IsokineticAdaptation, astate::IsokineticAdaptationState)
    h = adapted_step_size(astate.step_size)
    return IsokineticParams(h, trajectory_length(astate, h), mass_estimate(astate.mass))
end

# The trajectory length for step size `h`: tied to it while `steps_per_length > 0`.
trajectory_length(astate::IsokineticAdaptationState, h) = ifelse(
    astate.steps_per_length > 0, astate.steps_per_length * h, astate.trajectory_length
)

"""
    KineticSamplers.warmup(rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, θ;
                   step_size=nothing, inverse_mass=nothing)

All phases of `adapt` from `θ` (see [`IsokineticAdaptation`](@ref)), each a
[`KineticSamplers.run`](@ref); the trajectory length from the autocorrelation window is computed
on the host. Returns `(state, params, traces)`: the [`IsokineticState`](@ref) reached, the
[`IsokineticParams`](@ref) to sample with, and the traces of the phases run (`opening` when
`adapt.opening > 0`, `main`, and with [`AutocorrelationTrajectory`](@ref) also `window` and
`final`).
"""
function warmup(
        rng, ℓ, adapt::IsokineticAdaptation, alg::AbstractIsokinetic, θ; step_size = nothing,
        inverse_mass = nothing
    )
    rule, n = trajectory_rule(adapt, alg), adapt.num_warmup - adapt.opening
    n_main = main_length(adapt, alg)
    check_trajectory(rule, adapt, alg, n)
    θ, inverse_mass, opening = isokinetic_opening(rng, ℓ, adapt, alg, θ, inverse_mass)
    astate = init(rng, ℓ, adapt, alg, θ; step_size, inverse_mass)
    astate, main = run(rng, ℓ, adapt, alg, astate, n_main)
    state, params, rest = after_main(rng, ℓ, adapt, rule, alg, astate, n)
    return state, params, (; opening..., main, rest...)
end

after_main(rng, ℓ, adapt, ::FixedTrajectory, alg, astate, n) =
    (astate.state, parameters(adapt, astate), (;))

function after_main(rng, ℓ, adapt, rule::AutocorrelationTrajectory, alg, astate, n)
    n_window, n_final = window_final_lengths(adapt, n)
    params = parameters(adapt, astate)
    window_params = IsokineticParams(
        params.step_size, sqrt(oftype(params.step_size, length(astate.state.θ))),
        params.inverse_mass
    )
    state, window = run(rng, ℓ, alg, window_params, astate.state, n_window)
    L = autocorrelation_trajectory_length(rule, alg, window_params, window.positions)
    astate = IsokineticAdaptationState(
        state, fresh_step_size(adapt, alg, params.step_size), params.inverse_mass,
        traced(L), traced(zero(L)), traced(0)
    )
    astate, final = run(rng, ℓ, adapt, alg, astate, n_final)
    return astate.state, parameters(adapt, astate), (; window, final)
end

"""
The position and inverse mass after `adapt.opening` iterations of the relaxed WALNUTS opening
from `θ` and `inverse_mass`, and the opening's trace (as a one-field named tuple, empty without
an opening). A fixed inverse mass stays fixed.
"""
function isokinetic_opening(rng, ℓ, adapt::IsokineticAdaptation, alg, θ, inverse_mass)
    adapt.opening > 0 || return θ, inverse_mass, (;)
    fixed = adapt.mass isa InverseMass
    mass = fixed ? adapt.mass : DiagonalMassAdaptation()
    walnuts = WalnutsAdaptation(adapt.opening; adapt.opening, mass)
    sampler = WALNUTS()
    astate = init(rng, ℓ, walnuts, sampler, θ; inverse_mass)
    astate, trace = run(rng, ℓ, walnuts, sampler, astate, adapt.opening)
    estimate = fixed ? nothing : parameters(walnuts, astate).inverse_mass
    return astate.state.θ, estimate, (; opening = trace)
end

"""
    check_window_thinning(alg)

Throws if the autocorrelation window cannot record every transition of `alg`, as for
[`MAMS`](@ref) with `thin > 1`.
"""
check_window_thinning(::MCLMC) = nothing
check_window_thinning(alg::MAMS) = alg.thin == 1 ||
    throw(ArgumentError("the autocorrelation window needs MAMS with thin = 1, got $(alg.thin)"))

"""
    autocorrelation_trajectory_length(rule::AutocorrelationTrajectory, alg, params,
                                      positions)

The trajectory length from the autocorrelation window `positions` (one column per step) run
with `params`; `params.trajectory_length` if no coordinate has a finite autocorrelation time.
"""
function autocorrelation_trajectory_length(rule, alg::MAMS, params, positions)
    τ = filter(isfinite, autocorrelation_times(positions))
    isempty(τ) && return params.trajectory_length
    return trajectory_factor(rule, alg) * params.trajectory_length * length(τ) / sum(inv, τ)
end

function autocorrelation_trajectory_length(rule, alg::MCLMC, params, positions)
    τ = filter(isfinite, autocorrelation_times(positions))
    isempty(τ) && return params.trajectory_length
    return trajectory_factor(rule, alg) * params.step_size * sum(τ) / length(τ)
end

"""
    autocorrelation_times(positions)

The integrated autocorrelation time of each row of `positions` (one column per draw), by
Geyer's initial monotone sequence estimator (see `initial_monotone_time`); `NaN` for a
row that does not vary.
"""
function autocorrelation_times(positions)
    x = Array(positions)
    n = size(x, 2)
    return map(eachrow(x)) do row
        c = row .- sum(row) / n
        variance = sum(abs2, c) / n
        variance > 0 || return oftype(variance, NaN)
        ρ(k) = dot(view(c, 1:(n - k)), view(c, (1 + k):n)) / (n * variance)
        initial_monotone_time(ρ, n)
    end
end

"""
    initial_monotone_time(ρ, n)

The integrated autocorrelation time `2 Σ_k P_k - 1` from the autocorrelations `ρ(t)` at lags
`t = 0, …, n - 1`, by Geyer's initial monotone sequence: the pair sums
`P_k = ρ(2k) + ρ(2k + 1)`, each lowered to at most the one before, up to the first that is not
positive.
"""
function initial_monotone_time(ρ, n)
    total = zero(float(ρ(0)))
    previous = oftype(total, Inf)
    k = 0
    while 2k + 1 < n
        pair = min(ρ(2k) + ρ(2k + 1), previous)
        pair > 0 || break
        total += pair
        previous = pair
        k += 1
    end
    return 2 * total - 1
end
