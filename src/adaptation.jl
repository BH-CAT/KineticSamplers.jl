"""
    DiscountedMoments(weight, mean, sum_sq_dev)

Exponentially discounted running mean and sum of squared deviations of a sequence of vectors;
the variance estimate is `sum_sq_dev ./ weight`.
"""
struct DiscountedMoments{T, V}
    weight::T
    mean::V
    sum_sq_dev::V
end

"""
    discounted_moments(weight, mean, variance)

Moments that start as if `weight` observations with this `mean` and `variance` had been seen.
"""
discounted_moments(weight, mean, variance) = DiscountedMoments(weight, mean, weight .* variance)

"""
    observe(moments::DiscountedMoments, discount, y)

The moments after discounting the past by `discount` and adding the observation `y`.
"""
function observe(moments::DiscountedMoments, discount, y)
    delta = y .- moments.mean
    weight = discount * moments.weight + 1
    mean = moments.mean .+ delta ./ weight
    sum_sq_dev = discount .* moments.sum_sq_dev .+ delta .* (y .- mean)
    return DiscountedMoments(weight, mean, sum_sq_dev)
end

variance(moments::DiscountedMoments) = moments.sum_sq_dev ./ moments.weight

Base.copy(moments::DiscountedMoments) =
    DiscountedMoments(copy(moments.weight), copy(moments.mean), copy(moments.sum_sq_dev))

"""
    WalnutsAdaptation(; num_warmup=1000, opening=75, target_accept=0.8,
                      step_size=DualAveraging(),
                      step_size_update=default_step_size_update(step_size),
                      mass=LowRankMassAdaptation(num_warmup - opening),
                      max_macro_steps_target=15.0, adapt_min_micro_steps=true,
                      min_micro_steps=1, max_min_micro_steps=typemax(Int),
                      divergence_threshold=1000.0)

Adaptation of [`WalnutsParameters`](@ref) over `num_warmup` iterations (the default mass
adaptation is scheduled for them):

- the logarithm of the step size by the Optimisers.jl rule `step_size` with gradient
  `target_accept - α` (see [`StepSizeAdapter`](@ref)). With `step_size_update = :macro_step`,
  `α` is the acceptance statistic of each macro step; with `:transition`, it is the mean over
  a transition's macro steps, or 0 if a macro step failed. The default is Stan's
  [`DualAveraging`](@ref), updated per transition; walnutpie's is
  [`walnutpie_step_size_rule`](@ref), updated per macro step;
- the inverse mass by `mass`: nutpie's low-rank estimate ([`LowRankMassAdaptation`](@ref),
  the default) or walnutpie's diagonal estimate ([`DiagonalMassAdaptation`](@ref)). An
  inverse mass (a vector holding its diagonal, or a [`LowRankInverseMass`](@ref)) as `mass`
  stays fixed;
- when `adapt_min_micro_steps`, the micro steps per macro step: the mean trajectory size
  divided by `max_macro_steps_target`, rounded, and between `min_micro_steps` and
  `max_min_micro_steps`.

The first `opening` iterations are relaxed: a macro step passes unless the joint log density
drops by more than `divergence_threshold`, without a reversibility check, and the step-size
statistic is `min(1, exp(-ΔH))`. This moves a chain started far from the posterior, where no
step halving meets `max_error`. After the opening, the adaptation restarts (see
[`Walnuts.restart`](@ref)) from the position, step size and inverse mass reached.

walnutpie's adaptation is `WalnutsAdaptation(; opening = 0, step_size =
walnutpie_step_size_rule(), mass = DiagonalMassAdaptation(; skip_unmoved = false))`.

Run it with [`Walnuts.init`](@ref), [`Walnuts.step`](@ref) or [`Walnuts.run`](@ref), and read
the result with [`Walnuts.parameters`](@ref).
"""
struct WalnutsAdaptation{T, R, M}
    target_accept::T
    step_size::R
    step_size_update::Symbol
    mass::M
    max_macro_steps_target::T
    adapt_min_micro_steps::Bool
    min_micro_steps::Int
    max_min_micro_steps::Int
    opening::Int
    divergence_threshold::T
    function WalnutsAdaptation{T, R, M}(
            target_accept, step_size, step_size_update, mass, max_macro_steps_target,
            adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
            divergence_threshold
        ) where {T, R, M}
        0 < target_accept < 1 ||
            throw(ArgumentError("target_accept must be in (0, 1), got $target_accept"))
        step_size isa Optimisers.AbstractRule ||
            throw(ArgumentError("step_size must be an Optimisers.jl rule, got $step_size"))
        step_size_update in (:macro_step, :transition) || throw(
            ArgumentError(
                "step_size_update must be :macro_step or :transition, got " *
                    repr(step_size_update)
            )
        )
        mass isa Union{MassAdaptation, InverseMass} || throw(
            ArgumentError(
                "mass must be a DiagonalMassAdaptation, a LowRankMassAdaptation or an " *
                    "inverse mass, got $mass"
            )
        )
        mass isa InverseMass && check_inverse_mass(mass)
        check_step_size_rule(step_size)
        isfinite(max_macro_steps_target) && max_macro_steps_target > 0 || throw(
            ArgumentError(
                "max_macro_steps_target must be finite and positive, got $max_macro_steps_target"
            )
        )
        min_micro_steps >= 1 ||
            throw(ArgumentError("min_micro_steps must be at least 1, got $min_micro_steps"))
        max_min_micro_steps >= min_micro_steps || throw(
            ArgumentError(
                "max_min_micro_steps must be at least min_micro_steps = $min_micro_steps, " *
                    "got $max_min_micro_steps"
            )
        )
        opening >= 0 || throw(ArgumentError("opening must be nonnegative, got $opening"))
        isfinite(divergence_threshold) && divergence_threshold > 0 || throw(
            ArgumentError(
                "divergence_threshold must be finite and positive, got $divergence_threshold"
            )
        )
        return new{T, R, M}(
            target_accept, step_size, step_size_update, mass, max_macro_steps_target,
            adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
            divergence_threshold
        )
    end
end

function WalnutsAdaptation(
        target_accept, step_size, step_size_update, mass, max_macro_steps_target,
        adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
        divergence_threshold
    )
    T = float(
        promote_type(
            typeof(target_accept), typeof(max_macro_steps_target), typeof(divergence_threshold)
        )
    )
    return WalnutsAdaptation{T, typeof(step_size), typeof(mass)}(
        target_accept, step_size, step_size_update, mass, max_macro_steps_target,
        adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
        divergence_threshold
    )
end

"""
    walnutpie_step_size_rule()

walnutpie's step-size rule, `Decayed(Optimisers.Adam(0.05, (0.8, 0.9), 1e-4); power = 0.5)`.
"""
walnutpie_step_size_rule() = Decayed(Optimisers.Adam(0.05, (0.8, 0.9), 1.0e-4); power = 0.5)

"""
    default_step_size_update(rule)

How often `rule` adapts the step size by default: `:transition` for [`DualAveraging`](@ref)
and `:macro_step` otherwise.
"""
default_step_size_update(rule) = :macro_step
default_step_size_update(::DualAveraging) = :transition

WalnutsAdaptation(;
    num_warmup = 1000, opening = 75, target_accept = 0.8, step_size = DualAveraging(),
    step_size_update = default_step_size_update(step_size),
    mass = LowRankMassAdaptation(num_warmup - opening), max_macro_steps_target = 15.0,
    adapt_min_micro_steps = true, min_micro_steps = 1, max_min_micro_steps = typemax(Int),
    divergence_threshold = 1000.0
) = WalnutsAdaptation(
    target_accept, step_size, step_size_update, mass, max_macro_steps_target,
    adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
    divergence_threshold
)

"""
    DiagonalMassAdaptation(; init_count=4.0, skip_unmoved=true)

walnutpie's adaptation of a diagonal inverse mass: `sqrt(var(θ) / var(∇log p))` from
discounted moments of the draws and their gradients, where the initial inverse mass counts as
`init_count` observations and the discount at iteration `t` (from 0) is
`1 - 1 / (init_count + t)`. With `skip_unmoved`, as in nutpie, the moments skip a draw that
is the starting point of its transition, or within four macro steps of it when a macro step
failed; walnutpie uses every draw.
"""
struct DiagonalMassAdaptation{T}
    init_count::T
    skip_unmoved::Bool
    function DiagonalMassAdaptation{T}(init_count, skip_unmoved) where {T}
        isfinite(init_count) && init_count > 0 ||
            throw(ArgumentError("init_count must be finite and positive, got $init_count"))
        return new{T}(init_count, skip_unmoved)
    end
end

DiagonalMassAdaptation(init_count, skip_unmoved = true) =
    DiagonalMassAdaptation{float(typeof(init_count))}(init_count, skip_unmoved)
DiagonalMassAdaptation(; init_count = 4.0, skip_unmoved = true) =
    DiagonalMassAdaptation(init_count, skip_unmoved)

"""
    moved(info)

Whether a transition's draw moved away from its start, as nutpie judges it: the selected point
is not the start, and is more than four macro steps from it when a macro step failed.
"""
moved(info) = ifelse(
    info.leaf_failed, abs(info.selected_index) > 4, info.selected_index != 0
)

"""
    DiagonalMassState(draw_moments, score_moments)

The discounted moments of the draws and of their gradients behind a diagonal inverse mass.
"""
struct DiagonalMassState{M <: DiscountedMoments}
    draw_moments::M
    score_moments::M
end

Base.copy(ms::DiagonalMassState) =
    DiagonalMassState(copy(ms.draw_moments), copy(ms.score_moments))

"""
    WalnutsAdaptationState

State of a [`WalnutsAdaptation`](@ref): the current position (field `state`, a
[`WalnutsState`](@ref)), the step-size adapter (`step_size`), the mass estimate (`mass`, a
[`DiagonalMassState`](@ref), a [`LowRankMassState`](@ref), or a fixed inverse mass), the
running total and count of
trajectory sizes, and the number of iterations.
"""
struct WalnutsAdaptationState{S <: WalnutsState, A, M, T, I}
    state::S
    step_size::A
    mass::M
    trajectory_size_total::T
    trajectory_count::T
    iteration::I
end

"""
    initial_mass(grad; smoothing=1e-5)

Diagonal mass from the gradient at the initial point, `(1 - smoothing) |grad| + smoothing`.
"""
initial_mass(grad; smoothing = 1.0e-5) = (1 - smoothing) .* abs.(grad) .+ smoothing

"""
    Walnuts.init(adapt::WalnutsAdaptation, ℓ, θ; step_size=1.0, inverse_mass=nothing)

The adaptation state at `θ` of the log density `ℓ` (a LogDensityProblems object with
gradients), starting from `step_size` and `inverse_mass` (ones by default; a vector holding the
diagonal, or a [`LowRankInverseMass`](@ref)). When `adapt.mass` is a fixed inverse mass, that
is the inverse mass and `inverse_mass` must not be given. Returns an [`OpeningState`](@ref)
when `adapt.opening > 0`, and a [`WalnutsAdaptationState`](@ref) otherwise.
"""
function init(adapt::WalnutsAdaptation, ℓ, θ; step_size = 1.0, inverse_mass = nothing)
    state = log_density_state(ℓ, θ)
    if adapt.mass isa InverseMass
        isnothing(inverse_mass) || throw(
            ArgumentError(
                "adapt.mass is a fixed inverse mass, so init takes no inverse_mass"
            )
        )
        inverse_mass = adapt.mass
    end
    inverse_mass = something(inverse_mass, fill!(similar(θ, float(eltype(θ))), 1))
    mass_axes(inverse_mass) == axes(θ) || throw(
        DimensionMismatch(
            "inverse_mass and θ must have the same axes: $(mass_axes(inverse_mass)), $(axes(θ))"
        )
    )
    astate = fresh_adaptation(adapt, state, fresh_step_size(adapt, step_size), inverse_mass)
    return adapt.opening > 0 ? OpeningState(astate, adapt.opening) : astate
end

"""
    OpeningState(astate, remaining)

An adaptation state `astate` with `remaining` iterations of the opening phase left (see
[`WalnutsAdaptation`](@ref)). Stepping through the opening with [`Walnuts.step`](@ref) needs
`remaining` to be an ordinary integer; under Reactant, run the opening with
[`Walnuts.run`](@ref).
"""
struct OpeningState{S <: WalnutsAdaptationState, I}
    astate::S
    remaining::I
end

Base.copy(os::OpeningState) = OpeningState(copy(os.astate), copy(os.remaining))

"""
    Walnuts.restart(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

A new adaptation state for `adapt` at `astate`'s position, step size and inverse mass, with
the step-size adapter, the mass estimate and the trajectory-size statistics started afresh. For
an [`OpeningState`](@ref), this ends the opening.
"""
restart(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState) = fresh_adaptation(
    adapt, astate.state, fresh_step_size(adapt, astate.step_size),
    current_inverse_mass(astate)
)
restart(adapt::WalnutsAdaptation, os::OpeningState) = restart(adapt, os.astate)

fresh_step_size(adapt::WalnutsAdaptation, step_size::Real) =
    StepSizeAdapter(step_size, adapt.step_size; adapt.target_accept)

fresh_step_size(adapt::WalnutsAdaptation, adapter::StepSizeAdapter) = step_size_adapter(
    copy(adapter.log_step_size), adapt.step_size,
    convert(eltype(adapter.log_step_size), adapt.target_accept)
)

function fresh_adaptation(adapt::WalnutsAdaptation, state, step_size, inverse_mass)
    T = typeof(adapt.target_accept)
    mass = fresh_mass(adapt.mass, state.θ, inverse_mass)
    return WalnutsAdaptationState(
        state, step_size, mass, traced(T(2)), traced(T(1)), traced(0)
    )
end

function fresh_mass(adapt::DiagonalMassAdaptation, θ, inverse_mass)
    diagonal = mass_diagonal(inverse_mass)
    count = traced(adapt.init_count)
    return DiagonalMassState(
        discounted_moments(count, zero(diagonal), diagonal),
        discounted_moments(copy(count), zero(diagonal), inv.(diagonal))
    )
end

const MassAdaptation = Union{DiagonalMassAdaptation, LowRankMassAdaptation}
const InverseMass = Union{AbstractVector, LowRankInverseMass}

positive(x) = all(v -> isfinite(v) && v > 0, x)

function check_inverse_mass(inverse_mass)
    ok = inverse_mass isa LowRankInverseMass ?
        positive(inverse_mass.stds) && positive(inverse_mass.vals) &&
        all(isfinite, inverse_mass.vecs) : positive(inverse_mass)
    ok || throw(ArgumentError("a fixed inverse mass must be finite and positive"))
    return inverse_mass
end

function fresh_mass(fixed::InverseMass, θ, inverse_mass)
    mass_axes(fixed) == axes(θ) || throw(
        DimensionMismatch(
            "the fixed inverse mass and θ must have the same axes: " *
                "$(mass_axes(fixed)), $(axes(θ))"
        )
    )
    return copy(fixed)
end

function observe_mass(
        adapt::DiagonalMassAdaptation, ms::DiagonalMassState, iteration, θ, grad, kept
    )
    discount = 1 - 1 / (adapt.init_count + iteration)
    keep = kept | !adapt.skip_unmoved
    return DiagonalMassState(
        select_moments(keep, observe(ms.draw_moments, discount, θ), ms.draw_moments),
        select_moments(keep, observe(ms.score_moments, discount, grad), ms.score_moments)
    )
end

select_moments(condition, a::DiscountedMoments, b::DiscountedMoments) = DiscountedMoments(
    ifelse(condition, a.weight, b.weight), select(condition, a.mean, b.mean),
    select(condition, a.sum_sq_dev, b.sum_sq_dev)
)

current_inverse_mass(astate::WalnutsAdaptationState{<:Any, <:Any, <:DiagonalMassState}) =
    sqrt.(variance(astate.mass.draw_moments) ./ variance(astate.mass.score_moments))
current_inverse_mass(astate::WalnutsAdaptationState{<:Any, <:Any, <:LowRankMassState}) =
    astate.mass.inverse_mass
current_inverse_mass(astate::WalnutsAdaptationState{<:Any, <:Any, <:InverseMass}) =
    astate.mass

observe_mass(::InverseMass, inverse_mass, iteration, θ, grad, kept) = inverse_mass

step_size(astate::WalnutsAdaptationState) = step_size(astate.step_size)

"""
    min_micro_steps(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

`adapt.min_micro_steps`, raised to the mean trajectory size divided by
`adapt.max_macro_steps_target` (rounded half away from zero) when `adapt.adapt_min_micro_steps`,
and at most `adapt.max_min_micro_steps`.
"""
function min_micro_steps(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)
    adapt.adapt_min_micro_steps || return adapt.min_micro_steps
    x = astate.trajectory_size_total / astate.trajectory_count / adapt.max_macro_steps_target
    x = min(x, adapt.max_min_micro_steps)
    return max(adapt.min_micro_steps, unsafe_trunc(Int, round_half_up(x)))
end

"""
    Walnuts.parameters(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

The [`WalnutsParameters`](@ref) of the adaptation's current state, with the adapted step size
(see [`adapted_step_size`](@ref)).
"""
parameters(adapt::WalnutsAdaptation, os::OpeningState) = parameters(adapt, os.astate)

parameters(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState) = WalnutsParameters(
    adapted_step_size(astate.step_size), current_inverse_mass(astate),
    min_micro_steps(adapt, astate)
)

Base.copy(astate::WalnutsAdaptationState) = WalnutsAdaptationState(
    copy(astate.state),
    copy(astate.step_size), copy(astate.mass), copy(astate.trajectory_size_total),
    copy(astate.trajectory_count), copy(astate.iteration)
)

"""
    Walnuts.step(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate)

One adaptation iteration: a transition with the current step size, inverse mass and micro
steps (with `step_size_update = :macro_step`, the step size takes one step per macro step),
then an update of the step size (with `:transition`), the mass and the trajectory-size
estimates with the new draw. For an [`OpeningState`](@ref) the transition is relaxed, and
after the last opening iteration the adaptation restarts. Returns `(astate′, info)`, where
`info` adds the `step_size` and `min_micro_steps` used to the fields of
[`Walnuts.step`](@ref). With a [`LowRankMassAdaptation`](@ref), `astate′` shares `astate`'s
buffers of draws and gradients and updates them in place; `copy(astate)` first to keep
`astate`.
"""
step(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate::WalnutsAdaptationState) =
    adaptation_step(rng, adapt, alg, ℓ, astate, nothing)

function step(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, os::OpeningState)
    astate, info = adaptation_step(rng, adapt, alg, ℓ, os.astate, adapt.divergence_threshold)
    remaining = os.remaining - 1
    remaining > 0 && return OpeningState(astate, remaining), info
    return restart(adapt, astate), info
end

function adaptation_step(rng, adapt, alg, ℓ, astate, divergence_threshold)
    h = step_size(astate)
    micro_steps = min_micro_steps(adapt, astate)
    inv_mass = current_inverse_mass(astate)
    if adapt.step_size_update === :macro_step
        state, step_size_state, info = transition(
            rng, alg, ℓ, inv_mass, h, micro_steps, astate.state, astate.step_size;
            divergence_threshold
        )
    else
        state, _, info = transition(
            rng, alg, ℓ, inv_mass, h, micro_steps, astate.state, NoAdaptation();
            divergence_threshold
        )
        α = ifelse(info.leaf_failed, zero(info.accept_stat), info.accept_stat)
        step_size_state = update(astate.step_size, α)
    end
    mass = observe_mass(
        adapt.mass, astate.mass, astate.iteration, state.θ, state.grad, moved(info)
    )
    trajectory_size_total = astate.trajectory_size_total + info.trajectory_size
    astate = WalnutsAdaptationState(
        state, step_size_state, mass, trajectory_size_total, astate.trajectory_count + 1,
        astate.iteration + 1
    )
    return astate, merge(info, (; step_size = h, min_micro_steps = micro_steps))
end

function adaptation_trace(alg, θ, n)
    iterations = Base.OneTo(n)
    return (;
        positions = similar(θ, (axes(θ, 1), iterations)), info_vectors(alg, θ, iterations)...,
        step_size = similar(θ, iterations), min_micro_steps = similar(θ, Int, iterations),
    )
end

"""
    Walnuts.run(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate, n)

`n` adaptation iterations in one loop (one compiled program under Reactant). For an
[`OpeningState`](@ref), the remaining opening iterations run in a first loop, the adaptation
restarts, and the rest run in a second loop; `n` must be at least `adapt.opening`. Returns
`(astate′, trace)` with one column of `trace.positions` and one element of each other field
per iteration, for the `info` fields of the adaptation's [`Walnuts.step`](@ref).
"""
function run(
        rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate::WalnutsAdaptationState,
        n::Integer
    )
    trace = adaptation_trace(alg, astate.state.θ, n)
    astate, _ = adaptation_loop!(trace, rng, adapt, alg, ℓ, copy(astate), traced(0), n, nothing)
    return astate, trace
end

function run(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, os::OpeningState, n::Integer)
    # Under Reactant `os.remaining` is traced; `init` and `step` keep it at most `opening`.
    remaining = os.remaining isa Integer ? os.remaining : adapt.opening
    n >= remaining || throw(
        ArgumentError(
            "Walnuts.run must cover the opening: n = $n is less than its $remaining remaining " *
                "iterations"
        )
    )
    trace = adaptation_trace(alg, os.astate.state.θ, n)
    astate, i = adaptation_loop!(
        trace, rng, adapt, alg, ℓ, copy(os.astate), traced(0), copy(os.remaining),
        adapt.divergence_threshold
    )
    astate, _ = adaptation_loop!(
        trace, rng, adapt, alg, ℓ, restart(adapt, astate), i, n, nothing
    )
    return astate, trace
end

"""
Adaptation iterations from number `i` up to `stop`, recorded in `trace`, with macro steps
relaxed by `divergence_threshold` (or not, for `nothing`). Returns the state and `stop`.
"""
function adaptation_loop!(trace, rng, adapt, alg, ℓ, astate, i, stop, divergence_threshold)
    @trace track_numbers = false while i < stop
        i += 1
        astate, info = adaptation_step(rng, adapt, alg, ℓ, astate, divergence_threshold)
        record!(trace, i, astate.state.θ, info)
    end
    return astate, i
end

"""
    Walnuts.converged(adapt::WalnutsAdaptation, astates; step_size_tol=0.1, mass_tol=1.0)

Whether chains' adaptations agree, as in walnutpie: every chain's step size is within relative
distance `step_size_tol` of the geometric mean step size, and every chain's diagonal mass (the
inverse of the diagonal of its inverse mass) is within relative L2 distance `mass_tol` of the
elementwise geometric mean mass.
"""
function converged(adapt::WalnutsAdaptation, astates; step_size_tol = 0.1, mass_tol = 1.0)
    params = [parameters(adapt, a) for a in astates]
    log_steps = [log(p.step_size) for p in params]
    log_masses = [-log.(Array(mass_diagonal(p.inverse_mass))) for p in params]
    mean_step = exp(sum(log_steps) / length(log_steps))
    mean_mass = exp.(sum(log_masses) ./ length(log_masses))
    step_diff = maximum(abs(exp(s) - mean_step) / mean_step for s in log_steps)
    mass_diff = maximum(norm((exp.(m) .- mean_mass) ./ mean_mass) for m in log_masses)
    return step_diff <= step_size_tol && mass_diff <= mass_tol
end
