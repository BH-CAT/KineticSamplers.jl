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
    WalnutsAdaptation(num_warmup; opening=75, target_accept=0.8,
                      step_size_rule=DualAveraging(),
                      step_size_update=default_step_size_update(step_size_rule),
                      mass=LowRankMassAdaptation(),
                      max_macro_steps_target=15.0, adapt_min_micro_steps=true,
                      min_micro_steps=1, max_min_micro_steps=typemax(Int),
                      opening_logp_drop=1000.0,
                      restart_step_size=false)

Adaptation of [`WalnutsParameters`](@ref) over `num_warmup` iterations, the opening included;
a [`LowRankMassAdaptation`](@ref) or [`HistoryMassAdaptation`](@ref) `mass` is scheduled for the
`num_warmup - opening` iterations after it:

- the logarithm of the step size by the Optimisers.jl rule `step_size_rule` with gradient
  `target_accept - α`. With `step_size_update = :macro_step`,
  `α` is the acceptance statistic of each macro step; with `:transition`, it is the mean over
  a transition's macro steps, or 0 if a macro step failed. The default is Stan's
  [`DualAveraging`](@ref), updated per transition; walnutpie's is
  [`walnutpie_step_size_rule`](@ref), updated per macro step;
- the inverse mass by `mass`: nutpie's low-rank estimate ([`LowRankMassAdaptation`](@ref),
  the default), the same estimate from the recent warmup history
  ([`HistoryMassAdaptation`](@ref)), that estimate with its store and fits on the host
  ([`HostMassAdaptation`](@ref)), or walnutpie's diagonal estimate
  ([`DiagonalMassAdaptation`](@ref)). An
  inverse mass (a vector holding its diagonal, or a [`LowRankInverseMass`](@ref)) as `mass`
  stays fixed;
- when `adapt_min_micro_steps`, the micro steps per macro step: the mean trajectory size
  divided by `max_macro_steps_target`, rounded, and between `min_micro_steps` and
  `max_min_micro_steps`.

The first `opening` iterations are relaxed: a macro step passes unless the joint log density
drops by more than `opening_logp_drop`, without a reversibility check, and the step-size
statistic is `min(1, exp(-ΔH))`. This moves a chain started far from the posterior, where no
step halving meets `max_error`. The opening uses Euclidean dynamics whatever the `dynamics` of
the [`WALNUTS`](@ref) sampler. After it, the adaptation starts afresh from the position,
step size and inverse mass reached, with the step size scaled by `√d` for isokinetic dynamics;
the initial step size is therefore a Euclidean one when `opening > 0`.

With `restart_step_size`, the step-size adapter restarts from the current step size once the
mass estimate stops changing (the last `final_fraction` of a [`LowRankMassAdaptation`](@ref),
or after the last fit of a [`HistoryMassAdaptation`](@ref)),
as Stan restarts dual averaging after each metric update, so the adapted step size reflects
only the final inverse mass. This helps when the estimate changes late in warmup; when it
settles early, the shorter average tends to give a smaller step size than needed.

walnutpie's adaptation is `WalnutsAdaptation(num_warmup; opening = 0, step_size_rule =
walnutpie_step_size_rule(), mass = DiagonalMassAdaptation(; skip_unmoved = false))`.

Run all `num_warmup` iterations with [`KineticSamplers.warmup`](@ref), or drive them with
[`KineticSamplers.init`](@ref), [`KineticSamplers.kernel_step`](@ref) or [`KineticSamplers.run`](@ref)
and read the result with [`KineticSamplers.parameters`](@ref).
"""
struct WalnutsAdaptation{T, R, M}
    num_warmup::Int
    target_accept::T
    step_size_rule::R
    step_size_update::Symbol
    mass::M
    max_macro_steps_target::T
    adapt_min_micro_steps::Bool
    min_micro_steps::Int
    max_min_micro_steps::Int
    opening::Int
    opening_logp_drop::T
    restart_step_size::Bool
    function WalnutsAdaptation{T, R, M}(
            num_warmup, target_accept, step_size_rule, step_size_update, mass, max_macro_steps_target,
            adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
            opening_logp_drop, restart_step_size
        ) where {T, R, M}
        check_target_accept(target_accept)
        check_step_size_rule(step_size_rule)
        mass isa HostMassAdaptation || check_mass(mass)
        step_size_update in (:macro_step, :transition) || throw(
            ArgumentError(
                "step_size_update must be :macro_step or :transition, got " *
                    repr(step_size_update)
            )
        )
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
        num_warmup >= max(opening, 1) || throw(
            ArgumentError(
                "num_warmup must be at least 1 and cover the opening ($opening iterations), " *
                    "got $num_warmup"
            )
        )
        isfinite(opening_logp_drop) && opening_logp_drop > 0 || throw(
            ArgumentError(
                "opening_logp_drop must be finite and positive, got $opening_logp_drop"
            )
        )
        mass = scheduled_mass(mass, num_warmup - opening)
        return new{T, R, M}(
            num_warmup, target_accept, step_size_rule, step_size_update, mass, max_macro_steps_target,
            adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
            opening_logp_drop, restart_step_size
        )
    end
end

"""
    walnutpie_step_size_rule()

walnutpie's step-size rule: `Optimisers.Adam(0.05, (0.8, 0.9), 1e-4)` with its update at
step `t` scaled by `1/√t`.
"""
walnutpie_step_size_rule() = Decayed(Optimisers.Adam(0.05, (0.8, 0.9), 1.0e-4); power = 0.5)

"""
    default_step_size_update(rule)

How often `rule` adapts the step size by default: `:transition` for [`DualAveraging`](@ref)
and `:macro_step` otherwise.
"""
default_step_size_update(rule) = :macro_step
default_step_size_update(::DualAveraging) = :transition

function WalnutsAdaptation(
        num_warmup::Integer; opening = 75, target_accept = 0.8, step_size_rule = DualAveraging(),
        step_size_update = default_step_size_update(step_size_rule),
        mass = LowRankMassAdaptation(), max_macro_steps_target = 15.0,
        adapt_min_micro_steps = true, min_micro_steps = 1, max_min_micro_steps = typemax(Int),
        opening_logp_drop = 1000.0, restart_step_size = false
    )
    T = float(
        promote_type(
            typeof(target_accept), typeof(max_macro_steps_target), typeof(opening_logp_drop)
        )
    )
    return WalnutsAdaptation{T, typeof(step_size_rule), typeof(mass)}(
        num_warmup, target_accept, step_size_rule, step_size_update, mass, max_macro_steps_target,
        adapt_min_micro_steps, min_micro_steps, max_min_micro_steps, opening,
        opening_logp_drop, restart_step_size
    )
end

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

DiagonalMassAdaptation(; init_count = 4.0, skip_unmoved = true) =
    DiagonalMassAdaptation{float(typeof(init_count))}(init_count, skip_unmoved)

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
`WalnutsState`), the step-size adapter (`step_size`), the mass estimate (`mass`, a
`DiagonalMassState`, a `LowRankMassState`, a `HistoryMassState`, or
a fixed inverse mass), the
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

chain_state(astate::WalnutsAdaptationState) = chain_state(astate.state)

"""
    initial_mass(grad; smoothing=1e-5)

Diagonal mass from the gradient at the initial point, `(1 - smoothing) |grad| + smoothing`.
"""
initial_mass(grad; smoothing = 1.0e-5) = (1 - smoothing) .* abs.(grad) .+ smoothing

"""
    KineticSamplers.init(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, θ; step_size=1.0,
                 inverse_mass=nothing)

The adaptation state at `θ` of the log density `ℓ` (a LogDensityProblems object with
gradients), starting from `step_size` and `inverse_mass` (ones by default; a vector holding the
diagonal, or a [`LowRankInverseMass`](@ref)). When `adapt.mass` is a fixed inverse mass, that
is the inverse mass and `inverse_mass` must not be given. With `adapt.opening > 0`, the
state starts in the opening.
"""
function init(
        rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, θ; step_size = 1.0, inverse_mass = nothing
    )
    state = log_density_state(ℓ, θ)
    inverse_mass = initial_inverse_mass(adapt.mass, inverse_mass, θ)
    astate = fresh_adaptation(adapt, state, fresh_step_size(adapt, step_size), inverse_mass)
    return adapt.opening > 0 ? OpeningState(astate, adapt.opening) : astate
end

"""
    OpeningState(astate, remaining)

An adaptation state `astate` with `remaining` iterations of the opening phase left (see
[`WalnutsAdaptation`](@ref)). Stepping through the opening with [`KineticSamplers.kernel_step`](@ref)
needs `remaining` to be an ordinary integer; under Reactant, run the opening with
[`KineticSamplers.run`](@ref).
"""
struct OpeningState{S <: WalnutsAdaptationState, I}
    astate::S
    remaining::I
end

Base.copy(os::OpeningState) = OpeningState(copy(os.astate), copy(os.remaining))

"""
    KineticSamplers.restart(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

A new adaptation state for `adapt` at `astate`'s position, step size and inverse mass, with
the step-size adapter, the mass estimate and the trajectory-size statistics started afresh. For
an `OpeningState`, this ends the opening.
"""
restart(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState) = fresh_adaptation(
    adapt, astate.state, fresh_step_size(adapt, astate.step_size),
    current_inverse_mass(astate)
)
restart(adapt::WalnutsAdaptation, os::OpeningState) = restart(adapt, os.astate)

fresh_step_size(adapt, step_size::Real) =
    StepSizeAdapter(step_size, adapt.step_size_rule; adapt.target_accept)

fresh_step_size(adapt, adapter::StepSizeAdapter) = step_size_adapter(
    copy(adapter.log_step_size), adapt.step_size_rule,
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

const MassAdaptation =
    Union{DiagonalMassAdaptation, LowRankMassAdaptation, HistoryMassAdaptation}
const InverseMass = Union{AbstractVector, LowRankInverseMass}

positive(x) = all(v -> isfinite(v) && v > 0, x)

check_target_accept(target_accept) = 0 < target_accept < 1 ||
    throw(ArgumentError("target_accept must be in (0, 1), got $target_accept"))

function check_mass(mass)
    mass isa Union{MassAdaptation, InverseMass} || throw(
        ArgumentError(
            "mass must be a DiagonalMassAdaptation, a LowRankMassAdaptation, a " *
                "HistoryMassAdaptation or an inverse mass, got $mass"
        )
    )
    mass isa InverseMass && check_inverse_mass(mass)
    return mass
end

"""
    scheduled_mass(mass, num_warmup)

`mass` with its schedule set for `num_warmup` warmup iterations; a mass without a schedule (a
fixed inverse mass or a [`DiagonalMassAdaptation`](@ref)) as is.
"""
scheduled_mass(mass, num_warmup) = mass

check_schedule_length(mass, num_warmup) = num_warmup >= 1 || throw(
    ArgumentError(
        "the adaptation leaves $num_warmup warmup iterations for its " *
            "$(nameof(typeof(mass))), which needs at least 1"
    )
)

check_scheduled(mass) = mass.num_warmup >= 1 || throw(
    ArgumentError(
        "this $(nameof(typeof(mass))) has no schedule; pass it as the mass of a " *
            "WalnutsAdaptation, IsokineticAdaptation or PooledAdaptation, which sets it"
    )
)

# `x` with the fields named in `changes` replaced.
with_fields(x::T, changes::NamedTuple) where {T} =
    T(map(name -> get(changes, name, getfield(x, name)), fieldnames(T))...)

"""
The inverse mass an adaptation with `mass` starts from: `mass` if it is fixed (then
`inverse_mass` must be `nothing`), otherwise `inverse_mass`, by default ones.
"""
function initial_inverse_mass(mass, inverse_mass, θ)
    if mass isa InverseMass
        isnothing(inverse_mass) || throw(
            ArgumentError("adapt.mass is a fixed inverse mass, so init takes no inverse_mass")
        )
        inverse_mass = mass
    end
    inverse_mass = something(inverse_mass, fill!(similar(θ, float(eltype(θ))), 1))
    mass_axes(inverse_mass) == axes(θ) || throw(
        DimensionMismatch(
            "inverse_mass and θ must have the same axes: $(mass_axes(inverse_mass)), $(axes(θ))"
        )
    )
    return inverse_mass
end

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

current_inverse_mass(astate::WalnutsAdaptationState) = mass_estimate(astate.mass)

mass_estimate(ms::DiagonalMassState) =
    sqrt.(variance(ms.draw_moments) ./ variance(ms.score_moments))
mass_estimate(ms::LowRankMassState) = ms.inverse_mass
mass_estimate(inverse_mass::InverseMass) = inverse_mass

# The last iteration whose draw can change the estimate of `mass`, or `nothing` if every draw
# can.
mass_freeze_iteration(la::LowRankMassAdaptation) = la.final_start - 1
mass_freeze_iteration(mass) = nothing

"""
`adapter`, restarted from its current step size after the last iteration that can change the
estimate of `mass`, when `adapt.restart_step_size`.
"""
function restart_at_frozen_mass(adapt, mass, adapter, iteration)
    freeze = mass_freeze_iteration(mass)
    adapt.restart_step_size && !isnothing(freeze) || return adapter
    return select_adapter(iteration == freeze, fresh_step_size(adapt, adapter), adapter)
end

# Keeps `b`'s rule and target, which are traced when `b` is.
select_adapter(condition, a::StepSizeAdapter, b::StepSizeAdapter) = StepSizeAdapter(
    select(condition, a.log_step_size, b.log_step_size), b.rule,
    select_tree(condition, a.state, b.state), b.target_accept
)

select_tree(condition, a::AbstractArray, b::AbstractArray) = select(condition, a, b)
select_tree(condition, a::Number, b::Number) = ifelse(condition, a, b)
select_tree(condition, a::Union{Tuple, NamedTuple}, b::Union{Tuple, NamedTuple}) =
    map((x, y) -> select_tree(condition, x, y), a, b)

observe_mass(::InverseMass, inverse_mass, iteration, θ, grad, kept) = inverse_mass
observe_mass(::MassAdaptation, inverse_mass::InverseMass, iteration, θ, grad, kept) = inverse_mass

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
    raised = max(adapt.min_micro_steps, unsafe_trunc(Int, round_half_up(x)))
    return min(raised, adapt.max_min_micro_steps)
end

"""
    KineticSamplers.parameters(adapt::WalnutsAdaptation, astate)

The [`WalnutsParameters`](@ref) of the adaptation state `astate`, with the adapted step size:
the averaged iterate for [`DualAveraging`](@ref), and the current step size for other rules.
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
    KineticSamplers.kernel_step(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, astate)

One adaptation iteration: a transition with the current step size, inverse mass and micro
steps (with `step_size_update = :macro_step`, the step size takes one step per macro step),
then an update of the step size (with `:transition`), the mass and the trajectory-size
estimates with the new draw. During the opening the transition is relaxed, and
after the last opening iteration the adaptation restarts. Returns `(astate′, info)`, where
`info` adds the `step_size` and `min_micro_steps` used to the fields of
[`KineticSamplers.kernel_step`](@ref). With a [`LowRankMassAdaptation`](@ref), `astate′` shares
`astate`'s buffers of draws and gradients and updates them in place; `copy(astate)` first to
keep `astate`.
"""
kernel_step(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, astate::WalnutsAdaptationState) =
    adaptation_step(rng, ℓ, adapt, alg, astate, nothing)

function kernel_step(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, os::OpeningState)
    astate, info = adaptation_step(
        rng, ℓ, adapt, opening_algorithm(alg), os.astate, adapt.opening_logp_drop
    )
    remaining = os.remaining - 1
    remaining > 0 && return OpeningState(astate, remaining), info
    return end_opening(adapt, alg, astate), info
end

"""
The opening runs Euclidean dynamics, which move a chain started far from the posterior where
isokinetic steps fail: `alg` with Euclidean dynamics.
"""
opening_algorithm(alg::WALNUTS{T, R, EuclideanDynamics}) where {T, R} = alg
opening_algorithm(alg::WALNUTS{T, R, D, U, S}) where {T, R, D, U, S} =
    WALNUTS{T, R, EuclideanDynamics, U, S}(
    alg.max_error, alg.max_step_halvings, alg.max_depth, alg.uturn, alg.min_depth,
    alg.step_selection, EuclideanDynamics()
)

"""
The adaptation restarted after the opening for `alg`. An isokinetic step is a distance in the
whitened coordinates, about `√d` times a Euclidean step, so the step size is scaled by `√d`.
"""
end_opening(adapt, alg::WALNUTS{T, R, EuclideanDynamics}, astate) where {T, R} =
    restart(adapt, astate)

function end_opening(adapt, alg::WALNUTS, astate)
    adapter = astate.step_size
    log_scale = log(sqrt(oftype(float(adapt.target_accept), length(astate.state.θ))))
    scaled = StepSizeAdapter(
        adapter.log_step_size .+ log_scale, adapter.rule, adapter.state, adapter.target_accept
    )
    return restart(
        adapt, WalnutsAdaptationState(
            astate.state, scaled, astate.mass, astate.trajectory_size_total,
            astate.trajectory_count, astate.iteration
        )
    )
end

function adaptation_step(rng, ℓ, adapt, alg, astate, opening_logp_drop)
    h = step_size(astate)
    micro_steps = min_micro_steps(adapt, astate)
    inv_mass = current_inverse_mass(astate)
    if adapt.step_size_update === :macro_step
        state, step_size_state, info = transition(
            rng, ℓ, alg, inv_mass, h, micro_steps, astate.state, astate.step_size;
            opening_logp_drop
        )
    else
        state, _, info = transition(
            rng, ℓ, alg, inv_mass, h, micro_steps, astate.state, NoAdaptation();
            opening_logp_drop
        )
        α = ifelse(info.leaf_failed, zero(info.accept_stat), info.accept_stat)
        step_size_state = update(astate.step_size, α)
    end
    mass = observe_mass(
        adapt.mass, astate.mass, astate.iteration, state.θ, state.grad, moved(info)
    )
    step_size_state =
        restart_at_frozen_mass(adapt, adapt.mass, step_size_state, astate.iteration)
    trajectory_size_total = astate.trajectory_size_total + info.trajectory_size
    info = merge(
        info, (; step_size = h, min_micro_steps = micro_steps),
        mass_info(adapt.mass, astate.iteration, state, info)
    )
    astate = WalnutsAdaptationState(
        state, step_size_state, mass, trajectory_size_total, astate.trajectory_count + 1,
        astate.iteration + 1
    )
    return astate, info
end

adaptation_vectors(adapt::WalnutsAdaptation, θ, indices) = (;
    min_micro_steps = similar(θ, Int, indices), mass_vectors(adapt.mass, θ, indices)...,
)

"""
    KineticSamplers.run(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, astate, n)

`n` adaptation iterations in one loop (one compiled program under Reactant). During the
opening, the remaining opening iterations run in a first loop, the adaptation
restarts, and the rest run in a second loop. A run with fewer iterations than the opening has
left stays in the opening, which needs `astate.remaining` to be an ordinary integer; under
Reactant with `remaining` traced, `n` must be at least `adapt.opening`. Returns
`(astate′, trace)` with one column of `trace.positions` and one element of each other field
per iteration: `trace.logp` holds the log density at each position, and the other fields are
the `info` fields of the adaptation's [`KineticSamplers.kernel_step`](@ref). A compiled run reuses
`astate`'s buffers for `astate′`, so `astate` cannot be used after the call.
"""
function run(
        rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, astate::WalnutsAdaptationState,
        n::Integer
    )
    trace = adaptation_trace(adapt, alg, astate.state.θ, n)
    astate, _ = record_steps!(trace, adaptation_advance(rng, ℓ, adapt, alg, nothing), working_copy(astate), traced(0), n)
    return astate, trace
end

function run(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, os::OpeningState, n::Integer)
    trace = adaptation_trace(adapt, alg, os.astate.state.θ, n)
    opening = adaptation_advance(
        rng, ℓ, adapt, opening_algorithm(alg), adapt.opening_logp_drop
    )
    if os.remaining isa Integer && n < os.remaining
        astate, _ = record_steps!(trace, opening, working_copy(os.astate), traced(0), n)
        return OpeningState(astate, os.remaining - n), trace
    end
    # Under Reactant `os.remaining` is traced; `init` and `kernel_step` keep it at most `opening`.
    remaining = os.remaining isa Integer ? os.remaining : adapt.opening
    n >= remaining || throw(
        ArgumentError(
            "KineticSamplers.run must cover the opening: n = $n is less than its " *
                "$remaining remaining iterations"
        )
    )
    astate, i = record_steps!(trace, opening, working_copy(os.astate), traced(0), copy(os.remaining))
    astate, _ = record_steps!(
        trace, adaptation_advance(rng, ℓ, adapt, alg, nothing), end_opening(adapt, alg, astate),
        i, n
    )
    return astate, trace
end

# Adaptation iterations with macro steps relaxed by `opening_logp_drop` (or not, for `nothing`).
adaptation_advance(rng, ℓ, adapt, alg, opening_logp_drop) =
    astate -> adaptation_step(rng, ℓ, adapt, alg, astate, opening_logp_drop)

"""
    KineticSamplers.warmup(rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, θ; step_size=1.0,
                   inverse_mass=nothing)

The `adapt.num_warmup` iterations of `adapt` from `θ`: [`KineticSamplers.init`](@ref) with
`step_size` and `inverse_mass`, then one [`KineticSamplers.run`](@ref). Returns
`(state, params, trace)`: the [`WalnutsState`](@ref) reached, the
[`WalnutsParameters`](@ref) to sample with, and the trace of the run, whose first
`adapt.opening` iterations are the opening. Throws for a [`HostMassAdaptation`](@ref), which
fits between runs (see [`refit!`](@ref)).
"""
function warmup(
        rng, ℓ, adapt::WalnutsAdaptation, alg::WALNUTS, θ; step_size = 1.0, inverse_mass = nothing
    )
    adapt.mass isa HostMassAdaptation && throw(
        ArgumentError(
            "warmup cannot fit a HostMassAdaptation; call KineticSamplers.run in runs that end at each fit, with refit! between them"
        )
    )
    astate = init(rng, ℓ, adapt, alg, θ; step_size, inverse_mass)
    astate, trace = run(rng, ℓ, adapt, alg, astate, adapt.num_warmup)
    return astate.state, parameters(adapt, astate), trace
end

"""
    KineticSamplers.converged(adapt::WalnutsAdaptation, astates; step_size_tol=0.1, mass_tol=1.0)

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
