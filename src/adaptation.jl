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
    WalnutsAdaptation(; target_accept=0.8, step_size_adaptation=:adam, learning_rate=0.05,
                      beta=(0.8, 0.9), epsilon=1e-4, learning_rate_decay=0.5,
                      mass_init_count=4.0, low_rank=nothing, max_macro_steps_target=15.0,
                      adapt_mass=true, adapt_min_micro_steps=true, min_micro_steps=1,
                      divergence_threshold=nothing)

Adaptation of [`WalnutsParameters`](@ref). The defaults follow walnutpie:

- the step size, with `step_size_adaptation = :adam`, by Adam on its logarithm, one step per
  macro step with gradient `target_accept - α`, learning rate
  `learning_rate / t^learning_rate_decay` at step `t`, and Adam's `beta` and `epsilon` (see
  [`AdamStepSize`](@ref)). With `step_size_adaptation = :dual_averaging`, by Stan's dual
  averaging (see [`DualAveragingStepSize`](@ref)), one step per transition with the mean
  acceptance statistic of its macro steps, or 0 if a macro step failed; the adapted step
  size is then the averaged iterate;
- when `adapt_mass`, the diagonal inverse mass `sqrt(var(θ) / var(∇log p))` from discounted
  moments of the draws and their gradients, where the initial mass counts as
  `mass_init_count` observations and the discount at iteration `t` (from 0) is
  `1 - 1 / (mass_init_count + t)`. With a [`LowRankMassAdaptation`](@ref) as `low_rank`, a
  [`LowRankInverseMass`](@ref) estimated from windows of draws and gradients instead;
- when `adapt_min_micro_steps`, the micro steps per macro step: the mean trajectory size
  divided by `max_macro_steps_target`, rounded, and at least `min_micro_steps`.

With a numeric `divergence_threshold`, every macro step during adaptation is relaxed: it
passes unless the joint log density drops by more than `divergence_threshold`, without a
reversibility check, and the step-size statistic is `min(1, exp(-ΔH))`. Such an opening phase
moves a chain started far from the posterior quickly; follow it with
[`Walnuts.restart`](@ref) and an adaptation without `divergence_threshold`.

Run it with [`Walnuts.init`](@ref), [`Walnuts.step`](@ref) or [`Walnuts.run`](@ref), and read
the result with [`Walnuts.parameters`](@ref).
"""
struct WalnutsAdaptation{T, L}
    target_accept::T
    step_size_adaptation::Symbol
    learning_rate::T
    beta::Tuple{T, T}
    epsilon::T
    learning_rate_decay::T
    mass_init_count::T
    low_rank::L
    max_macro_steps_target::T
    adapt_mass::Bool
    adapt_min_micro_steps::Bool
    min_micro_steps::Int
    divergence_threshold::Union{Nothing, T}
    function WalnutsAdaptation{T, L}(
            target_accept, step_size_adaptation, learning_rate, beta, epsilon,
            learning_rate_decay, mass_init_count, low_rank, max_macro_steps_target,
            adapt_mass, adapt_min_micro_steps, min_micro_steps, divergence_threshold
        ) where {T, L}
        0 < target_accept < 1 ||
            throw(ArgumentError("target_accept must be in (0, 1), got $target_accept"))
        step_size_adaptation in (:adam, :dual_averaging) || throw(
            ArgumentError(
                "step_size_adaptation must be :adam or :dual_averaging, got " *
                    repr(step_size_adaptation)
            )
        )
        isfinite(mass_init_count) && mass_init_count > 0 || throw(
            ArgumentError(
                "mass_init_count must be finite and positive, got $mass_init_count"
            )
        )
        isnothing(low_rank) || adapt_mass ||
            throw(ArgumentError("low_rank needs adapt_mass = true"))
        isfinite(max_macro_steps_target) && max_macro_steps_target > 0 || throw(
            ArgumentError(
                "max_macro_steps_target must be finite and positive, got $max_macro_steps_target"
            )
        )
        min_micro_steps >= 1 ||
            throw(ArgumentError("min_micro_steps must be at least 1, got $min_micro_steps"))
        isnothing(divergence_threshold) || divergence_threshold > 0 || throw(
            ArgumentError(
                "divergence_threshold must be positive or nothing, got $divergence_threshold"
            )
        )
        return new{T, L}(
            target_accept, step_size_adaptation, learning_rate, beta, epsilon,
            learning_rate_decay, mass_init_count, low_rank, max_macro_steps_target,
            adapt_mass, adapt_min_micro_steps, min_micro_steps, divergence_threshold
        )
    end
end

function WalnutsAdaptation(
        target_accept, step_size_adaptation, learning_rate, beta, epsilon,
        learning_rate_decay, mass_init_count, low_rank, max_macro_steps_target, adapt_mass,
        adapt_min_micro_steps, min_micro_steps, divergence_threshold
    )
    T = float(
        promote_type(
            typeof(target_accept), typeof(learning_rate), eltype(beta),
            typeof(epsilon), typeof(learning_rate_decay),
            typeof(mass_init_count), typeof(max_macro_steps_target),
            typeof(something(divergence_threshold, target_accept))
        )
    )
    return WalnutsAdaptation{T, typeof(low_rank)}(
        target_accept, step_size_adaptation, learning_rate, beta, epsilon,
        learning_rate_decay, mass_init_count, low_rank, max_macro_steps_target, adapt_mass,
        adapt_min_micro_steps, min_micro_steps, divergence_threshold
    )
end

WalnutsAdaptation(;
    target_accept = 0.8, step_size_adaptation = :adam, learning_rate = 0.05,
    beta = (0.8, 0.9), epsilon = 1.0e-4, learning_rate_decay = 0.5, mass_init_count = 4.0,
    low_rank = nothing, max_macro_steps_target = 15.0, adapt_mass = true,
    adapt_min_micro_steps = true, min_micro_steps = 1, divergence_threshold = nothing
) = WalnutsAdaptation(
    target_accept, step_size_adaptation, learning_rate, beta, epsilon,
    learning_rate_decay, mass_init_count, low_rank, max_macro_steps_target, adapt_mass,
    adapt_min_micro_steps, min_micro_steps, divergence_threshold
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
[`DiagonalMassState`](@ref) or [`LowRankMassState`](@ref)), the running total and count of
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
    Walnuts.init(adapt::WalnutsAdaptation, ℓ, θ; step_size=1.0, inverse_mass=ones)

The adaptation state at `θ` of the log density `ℓ` (a LogDensityProblems object with
gradients), starting from `step_size` and the diagonal `inverse_mass`.
"""
function init(
        adapt::WalnutsAdaptation, ℓ, θ; step_size = 1.0,
        inverse_mass = fill!(similar(θ, float(eltype(θ))), 1)
    )
    state = log_density_state(ℓ, θ)
    axes(inverse_mass) == axes(θ) || throw(
        DimensionMismatch(
            "inverse_mass and θ must have the same axes: $(axes(inverse_mass)), $(axes(θ))"
        )
    )
    return fresh_adaptation(adapt, state, fresh_step_size(adapt, step_size), inverse_mass)
end

"""
    Walnuts.restart(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

A new adaptation state for `adapt` at `astate`'s position, step size and inverse mass, with
the step-size adapter, the mass estimate and the trajectory-size statistics started afresh.
"""
restart(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState) = fresh_adaptation(
    adapt, astate.state, fresh_step_size(adapt, astate.step_size),
    current_inverse_mass(astate)
)

function fresh_step_size(adapt::WalnutsAdaptation, step_size::Real)
    log_step_size = fill(log(float(step_size)), 1)
    adapt.step_size_adaptation === :adam && return fresh_adam(adapt, log_step_size)
    return fresh_dual_averaging(adapt, step_size)
end

function fresh_step_size(adapt::WalnutsAdaptation, adam::AdamStepSize)
    adapt.step_size_adaptation === :adam && return fresh_adam(adapt, copy(adam.log_step_size))
    return fresh_dual_averaging(adapt, step_size(adam))
end

function fresh_step_size(adapt::WalnutsAdaptation, da::DualAveragingStepSize)
    adapt.step_size_adaptation === :dual_averaging &&
        return fresh_dual_averaging(adapt, step_size(da))
    return fresh_adam(adapt, copy(da.log_step_size))
end

function fresh_adam(adapt::WalnutsAdaptation, log_step_size)
    T = typeof(adapt.target_accept)
    rule = Optimisers.Adam(one(T), adapt.beta, adapt.epsilon)
    return AdamStepSize(
        log_step_size, Optimisers.init(rule, log_step_size), rule, zero(T),
        adapt.target_accept, adapt.learning_rate, adapt.learning_rate_decay
    )
end

fresh_dual_averaging(adapt::WalnutsAdaptation, step_size) =
    DualAveragingStepSize(step_size; adapt.target_accept)

function fresh_adaptation(adapt::WalnutsAdaptation, state, step_size, inverse_mass)
    T = typeof(adapt.target_accept)
    mass = fresh_mass(something(adapt.low_rank, adapt), state.θ, inverse_mass)
    return WalnutsAdaptationState(state, step_size, mass, T(2), T(1), 0)
end

function fresh_mass(adapt::WalnutsAdaptation, θ, inverse_mass)
    diagonal = mass_diagonal(inverse_mass)
    return DiagonalMassState(
        discounted_moments(adapt.mass_init_count, zero(diagonal), diagonal),
        discounted_moments(adapt.mass_init_count, zero(diagonal), inv.(diagonal))
    )
end

function observe_mass(adapt::WalnutsAdaptation, ms::DiagonalMassState, iteration, θ, grad)
    discount = 1 - 1 / (adapt.mass_init_count + iteration)
    return DiagonalMassState(
        observe(ms.draw_moments, discount, θ), observe(ms.score_moments, discount, grad)
    )
end

current_inverse_mass(astate::WalnutsAdaptationState{<:Any, <:Any, <:DiagonalMassState}) =
    sqrt.(variance(astate.mass.draw_moments) ./ variance(astate.mass.score_moments))
current_inverse_mass(astate::WalnutsAdaptationState{<:Any, <:Any, <:LowRankMassState}) =
    astate.mass.inverse_mass

step_size(astate::WalnutsAdaptationState) = step_size(astate.step_size)

"""
    min_micro_steps(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

`adapt.min_micro_steps`, raised to the mean trajectory size divided by
`adapt.max_macro_steps_target` (rounded half away from zero) when `adapt.adapt_min_micro_steps`.
"""
function min_micro_steps(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)
    adapt.adapt_min_micro_steps || return adapt.min_micro_steps
    x = astate.trajectory_size_total / astate.trajectory_count / adapt.max_macro_steps_target
    return max(adapt.min_micro_steps, unsafe_trunc(Int, round_half_up(x)))
end

"""
    Walnuts.parameters(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState)

The [`WalnutsParameters`](@ref) of the adaptation's current state, with the adapted step size
(see [`adapted_step_size`](@ref)).
"""
parameters(adapt::WalnutsAdaptation, astate::WalnutsAdaptationState) = WalnutsParameters(
    adapted_step_size(astate.step_size), current_inverse_mass(astate),
    min_micro_steps(adapt, astate)
)

Base.copy(astate::WalnutsAdaptationState) = WalnutsAdaptationState(
    WalnutsState(copy(astate.state.θ), copy(astate.state.logp), copy(astate.state.grad)),
    copy(astate.step_size), copy(astate.mass), copy(astate.trajectory_size_total),
    copy(astate.trajectory_count), copy(astate.iteration)
)

kernel_adapter(adapter) = adapter
kernel_adapter(::DualAveragingStepSize) = NoAdaptation()

after_transition(::AdamStepSize, kernel_adapter, info) = kernel_adapter
after_transition(da::DualAveragingStepSize, kernel_adapter, info) =
    update(da, ifelse(info.leaf_failed, zero(info.accept_stat), info.accept_stat))

"""
    Walnuts.step(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate)

One adaptation iteration: a transition with the current step size, inverse mass and micro
steps (Adam takes one step per macro step), then an update of the step size (for dual
averaging), the mass and the trajectory-size estimates with the new draw. Returns
`(astate′, info)`, where `info` adds the `step_size` and `min_micro_steps` used to the fields
of [`Walnuts.step`](@ref).
"""
function step(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate::WalnutsAdaptationState)
    h = step_size(astate)
    micro_steps = min_micro_steps(adapt, astate)
    state, kernel_out, info = transition(
        rng, alg, ℓ, current_inverse_mass(astate), h, micro_steps, astate.state,
        kernel_adapter(astate.step_size); adapt.divergence_threshold
    )
    step_size_state = after_transition(astate.step_size, kernel_out, info)
    mass = astate.mass
    if adapt.adapt_mass
        mass = observe_mass(
            something(adapt.low_rank, adapt), mass, astate.iteration, state.θ, state.grad
        )
    end
    trajectory_size_total = astate.trajectory_size_total + info.trajectory_size
    astate = WalnutsAdaptationState(
        state, step_size_state, mass, trajectory_size_total, astate.trajectory_count + 1,
        astate.iteration + 1
    )
    return astate, merge(info, (; step_size = h, min_micro_steps = micro_steps))
end

"""
    Walnuts.run(rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate, n)

`n` adaptation iterations in one loop (one compiled program under Reactant). Returns
`(astate′, trace)` with one column of `trace.positions` and one element of each other field
per iteration, for the `info` fields of the adaptation's [`Walnuts.step`](@ref).
"""
function run(
        rng, adapt::WalnutsAdaptation, alg::WALNUTS, ℓ, astate::WalnutsAdaptationState,
        n::Integer
    )
    θ = astate.state.θ
    iterations = Base.OneTo(n)
    positions = similar(θ, (axes(θ, 1), iterations))
    trace = (;
        positions, info_vectors(θ, iterations)..., step_size = similar(θ, iterations),
        min_micro_steps = similar(θ, Int, iterations),
    )
    astate = copy(astate)
    i = traced(0)
    @trace track_numbers = false while i < n
        i += 1
        astate, info = step(rng, adapt, alg, ℓ, astate)
        record!(trace, i, astate.state.θ, info)
    end
    return astate, trace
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
