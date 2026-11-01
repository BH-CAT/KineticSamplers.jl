"""
    StepSizeAdapter(step_size, rule; target_accept=0.8)

Adaptation of the logarithm of the step size by the Optimisers.jl `rule`: each
`update` with an acceptance statistic `α` applies `rule` with gradient
`target_accept - α`. The rule can be any Optimisers.jl rule, a `Decayed` one, or
[`DualAveraging`](@ref).
"""
struct StepSizeAdapter{V, R, S, T}
    log_step_size::V
    rule::R
    state::S
    target_accept::T
end

function StepSizeAdapter(step_size, rule; target_accept = 0.8)
    T = float(typeof(step_size))
    return step_size_adapter(fill(log(T(step_size)), 1), rule, T(target_accept))
end

step_size_adapter(log_step_size, rule, target_accept) = StepSizeAdapter(
    log_step_size, check_step_size_rule(rule),
    traced_numbers(Optimisers.init(rule, log_step_size)), target_accept
)

# Traced loops use `track_numbers = false`, so every number in a rule's state must be traced.
traced_numbers(x::Number) = traced(x)
traced_numbers(x::Union{Tuple, NamedTuple}) = map(traced_numbers, x)
traced_numbers(x) = x

step_size(adapter::StepSizeAdapter) = exp(@allowscalar adapter.log_step_size[begin])

"""
    adapted_step_size(adapter::StepSizeAdapter)

The step size to sample with once adaptation ends: the averaged iterate for
[`DualAveraging`](@ref), and the current step size otherwise.
"""
adapted_step_size(adapter::StepSizeAdapter) =
    exp(@allowscalar averaged(adapter.rule, adapter.state, adapter.log_step_size)[begin])

averaged(rule, state, x) = x

"""
    update(adapter::StepSizeAdapter, α)

The adapter after one step of its rule with acceptance statistic `α`.
"""
update(adapter::StepSizeAdapter, α) = descend(adapter, adapter.target_accept - α)

"""
    descend(adapter::StepSizeAdapter, gradient)

The adapter after one step of its rule with `gradient`, the gradient of the log step size: a
positive one shrinks the step size.
"""
function descend(adapter::StepSizeAdapter, gradient)
    gradient = fill!(similar(adapter.log_step_size), gradient)
    state, Δ = Optimisers.apply!(
        adapter.rule, copy_state(adapter.state), adapter.log_step_size, gradient
    )
    return StepSizeAdapter(
        adapter.log_step_size .- Δ, adapter.rule, state, adapter.target_accept
    )
end

Base.copy(adapter::StepSizeAdapter) = StepSizeAdapter(
    copy(adapter.log_step_size), adapter.rule, copy_state(adapter.state),
    adapter.target_accept
)

# Optimisers.jl rules update their state arrays in place.
copy_state(x::AbstractArray) = copy(x)
copy_state(x::Union{Tuple, NamedTuple}) = map(copy_state, x)
copy_state(x::Number) = copy(x)
copy_state(x) = x

"""
    Decayed(rule; power=0.5)

The Optimisers.jl `rule` with its update at step `t` scaled by `t^-power`. walnutpie adapts
the step size with `Decayed(Optimisers.Adam(0.05, (0.8, 0.9), 1e-4); power = 0.5)`.
"""
struct Decayed{R, T} <: Optimisers.AbstractRule
    rule::R
    power::T
end

Decayed(rule; power = 0.5) = Decayed(rule, power)

Optimisers.init(rule::Decayed, x) = (Optimisers.init(rule.rule, x), zero(eltype(x)))

function Optimisers.apply!(rule::Decayed, (inner, t), x, dx)
    t = t + 1
    inner, Δ = Optimisers.apply!(rule.rule, inner, x, dx)
    return (inner, t), Δ .* t^(-oftype(t, rule.power))
end

averaged(rule::Decayed, (inner, _), x) = averaged(rule.rule, inner, x)

"""
    DualAveraging(; gamma=0.05, t0=10, kappa=0.75, shift=log(10))

Nesterov's dual averaging as in Stan, as an Optimisers.jl rule: at step `t` the parameter
moves to `μ - sqrt(t) / gamma * H̄ₜ`, where `H̄ₜ` is the running mean of the gradients with
`t0` pseudo-observations at zero and `μ` is the initial parameter plus `shift`. The state
keeps the average of these iterates with weights `t^-kappa`, which gives the step size once
adaptation ends.
"""
struct DualAveraging{T} <: Optimisers.AbstractRule
    gamma::T
    t0::T
    kappa::T
    shift::T
    DualAveraging{T}(gamma, t0, kappa, shift) where {T} = new{T}(gamma, t0, kappa, shift)
end

DualAveraging(gamma, t0, kappa, shift) = DualAveraging{
    float(promote_type(typeof(gamma), typeof(t0), typeof(kappa), typeof(shift))),
}(gamma, t0, kappa, shift)
DualAveraging(; gamma = 0.05, t0 = 10.0, kappa = 0.75, shift = log(10.0)) =
    DualAveraging(gamma, t0, kappa, shift)

function Optimisers.init(rule::DualAveraging, x)
    T = eltype(x)
    return (; hbar = zero(x), t = zero(T), mu = x .+ T(rule.shift), mean = copy(x))
end

function Optimisers.apply!(rule::DualAveraging, state, x, dx)
    t = state.t + 1
    w = 1 / (t + oftype(t, rule.t0))
    hbar = (1 - w) .* state.hbar .+ w .* dx
    x_new = state.mu .- (sqrt(t) / oftype(t, rule.gamma)) .* hbar
    η = t^(-oftype(t, rule.kappa))
    mean = η .* x_new .+ (1 - η) .* state.mean
    return (; hbar, t, state.mu, mean), x .- x_new
end

averaged(::DualAveraging, state, x) = state.mean

"""
    check_step_size_rule(rule)

`rule`, if it can adapt the step size: [`DualAveraging`](@ref) sets the log step size itself, so
it must be the rule, not part of a `Decayed` rule or an `Optimisers.OptimiserChain`.
"""
function check_step_size_rule(rule)
    rule isa Optimisers.AbstractRule ||
        throw(ArgumentError("step_size_rule must be an Optimisers.jl rule, got $rule"))
    rule isa DualAveraging || !contains_dual_averaging(rule) || throw(
        ArgumentError(
            "DualAveraging sets the log step size itself, so it cannot be part of another rule"
        )
    )
    return rule
end

contains_dual_averaging(::DualAveraging) = true
contains_dual_averaging(rule::Decayed) = contains_dual_averaging(rule.rule)
contains_dual_averaging(rule::Optimisers.OptimiserChain) = any(contains_dual_averaging, rule.opts)
contains_dual_averaging(rule) = false
