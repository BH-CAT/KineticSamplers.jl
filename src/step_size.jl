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
        throw(ArgumentError("the rule of StepSize must be an Optimisers.jl rule, got $rule"))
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

"""
    step_size_target(alg)

The default value the step-size rule aims at for `alg`: for an adjusted sampler (see
[`metropolis_adjusted`](@ref)) an acceptance rate, 0.8 for [`WALNUTS`](@ref) and 0.9 for
[`MAMS`](@ref), and for an unadjusted one the variance of the energy error per dimension,
2.6e-4 for [`MCLMC`](@ref). The `target` of a [`KineticSamplers.StepSize`](@ref) replaces it;
an algorithm without a method must be given one.
"""
step_size_target(::MCLMC) = 2.6e-4
step_size_target(::MAMS) = 0.9
step_size_target(::WALNUTS) = 0.8
function step_size_target(alg)
    throw(
        ArgumentError(
            "there is no default step-size target for $(nameof(typeof(alg))): give StepSize a " *
                "target or define KineticSamplers.step_size_target for it"
        )
    )
end

default_rule(alg) = default_rule(adjustment(alg))
default_rule(::Unadjusted) = EnergyNewton()
default_rule(::Adjusted) = DualAveraging(; gamma = 0.5, shift = 0)

"""
    EnergyNewton(; exponent=6, max_factor=2, winsor=100, divergence_shrink=1.25,
                 stuck_shrink=4)

A step-size rule for MCLMC in a [`KineticSamplers.StepSize`](@ref), from the energy errors of a block's
steps of the chains that are not stuck. With `ξ` the mean over the steps of
`min(ΔE² / d, winsor target)`, counting `winsor target` for each step that diverged,
`min(winsor target, max_error²)` for each step that was halved and did not diverge (its
`ΔE² / d` at the full step size exceeded `max_error²`; see [`MCLMC`](@ref)), and leaving out
steps that did not diverge but have a non-finite energy error, the log step size moves by
`-(log ξ - log target) / exponent`, limited to a factor of `max_factor` per block: the step that
reaches the target if `ξ` grows as `h^exponent`. A fraction `f` of divergent steps thus makes
`ξ` at least `f winsor target`, and halving does not hide from `ξ` the error of the steps it
redoes. If a step of the block diverged, the next step size is also at
most the block's divided by `divergence_shrink`, and if every step diverged, so that no chain
moved, at most the block's divided by `stuck_shrink`. The adapted step size is the geometric
mean of the step sizes since the rule last started, over the newer half of them.

The energy error variance of a second-order integrator grows as `h⁶` where the integration
error is small, so with `exponent = 6` the rule reaches the target in a few blocks from any
start, and the averaging removes the scatter of single blocks.
"""
struct EnergyNewton{T}
    exponent::T
    max_factor::T
    winsor::T
    divergence_shrink::T
    stuck_shrink::T
    function EnergyNewton{T}(
            exponent, max_factor, winsor, divergence_shrink, stuck_shrink
        ) where {T}
        exponent > 0 || throw(ArgumentError("exponent must be positive, got $exponent"))
        max_factor > 1 ||
            throw(ArgumentError("max_factor must be greater than 1, got $max_factor"))
        winsor > 0 || throw(ArgumentError("winsor must be positive, got $winsor"))
        divergence_shrink >= 1 || throw(
            ArgumentError("divergence_shrink must be at least 1, got $divergence_shrink")
        )
        stuck_shrink >= divergence_shrink || throw(
            ArgumentError(
                "stuck_shrink must be at least divergence_shrink = $divergence_shrink, " *
                    "got $stuck_shrink"
            )
        )
        return new{T}(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)
    end
end

function EnergyNewton(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)
    T = float(
        promote_type(
            typeof(exponent), typeof(max_factor), typeof(winsor), typeof(divergence_shrink),
            typeof(stuck_shrink)
        )
    )
    return EnergyNewton{T}(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)
end

EnergyNewton(;
    exponent = 6, max_factor = 2, winsor = 100, divergence_shrink = 1.25, stuck_shrink = 4,
) = EnergyNewton(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)

"""
    EnergyNewtonAdapter

The state of an [`EnergyNewton`](@ref) rule: the rule and the log step sizes since it started,
the last being the current one.
"""
struct EnergyNewtonAdapter{R, T}
    rule::R
    log_step_sizes::Vector{T}
end

step_size(adapter::EnergyNewtonAdapter) = exp(last(adapter.log_step_sizes))

function adapted_step_size(adapter::EnergyNewtonAdapter)
    newer = adapter.log_step_sizes[(end ÷ 2 + 1):end]
    return exp(mean_of(newer))
end

# The step-size adapter of `rule` starting at step size `h`.
block_adapter(rule::EnergyNewton, h) = EnergyNewtonAdapter(rule, [log(float(h))])
block_adapter(rule, h) = StepSizeAdapter(h, rule)

"""
    KineticSamplers.StepSizeTuner

The tuner that [`KineticSamplers.tuner`](@ref) makes for a [`KineticSamplers.StepSize`](@ref)
rule, for the params field `N`. [`tune!!`](@ref) updates it and the kernel after a block, and
[`KineticSamplers.adapted`](@ref) writes the step size to sample with.
"""
mutable struct StepSizeTuner{N, G, A, T, S, L, R, F}
    const alg::G
    adapter::A
    const target::T
    # The number of coordinates of the statistic.
    const dimension::Int
    # Integrator steps per trajectory, which sets the trajectory length (`nothing`: left alone).
    const trajectory_steps::S
    # The `CurvatureCap` (`nothing`: none), its ring of block-end positions, and the caps
    # computed, the last of which is in force.
    const limit::L
    const ring::R
    const caps::Vector{CapRecord{F}}
    StepSizeTuner{N, G, A, T, S, L, R, F}(alg, adapter, target, dimension, trajectory_steps, limit, ring, caps) where {N, G, A, T, S, L, R, F} =
        new{N, G, A, T, S, L, R, F}(alg, adapter, target, dimension, trajectory_steps, limit, ring, caps)
end

tuned_field(::StepSizeTuner{N}) where {N} = N

function step_size_tuner(alg, rule, h, target, field, dimension, trajectory_steps, limit = nothing, ring = nothing)
    rule isa EnergyNewton && metropolis_adjusted(alg) &&
        throw(ArgumentError("EnergyNewton adapts the step size of MCLMC only, got $alg"))
    adapter = block_adapter(rule, h)
    F = float(typeof(h))
    return StepSizeTuner{field, typeof(alg), typeof(adapter), typeof(target), typeof(trajectory_steps), typeof(limit), typeof(ring), F}(
        alg, adapter, target, dimension, trajectory_steps, limit, ring, CapRecord{F}[]
    )
end

step_size_cap(tuner::StepSizeTuner) = step_size_cap(tuner.caps)
step_size_cap(caps::Vector{CapRecord{F}}) where {F} = isempty(caps) ? F(Inf) : last(caps).step_size_cap

# The tuner's adapter at most the cap in force.
function cap_adapter!(tuner::StepSizeTuner)
    isempty(tuner.caps) || (tuner.adapter = capped_adapter(tuner.adapter, step_size_cap(tuner)))
    return tuner
end

"""
    tune!!(kernel::KineticKernel, tuner::StepSizeTuner, stats)

Updates `tuner` with the statistics `stats` of a block of steps of `kernel`, as
[`RecordStats`](@ref) records them (one or `K` chains), and returns `kernel` with the step size of
the next block. `kernel` itself is not updated, so use what it returns.
"""
function tune!!(kernel::KineticKernel, tuner::StepSizeTuner, stats)
    tuner.adapter, _ = update_block(tuner.adapter, tuner.alg, stats, tuner.dimension, tuner.target)
    cap_adapter!(tuner)
    return write_step_size(kernel, tuner, min(step_size(tuner.adapter), step_size_cap(tuner)))
end

"""
    update_block(adapter, alg, trace, d, target)

The step-size adapter after a block's `trace` of the chains of `alg` on `d` coordinates at
`target`, and the block's statistic for the history: the gradient of the log step size for an
Optimisers.jl rule, and `log(ξ / target)` for [`EnergyNewton`](@ref).
"""
function update_block(adapter::StepSizeAdapter, alg, trace, d, target)
    error = step_size_error(alg, trace, d, target)
    return descend(adapter, error), error
end

function update_block(adapter::EnergyNewtonAdapter, alg, trace, d, target)
    rule = adapter.rule
    errors, diverged = Array(trace.energy_error), Array(trace.diverged)
    halved = halved_steps(trace) .& .!diverged
    largest = rule.winsor * target
    halved_value = any(halved) ? min(largest, oftype(largest, max_energy_error(alg))^2) : largest
    counted = [
        min.(abs2.(filter(isfinite, errors[.!(diverged .| halved)])) ./ d, largest);
        fill(largest, count(diverged));
        fill(halved_value, count(halved))
    ]
    ξ = isempty(counted) ? oftype(target, NaN) : mean_of(counted)
    current = last(adapter.log_step_sizes)
    limit = log(rule.max_factor)
    step = isnan(ξ) ? zero(current) :
        clamp((log(ξ) - log(target)) / rule.exponent, -limit, limit)
    next = current - step
    if all(diverged)
        next = min(next, current - log(rule.stuck_shrink))
    elseif any(diverged)
        next = min(next, current - log(rule.divergence_shrink))
    end
    return EnergyNewtonAdapter(rule, [adapter.log_step_sizes; next]), log(ξ / target)
end

"""
    KineticSamplers.step_size_statistic(alg, stats, d)

The statistic of a block of steps of `alg` on `d` coordinates that a step-size rule steers to its
target, from the block's `stats` as [`KineticSamplers.RecordStats`](@ref) records them: for an
adjusted algorithm (see [`KineticSamplers.metropolis_adjusted`](@ref)) the mean `accept_prob`,
and for an unadjusted one the mean of `ΔE² / d` over the steps with a finite energy error
`energy_error` (`Inf` if there are none). [`WALNUTS`](@ref) averages its `accept_stat`, with a
failed leaf counted as zero.
"""
step_size_statistic(alg, stats, d) = step_size_statistic(adjustment(alg), stats, d)
step_size_statistic(::Adjusted, stats, d) = mean_of(Array(stats.accept_prob))

function step_size_statistic(::Unadjusted, stats, d)
    errors = filter(isfinite, Array(stats.energy_error))
    return isempty(errors) ? Inf : sum(abs2, errors) / (length(errors) * d)
end

function step_size_statistic(::WALNUTS, stats, d)
    α = Array(stats.accept_stat)
    return mean_of(ifelse.(Array(stats.leaf_failed), zero(α), α))
end

# The gradient of the log step size from a block's `stats` of the chains of `alg` on `d`
# coordinates at `target`: positive when the step size should shrink. A divergence in an
# unadjusted block adds 0.5.
step_size_error(alg, stats, d, target) =
    step_size_error(adjustment(alg), step_size_statistic(alg, stats, d), stats, target)
step_size_error(::Adjusted, statistic, stats, target) = target - statistic
step_size_error(::Unadjusted, ξ, stats, target) =
    clamp(log(ξ / target), -5, 5) / 6 + (any(Array(stats.diverged)) ? 0.5 : 0.0)

"""
    energy_statistics(trace, d)

The energy statistics of the trace of one or more blocks of MCLMC or MAMS on `d` coordinates
(a vector of traces for several), pooled over the steps of all chains: `energy_var`, the mean of
`ΔE² / d` over the steps at the full step size, those that were not halved, did not diverge and
have a finite energy error; `divergent`, the fraction of steps that diverged (0 for MAMS);
`halved`, the fraction of steps that were halved and did not diverge (0 for MAMS and without
halving); and `mean_energy_error`, the mean `ΔE` over the same steps as `energy_var`. For MAMS
a step is a transition and `ΔE` that of its proposal.

At stationarity the mean energy error of MCLMC is the divergence from the target that the
velocity refresh removes per step, and it is not negative; with `max_step_halvings > 0` the
step map depends on the state and the mean energy error loses that meaning (see
[Stiff modes in MCLMC](@ref)).
"""
energy_statistics(trace, d) = pooled_energy(step_flags(trace)..., d)

function energy_statistics(traces::AbstractVector, d)
    isempty(traces) && throw(ArgumentError("there are no traces to take energy statistics of"))
    flags = map(step_flags, traces)
    return pooled_energy((reduce(vcat, getindex.(flags, i)) for i in 1:3)..., d)
end

# The energy errors of the steps of `trace`, and whether each diverged and whether each was
# halved, as vectors.
step_flags(trace) = (
    vec(Array(trace.energy_error)),
    haskey(trace, :diverged) ? vec(Array(trace.diverged)) : falses(length(trace.energy_error)),
    vec(halved_steps(trace)),
)

# Whether each step of `trace` was halved; none for a trace without halvings.
halved_steps(trace) = haskey(trace, :step_halvings) ? Array(trace.step_halvings) .> 0 :
    falses(size(trace.energy_error))

function pooled_energy(errors, diverged, halved, d)
    usable = filter(isfinite, errors[.!(diverged .| halved)])
    T = float(eltype(errors))
    energy_var = isempty(usable) ? T(NaN) : mean_of(abs2.(usable)) / d
    mean_energy_error = isempty(usable) ? T(NaN) : mean_of(usable)
    return (;
        energy_var, divergent = T(mean_of(diverged)), halved = T(mean_of(halved .& .!diverged)),
        mean_energy_error,
    )
end

"""
    check_energy(trace, d; target_energy_var=2.6e-4, factor=4, max_divergent=0.01,
                 max_halved=0.01)

The [`energy_statistics`](@ref) of `trace` (or a vector of traces), after checking them:
throws if more than a fraction `max_divergent` of the steps diverged, if more than a fraction
`max_halved` were halved, or if the energy error variance per dimension exceeds `factor` times
`target_energy_var`. Between blocks of sampling, it stops a run whose step size has become too
large for where the chains are, instead of letting it continue with biased draws;
the warmup of [`MCLMC`](@ref) warns at its end by the same limits (see
[`KineticSamplers.warmup_check`](@ref)).

Where the variance follows `h⁶`, `factor = 4` is a step size about 26% above the one that
reaches the target, beyond the scatter of a block of a few hundred steps. A diverged step keeps
its position, so at `max_divergent = 0.01` the chains stall at one step in a hundred. A halved
step had an energy error above `max_error √d` at the full step size, far above the target, so
halving that is more than occasional says the step size is too large.
"""
function check_energy(
        trace, d; target_energy_var = 2.6e-4, factor = 4, max_divergent = 0.01,
        max_halved = 0.01
    )
    statistics = energy_statistics(trace, d)
    problem = energy_problem(statistics; target_energy_var, factor, max_divergent, max_halved)
    isnothing(problem) || error(problem)
    return statistics
end

# What is wrong with the `energy_statistics` `statistics` by the limits of `check_energy`, or
# `nothing`.
function energy_problem(
        statistics; target_energy_var, factor = 4, max_divergent = 0.01, max_halved = 0.01
    )
    (; energy_var, divergent, halved) = statistics
    divergent <= max_divergent ||
        return "a fraction $divergent of the steps diverged, above max_divergent = $max_divergent"
    halved <= max_halved ||
        return "a fraction $halved of the steps were halved, above max_halved = $max_halved: " *
        "the step size is too large where the chains are"
    energy_var <= factor * target_energy_var ||
        return "the energy error variance per dimension is $energy_var, above factor × " *
        "target_energy_var = $(factor * target_energy_var): the step size is too large where " *
        "the chains are"
    return nothing
end


mean_of(x) = sum(x) / length(x)

"""
    walnutpie_step_size_rule()

walnutpie's step-size rule: `Optimisers.Adam(0.05, (0.8, 0.9), 1e-4)` with its update at
step `t` scaled by `1/√t`.
"""
walnutpie_step_size_rule() = Decayed(Optimisers.Adam(0.05, (0.8, 0.9), 1.0e-4); power = 0.5)

# The adapter with its current step size at most `cap`.
function capped_adapter(adapter::EnergyNewtonAdapter, cap)
    log_cap = log(cap)
    last(adapter.log_step_sizes) > log_cap || return adapter
    return EnergyNewtonAdapter(adapter.rule, [adapter.log_step_sizes[begin:(end - 1)]; log_cap])
end

function capped_adapter(adapter::StepSizeAdapter, cap)
    step_size(adapter) > cap || return adapter
    return StepSizeAdapter(
        fill!(similar(adapter.log_step_size), log(cap)), adapter.rule, adapter.state,
        adapter.target_accept
    )
end
