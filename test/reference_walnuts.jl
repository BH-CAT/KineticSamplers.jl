"""
Recursive WALNUTS transition following walnutpie's `walnuts.hpp` function by function, used as
the reference implementation for the package's kernel. `logp_grad(θ)` returns
`(log π(θ), ∇log π(θ))`; `inv_mass` is the diagonal of the inverse mass matrix or the dense
inverse mass matrix; `adapt(α)` receives the acceptance statistic of each macro step.

Spans also keep every orbit point with its time index (the start is at 0) and log weight, so
that tests can rebuild an orbit from any of its points.
"""
module ReferenceWalnuts

using LinearAlgebra: dot
using KineticSamplers: draw_momentum, draw_direction, draw_uniform

struct Span{V, T, P}
    θ_bk::V
    ρ_bk::V
    grad_bk::V
    logp_bk::T
    t_bk::Int
    log_ratio_bk::T
    θ_fw::V
    ρ_fw::V
    grad_fw::V
    logp_fw::T
    t_fw::Int
    log_ratio_fw::T
    θ_select::V
    grad_select::V
    logp_pos_select::T
    t_select::Int
    logp::T
    ρ_sum::V
    points::P
end

"""
A span of one point at time `t`; `logp_joint` is its joint log density and `log_ratio` the
log of the product of backward-to-forward micro-step count probabilities from the start to
it, so that its log weight is `logp_joint + log_ratio`. `interval` and `count` describe the
macro step that reached it (the left time of the interval and the micro steps used).
"""
function initial_span(
        θ, ρ, grad, logp_pos, logp_joint; t = 0, log_ratio = zero(logp_joint),
        interval = nothing, count = 0
    )
    logw = logp_joint + log_ratio
    points = [(; t, θ, ρ, logw, interval, count)]
    return Span(
        θ, ρ, grad, logp_joint, t, log_ratio, θ, ρ, grad, logp_joint, t, log_ratio,
        θ, grad, logp_pos, t, logw, ρ, points
    )
end

logp_momentum(ρ, inv_mass::AbstractVector) = -0.5 * sum(inv_mass .* ρ .^ 2)
logp_momentum(ρ, inv_mass::AbstractMatrix) = -0.5 * dot(ρ, inv_mass * ρ)

scaled(inv_mass::AbstractVector, x) = inv_mass .* x
scaled(inv_mass::AbstractMatrix, x) = inv_mass * x

position_step(inv_mass::AbstractVector, step, ρ) = step .* inv_mass .* ρ
position_step(inv_mass::AbstractMatrix, step, ρ) = step .* (inv_mass * ρ)

function log_sum_exp(x1, x2)
    m = max(x1, x2)
    (isnan(x1) || isnan(x2)) && return oftype(m, NaN)
    (isinf(m) || isnan(x1 + x2)) && return m
    return m + log(exp(x1 - m) + exp(x2 - m))
end

function uturn(forward::Bool, span1, span2, inv_mass, criterion)
    span_bk, span_fw = forward ? (span1, span2) : (span2, span1)
    criterion === :generalized && return generalized_uturn(span_bk, span_fw, inv_mass)
    scaled_diff = scaled(inv_mass, span_fw.θ_fw .- span_bk.θ_bk)
    return dot(span_fw.ρ_fw, scaled_diff) < 0 || dot(span_bk.ρ_bk, scaled_diff) < 0
end

# Stan's criterion, with spans in time order: `persist` fails for the whole trajectory, for
# the backward span plus the first point of the forward span, or for the forward span plus the
# last point of the backward span.
function generalized_uturn(span_bk, span_fw, inv_mass)
    persist(ρ_minus, ρ_plus, ρ_sum) =
        dot(scaled(inv_mass, ρ_minus), ρ_sum) > 0 && dot(scaled(inv_mass, ρ_plus), ρ_sum) > 0
    return !(
        persist(span_bk.ρ_bk, span_fw.ρ_fw, span_bk.ρ_sum .+ span_fw.ρ_sum) &&
            persist(span_bk.ρ_bk, span_fw.ρ_bk, span_bk.ρ_sum .+ span_fw.ρ_bk) &&
            persist(span_bk.ρ_fw, span_fw.ρ_fw, span_fw.ρ_sum .+ span_bk.ρ_fw)
    )
end

function leapfrog(logp_grad, inv_mass, step, num_steps, θ, ρ, grad)
    half_step = 0.5 * step
    logp_pos = oftype(step, NaN)
    for _ in 1:num_steps
        ρ = ρ .+ half_step .* grad
        θ = θ .+ position_step(inv_mass, step, ρ)
        logp_pos, grad = logp_grad(θ)
        ρ = ρ .+ half_step .* grad
    end
    return θ, ρ, grad, logp_pos
end

function within_tolerance(logp_grad, inv_mass, step, num_steps, max_error, logp, θ, ρ, grad)
    θ, ρ, grad, logp_pos = leapfrog(logp_grad, inv_mass, step, num_steps, θ, ρ, grad)
    return abs(logp_pos + logp_momentum(ρ, inv_mass) - logp) <= max_error
end

function reversible(
        logp_grad, inv_mass, step, num_steps, min_micro_steps, max_error,
        logp, θ, ρ, grad
    )
    num_steps == 1 && return true
    while num_steps >= 2 * min_micro_steps
        num_steps ÷= 2
        step *= 2
        within_tolerance(logp_grad, inv_mass, step, num_steps, max_error, logp, θ, -ρ, grad) &&
            return false
    end
    return true
end

span_end(span, forward) = forward ?
    (span.θ_fw, span.ρ_fw, span.grad_fw, span.logp_fw) :
    (span.θ_bk, span.ρ_bk, span.grad_bk, span.logp_bk)

"""
    macro_step(logp_grad, inv_mass, step, forward, cfg, span, adapt)

Return `nothing` if no micro-step count conserves the Hamiltonian within `cfg.max_error`
reversibly, and otherwise the end state and the chosen number of micro steps.
"""
function macro_step(logp_grad, inv_mass, step, forward::Bool, cfg, span, adapt)
    θ, ρ, grad, logp = span_end(span, forward)
    step = forward ? step : -step
    num_steps = cfg.min_micro_steps
    for _ in 1:cfg.max_step_halvings
        θ_next, ρ_next, grad_next, logp_pos_next =
            leapfrog(logp_grad, inv_mass, step, num_steps, θ, ρ, grad)
        logp_next = logp_pos_next + logp_momentum(ρ_next, inv_mass)
        if num_steps == cfg.min_micro_steps
            min_accept = exp(-abs(logp - logp_next))
            adapt(isfinite(min_accept) ? min_accept : zero(min_accept))
        end
        if abs(logp - logp_next) <= cfg.max_error
            reversible(
                logp_grad, inv_mass, step, num_steps, cfg.min_micro_steps,
                cfg.max_error, logp_next, θ_next, ρ_next, grad_next
            ) || return nothing
            return (;
                θ = θ_next, ρ = ρ_next, grad = grad_next, logp_pos = logp_pos_next,
                logp = logp_next, num_steps, log_ratio = zero(logp_next),
            )
        end
        num_steps *= 2
        step *= 0.5
    end
    return nothing
end

"""
The smallest count `cfg.min_micro_steps * 2^k` up to `max_count` whose `step`-sized leapfrog
trajectory from `(θ, ρ, grad)` changes the joint log density `logp` by at most `cfg.max_error`,
with its end state, or `nothing`. Calls `adapt` with the acceptance statistic of the first
attempt when `adapt` is given.
"""
function smallest_count(logp_grad, inv_mass, step, cfg, θ, ρ, grad, logp, max_count; adapt = nothing)
    num_steps = cfg.min_micro_steps
    while num_steps <= max_count
        θ_next, ρ_next, grad_next, logp_pos_next = leapfrog(
            logp_grad, inv_mass, step * (cfg.min_micro_steps / num_steps), num_steps, θ, ρ, grad
        )
        logp_next = logp_pos_next + logp_momentum(ρ_next, inv_mass)
        if num_steps == cfg.min_micro_steps && !isnothing(adapt)
            min_accept = exp(-abs(logp - logp_next))
            adapt(isfinite(min_accept) ? min_accept : zero(min_accept))
        end
        abs(logp - logp_next) <= cfg.max_error && return (;
            num_steps, θ = θ_next, ρ = ρ_next, grad = grad_next, logp_pos = logp_pos_next,
            logp = logp_next,
        )
        num_steps *= 2
    end
    return nothing
end

"""
The probability that a randomized macro step uses `count` micro steps when `smallest` (or
`nothing`, for no passing count) is the smallest count within tolerance.
"""
function count_probability(count, smallest, max_count)
    isnothing(smallest) && return 0.0
    count == smallest && return 2 * smallest <= max_count ? 2 / 3 : 1.0
    count == 2 * smallest && return 1 / 3
    return 0.0
end

"""
    randomized_macro_step(logp_grad, inv_mass, step, forward, cfg, span, adapt, draws,
                          choose_count, count_log)

A WALNUTS-R2P macro step from the `forward` end of `span`. The count is the smallest count
within tolerance, or twice it when a uniform draw is below 1/3 (and twice it is allowed); with
`choose_count`, it is `choose_count(interval, smallest, max_count)` instead, where `interval`
is the left time of the macro step. With a `count_log` dictionary, the count is recorded under
that left time. Returns `nothing` if no count passes or the backward
probability of the count used is 0, and otherwise the end state, the count and the log of the
backward over the forward probability.
"""
function randomized_macro_step(
        logp_grad, inv_mass, step, forward::Bool, cfg, span, adapt, draws, choose_count,
        count_log
    )
    θ, ρ, grad, logp = span_end(span, forward)
    u = draw_uniform(draws, typeof(logp))
    step = forward ? step : -step
    max_count = cfg.min_micro_steps * 2^(cfg.max_step_halvings - 1)
    found = smallest_count(logp_grad, inv_mass, step, cfg, θ, ρ, grad, logp, max_count; adapt)
    isnothing(found) && return nothing
    smallest = found.num_steps
    interval = forward ? span.t_fw : span.t_bk - 1
    count = if isnothing(choose_count)
        u < 1 / 3 && 2 * smallest <= max_count ? 2 * smallest : smallest
    else
        choose_count(interval, smallest, max_count)
    end
    isnothing(count_log) || (count_log[interval] = count)
    count_probability(count, smallest, max_count) > 0 || return nothing
    θ_end, ρ_end, grad_end, logp_pos_end =
        leapfrog(logp_grad, inv_mass, step * (cfg.min_micro_steps / count), count, θ, ρ, grad)
    logp_end = logp_pos_end + logp_momentum(ρ_end, inv_mass)
    back = smallest_count(
        logp_grad, inv_mass, step, cfg, θ_end, -ρ_end, grad_end, logp_end, count
    )
    p_backward = count_probability(count, isnothing(back) ? nothing : back.num_steps, max_count)
    p_backward > 0 || return nothing
    log_ratio = log(p_backward) - log(count_probability(count, smallest, max_count))
    return (;
        θ = θ_end, ρ = ρ_end, grad = grad_end, logp_pos = logp_pos_end, logp = logp_end,
        num_steps = count, log_ratio,
    )
end

function combine(draws, metropolis::Bool, forward::Bool, span_old, span_new)
    logp_total = log_sum_exp(span_old.logp, span_new.logp)
    log_denominator = metropolis ? span_old.logp : logp_total
    update_logprob = span_new.logp - log_denominator
    update = log(draw_uniform(draws, typeof(logp_total))) < update_logprob
    selected = update ? span_new : span_old
    span_bk, span_fw = forward ? (span_old, span_new) : (span_new, span_old)
    return Span(
        span_bk.θ_bk, span_bk.ρ_bk, span_bk.grad_bk, span_bk.logp_bk, span_bk.t_bk,
        span_bk.log_ratio_bk, span_fw.θ_fw, span_fw.ρ_fw, span_fw.grad_fw, span_fw.logp_fw,
        span_fw.t_fw, span_fw.log_ratio_fw, selected.θ_select, selected.grad_select,
        selected.logp_pos_select, selected.t_select, logp_total, span_old.ρ_sum .+ span_new.ρ_sum,
        vcat(span_bk.points, span_fw.points)
    )
end

function build_leaf(
        draws, logp_grad, span, inv_mass, step, forward, cfg, adapt, choose_count, count_log
    )
    next = if cfg.step_selection === :randomized
        randomized_macro_step(
            logp_grad, inv_mass, step, forward, cfg, span, adapt, draws, choose_count,
            count_log
        )
    else
        macro_step(logp_grad, inv_mass, step, forward, cfg, span, adapt)
    end
    next === nothing && return nothing
    t = forward ? span.t_fw + 1 : span.t_bk - 1
    log_ratio = (forward ? span.log_ratio_fw : span.log_ratio_bk) + next.log_ratio
    return initial_span(
        next.θ, next.ρ, next.grad, next.logp_pos, next.logp; t, log_ratio,
        interval = forward ? t - 1 : t, count = next.num_steps
    )
end

function build_span(
        draws, logp_grad, inv_mass, step, depth, forward, cfg, last_span, adapt, choose_count,
        count_log
    )
    depth == 0 && return build_leaf(
        draws, logp_grad, last_span, inv_mass, step, forward, cfg, adapt, choose_count,
        count_log
    )
    subspan1 = build_span(
        draws, logp_grad, inv_mass, step, depth - 1, forward, cfg, last_span, adapt,
        choose_count, count_log
    )
    subspan1 === nothing && return nothing
    subspan2 = build_span(
        draws, logp_grad, inv_mass, step, depth - 1, forward, cfg, subspan1, adapt,
        choose_count, count_log
    )
    subspan2 === nothing && return nothing
    depth > cfg.min_depth && uturn(forward, subspan1, subspan2, inv_mass, cfg.uturn) &&
        return nothing
    return combine(draws, false, forward, subspan1, subspan2)
end

"""
    transition(draws, logp_grad, inv_mass, step, cfg, θ, grad, logp_pos, adapt;
               momentum_factor=nothing, choose_count=nothing, count_log=nothing)

One WALNUTS transition from `θ` (with gradient `grad` and log density `logp_pos`). `cfg` has
fields `max_depth`, `min_depth` (the depth up to which subtrees are not checked for U-turns),
`max_step_halvings`, `min_micro_steps`, `max_error`, `uturn` (`:endpoint` or `:generalized`)
and `step_selection` (`:deterministic` or `:randomized`). The momentum is
`momentum_factor * z` for a standard normal `z`, or `z ./ sqrt.(inv_mass)` when
`momentum_factor` is `nothing`; `choose_count` overrides the randomized count choice and
`count_log` records the counts chosen (see [`randomized_macro_step`](@ref)).

Returns the selected position, its gradient and log density and its time index, the number
of doublings kept, the orbit's points in time order, and the directions drawn (one more than
the depth when an extension was discarded).
"""
function transition(
        draws, logp_grad, inv_mass, step, cfg, θ, grad, logp_pos, adapt;
        momentum_factor = nothing, choose_count = nothing, count_log = nothing
    )
    z = draw_momentum(draws, θ)
    ρ = isnothing(momentum_factor) ? inv.(sqrt.(inv_mass)) .* z : momentum_factor * z
    logp_joint = logp_pos + logp_momentum(ρ, inv_mass)
    span = initial_span(θ, ρ, grad, logp_pos, logp_joint)
    depth = 0
    directions = Bool[]
    while depth < cfg.max_depth
        forward = draw_direction(draws)
        push!(directions, forward)
        next = build_span(
            draws, logp_grad, inv_mass, step, depth, forward, cfg, span, adapt, choose_count,
            count_log
        )
        next === nothing && break
        combined_uturn = depth + 1 > cfg.min_depth &&
            uturn(forward, span, next, inv_mass, cfg.uturn)
        span = combine(draws, true, forward, span, next)
        depth += 1
        combined_uturn && break
    end
    return (;
        θ = span.θ_select, grad = span.grad_select, logp = span.logp_pos_select,
        selected_index = span.t_select, depth, span.points, directions,
    )
end

end
