"""
Recursive WALNUTS transition following walnutpie's `walnuts.hpp` function by function, used as
the reference implementation for the package's kernel. `logp_grad(θ)` returns
`(log π(θ), ∇log π(θ))`; `inv_mass` is the diagonal of the inverse mass matrix or the dense
inverse mass matrix; `adapt(α)` receives the acceptance statistic of each macro step.
"""
module ReferenceWalnuts

using LinearAlgebra: dot
using Walnuts: draw_momentum, draw_direction, draw_uniform

struct Span{V, T}
    θ_bk::V
    ρ_bk::V
    grad_bk::V
    logp_bk::T
    θ_fw::V
    ρ_fw::V
    grad_fw::V
    logp_fw::T
    θ_select::V
    grad_select::V
    logp_pos_select::T
    logp::T
    ρ_sum::V
end

initial_span(θ, ρ, grad, logp_pos, logp_joint) =
    Span(θ, ρ, grad, logp_joint, θ, ρ, grad, logp_joint, θ, grad, logp_pos, logp_joint, ρ)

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

"""
    macro_step(logp_grad, inv_mass, step, forward, cfg, span, adapt)

Return `nothing` if no micro-step count conserves the Hamiltonian within `cfg.max_error`
reversibly, and otherwise the end state and the chosen number of micro steps.
"""
function macro_step(logp_grad, inv_mass, step, forward::Bool, cfg, span, adapt)
    θ = forward ? span.θ_fw : span.θ_bk
    ρ = forward ? span.ρ_fw : span.ρ_bk
    grad = forward ? span.grad_fw : span.grad_bk
    logp = forward ? span.logp_fw : span.logp_bk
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
                logp = logp_next, num_steps,
            )
        end
        num_steps *= 2
        step *= 0.5
    end
    return nothing
end

function combine(draws, metropolis::Bool, forward::Bool, span_old, span_new)
    logp_total = log_sum_exp(span_old.logp, span_new.logp)
    log_denominator = metropolis ? span_old.logp : logp_total
    update_logprob = span_new.logp - log_denominator
    update = log(draw_uniform(draws, typeof(logp_total))) < update_logprob
    selected = update ? span_new : span_old
    span_bk, span_fw = forward ? (span_old, span_new) : (span_new, span_old)
    return Span(
        span_bk.θ_bk, span_bk.ρ_bk, span_bk.grad_bk, span_bk.logp_bk,
        span_fw.θ_fw, span_fw.ρ_fw, span_fw.grad_fw, span_fw.logp_fw,
        selected.θ_select, selected.grad_select, selected.logp_pos_select, logp_total,
        span_old.ρ_sum .+ span_new.ρ_sum
    )
end

function build_leaf(logp_grad, span, inv_mass, step, forward, cfg, adapt)
    next = macro_step(logp_grad, inv_mass, step, forward, cfg, span, adapt)
    next === nothing && return nothing
    return initial_span(next.θ, next.ρ, next.grad, next.logp_pos, next.logp)
end

function build_span(draws, logp_grad, inv_mass, step, depth, forward, cfg, last_span, adapt)
    depth == 0 && return build_leaf(logp_grad, last_span, inv_mass, step, forward, cfg, adapt)
    subspan1 = build_span(
        draws, logp_grad, inv_mass, step, depth - 1, forward, cfg,
        last_span, adapt
    )
    subspan1 === nothing && return nothing
    subspan2 = build_span(
        draws, logp_grad, inv_mass, step, depth - 1, forward, cfg,
        subspan1, adapt
    )
    subspan2 === nothing && return nothing
    uturn(forward, subspan1, subspan2, inv_mass, cfg.uturn) && return nothing
    return combine(draws, false, forward, subspan1, subspan2)
end

"""
    transition(draws, logp_grad, inv_mass, step, cfg, θ, grad, logp_pos, adapt;
               momentum_factor=nothing)

One WALNUTS transition from `θ` (with gradient `grad` and log density `logp_pos`). `cfg` has
fields `max_depth`, `max_step_halvings`, `min_micro_steps`, `max_error` and `uturn`
(`:endpoint` or `:generalized`). The momentum is `momentum_factor * z` for a standard normal
`z`, or `z ./ sqrt.(inv_mass)` when `momentum_factor` is `nothing`. Returns the selected
position, its gradient and log density, and the number of doublings kept.
"""
function transition(
        draws, logp_grad, inv_mass, step, cfg, θ, grad, logp_pos, adapt;
        momentum_factor = nothing
    )
    z = draw_momentum(draws, θ)
    ρ = isnothing(momentum_factor) ? inv.(sqrt.(inv_mass)) .* z : momentum_factor * z
    logp_joint = logp_pos + logp_momentum(ρ, inv_mass)
    span = initial_span(θ, ρ, grad, logp_pos, logp_joint)
    depth = 0
    while depth < cfg.max_depth
        forward = draw_direction(draws)
        next = build_span(draws, logp_grad, inv_mass, step, depth, forward, cfg, span, adapt)
        next === nothing && break
        combined_uturn = uturn(forward, span, next, inv_mass, cfg.uturn)
        span = combine(draws, true, forward, span, next)
        depth += 1
        combined_uturn && break
    end
    return (; θ = span.θ_select, grad = span.grad_select, logp = span.logp_pos_select, depth)
end

end
