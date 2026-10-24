"""
    DualAveragingStepSize(step_size; target_accept=0.8, gamma=0.05, t0=10.0, kappa=0.75)

Step-size adaptation by Nesterov's dual averaging of the log step size, as in Stan. Each
[`update`](@ref) with an acceptance statistic `α` moves the log step size to
`μ - sqrt(t) / gamma * H̄ₜ`, where `H̄ₜ` is the running mean of `target_accept - α` with
`t0` pseudo-observations at zero and `μ = log(10 * step_size)`; the adapted step size is the
exponential of the average of these iterates with weights `t^-kappa`.
"""
struct DualAveragingStepSize{V, T}
    log_step_size::V
    log_step_size_bar::V
    hbar::T
    t::T
    mu::T
    target_accept::T
    gamma::T
    t0::T
    kappa::T
end

function DualAveragingStepSize(
        step_size; target_accept = 0.8, gamma = 0.05, t0 = 10.0, kappa = 0.75
    )
    T = float(typeof(step_size))
    log_step_size = log(T(step_size))
    return DualAveragingStepSize(
        fill(log_step_size, 1), fill(log_step_size, 1), zero(T), zero(T),
        log(T(10)) + log_step_size, T(target_accept), T(gamma), T(t0), T(kappa)
    )
end

step_size(da::DualAveragingStepSize) = exp(@allowscalar da.log_step_size[begin])

"""
    adapted_step_size(adapter)

The step size to sample with once adaptation ends: the averaged iterate for dual averaging,
and the current step size otherwise.
"""
adapted_step_size(adapter) = step_size(adapter)
adapted_step_size(da::DualAveragingStepSize) = exp(@allowscalar da.log_step_size_bar[begin])

function update(da::DualAveragingStepSize, α)
    t = da.t + 1
    w = 1 / (t + da.t0)
    hbar = (1 - w) * da.hbar + w * (da.target_accept - α)
    log_step_size = zero(da.log_step_size) .+ (da.mu - sqrt(t) / da.gamma * hbar)
    η = t^(-da.kappa)
    log_step_size_bar = η .* log_step_size .+ (1 - η) .* da.log_step_size_bar
    return DualAveragingStepSize(
        log_step_size, log_step_size_bar, hbar, t, da.mu, da.target_accept, da.gamma,
        da.t0, da.kappa
    )
end

Base.copy(da::DualAveragingStepSize) = DualAveragingStepSize(
    copy(da.log_step_size), copy(da.log_step_size_bar), copy(da.hbar), copy(da.t),
    copy(da.mu), da.target_accept, da.gamma, da.t0, da.kappa
)
