using LogDensityProblems: LogDensityProblems

"""
    DiagonalGaussian(scales)

Zero-mean Gaussian with independent coordinates of standard deviation `scales`. Calling it on
`θ` returns `(log density, gradient)`, up to a constant; it also implements
LogDensityProblems.
"""
struct DiagonalGaussian{V}
    scales::V
end

function (target::DiagonalGaussian)(θ)
    z = θ ./ target.scales
    return -0.5 * sum(abs2, z), -(z ./ target.scales)
end

LogDensityProblems.dimension(target::DiagonalGaussian) = length(target.scales)

"""
    CorrelatedGaussian(mean, cov)

Gaussian with this mean and covariance. Calling it on `θ` returns `(log density, gradient)`,
up to a constant; it also implements LogDensityProblems.
"""
struct CorrelatedGaussian{V, M}
    mean::V
    precision::M
end

function CorrelatedGaussian(mean, cov)
    precision = inv(cov)
    return CorrelatedGaussian{typeof(mean), typeof(precision)}(mean, precision)
end

function (target::CorrelatedGaussian)(θ)
    r = θ .- target.mean
    grad = -(target.precision * r)
    return 0.5 * dot(r, grad), grad
end

LogDensityProblems.dimension(target::CorrelatedGaussian) = length(target.mean)

"""
    Funnel(d)

Neal's funnel in `d` dimensions: `v ~ Normal(0, 3)` and `xᵢ | v ~ Normal(0, exp(v / 2))`, with
`θ = [v; x]`. Calling it on `θ` returns `(log density, gradient)`, up to a constant; it also
implements LogDensityProblems.
"""
struct Funnel
    d::Int
end

function (::Funnel)(θ)
    v = θ[begin]
    x = θ[(begin + 1):end]
    precision = exp(-v)
    sum_sq = sum(abs2, x)
    logp = -v^2 / 18 - length(x) * v / 2 - 0.5 * sum_sq * precision
    grad_v = -v / 9 - length(x) / 2 + 0.5 * sum_sq * precision
    return logp, vcat(grad_v, -x .* precision)
end

LogDensityProblems.dimension(target::Funnel) = target.d

"""
    CountingTarget(target)

`target` with its gradient evaluations counted in `num_grads[]`.
"""
struct CountingTarget{T}
    target::T
    num_grads::Base.RefValue{Int}
end

CountingTarget(target) = CountingTarget(target, Ref(0))

(counting::CountingTarget)(θ) = (counting.num_grads[] += 1; counting.target(θ))

LogDensityProblems.dimension(counting::CountingTarget) =
    LogDensityProblems.dimension(counting.target)

const CallableTarget = Union{DiagonalGaussian, CorrelatedGaussian, Funnel, CountingTarget}

LogDensityProblems.capabilities(::Type{<:CallableTarget}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(target::CallableTarget, θ) = first(target(θ))
LogDensityProblems.logdensity_and_gradient(target::CallableTarget, θ) = target(θ)
