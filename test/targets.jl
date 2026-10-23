"""
    DiagonalGaussian(scales)

Zero-mean Gaussian with independent coordinates of standard deviation `scales`. Calling it on
`θ` returns `(log density, gradient)`, up to a constant.
"""
struct DiagonalGaussian{V}
    scales::V
end

function (target::DiagonalGaussian)(θ)
    z = θ ./ target.scales
    return -0.5 * sum(abs2, z), -(z ./ target.scales)
end

"""
    Funnel(d)

Neal's funnel in `d` dimensions: `v ~ Normal(0, 3)` and `xᵢ | v ~ Normal(0, exp(v / 2))`, with
`θ = [v; x]`. Calling it on `θ` returns `(log density, gradient)`, up to a constant.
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
