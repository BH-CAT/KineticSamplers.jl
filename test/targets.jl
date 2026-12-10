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

"""
    SteppedGaussian(d, height)

Standard Gaussian in `d` dimensions whose log density drops by `height` where
`θ[begin] > 1`. The gradient is the Gaussian's, so a macro step across the drop fails. Calling
it on `θ` returns `(log density, gradient)`, up to a constant; it also implements
LogDensityProblems.
"""
struct SteppedGaussian
    d::Int
    height::Float64
end

(target::SteppedGaussian)(θ) =
    (-0.5 * sum(abs2, θ) - target.height * (θ[begin] > 1), -θ)

LogDensityProblems.dimension(target::SteppedGaussian) = target.d

"""
    StiffGaussian(directions, curvature)

Zero-mean Gaussian with precision `I + (curvature - 1) U Uᵀ` for the orthonormal columns `U` of
`directions`. Calling it on `θ` returns `(log density, gradient)`; it also implements
LogDensityProblems, and `precision(target, v)` is its Hessian of the negative log density
times `v`, which is also its `KineticSamplers.logdensity_and_hessian_vector_product`, negated.
"""
struct StiffGaussian{M, T}
    directions::M
    curvature::T
end

precision(target::StiffGaussian, v) =
    v .+ target.directions * ((target.curvature - 1) .* (target.directions' * v))

function (target::StiffGaussian)(θ)
    grad = -precision(target, θ)
    return 0.5 * dot(θ, grad), grad
end

LogDensityProblems.dimension(target::StiffGaussian) = size(target.directions, 1)

KineticSamplers.has_hessian_vector_product(::Type{<:StiffGaussian}) = true
KineticSamplers.logdensity_and_hessian_vector_product(target::StiffGaussian, θ, v) =
    (first(target(θ)), -precision(target, v))

const CallableTarget = Union{
    DiagonalGaussian, CorrelatedGaussian, Funnel, CountingTarget, SteppedGaussian, StiffGaussian,
}

LogDensityProblems.capabilities(::Type{<:CallableTarget}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(target::CallableTarget, θ) = first(target(θ))
LogDensityProblems.logdensity_and_gradient(target::CallableTarget, θ) = target(θ)

"""
    Quartic(A; order=1)

The log density `-Σ θ⁴ / 4 - θᵀ A θ / 2`, whose Hessian of the negative log density is
`Diagonal(3θ²) + A`, with LogDensityProblems capabilities of order `order`: with `order = 2` it
also gives the dense Hessian.
"""
struct Quartic{O, M}
    A::M
end

Quartic(A; order = 1) = Quartic{order, typeof(A)}(A)

quartic_hessian(target::Quartic, θ) = Diagonal(3 .* θ .^ 2) + target.A

LogDensityProblems.capabilities(::Type{<:Quartic{O}}) where {O} =
    LogDensityProblems.LogDensityOrder{O}()
LogDensityProblems.dimension(target::Quartic) = size(target.A, 1)
LogDensityProblems.logdensity(target::Quartic, θ) =
    -sum(θ .^ 4) / 4 - sum(θ .* (target.A * θ)) / 2
LogDensityProblems.logdensity_and_gradient(target::Quartic, θ) =
    (LogDensityProblems.logdensity(target, θ), -(θ .^ 3 .+ target.A * θ))
LogDensityProblems.logdensity_gradient_and_hessian(target::Quartic, θ) =
    (LogDensityProblems.logdensity_and_gradient(target, θ)..., -quartic_hessian(target, θ))

"""
    QuarticProducts(quartic)

`quartic` with its own Hessian-vector product, which counts its calls in `QUARTIC_PRODUCTS`.
"""
struct QuarticProducts{Q}
    quartic::Q
end

const QUARTIC_PRODUCTS = Ref(0)

LogDensityProblems.capabilities(::Type{<:QuarticProducts}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(target::QuarticProducts) = LogDensityProblems.dimension(target.quartic)
LogDensityProblems.logdensity_and_gradient(target::QuarticProducts, θ) =
    LogDensityProblems.logdensity_and_gradient(target.quartic, θ)
KineticSamplers.has_hessian_vector_product(::Type{<:QuarticProducts}) = true

function KineticSamplers.logdensity_and_hessian_vector_product(target::QuarticProducts, θ, v)
    QUARTIC_PRODUCTS[] += 1
    logp = LogDensityProblems.logdensity(target.quartic, θ)
    return logp, -(3 .* θ .^ 2 .* v .+ target.quartic.A * v)
end

"""
    FreezingTarget(target::KineticSamplers.Target; frozen=0)

A target for the pooled warmup that runs `target`, records in `starts` the positions of every
start and restart of the chains, and keeps chain 2 where it was in the first `frozen`
blocks: on the host by restoring its state, and on a device by restarting all chains with chain
2 at its position before the block.
"""
struct FreezingTarget{T}
    target::T
    frozen::Int
    blocks::Base.RefValue{Int}
    starts::Vector{Matrix{Float64}}
end

FreezingTarget(target; frozen = 0) = FreezingTarget(target, frozen, Ref(0), Matrix{Float64}[])

LogDensityProblems.capabilities(::Type{<:FreezingTarget}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(f::FreezingTarget) = LogDensityProblems.dimension(f.target.ℓ)
LogDensityProblems.logdensity_and_gradient(f::FreezingTarget, θ) =
    LogDensityProblems.logdensity_and_gradient(f.target.ℓ, θ)

function KineticSamplers.init_chains(
        rngs, target::KineticSamplers.Target{<:FreezingTarget, Nothing}, alg, Θ
    )
    f = target.ℓ
    push!(f.starts, Array(Θ))
    return KineticSamplers.init_chains(rngs, f.target, alg, Θ)
end

function KineticSamplers.restart_chains!(
        rngs, target::KineticSamplers.Target{<:FreezingTarget, Nothing}, alg, chains::KineticSamplers.Chains, Θ
    )
    f = target.ℓ
    push!(f.starts, Array(Θ))
    return KineticSamplers.restart_chains!(rngs, f.target, alg, chains, Θ)
end

KineticSamplers.init_trace(
    target::KineticSamplers.Target{<:FreezingTarget, Nothing}, alg, params,
    chains::KineticSamplers.Chains, n, recorder
) = KineticSamplers.init_trace(target.ℓ.target, alg, params, chains, n, recorder)

function KineticSamplers.advance!(
        rngs, chains::KineticSamplers.Chains, trace,
        target::KineticSamplers.Target{<:FreezingTarget, Nothing}, alg, params, n, recorder
    )
    f = target.ℓ
    f.blocks[] += 1
    before = copy(chains.state)
    KineticSamplers.advance!(rngs, chains, trace, f.target, alg, params, n, recorder)
    f.blocks[] <= f.frozen && freeze_second_chain!(rngs, f.target, alg, chains, before)
    return nothing
end

function freeze_second_chain!(rngs, target, alg, chains, before)
    if chains.state.θ isa Array
        chains.state.θ[:, 2] = before.θ[:, 2]
        chains.state.grad[:, 2] = before.grad[:, 2]
        chains.state.logp[2] = before.logp[2]
        return
    end
    after = Array(chains.state.θ)
    after[:, 2] = Array(before.θ)[:, 2]
    KineticSamplers.restart_chains!(rngs, target, alg, chains, after)
    return
end

"""
    nutpie_window_counts(num_tune; good=trues(num_tune))

The number of draws nutpie's low-rank mass adaptation holds after each of `num_tune` tuning
draws with its default windows, following `GlobalStrategy::adapt` in nuts-rs, where only the
draws flagged in `good` join the windows.
"""
function nutpie_window_counts(num_tune; good = trues(num_tune))
    early_end = floor(Int, 0.3 * num_tune)
    final_window = num_tune - floor(Int, 0.15 * num_tune)
    held, split, window = 0, 0, 80
    return map(0:(num_tune - 1)) do draw
        if draw < final_window
            is_early = draw < early_end
            if !is_early && draw == early_end
                window = max(window, held - split)
            end
            switch_freq = is_early ? 10 : window
            held += good[draw + 1]
            next_window = is_early ? 10 : max(window + 1, round(Int, window * 1.5, RoundNearestTiesAway))
            if held - split >= switch_freq && next_window + draw <= final_window
                held -= split
                split = held
                is_early || (window = next_window)
            end
        end
        held
    end
end

"""
    nutpie_low_rank_factors(draws, grads, gamma, eigval_cutoff; max_rank=size(draws, 1),
                            max_wide=max_rank)

The scales, directions and eigenvalues of the inverse mass that nutpie's low-rank update
(`compute_update` in nuts-rs) estimates from the draws and gradients in the columns of `draws`
and `grads`, keeping at most `max_rank` of its directions, those with the largest `|log λ|`, of
which at most `max_wide` have `λ > 1`.
"""
function nutpie_low_rank_factors(
        draws, grads, gamma, eigval_cutoff; max_rank = size(draws, 1), max_wide = max_rank
    )
    n = size(draws, 2)
    draws_centered = draws .- sum(draws; dims = 2) ./ n
    grads_centered = grads .- sum(grads; dims = 2) ./ n
    stds = clamp.(
        (vec(sum(abs2, draws_centered; dims = 2)) ./ vec(sum(abs2, grads_centered; dims = 2))) .^
            (1 / 4), 1.0e-10, 1.0e10
    )
    draws_scaled = draws_centered ./ stds
    grads_scaled = grads_centered .* stds
    basis = Matrix(qr(hcat(svd(draws_scaled).U, svd(grads_scaled).U)).Q)
    draw_cov = Symmetric((basis' * draws_scaled) * (basis' * draws_scaled)' ./ gamma + I)
    grad_cov = Symmetric((basis' * grads_scaled) * (basis' * grads_scaled)' ./ gamma + I)
    grad_half = sqrt(grad_cov)
    grad_inv_half = inv(grad_half)
    mean_cov = Symmetric(grad_inv_half * sqrt(Symmetric(grad_half * draw_cov * grad_half)) * grad_inv_half)
    F = eigen(mean_cov)
    # The square roots above resolve eigenvalues only to about 1e-9 of the largest.
    values = clamp.(F.values, 1.0e-20, 1.0e20)
    kept = findall((values .> eigval_cutoff) .| (values .< 1 / eigval_cutoff))
    kept = kept[sortperm(abs.(log.(values[kept])); rev = true)]
    kept = kept[(values[kept] .< 1) .| (cumsum(values[kept] .> 1) .<= max_wide)]
    kept = kept[1:min(end, max_rank)]
    return stds, basis * F.vectors[:, kept], values[kept]
end

"""
    nutpie_low_rank(draws, grads, gamma, eigval_cutoff; kwargs...)

The dense inverse mass with the factors [`nutpie_low_rank_factors`](@ref) returns.
"""
function nutpie_low_rank(draws, grads, gamma, eigval_cutoff; kwargs...)
    stds, vecs, vals = nutpie_low_rank_factors(draws, grads, gamma, eigval_cutoff; kwargs...)
    D = Diagonal(stds)
    return D * (I + vecs * Diagonal(vals .- 1) * vecs') * D
end

"""
    dense_inverse_mass(inv_mass)

The dense matrix of a `LowRankInverseMass`.
"""
function dense_inverse_mass(inv_mass)
    D = Diagonal(inv_mass.stds)
    return D * (I + inv_mass.vecs * Diagonal(inv_mass.vals .- 1) * inv_mass.vecs') * D
end

"""
    thinned_store(num_warmup, recorded; discard, min_draws, capacity)

The record numbers a history store holds, and its stride, after each of `num_warmup`
iterations, where `recorded[i]` is whether iteration `i` is a record. Of `N` records so far,
it drops those numbered below the larger of `discard * N` and `min(0.2, 3 / N) * N`, keeping at
least `min_draws`, and keeps every other record, doubling the stride, while more than
`capacity` remain.
"""
function thinned_store(num_warmup, recorded; discard, min_draws, capacity)
    records, nrecords, stride = Int[], 0, 1
    return map(1:num_warmup) do done
        if recorded[done]
            nrecords += 1
            nrecords % stride == 0 && push!(records, nrecords)
            cut = max(
                round(Int, min(0.2, 3 / max(nrecords, 1)) * nrecords), floor(Int, discard * nrecords)
            ) + 1
            ndrop = min(count(<(cut), records), length(records) - min_draws)
            ndrop > 0 && deleteat!(records, 1:ndrop)
            while length(records) > capacity
                keepat!(records, reverse(lastindex(records):-2:firstindex(records)))
                stride *= 2
            end
        end
        (copy(records), stride)
    end
end
