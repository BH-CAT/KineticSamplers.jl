"""
    quantile_of(x, p)

The `p` quantile of the values `x`, interpolated linearly between order statistics (the
default definition of `Statistics.quantile`).
"""
function quantile_of(x, p)
    isempty(x) && throw(ArgumentError("the quantile of no values is undefined"))
    0 <= p <= 1 || throw(ArgumentError("p must be in [0, 1], got $p"))
    s = sort(vec(x))
    position = (length(s) - 1) * p + 1
    below = floor(Int, position)
    below == length(s) && return s[below]
    return s[below] + (position - below) * (s[below + 1] - s[below])
end

"""
    lanczos_coefficients(apply, start, iterations)

For each column `p` of `start`, the tridiagonal matrix of `m = min(iterations, d)` Lanczos
steps with full reorthogonalization, started at that column, for a symmetric operator `A_p`:
its diagonal `α[:, p]` and off-diagonal `β[:, p]`, of which the first `steps[p]` and
`steps[p] - 1` hold the steps taken. `apply(V)` returns the matrix whose column `p` is
`A_p V[:, p]`, so the operators of all columns are applied in one call. A column whose Krylov
space is exhausted stops early and then passes zero vectors to `apply`. Returns
`(α, β, steps)`; under Reactant the steps are one traced loop.
"""
function lanczos_coefficients(apply, start, iterations)
    iterations >= 1 || throw(ArgumentError("iterations must be at least 1, got $iterations"))
    d, P = size(start)
    T = eltype(start)
    m = min(iterations, d)
    basis = fill!(similar(start, (d, m, P)), 0)
    α = fill!(similar(start, (m, P)), 0)
    β = fill!(similar(start, (m, P)), 0)
    steps = fill!(similar(start, Int, (1, P)), m)
    V = start ./ sqrt.(sum(abs2, start; dims = 1))
    j = traced(0)
    @trace track_numbers = false while j < m
        j += 1
        basis[:, j, :] = V
        W = apply(V)
        a = sum(W .* V; dims = 1)
        for _ in 1:2
            overlaps = sum(basis .* reshape(W, d, 1, P); dims = 1)
            W = W .- dropdims(sum(basis .* overlaps; dims = 2); dims = 2)
        end
        b = sqrt.(sum(abs2, W; dims = 1))
        running = j .<= steps
        α[j, :] = vec(ifelse.(running, a, zero(T)))
        exhausted = b .<= sqrt(eps(T)) .* maximum(abs, α; dims = 1)
        β[j, :] = vec(ifelse.(running, b, zero(T)))
        stopping = running .& (exhausted .| (j == m))
        steps = ifelse.(stopping, j, steps)
        V = ifelse.(running .& .!stopping, W ./ b, zero(T))
    end
    return α, β, vec(steps)
end

"""
    largest_eigenvalues(apply, start, iterations)

For each column `p` of `start`, an estimate of the largest eigenvalue of a symmetric operator
`A_p` by `iterations` Lanczos steps with full reorthogonalization started at that column (see
`lanczos_coefficients`).
"""
largest_eigenvalues(apply, start, iterations) =
    tridiagonal_eigmax(lanczos_coefficients(apply, start, iterations)...)

# The largest eigenvalue of each column's tridiagonal matrix from `lanczos_coefficients`.
tridiagonal_eigmax(α, β, steps) = map(axes(α, 2)) do p
    s = steps[p]
    eigmax(SymTridiagonal(α[1:s, p], β[1:(s - 1), p]))
end

mass_scale(inv_mass::AbstractVector) = sqrt.(inv_mass)
mass_scale(inv_mass::LowRankInverseMass) = inv_mass.stds

"""
    whitened_hessian_products(ℓ, inverse_mass, X)

The function `V ->` the matrix whose column `p` is `Lᵀ H(x_p) L V[:, p]`, for `H` the Hessian
of the negative log density `ℓ` at the column `x_p` of `X` and `L` the factor of
`inverse_mass` (see `whitened`), on the host. The products of `H` are
[`KineticSamplers.logdensity_and_hessian_vector_product`](@ref) if `ℓ` has them (see
[`KineticSamplers.has_hessian_vector_product`](@ref)), and otherwise central differences of the
gradients of `ℓ`: with `u = L v`, `H u ≈ (∇(x - t u) - ∇(x + t u)) / 2t` for the gradient `∇`
of the log density. The step is `t = ∛ε (1 + ‖x ./ s‖)`, with `ε` the machine epsilon of the
positions and `s` the diagonal scale of `inverse_mass`, so that the perturbation, of size `t`
in the whitened coordinates, is the step of a central difference relative to the size of the
position in nearly whitened coordinates: it balances the truncation error, of order `t²`,
against the rounding error, of order `ε / t`.
"""
function whitened_hessian_products(ℓ, inverse_mass, X)
    Base.require_one_based_indexing(X)
    if has_hessian_vector_product(ℓ)
        products(U) = -stack(axes(X, 2)) do p
            last(logdensity_and_hessian_vector_product(ℓ, X[:, p], U[:, p]))
        end
        return V -> whitened_products(products, inverse_mass, V)
    end
    T = float(eltype(X))
    t = cbrt(eps(T)) .* (1 .+ map(norm, eachcol(X ./ mass_scale(inverse_mass))))'
    gradients(Y) = stack(p -> last(logdensity_and_gradient(ℓ, Y[:, p])), axes(Y, 2))
    differences(U) = (gradients(X .- t .* U) .- gradients(X .+ t .* U)) ./ (2 .* t)
    return V -> whitened_products(differences, inverse_mass, V)
end

"""
    whitened_products(products, inverse_mass, V)

`Lᵀ A L V` for the factor `L` of `inverse_mass` (see `whitened`) and the operator `A` with
`products(U) = A U`: the products of a Hessian in the coordinates the inverse mass whitens.
"""
whitened_products(products, inverse_mass, V) =
    whitened(inverse_mass, products(unwhitened(inverse_mass, V)))

"""
    HESSIAN_VECTOR_GRADIENTS

The gradients one Hessian-vector product counts as in the cost of the curvature cap: a central
difference takes two gradients, and forward-mode differentiation of the gradient costs about as
much.
"""
const HESSIAN_VECTOR_GRADIENTS = 2

# `x` moved to where `backend` runs.
to_backend(::Nothing, x) = x

"""
    curvature_coefficients(target::Target, inverse_mass, X, rng, iterations)

The `lanczos_coefficients` of the whitened Hessians of the negative log density of
`target` at the columns of `X` (on the host), started at normal vectors drawn from `rng`, a
generator of the backend of `target`, on that backend, returned on the host. On the host the products come from
`whitened_hessian_products`; with Reactant the whole Lanczos iteration is one compiled
program, and so are the products: those of the log density if it has them (see
[`KineticSamplers.has_hessian_vector_product`](@ref)), and otherwise forward-mode
differentiation with Enzyme of its gradient.
"""
curvature_coefficients(target::Target{<:Any, Nothing}, inverse_mass, X, rng, iterations) =
    lanczos_coefficients(
    whitened_hessian_products(target.ℓ, inverse_mass, X), randn(rng, float(eltype(X)), size(X)),
    iterations
)

"""
    largest_curvatures(target, inverse_mass, X; iterations=12, width=size(X, 2),
                       rng=Random.Xoshiro(1))

The largest eigenvalue `λ_max` of the whitened Hessian `Lᵀ H L` of the negative log density of
the [`KineticSamplers.Target`](@ref) (or log density) `target` at each column of `X`, with `L`
the factor of `inverse_mass` (see `whitened`), by `iterations` Lanczos steps from starts
drawn from `rng` (see `lanczos_coefficients`), on `width` columns at a time (see
`curvature_coefficients`), the last group padded with copies of the last column. Returns
`λ_max` and the number of Hessian-vector products, `width` per Lanczos step and group.
"""
function largest_curvatures(
        target, inverse_mass, X; iterations = 12, width = size(X, 2), rng = Xoshiro(1)
    )
    Base.require_one_based_indexing(X)
    target = as_target(target)
    d, P = size(X)
    rng = chain_generators(target.backend, rng)
    inverse_mass = to_backend(target.backend, inverse_mass)
    groups = map(1:width:P) do first
        columns = min.(first:(first + width - 1), P)
        α, β, steps = curvature_coefficients(
            target, inverse_mass, X[:, columns], rng, iterations
        )
        kept = 1:(min(first + width - 1, P) - first + 1)
        tridiagonal_eigmax(α[:, kept], β[:, kept], steps[kept])
    end
    return reduce(vcat, groups), min(iterations, d) * width * length(groups)
end

"""
    mode_step_size(λ, d, phase)

The step size `phase √d / √λ` at which a harmonic mode of whitened curvature `λ` advances by a
phase `phase` per MCLMC step in `d` dimensions (see [Stiff modes in MCLMC](@ref)); infinite if
`λ` is not positive.
"""
mode_step_size(λ, d, phase) = λ > 0 ? phase * sqrt(d / λ) : oftype(float(phase * λ), Inf)

"""
    default_mode_phase(alg::MCLMC)

The largest phase per step of a harmonic mode at which the stationary variance of the mode is
within 1% of the target's (see [Stiff modes in MCLMC](@ref)): 1.2 for McLachlan's integrator and
0.2 for leapfrog. BAOAB keeps the variance at every phase below its stability limit of 2, but
widens it near the limit when the refresh is slow, and many equally stiff modes can lock into a
wide oscillation near 1.5, so its phase, 1.2, leaves a margin below both.
"""
default_mode_phase(alg::MCLMC) = harmonic_mode_phase(alg.integrator)
harmonic_mode_phase(::McLachlan) = 1.2
harmonic_mode_phase(::Leapfrog) = 0.2
harmonic_mode_phase(::BAOAB) = 1.2

# The phase per step the curvature cap allows: `adapt.max_mode_phase`, that of
# `adapt.max_mode_bias` for `alg`'s integrator, or by default `alg`'s.
function mode_phase(adapt, alg)
    isnothing(adapt.max_mode_phase) || return adapt.max_mode_phase
    isnothing(adapt.max_mode_bias) && return default_mode_phase(alg)
    alg isa MCLMC || throw(
        ArgumentError("max_mode_bias sets the curvature cap of MCLMC, got $(nameof(typeof(alg)))")
    )
    return mode_phase_for_bias(alg.integrator, adapt.max_mode_bias)
end

"""
    KineticSamplers.CurvatureCap(; positions = 200, iterations = 12, quantile = 0.99,
                                  max_mode_phase = nothing, max_mode_bias = nothing)

The `limit` of a [`KineticSamplers.StepSize`](@ref) of an unadjusted sampler (see
[`KineticSamplers.metropolis_adjusted`](@ref)): caps the step size at `x★ √d / √λ_q`, the step
size at which a harmonic mode of curvature `λ_q` advances by the phase `x★` per step (see
[Stiff modes in MCLMC](@ref)). `λ_q` is the `quantile` quantile of the largest eigenvalues
`λ_max` of the Hessian of the negative log density, in the coordinates whitened by the inverse
mass, at the chains' latest block-end positions, `⌈positions / K⌉` per chain for `K` chains,
each by `iterations` Lanczos steps. `x★` is `max_mode_phase`; without it, the largest phase at
which the stationary variance of a harmonic mode is within `max_mode_bias` of the target's (see
[`KineticSamplers.mode_phase_for_bias`](@ref)), or without either
[`KineticSamplers.default_mode_phase`](@ref)`(alg)`.

The cap is computed again whenever the step-size tuner restarts after the inverse mass changed,
and at its [`KineticSamplers.adapted`](@ref) if none has been computed. It costs one
Hessian-vector product per Lanczos step and position.
"""
struct CurvatureCap{T}
    positions::Int
    iterations::Int
    quantile::T
    max_mode_phase::Union{T, Nothing}
    max_mode_bias::Union{T, Nothing}
    function CurvatureCap{T}(positions, iterations, quantile, max_mode_phase, max_mode_bias) where {T}
        positions >= 1 || throw(ArgumentError("positions must be at least 1, got $positions"))
        iterations >= 1 || throw(ArgumentError("iterations must be at least 1, got $iterations"))
        0 <= quantile <= 1 || throw(ArgumentError("quantile must be in [0, 1], got $quantile"))
        isnothing(max_mode_phase) || max_mode_phase > 0 ||
            throw(ArgumentError("max_mode_phase must be positive or nothing, got $max_mode_phase"))
        isnothing(max_mode_bias) || max_mode_bias > 0 ||
            throw(ArgumentError("max_mode_bias must be positive or nothing, got $max_mode_bias"))
        isnothing(max_mode_phase) || isnothing(max_mode_bias) || throw(
            ArgumentError("max_mode_phase and max_mode_bias both set the phase of the curvature cap; set one")
        )
        return new{T}(positions, iterations, quantile, max_mode_phase, max_mode_bias)
    end
end

CurvatureCap(positions, iterations, quantile, max_mode_phase, max_mode_bias) =
    CurvatureCap{float(typeof(quantile))}(positions, iterations, quantile, max_mode_phase, max_mode_bias)
CurvatureCap(; positions = 200, iterations = 12, quantile = 0.99, max_mode_phase = nothing, max_mode_bias = nothing) =
    CurvatureCap(positions, iterations, quantile, max_mode_phase, max_mode_bias)

"""
    CapRecord{T}

A curvature cap of the step size: the steps per chain its tuner had recorded when it was
computed, the step size before it, the cap, the curvature `λ_q` it is from, the median, 0.9 and
0.99 quantiles and the maximum of the curvatures `λ_max`, the number of positions, the gradients
per chain it cost, and `λ_max` at each position.
"""
struct CapRecord{T}
    steps::Int
    step_size::T
    step_size_cap::T
    curvature::T
    median::T
    p90::T
    p99::T
    max::T
    positions::Int
    gradients::Int
    curvatures::Vector{T}
end

cap_fields(x::CapRecord) = ntuple(i -> getfield(x, i), fieldcount(typeof(x)))
Base.:(==)(a::CapRecord, b::CapRecord) = cap_fields(a) == cap_fields(b)
Base.isequal(a::CapRecord, b::CapRecord) = isequal(cap_fields(a), cap_fields(b))
Base.hash(x::CapRecord, h::UInt) = hash(cap_fields(x), hash(CapRecord, h))

"""
    BlockEnds(slots, block)

Records each chain's position at the end of every block of `block` steps into a ring of
`slots` positions per chain, `positions` (`d × slots`, or `d × slots × K`), the newest in place
of the oldest, and counts the blocks recorded in `blocks`.
"""
struct BlockEnds
    slots::Int
    block::Int
end

for_block(recorder::BlockEnds, n) = BlockEnds(recorder.slots, n)

init_buffer(recorder::BlockEnds, state, info, capacity) = (;
    positions = fill!(steps_buffer(state.θ, state, recorder.slots), 0),
    blocks = fill!(similar(state.θ, Int, 1), 0),
)

# Every step of a block writes the same slot, so the block's last step stays there.
function record!(recorder::BlockEnds, buffer, i, state, info)
    slot = @allowscalar(buffer.blocks[1]) % recorder.slots + 1
    record_step!(buffer.positions, slot, state.θ, state)
    buffer.blocks .+= ifelse(i == recorder.block, 1, 0)
    return nothing
end

# A recording of the ring of block-end positions of `CurvatureCap` `limit` for `K` chains.
block_ends_recording(limit::CurvatureCap, K) = Recording((; ends = BlockEnds(cld(limit.positions, K), 0)))

# The positions the ring of `recording` holds, as the columns of a host matrix, and the number
# of chains; `nothing` before a block has run.
function ring_positions(recording::Recording)
    recording.steps > 0 || return nothing
    (; positions, blocks) = recording.buffers.ends
    X = Array(positions)
    held = min(only(Array(blocks)), size(X, 2))
    return reshape(X[:, 1:held, :], size(X, 1), :), size(X, 3)
end

"""
    curvature_cap(limit::CurvatureCap, alg, target, inverse_mass, recording, h)

The [`KineticSamplers.CapRecord`](@ref) of the cap of `limit` for the sampler `alg` from the
step size `h`, at the positions held by the ring `recording` (see `BlockEnds`) and the inverse
mass `inverse_mass`, by `largest_curvatures` on one position per chain at a time; `nothing`
before a block has run.
"""
function curvature_cap(limit::CurvatureCap, alg, target, inverse_mass, recording, h)
    held = ring_positions(recording)
    isnothing(held) && return nothing
    X, K = held
    λ, products = largest_curvatures(
        target, inverse_mass, X; iterations = limit.iterations, width = K
    )
    curvature = quantile_of(λ, limit.quantile)
    return CapRecord{typeof(h)}(
        recording.steps, h, mode_step_size(curvature, size(X, 1), mode_phase(limit, alg)),
        curvature, quantile_of(λ, 0.5), quantile_of(λ, 0.9), quantile_of(λ, 0.99), maximum(λ),
        size(X, 2), cld(HESSIAN_VECTOR_GRADIENTS * products, K), λ
    )
end

"""
    KineticSamplers.harmonic_step_map(integrator, x) -> (A, B)

The coefficients of `q' = A q + B p` of one step of `integrator` on a harmonic mode of unit
frequency at the phase `x` per step, from the integrator's kicks `p -= k q` and drifts
`q += t p`.
"""
function harmonic_step_map(::Leapfrog, x)
    return compose_harmonic(((:kick, x / 2), (:drift, x), (:kick, x / 2)))
end

function harmonic_step_map(::McLachlan, x)
    b = MCLACHLAN_B
    return compose_harmonic(
        ((:kick, b * x), (:drift, x / 2), (:kick, (1 - 2b) * x), (:drift, x / 2), (:kick, b * x))
    )
end

function compose_harmonic(substeps)
    T = float(typeof(last(first(substeps))))
    # The rows of the map from the start of the step to `q` and to `p`.
    q, p = (one(T), zero(T)), (zero(T), one(T))
    for (kind, c) in substeps
        if kind === :kick
            p = p .- c .* q
        else
            q = q .+ c .* p
        end
    end
    return q
end

"""
    KineticSamplers.mode_variance_factor(integrator, x)

The stationary variance of a harmonic mode at the phase `x` per step, relative to the target's,
with the velocity redrawn before every step: `B² / (1 - A²)` for the step map
`q' = A q + B p` (see [`KineticSamplers.harmonic_step_map`](@ref)), and `Inf` where `|A| ≥ 1`,
beyond the integrator's stability limit (see [Stiff modes in MCLMC](@ref)).
"""
function mode_variance_factor(integrator, x)
    A, B = harmonic_step_map(integrator, x)
    return abs(A) < 1 ? B^2 / (1 - A^2) : oftype(float(x), Inf)
end

"""
    KineticSamplers.mode_phase_for_bias(integrator, bias)

The largest phase `x` per step such that the stationary variance of a harmonic mode is within
`bias` of the target's at every phase up to `x` (see
[`KineticSamplers.mode_variance_factor`](@ref)), on a grid of 0.001. Defined for leapfrog and
McLachlan's integrator, whose one-step maps are linear on a harmonic mode.
"""
function mode_phase_for_bias(integrator, bias)
    bias > 0 || throw(ArgumentError("bias must be positive, got $bias"))
    x = 0.0
    while abs(mode_variance_factor(integrator, x + 0.001) - 1) <= bias
        x += 0.001
    end
    x > 0 || throw(ArgumentError("no phase keeps the variance within $bias of the target's"))
    return x
end
mode_phase_for_bias(integrator::BAOAB, bias) = throw(
    ArgumentError(
        "max_mode_bias needs a linear step map; BAOAB's refresh within the step makes its " *
            "variance depend on more than the phase, so set max_mode_phase instead"
    )
)
