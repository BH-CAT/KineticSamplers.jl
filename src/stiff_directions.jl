"""
    StiffDirections(hvp; draws=8, directions=8, steps=20, power=8, level=1, from=0.3)

Stiff directions added by a [`LowRankMassAdaptation`](@ref) to each estimate from the
fraction `from` of its warmup on, following the stiff-core correction of Comrade's
`FisherLowRank`. `hvp(θ, v)` returns the Hessian of the negative log density at `θ` times
`v`; under Reactant it must trace.

At `draws` of the held draws, evenly spaced, a `steps`-step Lanczos run (with full
reorthogonalization) on the Hessian in the coordinates whitened by the estimate, started from
the whitened gradient, gives its `directions` largest curvatures and their directions. With `W`
the span of the directions from all draws, the power mean `(mean_i Hᵢ^power)^(1/power)` of the
draws' Hessians on `W`, each formed from its own Ritz pairs, is diagonalized: a large `power`
follows the stiffest draw in each direction, and eigenvalues below about `10^(-14 / power)`
times the largest are not resolved. A second Lanczos run at each draw, outside `W`, gives the
largest curvature there, and the same power mean of those is the bulk curvature `κ`. Along the
`directions` largest eigendirections with curvature `ψ > level κ`, the inverse mass is scaled
by `level κ / ψ`, so they no longer limit the step size.

Each estimate costs `2 draws steps` Hessian-vector products; `update_every` of the
[`LowRankMassAdaptation`](@ref) spaces the estimates.
"""
struct StiffDirections{H, T}
    hvp::H
    draws::Int
    directions::Int
    steps::Int
    power::T
    level::T
    from::T
    function StiffDirections{H, T}(hvp, draws, directions, steps, power, level, from) where {H, T}
        draws >= 1 || throw(ArgumentError("draws must be at least 1, got $draws"))
        1 <= directions <= steps || throw(
            ArgumentError("directions must be between 1 and steps = $steps, got $directions")
        )
        power >= 1 || throw(ArgumentError("power must be at least 1, got $power"))
        level > 0 || throw(ArgumentError("level must be positive, got $level"))
        0 <= from < 1 || throw(ArgumentError("from must be in [0, 1), got $from"))
        return new{H, T}(hvp, draws, directions, steps, power, level, from)
    end
end

function StiffDirections(hvp, draws, directions, steps, power, level, from)
    T = float(promote_type(typeof(power), typeof(level), typeof(from)))
    return StiffDirections{typeof(hvp), T}(hvp, draws, directions, steps, power, level, from)
end

StiffDirections(hvp; draws = 8, directions = 8, steps = 20, power = 8, level = 1, from = 0.3) =
    StiffDirections(hvp, draws, directions, steps, power, level, from)

stiff_slots(::Nothing) = 0
stiff_slots(stiff::StiffDirections) = stiff.directions

"""
    initial_stiff_summary(stiff, vals)

The summary of a fit that applies no stiff directions (see [`stiff_correction`](@ref)): NaN
curvatures and none active, in the element type of a fit for the eigenvalues `vals`, or `(;)`
without `stiff`.
"""
initial_stiff_summary(::Nothing, vals) = (;)

function initial_stiff_summary(stiff::StiffDirections, vals)
    T = promote_type(eltype(vals), Float64)
    return (;
        curvatures = fill!(similar(vals, T, stiff.directions), NaN),
        bulk = traced(T(NaN)), cap = traced(T(NaN)), active = traced(0),
    )
end

"""
    lanczos_top(op, data, start, steps, k)

The `k` largest Ritz values and their Ritz vectors after `steps` Lanczos steps, with full
reorthogonalization, of the symmetric operator `v -> op(v, data...)` from the direction
`start`. When the Krylov space is exhausted early, the remaining Lanczos vectors are zero.
"""
function lanczos_top(op, data, start, steps, k)
    T = eltype(start)
    columns = reshape(Base.OneTo(steps + 1), 1, :)
    indices = Base.OneTo(steps)
    Q = (columns .== 1) .* (start ./ norm(start))
    α = fill!(similar(start, steps), 0)
    β = fill!(similar(start, steps), 0)
    j = traced(1)
    @trace track_numbers = false while j <= steps
        q = vec(Q * (columns .== j)')
        w = op(q, data...)
        a = dot(w, q)
        w = w .- Q * (Q' * w)
        w = w .- Q * (Q' * w)
        b = norm(w)
        α = α .+ (indices .== j) .* a
        β = β .+ (indices .== j) .* b
        exhausted = !(b > T(1.0e-10) * abs(a))
        Q = Q .+ (columns .== j + 1) .* select(exhausted, zero(w), w ./ b)
        j += 1
    end
    # Eigenvectors of the tridiagonal matrix from the SVD of a positive shift of it, and the
    # eigenvalues as their Rayleigh quotients. The values come from the singular vectors, not
    # the singular values: Reactant's compiled SVD returns wrong singular vectors when another
    # SVD in the same program uses only its singular values.
    i = Base.OneTo(steps)
    J = reshape(i, 1, :)
    tridiagonal = (i .== J) .* α .+ (i .== J .- 1) .* β .+ (i .== J .+ 1) .* reshape(β, 1, :)
    shift = sum(abs, tridiagonal)
    U = svd_robust(tridiagonal .+ shift .* (i .== J)).U[:, 1:k]
    return vec(sum(U .* (tridiagonal * U); dims = 1)), Q[:, 1:steps] * U
end

"""
    WhitenedHessian{S, T}(hvp)

The operator `(v, stds, vecs, vals, x, P) ->` the Hessian `hvp` at `x` in the coordinates
whitened by the [`LowRankInverseMass`](@ref) `(stds, vecs, vals)`, restricted to the complement
of the orthonormal columns of `P`. `hvp` sees vectors of element type `S`, and the result has
element type `T`.
"""
struct WhitenedHessian{S, T, H}
    hvp::H
end

WhitenedHessian{S, T}(hvp) where {S, T} = WhitenedHessian{S, T, typeof(hvp)}(hvp)

function (op::WhitenedHessian{S, T})(v, stds, vecs, vals, x, P) where {S, T}
    factor = LowRankInverseMass(stds, vecs, vals)
    restrict(u) = u .- P * (P' * u)
    u = unwhitened(factor, restrict(v))
    return restrict(whitened(factor, as_eltype(T, op.hvp(as_eltype(S, x), as_eltype(S, u)))))
end

power_mean(x, p) = (sum(v -> max(v, zero(v))^p, x) / length(x))^(1 / p)

"""
    stiff_draws(stiff, draws, grads, columns, count, T)

The `stiff.draws` draws and gradients, evenly spaced, of the columns `columns[1:count]` of
`draws` and `grads` (see [`fit_low_rank`](@ref)), with element type `T`, or `nothing` without
`stiff`.
"""
stiff_draws(::Nothing, draws, grads, columns, count, T) = nothing

function stiff_draws(stiff::StiffDirections, draws, grads, columns, count, T)
    m = stiff.draws
    targets = ((Base.OneTo(m) .- 1) .* (count - 1)) .÷ max(m - 1, 1) .+ 1
    held = sum(columns .* (Base.OneTo(length(columns)) .== reshape(targets, 1, :)); dims = 1)
    selection = ifelse.(Base.OneTo(size(draws, 2)) .== held, one(eltype(draws)), zero(eltype(draws)))
    return as_eltype(T, draws * selection), as_eltype(T, grads * selection)
end

"""
    stiff_correction(stiff, inverse_mass, draws, grads, S)

The directions and eigenvalues of `inverse_mass` with the stiff directions of `stiff` (see
[`StiffDirections`](@ref)) found at the `stiff.draws` columns of `draws` and `grads` (see
[`stiff_draws`](@ref)), and their summary `(; curvatures, bulk, cap, active)`: the curvatures
`ψ` of the `stiff.directions` stiffest directions, the bulk curvature `κ`, the cap `level κ`,
and the number of directions with `ψ` above the cap, which are the ones scaled. The
Hessian-vector product sees vectors of element type `S`.
"""
function stiff_correction(stiff, inverse_mass, draws, grads, S)
    T = eltype(draws)
    d = size(draws, 1)
    m, k, steps = stiff.draws, stiff.directions, stiff.steps
    op = WhitenedHessian{S, T}(stiff.hvp)
    (; stds, vecs, vals) = inverse_mass
    no_restriction = fill!(similar(draws, (d, 0)), 0)
    whitened_grad(i) = whitened(inverse_mass, grads[:, i])
    fallback = fill!(similar(draws, d), 1)
    starting(v, alternative) = select(norm(v) > 0, v, alternative)

    # One traced loop over the draws, so the Hessian-vector product is traced once; its results
    # fill the arrays by masked updates.
    block = reshape((Base.OneTo(k * m) .- 1) .÷ k .+ 1, 1, :)
    λ = fill!(similar(draws, k * m), 0)
    V = fill!(similar(draws, (d, k * m)), 0)
    i = traced(1)
    @trace track_numbers = false while i <= m
        top_vals, top_vecs = lanczos_top(
            op, (stds, vecs, vals, draws[:, i], no_restriction),
            starting(whitened_grad(i), fallback), steps, k
        )
        λ = λ .+ vec(block .== i) .* repeat(top_vals, m)
        V = V .+ (block .== i) .* repeat(top_vecs, 1, m)
        i += 1
    end
    W = span_basis(V, T)
    # Each draw's Ritz vectors are orthonormal and lie in the span W, so its Hessian on W is
    # C_i diag(λ_i) C_iᵀ with orthonormal C_i = Wᵀ V_i, and the mean of the powers is one product.
    C = W' * V
    top = max(maximum(λ), floatmin(T))
    weights = (max.(λ, zero(T)) ./ top) .^ stiff.power ./ m
    E = symmetric_svd((C .* reshape(weights, 1, :)) * C')
    ψ = top .* E.S[1:k] .^ (1 / stiff.power)
    stiff_vecs = W * E.U[:, 1:k]

    outside(v) = v .- W * (W' * v)
    bulk = fill!(similar(draws, m), 0)
    i = traced(1)
    @trace track_numbers = false while i <= m
        start_out = starting(outside(whitened_grad(i)), outside(fallback))
        top_out, _ = lanczos_top(
            op, (stds, vecs, vals, draws[:, i], W), start_out, steps, 1
        )
        bulk = bulk .+ (Base.OneTo(m) .== i) .* sum(top_out)
        i += 1
    end
    κ = power_mean(bulk, stiff.power)
    cap = stiff.level * κ
    shrink = ifelse.(ψ .> cap, cap ./ ψ, one(T))
    vecs, vals = whiten_on_top(inverse_mass, stiff_vecs, shrink)
    summary = (; curvatures = ψ, bulk = κ, cap, active = sum(ifelse.(ψ .> cap, 1, 0)))
    return vecs, vals, summary
end

"""
    outside_span(vecs, directions, F)

Orthonormal columns, one per column of `directions` (unit vectors), spanning the part of
`directions` outside the span of `vecs`, whose columns are orthonormal or zero: zero columns
where a direction lies in that span to within about `√eps(F)`.
"""
function outside_span(vecs, directions, F)
    residual = directions .- vecs * (vecs' * directions)
    residual = residual .- vecs * (vecs' * residual)
    E = symmetric_svd(residual' * residual)
    tol = max(one(F), size(directions, 2) * maximum(E.S)) * eps(F)
    scale = ifelse.(E.S .> tol, inv.(sqrt.(max.(E.S, tol))), zero(F))
    basis = residual * (E.U .* reshape(scale, 1, :))
    return orthonormalized(basis .- vecs * (vecs' * basis))
end

"""
    whiten_on_top(inverse_mass, directions, shrink)

The directions and eigenvalues of `L B Lᵀ`, where `L` is the factor of `inverse_mass` (see
[`whitened`](@ref)) and `B = I + directions (shrink - 1) directionsᵀ` scales the whitened
coordinates along the orthonormal `directions`. In the scaled coordinates the result is
`A B A` with `A = I + U (√Λ - 1) Uᵀ`, which is the identity outside the span of `U` and
`directions` and is diagonalized on it.
"""
function whiten_on_top(inverse_mass, directions, shrink)
    (; vecs, vals) = inverse_mass
    T = eltype(vecs)
    r = size(vecs, 2)
    outside = outside_span(vecs, directions, T)
    # With the basis Q = [vecs outside], A Q = Q + vecs X, so (A Q)ᵀ B A Q needs only the Gram
    # products of Q and directions.
    vecs_Q = hcat(vecs' * vecs, vecs' * outside)
    gram = vcat(vecs_Q, hcat(outside' * vecs, outside' * outside))
    X = (sqrt.(vals) .- 1) .* vecs_Q
    vecs_X = vecs_Q[:, 1:r] * X
    AQ_AQ = gram .+ vecs_Q' * X .+ X' * vecs_Q .+ X' * vecs_X
    AQ_directions = vcat(vecs' * directions, outside' * directions) .+ X' * (vecs' * directions)
    E = symmetric_svd(AQ_AQ .+ AQ_directions * ((shrink .- 1) .* AQ_directions'))
    new_vecs = vecs * E.U[1:r, :] .+ outside * E.U[(r + 1):end, :]
    # Null columns of Q give zero directions, which must keep eigenvalue 1.
    present = vec(sum(abs2, new_vecs; dims = 1)) .> T(0.5)
    return new_vecs, ifelse.(present, E.S, one(T))
end
