"""
    StiffDirections(hvp=nothing; draws=2, directions=8, block=directions + 8, iterations=3,
                    power=8, level=1)

Stiff directions added by a [`LowRankMassAdaptation`](@ref) to each of its estimates. `hvp(θ, V)`
returns the Hessian of the negative log density at `θ` times each column of the matrix `V`, both
on the host. For positions made of several arrays (see [`KineticSamplers.arrays`](@ref)), `θ` is
such a position, and `V` and the result are ones whose arrays have a trailing dimension of the
directions. Without `hvp`, the fit takes the product from its [`KineticSamplers.Target`](@ref) (see
[`KineticSamplers.has_hessian_vector_product`](@ref)).

In the coordinates whitened by the estimate, a block of `block` orthonormal columns takes
`iterations` steps of subspace iteration on the Hessians at `draws` of the held draws, evenly
spaced: each step multiplies the block by each draw's Hessian and orthonormalizes the sum. The
block starts from the first `directions` columns of the previous estimate's block, and the
whitened gradients of held draws fill the rest (all of it at the first estimate). On the last
block, the mean of the draws' Hessians is diagonalized, and along each eigenvector `v` the
curvature is the power mean `(mean_i max(vᵀ Hᵢ v, 0)^power)^(1/power)` over the draws: a
large `power` follows the stiffest draw. The eigenvectors with the `directions` largest mean
curvatures are the stiff directions, with curvatures `ψ`, and the bulk curvature `κ` is the
largest curvature among the others. Along the stiff directions with `ψ > level κ`, the inverse
mass is scaled by `level κ / ψ`, so they no longer limit the step size.

Each estimate costs `iterations draws` calls of `hvp` on `block` columns. To add them only to
later estimates, give the rule with `stiff` to a later [`KineticSamplers.Segment`](@ref) only.
"""
struct StiffDirections{H, T}
    hvp::H
    draws::Int
    directions::Int
    block::Int
    iterations::Int
    power::T
    level::T
    function StiffDirections{H, T}(
            hvp, draws, directions, block, iterations, power, level
        ) where {H, T}
        draws >= 1 || throw(ArgumentError("draws must be at least 1, got $draws"))
        directions >= 1 ||
            throw(ArgumentError("directions must be at least 1, got $directions"))
        block > directions || throw(
            ArgumentError("block must be greater than directions = $directions, got $block")
        )
        iterations >= 1 ||
            throw(ArgumentError("iterations must be at least 1, got $iterations"))
        power >= 1 || throw(ArgumentError("power must be at least 1, got $power"))
        level > 0 || throw(ArgumentError("level must be positive, got $level"))
        return new{H, T}(hvp, draws, directions, block, iterations, power, level)
    end
end

function StiffDirections(hvp, draws, directions, block, iterations, power, level)
    T = float(promote_type(typeof(power), typeof(level)))
    return StiffDirections{typeof(hvp), T}(hvp, draws, directions, block, iterations, power, level)
end

StiffDirections(
    hvp = nothing; draws = 2, directions = 8, block = directions + 8, iterations = 3,
    power = 8, level = 1
) = StiffDirections(hvp, draws, directions, block, iterations, power, level)

stiff_slots(::Nothing) = 0
stiff_slots(stiff::StiffDirections) = stiff.directions

"""
    stiff_with_products(stiff, target::Target, like)

`stiff`, or for [`StiffDirections`](@ref) without a Hessian-vector product the same directions
with the product of `target`, laid out on the devices as the position `like` (see
`KineticSamplers.negative_hessian_products`).
"""
stiff_with_products(stiff, target, like) = stiff
stiff_with_products(stiff::StiffDirections{Nothing}, target, like) =
    with_hvp(stiff, negative_hessian_products(target, like))

with_hvp(stiff::StiffDirections, hvp) = StiffDirections(
    hvp, stiff.draws, stiff.directions, stiff.block, stiff.iterations, stiff.power, stiff.level
)

# `stiff` with a Hessian-vector product on positions like `like` joined into vectors.
on_joined(::Nothing, like) = nothing
on_joined(stiff::StiffDirections, like) =
    with_hvp(stiff, (θ, V) -> joined_rows(stiff.hvp(split_rows(θ, like), split_rows(V, like))))

check_stiff_products(stiff) = nothing

check_stiff_products(::StiffDirections{Nothing}) = throw(
    ArgumentError(
        "StiffDirections without `hvp` take the Hessian-vector product from the " *
            "KineticSamplers.Target of a warmup only; pass `hvp` to StiffDirections"
    )
)

"""
    initial_stiff_summary(stiff, inverse_mass)

The summary of a fit that applies no stiff directions (see `stiff_correction`) for the
[`LowRankInverseMass`](@ref) `inverse_mass`: NaN curvatures, none active and a zero block, or
`(;)` without `stiff`.
"""
initial_stiff_summary(::Nothing, inverse_mass) = (;)

function initial_stiff_summary(stiff::StiffDirections, inverse_mass)
    (; stds, vecs, vals) = inverse_mass
    T = promote_type(eltype(vals), Float64)
    return (;
        curvatures = fill!(similar(vals, T, stiff.directions), NaN),
        bulk = traced(T(NaN)), cap = traced(T(NaN)), active = traced(0),
        basis = fill!(similar(vecs, (length(stds), stiff.block)), 0),
    )
end

"""
    shifted_eigen(C)

The eigenvalues, in decreasing order, and orthonormal eigenvectors of the symmetric matrix
`C`, from the SVD of a positive shift of it. The values are the Rayleigh quotients of the
singular vectors, not the singular values: Reactant's compiled SVD returns wrong singular
vectors when another SVD in the same program uses only its singular values.
"""
function shifted_eigen(C)
    i = axes(C, 1)
    U = svd_robust(C .+ sum(abs, C) .* (i .== permutedims(i))).U
    return vec(sum(U .* (C * U); dims = 1)), U
end

"""
    WhitenedHessian{S, T}(hvp)

The operator `(V, stds, vecs, vals, x) ->` the Hessian `hvp` at `x` times the columns of `V`,
in the coordinates whitened by the [`LowRankInverseMass`](@ref) `(stds, vecs, vals)`. `hvp`
sees arrays of element type `S`, and the result has element type `T`.
"""
struct WhitenedHessian{S, T, H}
    hvp::H
end

WhitenedHessian{S, T}(hvp) where {S, T} = WhitenedHessian{S, T, typeof(hvp)}(hvp)

function (op::WhitenedHessian{S, T})(V, stds, vecs, vals, x) where {S, T}
    products(U) = as_eltype(T, op.hvp(as_eltype(S, x), as_eltype(S, U)))
    return whitened_products(products, LowRankInverseMass(stds, vecs, vals), V)
end

"""
    stiff_draws(stiff, draws, grads, columns, count, T)

The `stiff.draws` draws, and the gradients of `stiff.block` draws, evenly spaced among the
columns `columns[1:count]` of `draws` and `grads` (see `fit_low_rank`), with element
type `T`, or `nothing` without `stiff`.
"""
stiff_draws(::Nothing, draws, grads, columns, count, T) = nothing

function stiff_draws(stiff::StiffDirections, draws, grads, columns, count, T)
    function evenly_spaced(m)
        targets = ((Base.OneTo(m) .- 1) .* (count - 1)) .÷ max(m - 1, 1) .+ 1
        held = sum(columns .* (Base.OneTo(length(columns)) .== reshape(targets, 1, :)); dims = 1)
        return ifelse.(Base.OneTo(size(draws, 2)) .== held, one(eltype(draws)), zero(eltype(draws)))
    end
    return as_eltype(T, draws * evenly_spaced(stiff.draws)),
        as_eltype(T, grads * evenly_spaced(stiff.block))
end

"""
    stiff_correction(stiff, inverse_mass, draws, grads, previous_basis, S)

The directions and eigenvalues of `inverse_mass` with the stiff directions of `stiff` (see
[`StiffDirections`](@ref)) found from the Hessians at the columns of `draws`, starting from
`previous_basis` and the whitened `grads` (see `stiff_draws`), and their summary
`(; curvatures, bulk, cap, active, basis)`: the curvatures `ψ` of the `stiff.directions`
stiffest directions, the bulk curvature `κ`, the cap `level κ`, the number of directions with
`ψ` above the cap, which are the ones scaled, and the last block, ordered by mean curvature, in
the element type of `previous_basis`. The Hessian-vector product sees arrays of element type `S`.
"""
function stiff_correction(stiff, inverse_mass, draws, grads, previous_basis, S)
    T = eltype(draws)
    m, k, b = stiff.draws, stiff.directions, stiff.block
    op = WhitenedHessian{S, T}(stiff.hvp)
    (; stds, vecs, vals) = inverse_mass

    seeds = whitened(inverse_mass, grads)
    seeds = seeds ./ max.(sqrt.(sum(abs2, seeds; dims = 1)), floatmin(T))
    previous = as_eltype(T, previous_basis[:, 1:k])
    present = sum(abs2, previous; dims = 1) .> T(0.5)
    products = hcat(ifelse.(present, previous, seeds[:, 1:k]), seeds[:, (k + 1):b])

    # Traced loops, so the Hessian-vector product is traced once. Each draw's Hessian on the
    # block fills its rows of `H` by a masked update.
    draw_of = (Base.OneTo(b * m) .- 1) .÷ b .+ 1
    H = fill!(similar(draws, (b * m, b)), 0)
    block = span_basis(products, T)
    iteration = traced(1)
    @trace track_numbers = false while iteration <= stiff.iterations
        block = span_basis(products, T)
        products = zero(block)
        i = traced(1)
        @trace track_numbers = false while i <= m
            Z = op(block, stds, vecs, vals, draws[:, i])
            products = products .+ Z
            H = ifelse.(draw_of .== i, repeat((block' * Z .+ Z' * block) ./ 2, m, 1), H)
            i += 1
        end
        iteration += 1
    end
    _, V = shifted_eigen(dropdims(sum(reshape(H, b, m, b); dims = 2); dims = 2) ./ m)
    # The curvature of each draw (rows) along each eigenvector (columns).
    along = dropdims(sum(reshape(repeat(V, m, 1) .* (H * V), b, m, b); dims = 1); dims = 1)
    top = max(maximum(along), floatmin(T))
    curvatures = top .* vec(
        sum((max.(along, zero(T)) ./ top) .^ stiff.power; dims = 1) ./ m
    ) .^ (1 / stiff.power)
    ordered = block * V
    ψ = curvatures[1:k]
    κ = maximum(curvatures[(k + 1):b])
    cap = stiff.level * κ
    scaled = (ψ .> cap) .& (cap > 0)
    shrink = ifelse.(scaled, cap ./ ψ, one(T))
    vecs, vals = whiten_on_top(inverse_mass, ordered[:, 1:k], shrink)
    summary = (;
        curvatures = ψ, bulk = κ, cap, active = sum(ifelse.(scaled, 1, 0)),
        basis = as_eltype(eltype(previous_basis), ordered),
    )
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
`whitened`) and `B = I + directions (shrink - 1) directionsᵀ` scales the whitened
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
