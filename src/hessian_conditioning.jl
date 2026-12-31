"""
    HessianConditioning(hvp=nothing; draws=2, directions=8, block=directions + 8, iterations=3,
                        power=8, level=1)

Conditions each inverse mass that a [`LowRankMassAdaptation`](@ref) fits with Hessian-vector
products of the log density: finds the most strongly curved (stiff) directions left after the fit
and shrinks the inverse mass along them. `hvp(θ, V)` returns the Hessian of the negative log
density at `θ` times each column of the matrix `V`. For positions made of several arrays (see
[`KineticSamplers.arrays`](@ref)), `θ` is such a position, and `V` and the result are ones whose
arrays have a trailing dimension of the directions. With a Reactant target the fit traces `hvp`,
under the rules of a log density. Without `hvp`, the fit takes the product from its
[`KineticSamplers.Target`](@ref) (see [`KineticSamplers.has_hessian_vector_product`](@ref)).

!!! warning "Experimental"
    `HessianConditioning` and the keyword `hessian` of [`LowRankMassAdaptation`](@ref) may change
    or be removed in a minor release.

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
later estimates, give the rule with `hessian` to a later [`KineticSamplers.Segment`](@ref) only.
"""
struct HessianConditioning{H, T}
    hvp::H
    draws::Int
    directions::Int
    block::Int
    iterations::Int
    power::T
    level::T
    function HessianConditioning{H, T}(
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

function HessianConditioning(hvp, draws, directions, block, iterations, power, level)
    T = float(promote_type(typeof(power), typeof(level)))
    return HessianConditioning{typeof(hvp), T}(hvp, draws, directions, block, iterations, power, level)
end

HessianConditioning(
    hvp = nothing; draws = 2, directions = 8, block = directions + 8, iterations = 3,
    power = 8, level = 1
) = HessianConditioning(hvp, draws, directions, block, iterations, power, level)

hessian_slots(::Nothing) = 0
hessian_slots(hessian::HessianConditioning) = hessian.directions

"""
    hessian_products(target, hessian::HessianConditioning)

The function `(θ, V) ->` the Hessian of the negative log density at the position `θ` times each
of the columns `V`: that of `hessian`, or without one that of `target` (see
`KineticSamplers.negative_hessian_products`).
"""
hessian_products(target, hessian::HessianConditioning) = hessian.hvp
hessian_products(target, ::HessianConditioning{Nothing}) = negative_hessian_products(target)
hessian_products(target::Compiling, hessian::HessianConditioning{Nothing}) =
    hessian_products(target.target, hessian)

"""
    initial_hessian_summary(hessian, target, inverse_mass)

The summary of a fit that applies no stiff directions (see `hessian_correction`) for the
[`LowRankInverseMass`](@ref) `inverse_mass`: NaN curvatures, none active and a zero block, or
`(;)` without `hessian`.
"""
initial_hessian_summary(::Nothing, target, inverse_mass) = (;)

function initial_hessian_summary(hessian::HessianConditioning, target, inverse_mass)
    (; stds, vecs, vals) = inverse_mass
    T = promote_type(eltype(vals), Float64)
    return (;
        curvatures = fill(T(NaN), hessian.directions), bulk = T(NaN), cap = T(NaN), active = 0,
        basis = zeroed(target_on(target, stds), columns_like(stds, eltype(vecs), hessian.block)),
    )
end

"""
    HessianBlock(products)

The function `(H, sums, V, inverse_mass, draws, i) -> nothing` that writes `Vᵀ A V` into the matrix
`H` and adds `A V` to `sums`, for the columns `V` and the Hessian `A` at column `i` of `draws` in the
coordinates whitened by the [`LowRankInverseMass`](@ref) `inverse_mass`. `products(θ, U)` gives
the products of the Hessian (see `hessian_products`) and sees arrays of the element type of `draws`.
"""
struct HessianBlock{P}
    products::P
end

function (op::HessianBlock)(H, sums, V, inverse_mass, draws, i)
    T, x = eltype(H), trailing_slice(draws, i)
    products(U) = as_eltype(T, op.products(x, as_eltype(eltype(x), U)))
    Z = whitened_products(products, inverse_mass, V)
    H .= direction_coordinates(V, Z)
    foreach((s, z) -> s .+= z, leaves(sums), leaves(Z))
    return nothing
end

function with_hessian(hessian::HessianConditioning, target, inverse_mass, kept, picks, previous_summary, like)
    evenly_spaced(m) = [picks[(i - 1) * (length(picks) - 1) ÷ max(m - 1, 1) + 1] for i in 1:m]
    function held(x, T, m)
        y, center = columns_like(like, T, m), arrays_on(target.backend, x.center, like)
        buffer = column_buffer(x, like, m)
        with_columns(target, (; x = buffer), (; x), evenly_spaced(m), like) do columns
            run_fit!(uncentered!, target, y, columns.x, center)
        end
        release!(buffer)
        return y
    end
    draws = held(kept.draws, eltype(like), hessian.draws)
    grads = held(kept.grads, eltype(inverse_mass.stds), hessian.block)
    basis = position_on(target.backend, previous_summary.basis, like)
    result = hessian_correction(hessian, target, inverse_mass, draws, grads, basis)
    foreach(release!, (draws, grads))
    (; vecs, vals) = inverse_mass
    isnothing(result) && return vecs, fill!(similar(vals), NaN), previous_summary
    release!(vecs)
    return result
end

uncentered!(y, x, ::Nothing) = convert_position!(y, x)
function uncentered!(y, x, center)
    foreach((b, a, c) -> b .= a .+ as_eltype(eltype(b), c), leaves(y), leaves(x), leaves(center))
    return nothing
end

function whiten!(y, inverse_mass, x)
    foreach((b, a) -> b .= a, leaves(y), leaves(whitened(inverse_mass, x)))
    return nothing
end

"""
    hessian_correction(hessian, target, inverse_mass, draws, grads, previous_basis)

The directions and eigenvalues of `inverse_mass` with the stiff directions of `hessian` (see
[`HessianConditioning`](@ref)) found from the Hessians at the `hessian.draws` columns `draws`, starting
from `previous_basis` and the whitened `hessian.block` columns `grads`, and their summary
`(; curvatures, bulk, cap, active, basis)`: the curvatures `ψ` of the `hessian.directions`
stiffest directions, the bulk curvature `κ`, the cap `level κ`, the number of directions with
`ψ` above the cap, which are the ones scaled, and the last block, ordered by mean curvature, in
the element type of `previous_basis`. The Hessian-vector product sees arrays of the element
type of `draws`. If a Hessian is not finite, the result is `nothing`. The eigenvalues of
`inverse_mass` are on the host, the other arrays on the backend of `target`.
"""
function hessian_correction(hessian, target, inverse_mass, draws, grads, previous_basis)
    m, k, b = hessian.draws, hessian.directions, hessian.block
    add_block! = HessianBlock(hessian_products(target, hessian))
    (; stds, vals) = inverse_mass
    T = eltype(stds)

    seeds = columns_like(stds, T, b)
    run_fit!(whiten!, target, seeds, inverse_mass, grads)
    norms = sqrt.(LinearAlgebra.diag(inner_products(target, seeds, seeds)))
    present = LinearAlgebra.diag(inner_products(target, previous_basis, previous_basis)) .> 0.5
    present[(k + 1):b] .= false
    from_previous = Matrix{T}(LinearAlgebra.Diagonal(present))
    from_seeds = Matrix{T}(LinearAlgebra.Diagonal(.!present ./ max.(norms, floatmin(T))))
    products = combined(target, T, (previous_basis, seeds), (from_previous, from_seeds))
    release!(seeds)

    H = zeros(T, b, b, m)
    local block
    for iteration in 1:hessian.iterations
        iteration == 1 || release!(block)
        block = span_basis(target, products)
        release!(products)
        products = zeroed(target, columns_like(stds, T, b))
        for i in 1:m
            Hi = small_array(stds, T, b, b)
            run_fit!(add_block!, target, Hi, products, block, inverse_mass, draws, i)
            H[:, :, i] = small_result(target, Hi)
        end
        if !all(isfinite, H)
            foreach(release!, (block, products))
            return nothing
        end
    end
    release!(products)
    hessians = (H .+ permutedims(H, (2, 1, 3))) ./ 2
    mean_hessian = LinearAlgebra.Symmetric(dropdims(sum(hessians; dims = 3); dims = 3) ./ m)
    V = LinearAlgebra.eigen(mean_hessian; sortby = -).vectors
    # The curvature of each draw (rows) along each eigenvector (columns).
    along = [LinearAlgebra.dot(v, view(hessians, :, :, i), v) for i in 1:m, v in eachcol(V)]
    top = max(maximum(along), floatmin(T))
    curvatures = top .* vec(
        sum((max.(along, zero(T)) ./ top) .^ hessian.power; dims = 1) ./ m
    ) .^ (1 / hessian.power)
    ψ = curvatures[1:k]
    κ = maximum(curvatures[(k + 1):b])
    cap = hessian.level * κ
    scaled = (ψ .> cap) .& (cap > 0)
    shrink = ifelse.(scaled, cap ./ ψ, one(T))
    directions = combined(target, T, (block,), (V[:, 1:k],))
    vecs, vals = whiten_on_top(target, inverse_mass, directions, shrink)
    summary = (;
        curvatures = ψ, bulk = κ, cap, active = count(scaled),
        basis = combined(target, eltype(previous_basis), (block,), (V,)),
    )
    foreach(release!, (block, directions))
    return vecs, vals, summary
end

"""
    outside_span(target, vecs, directions)

Orthonormal columns, one per column of `directions` (unit vectors), spanning the part of
`directions` outside the span of `vecs`, whose columns are orthonormal or zero: zero columns
where a direction lies in that span to within about `√eps`.
"""
function outside_span(target, vecs, directions)
    T, k = eltype(vecs), chain_count(directions)
    # `X C` minus its projection on the span of `vecs`.
    outside(X, C) = combined(target, eltype(vecs), (X, vecs), (C, -inner_products(target, vecs, X) * C))
    first_pass = outside(directions, Matrix{T}(LinearAlgebra.I, k, k))
    residual = outside(first_pass, Matrix{T}(LinearAlgebra.I, k, k))
    E = symmetric_svd(inner_products(target, residual, residual))
    tol = max(one(T), k * maximum(E.S)) * eps(T)
    scale = ifelse.(E.S .> tol, inv.(sqrt.(max.(E.S, tol))), zero(T))
    basis = combined(target, T, (residual,), (E.U .* reshape(scale, 1, :),))
    cleaned = outside(basis, Matrix{T}(LinearAlgebra.I, k, k))
    result = orthonormalized(target, cleaned)
    foreach(release!, (first_pass, residual, basis, cleaned))
    return result
end

"""
    whiten_on_top(target, inverse_mass, directions, shrink)

The directions and eigenvalues of `L B Lᵀ`, where `L` is the factor of `inverse_mass` (see
`whitened`) and `B = I + directions (shrink - 1) directionsᵀ` scales the whitened
coordinates along the orthonormal `directions`. In the scaled coordinates the result is
`A B A` with `A = I + U (√Λ - 1) Uᵀ`, which is the identity outside the span of `U` and
`directions` and is diagonalized on it.
"""
function whiten_on_top(target, inverse_mass, directions, shrink)
    (; vecs, vals) = inverse_mass
    T, r = eltype(vecs), length(vals)
    outside = outside_span(target, vecs, directions)
    # With the basis Q = [vecs outside], A Q = Q + vecs X, so (A Q)ᵀ B A Q needs only the Gram
    # products of Q and directions.
    vecs_outside = inner_products(target, vecs, outside)
    vecs_Q = hcat(inner_products(target, vecs, vecs), vecs_outside)
    gram = vcat(vecs_Q, hcat(vecs_outside', inner_products(target, outside, outside)))
    X = (sqrt.(vals) .- 1) .* vecs_Q
    vecs_X = vecs_Q[:, 1:r] * X
    AQ_AQ = gram .+ vecs_Q' * X .+ X' * vecs_Q .+ X' * vecs_X
    vecs_directions = inner_products(target, vecs, directions)
    outside_directions = inner_products(target, outside, directions)
    AQ_directions = vcat(vecs_directions, outside_directions) .+ X' * vecs_directions
    E = symmetric_svd(AQ_AQ .+ AQ_directions * ((shrink .- 1) .* AQ_directions'))
    new_vecs = combined(target, T, (vecs, outside), (E.U[1:r, :], E.U[(r + 1):end, :]))
    release!(outside)
    # Null columns of Q give zero directions, which must keep eigenvalue 1.
    present = vec(sum(E.U .* (gram * E.U); dims = 1)) .> T(0.5)
    return new_vecs, ifelse.(present, E.S, one(T))
end
