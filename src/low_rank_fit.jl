unbounded(x) = something(x, typemax(Int))

check_max_wide(max_wide) = isnothing(max_wide) || max_wide >= 0 ||
    throw(ArgumentError("max_wide must be nonnegative or nothing, got $max_wide"))

function column_eltype_parameter(E, name = :vecs_eltype)
    isnothing(E) && return Nothing
    E isa Type{<:AbstractFloat} ||
        throw(ArgumentError("$name must be nothing or a floating-point type, got $E"))
    return E
end

column_eltype(::Type{Nothing}, default) = default
column_eltype(::Type{E}, default) where {E} = E

round_half_up(x) = (whole = floor(x); whole + ifelse(x - whole >= 0.5, one(whole), zero(whole)))

# With at most 2 * estimate_columns(la) draws and gradients, a smaller dimension is estimated in
# full.
full_space(la, d) = d <= 2 * estimate_columns(la)

"""
    symmetric_svd(A)

The singular value decomposition of the symmetric part of `A`, which removes roundoff
asymmetry. It uses LAPACK's QR iteration, which converges on ill-conditioned inputs where the
default divide-and-conquer algorithm can fail.
"""
symmetric_svd(A) = svd_robust((A .+ A') ./ 2)

svd_robust(A::StridedMatrix{<:LinearAlgebra.BlasFloat}) = svd(A; alg = LinearAlgebra.QRIteration())
svd_robust(A) = svd(A)

"""
    spd_mean(a, b)

The geometric mean of the symmetric positive definite matrices `a` and `b⁻¹`: the symmetric
positive definite `x` with `x b x = a`. With the Cholesky factors `b = UᵀU` and `a = LLᵀ` and
the singular value decomposition `U L = W S Vᵀ`, it is `x = U⁻¹ W S Wᵀ U⁻ᵀ`. This stays
accurate when `a` and `b` are ill-conditioned, unlike forming `b^(±1/2)` from their
eigenvalues, which loses the directions where `b` is small to roundoff.
"""
function spd_mean(a, b)
    U = cholesky_upper(b)
    F = svd_robust(U * cholesky_upper(a)')
    Z = LinearAlgebra.UpperTriangular(U) \ F.U
    return (Z .* reshape(F.S, 1, :)) * Z'
end

# The upper triangular `U` with `A = UᵀU`, as a plain matrix.
cholesky_upper(A) = Matrix(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A)).U)

# The columns of draws, and of gradients, that a fit reads at once in `Float64`, which bounds its
# working memory beside the records.
const FIT_COLUMNS = 32

# The columns copied from the records by one call. Under Reactant the
# compile time of the copy grows quickly with this number times that of the position's arrays.
const COPIED_COLUMNS = 8

"""
    KeptSteps(blocks, center = nothing)

The steps kept of a recorder of positions: the positions `blocks`, oldest first, whose arrays have
a dimension of the steps of a block after their own, and for several chains one of the chains
after it. The positions recorded are those of `blocks` plus the position `center`, or those of
`blocks` for `nothing`.
"""
struct KeptSteps{A, C}
    blocks::Vector{A}
    center::C
end

KeptSteps(blocks) = KeptSteps(blocks, nothing)

kept_steps(x::KeptSteps) = x
kept_steps(x) = KeptSteps([x])

host_steps(x::KeptSteps) = KeptSteps(map(on_host, x.blocks), on_host(x.center))

# The steps and chains of each block of `kept`. The position `like` of one chain tells the
# dimensions of its arrays from those of steps and chains.
function block_size(kept, like)
    a, k = first(leaves(first(kept.blocks))), ndims(first(leaves(like)))
    return size(a, k + 1), size(a, k + 2)
end

# Where each column that a fit reads is kept: every chain at each of the steps `selected`.
function chain_columns(kept, like, selected)
    per_block, K = block_size(kept, like)
    return [
        (; block = cld(j, per_block), step = mod1(j, per_block), chain) for j in selected for chain in 1:K
    ]
end

"""
    Compiling(target)

Stands for `target` in a fit that compiles its programs without running them. The host reads
stand-ins for their results, zero vectors and identity matrices (see `small_result`), with which a
fit must take every branch that calls a program.
"""
struct Compiling{T, B}
    target::T
    backend::B
end

Compiling(target) = Compiling(target, target.backend)

# Whether the arrays of `x` are on devices, and the release of their memory there, after which
# nothing may read them. The Reactant extension adds the methods for its arrays.
on_devices(x) = device_array(first(leaves(x)))
device_array(a) = false
release!(x) = foreach(release_array!, leaves(x))
release_array!(a) = nothing

# An uninitialized position like `like` with element type `T`, or with `n` columns.
position_like(like, ::Type{T}) where {T} = map_arrays(a -> similar_axes(identity, a, T), like)
columns_like(like, ::Type{T}, n) where {T} =
    map_arrays(a -> similar_axes(axs -> (axs..., Base.OneTo(n)), a, T), like)

# The target whose programs work on the arrays of `x` where they are.
target_on(target, x) = on_devices(x) ? target : Target(nothing)

# `x` with its arrays set to zero in place. Under Reactant `fill!` would compile at every call.
zeroed(target, x) = (run_fit!(set_zero!, target, x); x)
function set_zero!(x)
    foreach(a -> a .= 0, leaves(x))
    return nothing
end

# A small uninitialized array on the backend of the position `like`, the same on every device, and
# the host copy of what a program wrote into it.
small_array(like, T, dims...) = similar_axes(_ -> map(Base.OneTo, dims), first(leaves(like)), T)
small_result(target, a) = on_host(a)
small_result(::Compiling, a::AbstractVector) = zeros(eltype(a), size(a))
small_result(::Compiling, a::AbstractMatrix) = Matrix{eltype(a)}(LinearAlgebra.I, size(a))

"""
    inner_products(target, V, W)

`VᵀW` on the host for the columns `V` and `W`, positions with a trailing dimension, computed in at
least `Float64`.
"""
function inner_products(target, V, W)
    G = small_array(V, promote_type(eltype(V), Float64), chain_count(V), chain_count(W))
    run_fit!(inner_products!, target, G, V, W)
    return small_result(target, G)
end

function inner_products!(G, V, W)
    T = eltype(G)
    G .= direction_coordinates(as_eltype(T, V), as_eltype(T, W))
    return nothing
end

"""
    combined(target, T, columns, coefficients)

New columns `Σᵢ columns[i] coefficients[i]` of element type `T`, for tuples of columns and of host
matrices.
"""
function combined(target, T, columns, coefficients)
    W = zeroed(target, resized(first(columns), T, size(first(coefficients), 2)))
    run_fit!(add_combined!, target, W, columns, coefficients)
    return W
end

function add_combined!(W, columns, coefficients)
    foreach(columns, coefficients) do V, C
        foreach(leaves(W), leaves(V)) do w, v
            w .+= reshape(direction_columns(v) * C, size(w))
        end
    end
    return nothing
end

# Uninitialized columns like `V`, of element type `T` and `n` in number.
resized(V, T, n) = map_arrays(a -> similar_axes(axs -> (Base.front(axs)..., Base.OneTo(n)), a, T), V)

function convert_position!(y, x)
    foreach((b, a) -> b .= a, leaves(y), leaves(x))
    return nothing
end

"""
    column_buffer(kept, like, n)

An uninitialized position like `like` with `n` columns, of the element type of the steps `kept`,
where those are kept.
"""
column_buffer(kept, like, n) = map_arrays(like, first(kept.blocks)) do l, b
    similar_axes(axs -> (axs[1:ndims(l)]..., Base.OneTo(n)), b, eltype(b))
end

"""
    with_columns(f, target, buffers, kept, picks, like)

`f` of the columns `picks` (see `chain_columns`) of each of the steps in the named tuple `kept`,
read into `buffers` and laid out on the backend of `target` like the position `like`. The values of
the columns after the last pick mean nothing. `f` may not keep the columns.
"""
function with_columns(f, target, buffers, kept, picks, like)
    columns = map((b, x) -> read_columns!(target, b, x, picks, like), buffers, kept)
    result = f(columns)
    foreach((c, b) -> c === b || release_array!(c), leaves(columns), leaves(buffers))
    return result
end

function read_columns!(target, buffer, kept, picks, like)
    reader = target_on(target, buffer)
    for into in Iterators.partition(eachindex(picks), COPIED_COLUMNS)
        # One program copies any number of picks: a last group with fewer repeats its last one.
        columns = [min(first(into) + i, last(into)) for i in 0:(COPIED_COLUMNS - 1)]
        copied = picks[columns]
        blocks = ntuple(i -> kept.blocks[copied[i].block], COPIED_COLUMNS)
        steps, chains = map(p -> p.step, copied), map(p -> p.chain, copied)
        run_fit!(copy_columns!, reader, buffer, blocks, columns, steps, chains)
    end
    return position_on(target.backend, buffer, like)
end

# Writes into column `into[i]` of `columns` the step `steps[i]` of chain `chains[i]` of `blocks[i]`.
function copy_columns!(columns, blocks, into, steps, chains)
    @allowscalar for (i, block) in pairs(blocks)
        copy_column!(columns, block, into[i], steps[i], chains[i])
    end
    return nothing
end

function copy_column!(columns, block, i, step, chain)
    foreach(leaves(columns), leaves(block)) do c, b
        dims = ntuple(_ -> Colon(), ndims(c) - 1)
        c[dims..., i] = ndims(b) == ndims(c) ? slice(b, dims..., step) : slice(b, dims..., step, chain)
    end
    return nothing
end

# The Reactant extension indexes traced arrays, which have no view at a traced index.
slice(a, indices...) = view(a, indices...)

filled_columns(x, m) = chain_row(Base.OneTo(size(x, ndims(x))) .<= m, x)

# Adds the first `m` of `columns` to the means and the sums of squared deviations of the `n`
# columns before them.
function add_columns!(moments, columns, m, n)
    foreach(leaves(moments.means), leaves(moments.squares), leaves(columns)) do mean, squares, x
        T, k, filled = eltype(mean), ndims(x), filled_columns(x, m)
        center = dropdims(sum(ifelse.(filled, T.(x), zero(T)); dims = k); dims = k) ./ m
        deviations = ifelse.(filled, x .- center, zero(T))
        shift = center .- mean
        squares .+= dropdims(sum(abs2, deviations; dims = k); dims = k) .+ shift .^ 2 .* (n * m / (n + m))
        mean .+= shift .* (m / (n + m))
    end
    return nothing
end

"""
    fit_scales!(stds, invalid, moments)

The scales `(var(x) / var(∇log p))^(1/4)` of the coordinates from the moments of the draws and
gradients, and the number of coordinates without one, which get 1: those whose draws and
gradients do not vary.
"""
function fit_scales!(stds, invalid, moments)
    counts = map(leaves(stds), leaves(moments.squares.draws), leaves(moments.squares.grads)) do s, x, g
        T = eltype(s)
        ratio = x ./ g
        s .= ifelse.(isnan.(ratio), one(T), clamp.(sqrt.(sqrt.(ratio)), T(1.0e-10), T(1.0e10)))
        sum(ifelse.(isnan.(ratio), one(T), zero(T)))
    end
    invalid .= sum(counts)
    return nothing
end

# Writes into `Z` the first `m` draws and then gradients of `columns`, centered and divided and
# multiplied by `stds`, with zeros for the other columns.
function standardize!(Z, columns, moments, stds, m)
    (; means) = moments
    foreach(
        leaves(Z), leaves(columns.draws), leaves(columns.grads), leaves(means.draws),
        leaves(means.grads), leaves(stds)
    ) do z, x, g, x_mean, g_mean, s
        T, c, filled = eltype(z), size(x, ndims(x)), filled_columns(x, m)
        view(z, trailing_indices(z, 1:c)...) .= ifelse.(filled, (x .- x_mean) ./ s, zero(T))
        view(z, trailing_indices(z, (c + 1):(2c))...) .= ifelse.(filled, (g .- g_mean) .* s, zero(T))
    end
    return nothing
end

"""
    fit_low_rank(la, target, draws, grads, picks, previous, previous_summary)

The [`LowRankInverseMass`](@ref) estimated by the rule `la` from the columns `picks` (see
`chain_columns`) of the draws and gradients kept in `draws` and `grads` (see `KeptSteps`), and the
summary of its stiff directions (see `with_hessian`); or `previous` and `previous_summary` if the
estimate is not finite, as when neither the draws nor the gradients of a coordinate vary.

Everything of the size of a position stays on the backend of `target`, laid out like `previous`,
and is read `FIT_COLUMNS` columns at a time by the functions given to `run_fit!`; the matrices of
the size of the number of columns are decomposed on the host.
"""
function fit_low_rank(la, target, draws, grads, picks, previous, previous_summary)
    like, kept = previous.stds, (; draws, grads)
    rank = length(previous.vals) - hessian_slots(la.hessian)
    estimate = estimate_low_rank(la, target, kept, picks, like, rank)
    isnothing(estimate) && return previous, previous_summary
    (; stds) = estimate
    vecs, vals, summary = with_hessian(la.hessian, target, estimate, kept, picks, previous_summary, like)
    if !all(isfinite, vals)
        foreach(release!, (stds, vecs))
        return previous, previous_summary
    end
    fitted = LowRankInverseMass(
        in_eltype(target, eltype(like), stds), in_eltype(target, eltype(previous.vecs), vecs),
        as_eltype(eltype(like), vals)
    )
    return fitted, summary
end

# The estimate of `fit_low_rank` before its stiff directions, or `nothing` if it is not finite.
function estimate_low_rank(la, target, kept, picks, like, rank)
    # The identity in XXᵀ/γ + I is about γ / ‖X‖² of XXᵀ, below Float32 resolution, so the
    # estimate is computed in at least Float64.
    T = promote_type(eltype(like), Float64)
    parts = collect(Iterators.partition(eachindex(picks), FIT_COLUMNS))
    buffers = map(x -> column_buffer(x, like, FIT_COLUMNS), kept)
    with_part(f, part) = with_columns(f, target, buffers, kept, view(picks, part), like)

    unset(_) = position_like(like, promote_type(eltype(like), Float64))
    moments = zeroed(target, (means = map(unset, kept), squares = map(unset, kept)))
    for part in parts
        with_part(part) do columns
            run_fit!(add_columns!, target, moments, columns, length(part), first(part) - 1)
        end
    end
    stds, invalid = position_like(like, T), small_array(like, T, 1)
    run_fit!(fit_scales!, target, stds, invalid, moments)

    standardized!(Z, part) = with_part(part) do columns
        run_fit!(standardize!, target, Z, columns, moments, stds, length(part))
        Z
    end
    # Outside the span of the draws and gradients both covariances are the identity, so the
    # estimate there has eigenvalue 1 and the span is all that has to be resolved.
    fit_directions = full_space(la, length(like)) ? full_directions : span_directions
    directions = only(small_result(target, invalid)) == 0 ?
        fit_directions(standardized!, la, target, parts, like, T, rank) : nothing
    foreach(release!, (moments, buffers))
    isnothing(directions) || return LowRankInverseMass(stds, directions...)
    release!(stds)
    return nothing
end

"""
    full_directions(standardized!, la, target, parts, like, T, rank)
    span_directions(standardized!, la, target, parts, like, T, rank)

The directions, laid out like the position `like` in element type `T`, and the eigenvalues that the
rule `la` keeps (see `geometric_mean_directions`), or `nothing` if the data are not finite. The
first resolves all coordinates, the second the span of the draws and gradients.
`standardized!(Z, part)` writes the standardized draws and gradients in `part`, one of the ranges
`parts`, into the columns `Z` and returns `Z`.
"""
function full_directions(standardized!, la, target, parts, like, T, rank)
    n = last(last(parts))
    Z = columns_like(like, T, 2 * FIT_COLUMNS)
    data = zeros(T, length(like), 2n)
    for part in parts
        within = draws_and_grads(eachindex(part), FIT_COLUMNS)
        data[:, draws_and_grads(part, n)] = gathered(target, standardized!(Z, part))[:, within]
    end
    release!(Z)
    all(isfinite, data) || return nothing
    vecs, vals = geometric_mean_directions(la, data[:, 1:n], data[:, (n + 1):end], rank)
    return position_on(target.backend, split_rows(vecs, like), like), vals
end

function span_directions(standardized!, la, target, parts, like, T, rank)
    n = last(last(parts))
    Z, Y = (columns_like(like, T, 2 * FIT_COLUMNS) for _ in 1:2)
    rows = map(part -> draws_and_grads(part, n), parts)
    within = map(part -> draws_and_grads(eachindex(part), FIT_COLUMNS), parts)
    gram = zeros(T, 2n, 2n)
    standardized!(Z, first(parts))
    for i in eachindex(parts)
        # In descending order, the last part read is the one that the next `i` needs.
        for j in reverse(i:lastindex(parts))
            other = i == j ? Z : standardized!(Y, parts[j])
            G = inner_products(target, Z, other)[within[i], within[j]]
            gram[rows[i], rows[j]] = G
            gram[rows[j], rows[i]] = G'
        end
        Z, Y = Y, Z
    end
    if !all(isfinite, gram)
        foreach(release!, (Z, Y))
        return nothing
    end

    coefficients = span_coefficients(gram, T)
    projected = coefficients' * gram
    vecs, vals = geometric_mean_directions(la, projected[:, 1:n], projected[:, (n + 1):end], rank)
    span_vecs = coefficients * (vecs .* reshape(vals .!= 1, 1, :))
    spanning = zeroed(target, columns_like(like, T, rank))
    for i in eachindex(parts)
        C = zeros(T, 2 * FIT_COLUMNS, rank)
        C[within[i], axes(span_vecs, 2)] = span_vecs[rows[i], :]
        run_fit!(add_combined!, target, spanning, (standardized!(Z, parts[i]),), (C,))
    end
    directions = orthonormalized(target, spanning)
    foreach(release!, (Z, Y, spanning))
    # A direction beyond those of the draws and gradients is zero, with eigenvalue 1.
    return directions, [vals; ones(T, rank - length(vals))]
end

# The columns `columns` of the draws and those of the gradients, which follow `n` columns of draws.
draws_and_grads(columns, n) = [columns; n .+ columns]

# The columns `Z`, whose arrays follow one another in the rows of a host matrix.
gathered(target, Z) = joined_rows(on_host(Z))
gathered(::Compiling, Z) = Matrix{eltype(Z)}(LinearAlgebra.I, length(Z) ÷ chain_count(Z), chain_count(Z))

# The position or columns `x` in element type `T`, laid out as `x` is, whose memory is released
# if it is copied.
function in_eltype(target, T, x)
    eltype(x) === T && return x
    y = position_like(x, T)
    run_fit!(convert_position!, target, y, x)
    release!(x)
    return y
end

"""
    geometric_mean_directions(la, draws, grads, rank)

At most `rank` eigenvectors and the eigenvalues of the geometric mean of the covariance of `draws`
and the inverse covariance of `grads`, both standardized and regularized by `la.gamma`, that the
rule `la` keeps; eigenvalues within its cutoff are 1.
"""
function geometric_mean_directions(la, draws, grads, rank)
    T = eltype(draws)
    draw_cov = draws * draws' ./ la.gamma + LinearAlgebra.I
    grad_cov = grads * grads' ./ la.gamma + LinearAlgebra.I
    E = symmetric_svd(spd_mean(draw_cov, grad_cov))
    vals, vecs = largest_log_eigenvalues(E.S, E.U, rank, la.max_wide)
    kept = (vals .> la.eigval_cutoff) .| (vals .< inv(la.eigval_cutoff))
    return vecs, ifelse.(kept, clamp.(vals, T(1.0e-20), T(1.0e20)), one(T))
end

"""
    with_hessian(hessian, target, inverse_mass, kept, picks, previous_summary, like)

The directions, the eigenvalues and the summary of the estimate `inverse_mass` corrected by
`hessian`, from the columns `picks` of the draws and gradients in `kept` (see `fit_low_rank`) and the
summary `previous_summary` of the previous fit. Directions that are not those of `inverse_mass` replace
them, and the memory of the latter is released. Eigenvalues that are not finite reject the fit.

A type of `hessian` has methods of this function, of `hessian_slots`, the number of columns it adds to
the inverse mass, and of `initial_hessian_summary`. All summaries have the same type and sizes, and
the arrays of the size of a position are used by functions given to `run_fit!`.
"""
with_hessian(::Nothing, target, inverse_mass, kept, picks, previous_summary, like) =
    inverse_mass.vecs, inverse_mass.vals, (;)

"""
    span_basis(target, data)

Orthonormal columns spanning the columns `data`, one per column of `data`, built from its Gram
matrix (see `span_coefficients`) and orthonormalized once more (see `orthonormalized`), with
zero columns for directions with singular values below `√(n eps)` times the largest, for `n`
columns. The second pass restores orthonormality for nearly parallel columns, whose Gram matrix
has the square of their condition number.
"""
function span_basis(target, data)
    T = eltype(data)
    coefficients = span_coefficients(inner_products(target, data, data), T)
    first_pass = combined(target, T, (data,), (coefficients,))
    basis = orthonormalized(target, first_pass)
    release!(first_pass)
    return basis
end

"""
    span_coefficients(gram, F)

The coefficients `C` of an orthonormal basis `X * C` of the span of the columns of `X`, from
their Gram matrix `gram = XᵀX`: orthonormal up to `F`'s precision times the condition number of
the Gram matrix, with zero columns for Gram eigenvalues below `size(gram, 1) eps(F)` times the
largest.
"""
function span_coefficients(gram, F)
    E = symmetric_svd(gram)
    tol = size(gram, 1) * eps(F) * maximum(E.S)
    scale = ifelse.(E.S .> tol, inv.(sqrt.(max.(E.S, tol))), zero(F))
    return E.U .* reshape(scale, 1, :)
end

"""
    orthonormalized(target, vecs)

New columns `vecs` times `(vecsᵀ vecs)^(-1/2)`, restricted to its eigenvalues above 1/2: for columns
that are nearly orthonormal or zero, the orthonormal columns closest to them, with the zero
columns kept.
"""
orthonormalized(target, vecs) =
    combined(target, eltype(vecs), (vecs,), (orthonormalizing(inner_products(target, vecs, vecs)),))

function orthonormalizing(gram)
    E = symmetric_svd(gram)
    scale = ifelse.(E.S .> 0.5, inv.(sqrt.(max.(E.S, 0.5))), zero(eltype(E.S)))
    return (E.U .* reshape(scale, 1, :)) * E.U'
end

"""
    largest_log_eigenvalues(vals, vecs, max_rank, max_wide=max_rank)

The eigenvalues `vals` (in decreasing order) and eigenvectors `vecs` reduced to the
`max_rank` with the largest `|log λ|`, of which at most `max_wide` have `λ > 1`: the largest
`a ≤ max_wide` and the smallest `max_rank - a`. A value above 1 beyond the largest `max_wide`
becomes 1.
"""
function largest_log_eigenvalues(vals, vecs, max_rank, max_wide = max_rank)
    m = length(vals)
    max_rank >= m && max_wide >= m && return vals, vecs
    r = min(max_rank, m)
    # λᵢ comes before λⱼ (j from the end) when log λᵢ ≥ -log λⱼ; both sequences decrease.
    from_top = min(sum(ifelse.(vals[1:r] .* vals[(m - r + 1):m] .>= 1, 1, 0)), max_wide)
    picks = collect(1:r)
    picks = ifelse.(picks .<= from_top, picks, picks .+ (m - r))
    picked = vals[picks]
    picked = ifelse.((picked .<= 1) .| (picks .<= max_wide), picked, one(eltype(picked)))
    return picked, vecs[:, picks]
end

"""
    fit_selection(n, m)

`m` evenly spaced positions in `1:n`, rounded half to even.
"""
function fit_selection(n, m)
    spacing = max(m - 1, 1)
    return map(1:m) do k
        below = 1 + ((k - 1) * (n - 1)) ÷ spacing
        twice_remainder = 2 * rem((k - 1) * (n - 1), spacing)
        below + ((twice_remainder > spacing) | ((twice_remainder == spacing) & isodd(below)))
    end
end
