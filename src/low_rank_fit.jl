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

check_stiff(stiff) = stiff isa Union{Nothing, StiffDirections} ||
    throw(ArgumentError("stiff must be nothing or a StiffDirections, got $stiff"))

round_half_up(x) = (whole = floor(x); whole + ifelse(x - whole >= 0.5, one(whole), zero(whole)))

# With at most 2 * estimate_columns(la) draws and gradients, a smaller dimension is estimated in
# full.
full_space(la, d) = d <= 2 * estimate_columns(la)

"""
    symmetric_svd(A)

The singular value decomposition of the symmetric part of `A`, which removes roundoff
asymmetry. On the CPU it uses LAPACK's QR iteration, which converges on ill-conditioned inputs
where the default divide-and-conquer algorithm can fail.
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

# The upper triangular `U` with `A = UᵀU`, as a plain matrix: Reactant's Cholesky
# factorization has `factors` but no `U` property.
function cholesky_upper(A)
    C = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A))
    return LinearAlgebra.triu(C.uplo == 'U' ? C.factors : C.factors')
end

# Rows of the draws a high-dimensional fit standardizes at once, which bounds its working
# memory.
const FIT_BLOCK_ROWS = 8192

"""
    fit_low_rank(la, draws, grads, steps, count, previous,
                 previous_stiff=initial_stiff_summary(la.stiff, previous); stiff=la.stiff,
                 value_type=eltype(draws))

The [`LowRankInverseMass`](@ref) estimated by the rule `la` from the draws and gradients of
every chain at the steps `steps[1:count]` of `draws` and `grads` (`d × n × K`), in the order
they were drawn, and the summary of its `stiff` directions (see `stiff_correction`); or
`previous` and
`previous_stiff` if the estimate is not finite, as when a coordinate of the draws does not
vary. The entries of `steps` after `count` are ignored; with `K` chains, `length(steps) K` is at
most `estimate_columns(la)`, and outside the full space (`full_space(la, d)`) the draws are
standardized and reduced `FIT_BLOCK_ROWS` rows at a time. The scales and eigenvalues have
element type `value_type`, which is also the element type the Hessian-vector products of the
stiff directions see.
"""
function fit_low_rank(
        la, draws, grads, steps, count, previous,
        previous_stiff = initial_stiff_summary(la.stiff, previous); stiff = la.stiff,
        value_type = eltype(draws)
    )
    # The identity in XXᵀ/γ + I is about γ / ‖X‖² of XXᵀ, below Float32 resolution, so the
    # estimate is computed in at least Float64 and returned in `value_type`, with columns in
    # the element type of `previous.vecs`.
    S = value_type
    T = promote_type(S, eltype(draws), Float64)
    d, _, K = size(draws)
    columns = step_columns(steps, draws, estimate_columns(la))
    k = length(columns)
    weights = ifelse.(Base.OneTo(k) .<= count * K, one(T), zero(T))
    n = T(count * K)
    held = stiff_draws(stiff, reshape(draws, d, :), reshape(grads, d, :), columns, count * K, T)
    # Outside the span of the draws and gradients both covariances are the identity, so the
    # estimate there has eigenvalue 1 and the span is all that has to be resolved.
    full = full_space(la, d)
    if full
        raw_stds, draws_projected, grads_projected =
            standardized(reshape(draws, d, :), reshape(grads, d, :), columns, weights, n, T)
    else
        rows = min(d, FIT_BLOCK_ROWS)
        blocks = cld(d, rows)
        raw_stds = fill!(similar(draws, T, d), 0)
        gram = fill!(similar(draws, T, (2k, 2k)), 0)
        i = traced(1)
        @trace track_numbers = false while i <= blocks
            # The last block overlaps the one before; its rows already counted are masked.
            first_row = min((i - 1) * rows + 1, d - rows + 1)
            block_stds, X, A = standardized(
                row_block(draws, first_row, rows), row_block(grads, first_row, rows), columns,
                weights, n, T
            )
            raw_stds = with_row_block(raw_stds, first_row, block_stds)
            fresh = ifelse.(first_row - 1 .+ Base.OneTo(rows) .> (i - 1) * rows, one(T), zero(T))
            XA = hcat(X, A)
            gram = gram .+ (XA .* fresh)' * XA
            i += 1
        end
        coefficients, draws_projected, grads_projected = span_coordinates(gram, k, T)
    end
    # A coordinate without variation gives 0 / 0; the decompositions must not see the NaN, and
    # the estimate is rejected below.
    stds = ifelse.(isfinite.(raw_stds), raw_stds, one(T))
    components = axes(draws_projected, 1)
    identity = components .== permutedims(components)
    draw_cov = draws_projected * draws_projected' ./ la.gamma .+ identity
    grad_cov = grads_projected * grads_projected' ./ la.gamma .+ identity
    mean_cov = spd_mean(draw_cov, grad_cov)
    E = symmetric_svd(mean_cov)
    rank = size(previous.vecs, 2) - stiff_slots(la.stiff)
    vals, eigvecs = largest_log_eigenvalues(E.S, E.U, rank, la.max_wide)
    kept = (vals .> la.eigval_cutoff) .| (vals .< inv(la.eigval_cutoff))
    vals = ifelse.(kept, clamp.(vals, T(1.0e-20), T(1.0e20)), one(T))
    if full
        vecs = eigvecs
    else
        span_vecs = coefficients * (eigvecs .* reshape(kept, 1, :))
        vecs = fill!(similar(draws, T, (d, size(span_vecs, 2))), 0)
        i = traced(1)
        @trace track_numbers = false while i <= blocks
            first_row = min((i - 1) * rows + 1, d - rows + 1)
            _, X, A = standardized(
                row_block(draws, first_row, rows), row_block(grads, first_row, rows), columns,
                weights, n, T
            )
            vecs = with_row_block(vecs, first_row, hcat(X, A) * span_vecs)
            i += 1
        end
        vecs = orthonormalized(vecs)
    end
    vecs, vals, summary = with_stiff(
        stiff, LowRankInverseMass(stds, vecs, vals), held, previous_stiff, S
    )
    finite = isfinite(sum(raw_stds) + sum(vals) + sum(vecs))
    inverse_mass = LowRankInverseMass(
        select(finite, as_eltype(S, stds), previous.stds),
        select(finite, as_eltype(eltype(previous.vecs), vecs), previous.vecs),
        select(finite, as_eltype(S, vals), previous.vals)
    )
    return inverse_mass, select_tree(finite, summary, previous_stiff)
end

"""
    step_columns(steps, draws, width)

The columns of `reshape(draws, d, :)` (`draws` is `d × n × K`) at the steps `steps`, chain by
chain within each step, followed by copies of the first up to `width` columns.
"""
function step_columns(steps, draws, width)
    _, n, K = size(draws)
    padding = width - length(steps) * K
    step = [repeat(eachindex(steps); inner = K); ones(Int, padding)]
    earlier_chains = [repeat(0:(K - 1); outer = length(steps)); zeros(Int, padding)]
    return steps[step] .+ n .* earlier_chains
end


with_stiff(::Nothing, inverse_mass, held, previous_stiff, S) =
    inverse_mass.vecs, inverse_mass.vals, (;)

with_stiff(stiff::StiffDirections, inverse_mass, (draws, grads), previous_stiff, S) =
    stiff_correction(stiff, inverse_mass, draws, grads, previous_stiff.basis, S)

"""
    span_basis(data, F)

Orthonormal columns spanning the columns of `data`, one per column of `data`, built from its
Gram matrix (see `span_coefficients`) and orthonormalized once more (see
`orthonormalized`), with zero columns for directions with singular values below
`√(size(data, 2) eps(F))` times the largest. The second pass restores orthonormality for
nearly parallel columns, whose Gram matrix has the square of their condition number.
"""
span_basis(data, F) = orthonormalized(data * span_coefficients(data' * data, F))

"""
    standardized(draws, grads, columns, weights, n, T)

For the columns `columns` of `draws` and `grads`, in element type `T`: the scales
`(var(x) / var(∇log p))^(1/4)` of their rows over the `n` columns with weight 1 in `weights`,
and the centered draws and gradients divided and multiplied by them, with zero columns where
the weight is 0.
"""
function standardized(draws, grads, columns, weights, n, T)
    draws, grads = as_eltype(T, draws[:, columns]), as_eltype(T, grads[:, columns])
    row_weights = reshape(weights, 1, :)
    draws_centered = (draws .- (draws * weights) ./ n) .* row_weights
    grads_centered = (grads .- (grads * weights) ./ n) .* row_weights
    draw_var = vec(sum(abs2, draws_centered; dims = 2)) ./ n
    grad_var = vec(sum(abs2, grads_centered; dims = 2)) ./ n
    raw_stds = clamp.(sqrt.(sqrt.(draw_var ./ grad_var)), T(1.0e-10), T(1.0e10))
    stds = ifelse.(isfinite.(raw_stds), raw_stds, one(T))
    return raw_stds, draws_centered ./ stds, grads_centered .* stds
end

# The rows of a block as an index array: a range with a traced start cannot index a traced
# array.
block_rows(first_row, rows) = first_row .+ (0:(rows - 1))

"""
    row_block(x, first_row, rows)

The `rows` rows of `reshape(x, d, :)` (`x` is `d × n × K`) from `first_row` on.
"""
function row_block(x, first_row, rows)
    # Indexed before the reshape: a lazy reshape of a view divides for every element it reads.
    return reshape(x[block_rows(first_row, rows), :, :], rows, :)
end

"""
    with_row_block(x, first_row, block)

`x`, updated in place, with the rows from `first_row` on replaced by `block`.
"""
function with_row_block(x::AbstractVector, first_row, block)
    x[block_rows(first_row, length(block))] = block
    return x
end

function with_row_block(x::AbstractMatrix, first_row, block)
    x[block_rows(first_row, size(block, 1)), :] = block
    return x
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
    span_coordinates(gram, k, F)

Coordinates on the span of the columns of `hcat(draws, grads)`, each with `k` columns, from
their Gram matrix `gram`: the coefficients `C` of the basis `hcat(draws, grads) * C` (see
`span_coefficients`), and the coordinates of `draws` and `grads` in it.
"""
function span_coordinates(gram, k, F)
    coefficients = span_coefficients(gram, F)
    coordinates = coefficients' * gram
    return coefficients, coordinates[:, 1:k], coordinates[:, (k + 1):end]
end

"""
    orthonormalized(vecs)

`vecs` times `(vecsᵀ vecs)^(-1/2)`, restricted to its eigenvalues above 1/2: for columns that
are nearly orthonormal or zero, the orthonormal columns closest to them, with the zero columns
kept.
"""
function orthonormalized(vecs)
    E = symmetric_svd(vecs' * vecs)
    scale = ifelse.(E.S .> 0.5, inv.(sqrt.(max.(E.S, 0.5))), zero(eltype(E.S)))
    return vecs * ((E.U .* reshape(scale, 1, :)) * E.U')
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

select_tree(condition, a::AbstractArray, b::AbstractArray) = select(condition, a, b)
select_tree(condition, a::Number, b::Number) = ifelse(condition, a, b)
select_tree(condition, a::Union{Tuple, NamedTuple}, b::Union{Tuple, NamedTuple}) =
    map((x, y) -> select_tree(condition, x, y), a, b)
