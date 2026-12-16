"""
    LowRankMassAdaptation(; gamma=1e-5, eigval_cutoff=2.0, early_fraction=0.3,
                          final_fraction=0.15, early_switch=10, first_window=80,
                          window_growth=1.5, max_window=nothing, update_every=1,
                          max_rank=nothing, max_wide=nothing, skip_unmoved=true,
                          record_every=1, stiff=nothing, vecs_eltype=nothing)

Adaptation of a [`LowRankInverseMass`](@ref) over the `num_warmup` iterations that the adaptation
holding it gives it (see [`WalnutsAdaptation`](@ref), [`IsokineticAdaptation`](@ref) and
[`PooledAdaptation`](@ref)), as in nutpie:

- the draws and their gradients are kept in a foreground and a background window; when the
  background window holds enough draws, the foreground draws are dropped and the background
  window becomes the foreground. The switch comes every `early_switch` draws during the first
  `early_fraction` of warmup, and after that when the background holds the current window
  size, which starts at `first_window` and grows by `window_growth` at each switch up to
  `max_window`. No switch happens if the next window would reach the last `final_fraction`
  of warmup, unless the background already holds `max_window` draws;
- at each switch, and every `update_every` draws in between, before the last
  `final_fraction` of warmup, the inverse mass is estimated from all kept draws: the
  diagonal scale `(var(θ) / var(∇log p))^(1/4)`, then, in that scale, the geometric mean of
  the regularized draw covariance and inverse gradient covariance (with `gamma` weighting the
  identity against the summed outer products). Its eigenvalues between `1 / eigval_cutoff`
  and `eigval_cutoff` are set to 1, and at most `max_rank` directions, those with the
  largest `|log λ|`, are kept, of which at most `max_wide` have `λ > 1`.

`max_window = nothing` leaves the windows unbounded, `update_every = nothing` estimates only
at switches, and `max_rank = nothing` and `max_wide = nothing` keep every direction. With `skip_unmoved`, as in
nutpie, the windows skip a draw that is the starting point of its transition, or within four
macro steps of it when a macro step failed. With `record_every = k`, only every `k`-th draw
joins the windows, so a window of the same size spans `k` times more of the chain; window sizes
count the draws held, and `update_every` counts every `k`-th draw. The draws and gradients
live in fixed-size buffers, so the estimate traces.

With `stiff = StiffDirections(hvp; ...)`, each estimate from a fraction of warmup on also
shrinks the inverse mass along stiff directions found from Hessian-vector products at held
draws (see [`StiffDirections`](@ref)); they take `stiff.directions` more columns of the
[`LowRankInverseMass`](@ref).

The estimate is computed in at least `Float64`. Its columns are stored with element type
`vecs_eltype`, by default that of the starting inverse mass (or of the positions, for a
diagonal one); `vecs_eltype = Float32` halves the memory of the columns for `Float64`
positions.
"""
struct LowRankMassAdaptation{T, S, E}
    num_warmup::Int
    gamma::T
    eigval_cutoff::T
    early_fraction::T
    final_fraction::T
    early_end::Int
    final_start::Int
    early_switch::Int
    first_window::Int
    window_growth::T
    max_window::Int
    update_every::Int
    max_rank::Int
    max_wide::Int
    skip_unmoved::Bool
    record_every::Int
    stiff::S
    capacity::Int
end

function LowRankMassAdaptation(;
        gamma = 1.0e-5, eigval_cutoff = 2.0, early_fraction = 0.3,
        final_fraction = 0.15, early_switch = 10, first_window = 80, window_growth = 1.5,
        max_window = nothing, update_every = 1, max_rank = nothing, max_wide = nothing,
        skip_unmoved = true, record_every = 1, stiff = nothing, vecs_eltype = nothing
    )
    gamma > 0 || throw(ArgumentError("gamma must be positive, got $gamma"))
    eigval_cutoff > 1 ||
        throw(ArgumentError("eigval_cutoff must be greater than 1, got $eigval_cutoff"))
    0 <= early_fraction < 1 ||
        throw(ArgumentError("early_fraction must be in [0, 1), got $early_fraction"))
    0 <= final_fraction <= 1 ||
        throw(ArgumentError("final_fraction must be in [0, 1], got $final_fraction"))
    early_switch >= 1 || throw(ArgumentError("early_switch must be at least 1, got $early_switch"))
    first_window >= 1 || throw(ArgumentError("first_window must be at least 1, got $first_window"))
    window_growth >= 1 ||
        throw(ArgumentError("window_growth must be at least 1, got $window_growth"))
    for (name, value) in (
            (:max_window, max_window), (:update_every, update_every), (:max_rank, max_rank),
        )
        isnothing(value) || value >= 1 ||
            throw(ArgumentError("$name must be at least 1 or nothing, got $value"))
    end
    check_max_wide(max_wide)
    record_every >= 1 ||
        throw(ArgumentError("record_every must be at least 1, got $record_every"))
    check_stiff(stiff)
    E = column_eltype_parameter(vecs_eltype)
    T = float(promote_type(typeof(gamma), typeof(eigval_cutoff), typeof(window_growth)))
    return LowRankMassAdaptation{T, typeof(stiff), E}(
        0, gamma, eigval_cutoff, early_fraction, final_fraction, 0, 0, early_switch,
        first_window, window_growth, unbounded(max_window), unbounded(update_every),
        unbounded(max_rank), unbounded(max_wide), skip_unmoved, record_every, stiff, 0
    )
end

function scheduled_mass(la::LowRankMassAdaptation, num_warmup)
    check_schedule_length(la, num_warmup)
    la = with_fields(
        la, (;
            num_warmup, early_end = unsafe_trunc(Int, la.early_fraction * num_warmup),
            final_start = num_warmup - unsafe_trunc(Int, la.final_fraction * num_warmup),
        )
    )
    return with_fields(la, (; capacity = window_capacity(la)))
end

unbounded(x) = something(x, typemax(Int))

check_max_wide(max_wide) = isnothing(max_wide) || max_wide >= 0 ||
    throw(ArgumentError("max_wide must be nonnegative or nothing, got $max_wide"))

function column_eltype_parameter(E, name = :vecs_eltype)
    isnothing(E) && return Nothing
    E isa Type{<:AbstractFloat} ||
        throw(ArgumentError("$name must be nothing or a floating-point type, got $E"))
    return E
end

# The element type of the stored columns of a low-rank mass adaptation, or `default`.
vecs_eltype(::LowRankMassAdaptation{T, S, E}, default) where {T, S, E} = column_eltype(E, default)
column_eltype(::Type{Nothing}, default) = default
column_eltype(::Type{E}, default) where {E} = E

check_stiff(stiff) = stiff isa Union{Nothing, StiffDirections} ||
    throw(ArgumentError("stiff must be nothing or a StiffDirections, got $stiff"))

round_half_up(x) = (whole = floor(x); whole + ifelse(x - whole >= 0.5, one(whole), zero(whole)))

"""
    window_update(la::LowRankMassAdaptation, draw, count, split, window, kept=true)

The window bookkeeping for draw number `draw` (from 0), which joins the windows if `kept` and
it is one of every `la.record_every` draws: `count` draws are kept, the first `split` of them
in the foreground, and `window` is the current main-phase window size. Returns whether the
windows are adapting (`adapting`), whether the draw joins them (`added`), the number of draws
held once it is added (`held`), whether the windows switch, how many draws to drop from the
front, and the new `count`, `split` and `window`.
"""
function window_update(la::LowRankMassAdaptation, draw, count, split, window, kept = true)
    adapting = draw < la.final_start
    early = draw < la.early_end
    window = ifelse(draw == la.early_end, min(max(window, count - split), la.max_window), window)
    added = adapting & kept & (rem(draw, la.record_every) == 0)
    count = count + ifelse(added, 1, 0)
    held = count
    background = count - split
    switch_after = ifelse(early, la.early_switch, window)
    grown = max(window + 1, unsafe_trunc(Int, round_half_up(window * la.window_growth)))
    next_window = ifelse(early, la.early_switch, min(grown, la.max_window))
    late = next_window * la.record_every + draw > la.final_start
    switching = adapting & (background >= switch_after) & (!late | (background >= la.max_window))
    dropped = ifelse(switching, split, 0)
    count = count - dropped
    split = ifelse(switching, count, split)
    window = ifelse(switching & !early, next_window, window)
    return (; adapting, added, held, switching, dropped, count, split, window)
end

"""
    window_capacity(la::LowRankMassAdaptation)

The most draws the windows hold at once during `la.num_warmup` iterations.
"""
function window_capacity(la::LowRankMassAdaptation)
    count, split, window, capacity = 0, 0, la.first_window, 3
    for draw in 0:(la.num_warmup - 1)
        (; held, count, split, window) = window_update(la, draw, count, split, window)
        capacity = max(capacity, held)
    end
    return capacity
end

"""
    LowRankMassState

The kept draws and gradients of a [`LowRankMassAdaptation`](@ref) (columns of `draws` and
`grads` in a ring starting at column `start + 1`, `count` of them, the first `split` in the
foreground), the current window size, the draw of the last estimate, the current
[`LowRankInverseMass`](@ref), and in `stiff` the summary of the stiff directions of the latest
estimate (see `stiff_correction` and `initial_stiff_summary`).
"""
struct LowRankMassState{M, S, I, L, F}
    draws::M
    grads::M
    slots::S
    start::I
    count::I
    split::I
    window::I
    last_update::I
    inverse_mass::L
    stiff::F
end

# The number of draws an estimate can use.
estimate_columns(la::LowRankMassAdaptation) = la.capacity

# With at most 2 * estimate_columns(la) draws and gradients, a smaller dimension is estimated in
# full.
full_space(la, d) = d <= 2 * estimate_columns(la)

# The columns of the estimate from the draws, followed by those of the stiff directions.
draw_rank(la, d) = min(full_space(la, d) ? d : 2 * estimate_columns(la), la.max_rank)
low_rank_dimension(la, d) = draw_rank(la, d) + stiff_slots(la.stiff)

function fresh_mass(la::LowRankMassAdaptation, θ, inverse_mass)
    Base.require_one_based_indexing(θ)
    check_scheduled(la)
    check_stiff_products(la.stiff)
    d, capacity = length(θ), la.capacity
    draws = fill!(similar(θ, (d, capacity)), 0)
    slots = fill!(similar(θ, Int, capacity), 0) .+ (1:capacity)
    low_rank = initial_low_rank(la, inverse_mass, θ)
    return LowRankMassState(
        draws, zero(draws), slots, traced(0), traced(0), traced(0),
        traced(min(la.first_window, la.max_window)), traced(0), low_rank,
        initial_stiff_summary(la.stiff, low_rank)
    )
end

function initial_low_rank(la, inverse_mass::AbstractVector, θ)
    m = low_rank_dimension(la, length(θ))
    vecs = fill!(similar(θ, vecs_eltype(la, eltype(inverse_mass)), (length(θ), m)), 0)
    vals = fill!(similar(θ, eltype(inverse_mass), m), 1)
    return LowRankInverseMass(sqrt.(inverse_mass), vecs, vals)
end

function initial_low_rank(la, inverse_mass::LowRankInverseMass, θ)
    size(inverse_mass.vecs, 2) == low_rank_dimension(la, length(θ)) || throw(
        DimensionMismatch(
            "a LowRankInverseMass of rank $(size(inverse_mass.vecs, 2)) cannot start an " *
                "adaptation of rank $(low_rank_dimension(la, length(θ)))"
        )
    )
    (; stds, vecs, vals) = copy(inverse_mass)
    return LowRankInverseMass(stds, as_eltype(vecs_eltype(la, eltype(vecs)), vecs), vals)
end

Base.copy(ms::LowRankMassState) = LowRankMassState(
    copy(ms.draws), copy(ms.grads), ms.slots, copy(ms.start), copy(ms.count), copy(ms.split),
    copy(ms.window), copy(ms.last_update), copy(ms.inverse_mass), map(copy, ms.stiff)
)

function observe_mass(la::LowRankMassAdaptation, ms::LowRankMassState, draw, θ, grad, kept)
    capacity = la.capacity
    keep = kept | !la.skip_unmoved
    (; adapting, added, switching, dropped, count, split, window) =
        window_update(la, draw, ms.count, ms.split, ms.window, keep)
    slot = rem(ms.start + ms.count, capacity) + 1
    # The buffers are updated in place: copying d × capacity arrays per draw is too costly.
    draws, grads = ms.draws, ms.grads
    draws[:, slot] = select(added, θ, draws[:, slot])
    grads[:, slot] = select(added, grad, grads[:, slot])
    start = rem(ms.start + dropped, capacity)
    recording = rem(draw, la.record_every) == 0
    due = recording & (div(draw - ms.last_update, la.record_every) >= la.update_every)
    estimating = adapting & (count >= 3) & (switching | due)
    last_update = ifelse(estimating, draw, ms.last_update)
    inverse_mass, stiff = ms.inverse_mass, ms.stiff
    @trace track_numbers = false if estimating
        inverse_mass, stiff = estimate_low_rank(
            la, draws, grads, ms.slots, start, count, inverse_mass, draw, stiff
        )
    end
    return LowRankMassState(
        draws, grads, ms.slots, start, count, split, window, last_update, inverse_mass, stiff
    )
end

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

"""
    estimate_low_rank(la::LowRankMassAdaptation, draws, grads, slots, start, count, previous,
                      draw=0, previous_stiff=initial_stiff_summary(la.stiff, previous))

The [`LowRankInverseMass`](@ref) and stiff summary estimated at warmup draw `draw` from the
`count` draws and gradients held in the ring of columns starting at column `start + 1` (`slots`
holds the column numbers); see `fit_low_rank`.
"""
function estimate_low_rank(
        la::LowRankMassAdaptation, draws, grads, slots, start, count, previous, draw = 0,
        previous_stiff = initial_stiff_summary(la.stiff, previous)
    )
    steps = rem.(slots .- 1 .+ start, la.capacity) .+ 1
    return fit_low_rank(
        la, one_chain(draws), one_chain(grads), steps, count, previous, draw, previous_stiff
    )
end

# A single chain's `d × n` draws as `d × n × 1`.
one_chain(x) = reshape(x, size(x)..., 1)

# Rows of the draws a high-dimensional fit standardizes at once, which bounds its working
# memory.
const FIT_BLOCK_ROWS = 8192

"""
    fit_low_rank(la, draws, grads, steps, count, previous, draw,
                 previous_stiff=initial_stiff_summary(la.stiff, previous); stiff=la.stiff,
                 value_type=eltype(draws))

The [`LowRankInverseMass`](@ref) estimated by the adaptation `la` at warmup draw `draw` from
the draws and gradients of every chain at the steps `steps[1:count]` of `draws` and `grads`
(`d × n × K`), in the order they were drawn, and the summary of its `stiff` directions (see
`stiff_correction`, and `previous_stiff` before `stiff.from`); or `previous` and
`previous_stiff` if the estimate is not finite, as when a coordinate of the draws does not
vary. The entries of `steps` after `count` are ignored; with `K` chains, `length(steps) K` is at
most `estimate_columns(la)`, and outside the full space (`full_space(la, d)`) the draws are
standardized and reduced `FIT_BLOCK_ROWS` rows at a time. The scales and eigenvalues have
element type `value_type`, which is also the element type the Hessian-vector products of the
stiff directions see.
"""
function fit_low_rank(
        la, draws, grads, steps, count, previous, draw,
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
    vals, eigvecs = largest_log_eigenvalues(E.S, E.U, la.max_rank, la.max_wide)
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
        stiff, la, LowRankInverseMass(stds, vecs, vals), held, draw, previous_stiff, S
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

with_stiff(::Nothing, la, inverse_mass, held, draw, previous_stiff, S) =
    inverse_mass.vecs, inverse_mass.vals, (;)

function with_stiff(
        stiff::StiffDirections, la, inverse_mass, (draws, grads), draw, previous_stiff, S
    )
    k = stiff.directions
    vecs = hcat(inverse_mass.vecs, fill!(similar(inverse_mass.vecs, (size(draws, 1), k)), 0))
    vals = vcat(inverse_mass.vals, fill!(similar(inverse_mass.vals, k), 1))
    summary = previous_stiff
    @trace track_numbers = false if draw >= stiff.from * la.num_warmup
        vecs, vals, summary = stiff_correction(
            stiff, inverse_mass, draws, grads, previous_stiff.basis, S
        )
    end
    return vecs, vals, summary
end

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
