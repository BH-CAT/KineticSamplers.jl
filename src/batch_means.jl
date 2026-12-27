"""
    BatchMeans(n, sums)

Integrated autocorrelation times of the rows of `K` chains, estimated from the sums and
square sums over consecutive blocks of `n` steps (see `add_block!` and `batch_times`), by
batch means at the batch sizes `n, 2n, 4n, …` (the blocking method of Flyvbjerg and Petersen
1989). `sums` is like the sums of a block, an array (rows × chains) or a position with a
trailing chain dimension in each of its arrays, whose axes and type the batches take; its values
are not used. Level `ℓ` holds, for each row and chain, the sum of
the steps of its incomplete batch of `2^ℓ` blocks, and for each row the sums over the
completed batches of all chains of the batch means and of their squares. The memory grows with
the logarithm of the number of blocks, not with the steps.
"""
mutable struct BatchMeans{M, V}
    const n::Int
    blocks::Int
    # Rows × chains: the sums and square sums over all steps.
    const sums::M
    const squares::M
    # Entry ℓ, for level ℓ ≥ 1: the sums of the incomplete batches (rows × chains).
    const partial::Vector{M}
    # Entry ℓ + 1, for level ℓ ≥ 0: the sums over the completed batches of the batch means and
    # of their squares (rows).
    const means::Vector{V}
    const mean_squares::Vector{V}
end

function BatchMeans(n::Integer, sums)
    n > 0 || throw(ArgumentError("the steps per block must be positive, got $n"))
    totals = zero_float(sums)
    row_sums = zero_rows(totals)
    return BatchMeans(
        n, 0, totals, zeros_like(totals), typeof(totals)[], typeof(row_sums)[], typeof(row_sums)[]
    )
end

"""
    add_block!(batches::BatchMeans, sums, squares)

Adds to `batches` a block of `batches.n` steps of each chain, given by the sums `sums` and
square sums `squares` (rows × chains) of the rows over its steps.
"""
function add_block!(batches::BatchMeans, sums, squares)
    array_axes(x) = map(axes, leaves(x))
    array_axes(sums) == array_axes(squares) || throw(
        DimensionMismatch("block sums $(array_axes(sums)) and square sums $(array_axes(squares)) differ")
    )
    array_axes(sums) == array_axes(batches.sums) || throw(
        DimensionMismatch("block sums $(array_axes(sums)) for batches of $(array_axes(batches.sums))")
    )
    add_leaves!(batches.sums, sums)
    add_leaves!(batches.squares, squares)
    batches.blocks += 1
    # `batch` is the sum over the steps of a batch completed at level `ℓ`.
    batch, ℓ = sums, 0
    while true
        if ℓ > 0
            ℓ > length(batches.partial) && push!(batches.partial, zeros_like(batches.sums))
            partial = batches.partial[ℓ]
            add_leaves!(partial, batch)
            batches.blocks % 2^ℓ == 0 || break
            batch = map_arrays(copy, partial)
            foreach(x -> fill!(x, 0), leaves(partial))
        end
        if ℓ + 1 > length(batches.means)
            push!(batches.means, zero_rows(batches.sums))
            push!(batches.mean_squares, zero_rows(batches.sums))
        end
        m = map_arrays(x -> x ./ (batches.n * 2^ℓ), batch)
        add_leaves!(batches.means[ℓ + 1], chain_sum(m))
        add_leaves!(batches.mean_squares[ℓ + 1], chain_sum(map_arrays(x -> x .^ 2, m)))
        ℓ += 1
    end
    return batches
end

add_leaves!(x, y) = foreach((a, b) -> a .+= b, leaves(x), leaves(y))

zero_float(x) = map_arrays(a -> fill!(similar(a, Float64), 0), x)
zero_rows(x) = map_arrays(a -> fill!(similar_axes(Base.front, a, Float64), 0), x)

"""
    batch_levels(batches::BatchMeans)

The number of batch sizes at which `batches` has a completed batch.
"""
batch_levels(batches::BatchMeans) = length(batches.means)

# The fewest batches, over all chains, at the batch size behind a resolved time.
const BATCHES_RESOLVED = 16
# Batch sizes above these multiples of the time settle (`BATCH_SETTLED`) and need no
# extrapolation (`BATCH_PLAIN`).
const BATCH_SETTLED = 1.5
const BATCH_PLAIN = 25

"""
    batch_times(batches::BatchMeans)

The integrated autocorrelation time of each row of the chains in `batches` together, as
`(; times, errors, resolved)`, each like the sums of one chain, by the batch-means estimate of
docs/src/adaptation.md with the thresholds `BATCH_SETTLED`, `BATCH_PLAIN` and
`BATCHES_RESOLVED`. A row that does not vary has time `NaN`.
"""
function batch_times(batches::BatchMeans)
    batches.blocks > 0 || throw(ArgumentError("the batch means need at least 2 batches, got none"))
    K = chain_count(batches.sums)
    levels = filter(ℓ -> K * (batches.blocks ÷ 2^ℓ) >= 2, 0:(batch_levels(batches) - 1))
    isempty(levels) && throw(
        ArgumentError("the batch means need at least 2 batches, got $(K * batches.blocks)")
    )
    steps = batches.n * batches.blocks * K
    grand = map_arrays(s -> s ./ steps, chain_sum(batches.sums))
    variance = map_arrays((q, g) -> (q .- steps .* g .^ 2) ./ (steps - 1), chain_sum(batches.squares), grand)
    counts = map(ℓ -> K * (batches.blocks ÷ 2^ℓ), levels)
    sizes = map(ℓ -> batches.n * 2^ℓ, levels)
    level_times = map(levels, counts, sizes) do ℓ, N, b
        map_arrays(batches.means[ℓ + 1], batches.mean_squares[ℓ + 1], variance) do means, squares, v
            m = means ./ N
            spread = (squares .- N .* m .^ 2) ./ (N - 1)
            b .* max.(spread, 0) ./ v
        end
    end
    times = map_arrays(a -> fill!(similar(a), NaN), variance)
    errors = map_arrays(a -> fill!(similar(a), NaN), variance)
    resolved = map_arrays(a -> fill!(similar(a, Bool), false), variance)
    for i in eachindex(leaves(variance))
        settle_times!(
            leaves(times)[i], leaves(errors)[i], leaves(resolved)[i], leaves(variance)[i],
            map(x -> leaves(x)[i], level_times), counts, sizes
        )
    end
    return (; times, errors, resolved)
end

# Fills `times`, `errors` and `resolved` for the rows of one array with the variances
# `variance`, from the times `level_times` at the batch sizes `sizes` with `counts` batches.
function settle_times!(times, errors, resolved, variance, level_times, counts, sizes)
    relative_error(i) = sqrt(2 / (counts[i] - 1))
    top = lastindex(sizes)
    for j in eachindex(variance)
        variance[j] > 0 || continue
        τ(i) = level_times[i][j]
        extrapolated(i) = 2 * τ(i + 1) - τ(i)
        # The larger of the two estimates at a batch size, which a mixture of fast and slow
        # components keeps above the batch size until the slow one settles.
        scale(i) = max(τ(i), extrapolated(i))
        i = findfirst(i -> sizes[i] >= BATCH_SETTLED * scale(i), firstindex(sizes):(top - 1))
        if !isnothing(i) && sizes[i] >= BATCH_PLAIN * τ(i) && counts[i] >= BATCHES_RESOLVED
            times[j], errors[j] = τ(i), τ(i) * relative_error(i)
            resolved[j] = true
        elseif !isnothing(i) && counts[i + 1] >= BATCHES_RESOLVED
            times[j] = extrapolated(i)
            errors[j] = τ(i + 1) * sqrt(5 / (counts[i + 1] - 1))
            resolved[j] = true
        else
            # The extrapolation from few batches can fall far below the batch means, even
            # below zero, so a time that is not resolved is the largest `τ_b` instead.
            k = argmax(τ, eachindex(sizes))
            times[j], errors[j] = τ(k), τ(k) * relative_error(k)
        end
    end
    return nothing
end

"""
    streamed_window_times(batches::BatchMeans, inverse_mass, logp)

The autocorrelation times over a window of the rows of `batches`, the coordinates monitored
under `inverse_mass` (see `monitored_coordinates`), and of the log density `logp` (steps ×
chains), as `(; coordinates, projections, logp, errors, resolved)`, where `errors` and
`resolved` hold the standard errors and the resolution (see `batch_times`) of the coordinates and
projections. The coordinates are like one chain's position, and the projections are those along
the columns of `inverse_mass` whose eigenvalue is not 1.
"""
function streamed_window_times(batches::BatchMeans, inverse_mass, logp)
    (; times, errors, resolved) = batch_times(batches)
    rows(x) = monitored_rows(inverse_mass, x)
    return (;
        rows(times)..., logp = logp_time(logp), errors = rows(errors), resolved = rows(resolved),
    )
end

# The values `x`, one per monitored coordinate, of the scaled coordinates and of the projections.
monitored_rows(::AbstractVector, x) =
    (; coordinates = x, projections = similar(first(leaves(x)), 0))
monitored_rows(inverse_mass::LowRankInverseMass, x::NamedTuple) = (;
    coordinates = x.coordinates, projections = x.projections[projected_columns(inverse_mass)],
)
function monitored_rows(inverse_mass::LowRankInverseMass, x)
    d = length(inverse_mass.stds)
    return (;
        coordinates = x[begin:(begin + d - 1)],
        projections = x[(firstindex(x) + d - 1) .+ projected_columns(inverse_mass)],
    )
end
