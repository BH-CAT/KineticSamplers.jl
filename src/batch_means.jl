"""
    BatchMeans(n, sums)

Integrated autocorrelation times of the rows of `K` chains, estimated from the sums and
square sums over consecutive blocks of `n` steps (see `add_block!` and `batch_times`), by
batch means at the batch sizes `n, 2n, 4n, …` (the blocking method of Flyvbjerg and Petersen
1989). `sums` is an array like the sums of a block (rows × chains), whose axes and array type
the batches take; its values are not used. Level `ℓ` holds, for each row and chain, the sum of
the steps of its incomplete batch of `2^ℓ` blocks, and for each row the sums over the
completed batches of all chains of the batch means and of their squares. The memory grows with
the logarithm of the number of blocks, not with the steps.
"""
mutable struct BatchMeans{M <: AbstractMatrix{Float64}, V <: AbstractVector{Float64}}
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
    row_sums = zero_float(similar(totals, (axes(totals, 1),)))
    return BatchMeans(
        n, 0, totals, zero(totals), typeof(totals)[], typeof(row_sums)[], typeof(row_sums)[]
    )
end

"""
    add_block!(batches::BatchMeans, sums, squares)

Adds to `batches` a block of `batches.n` steps of each chain, given by the sums `sums` and
square sums `squares` (rows × chains) of the rows over its steps.
"""
function add_block!(batches::BatchMeans, sums, squares)
    axes(sums) == axes(squares) || throw(
        DimensionMismatch("block sums $(axes(sums)) and square sums $(axes(squares)) differ")
    )
    axes(sums) == axes(batches.sums) || throw(
        DimensionMismatch("block sums $(axes(sums)) for batches of $(axes(batches.sums))")
    )
    batches.sums .+= sums
    batches.squares .+= squares
    batches.blocks += 1
    # `batch` is the sum over the steps of a batch completed at level `ℓ`.
    batch, ℓ = sums, 0
    while true
        if ℓ > 0
            ℓ > length(batches.partial) && push!(batches.partial, zero(batches.sums))
            partial = batches.partial[ℓ]
            partial .+= batch
            batches.blocks % 2^ℓ == 0 || break
            batch = copy(partial)
            fill!(partial, 0)
        end
        if ℓ + 1 > length(batches.means)
            push!(batches.means, zero_float(similar(batches.sums, (axes(batches.sums, 1),))))
            push!(batches.mean_squares, zero(last(batches.means)))
        end
        m = batch ./ (batches.n * 2^ℓ)
        batches.means[ℓ + 1] .+= chain_sum(m)
        batches.mean_squares[ℓ + 1] .+= chain_sum(m .^ 2)
        ℓ += 1
    end
    return batches
end

zero_float(x) = fill!(similar(x, Float64), 0)
chain_sum(x) = dropdims(sum(x; dims = 2); dims = 2)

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
`(; times, errors, resolved)`, each indexed like the rows. At batch size `b` with `N`
completed batches over all chains, `τ_b = b S²_b / var⁺`, with `S²_b` the variance of the
batch means about their mean and `var⁺` the variance of all steps of all chains about their
mean; pooling the chains about the grand mean keeps the spread between the chains in both, as
in `multichain_times`. `τ_b` rises with `b` toward the time `τ` as `τ - c / b` once `b` is
above it, and its standard error `τ_b √(2 / (N - 1))` grows as `N` falls. The extrapolation
`τ̂_b = 2 τ_{2b} - τ_b` removes the `c / b` term. Each row takes the smallest `b`, other than
the largest, with `b ≥ BATCH_SETTLED max(τ_b, τ̂_b)`, and its time is `τ_b` if
`b ≥ BATCH_PLAIN τ_b`, and otherwise `τ̂_b`, with standard error `τ_{2b} √(5 / (N_{2b} - 1))`,
that of independent batch means. A time is resolved if such a `b` exists and the batch size
its time is taken at has at least `BATCHES_RESOLVED` batches. A time that is not resolved is
the largest `τ_b` over the batch sizes with at least 2 batches, which is nonnegative and, the
batch means being biased low, a lower bound up to its noise. A row that does not vary has time
`NaN`.
"""
function batch_times(batches::BatchMeans)
    batches.blocks > 0 || throw(ArgumentError("the batch means need at least 2 batches, got none"))
    K = size(batches.sums, 2)
    levels = filter(ℓ -> K * (batches.blocks ÷ 2^ℓ) >= 2, 0:(batch_levels(batches) - 1))
    isempty(levels) && throw(
        ArgumentError("the batch means need at least 2 batches, got $(K * batches.blocks)")
    )
    steps = batches.n * batches.blocks * K
    grand = chain_sum(batches.sums) ./ steps
    variance = (chain_sum(batches.squares) .- steps .* grand .^ 2) ./ (steps - 1)
    counts = map(ℓ -> K * (batches.blocks ÷ 2^ℓ), levels)
    sizes = map(ℓ -> batches.n * 2^ℓ, levels)
    level_times = map(levels, counts, sizes) do ℓ, N, b
        m = batches.means[ℓ + 1] ./ N
        spread = (batches.mean_squares[ℓ + 1] .- N .* m .^ 2) ./ (N - 1)
        b .* max.(spread, 0) ./ variance
    end
    times = fill!(similar(variance), NaN)
    errors = fill!(similar(variance), NaN)
    resolved = fill!(similar(variance, Bool), false)
    relative_error(i) = sqrt(2 / (counts[i] - 1))
    top = lastindex(levels)
    for j in eachindex(variance)
        variance[j] > 0 || continue
        τ(i) = level_times[i][j]
        extrapolated(i) = 2 * τ(i + 1) - τ(i)
        # The larger of the two estimates at a batch size, which a mixture of fast and slow
        # components keeps above the batch size until the slow one settles.
        scale(i) = max(τ(i), extrapolated(i))
        i = findfirst(i -> sizes[i] >= BATCH_SETTLED * scale(i), firstindex(levels):(top - 1))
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
            k = argmax(τ, eachindex(levels))
            times[j], errors[j] = τ(k), τ(k) * relative_error(k)
        end
    end
    return (; times, errors, resolved)
end

"""
    streamed_window_times(batches::BatchMeans, d, columns, logp)

The autocorrelation times over a window of the rows of `batches`, the `d` scaled coordinates
followed by the projections along the inverse-mass columns (see `monitored_coordinates`), of
which those along `columns` are kept, and of the log density `logp` (steps × chains), as
`(; coordinates, projections, logp, errors, resolved)`, where `errors` and `resolved` hold the
standard errors and the resolution (see `batch_times`) of the coordinates and projections.
"""
function streamed_window_times(batches::BatchMeans, d, columns, logp)
    (; times, errors, resolved) = batch_times(batches)
    first = firstindex(times)
    coordinates = first:(first + d - 1)
    projections = (first + d - 1) .+ columns
    rows(x) = (; coordinates = x[coordinates], projections = x[projections])
    return (;
        rows(times)..., logp = logp_time(logp), errors = rows(errors), resolved = rows(resolved),
    )
end
