"""
    HistoryMassAdaptation(; gamma=1e-5, eigval_cutoff=2.0, max_rank=nothing,
                          max_wide=nothing, record_every=2, discard=0.5, min_draws=12,
                          max_fit_draws=192, capacity=2 ⌈max_fit_draws / 0.75⌉,
                          first_fit=100, early_every=10, early_fraction=0.3,
                          late_every=80, final_fraction=0.15, skip_unmoved=true,
                          stiff=nothing, vecs_eltype=nothing, store_eltype=nothing)

Adaptation of a [`LowRankInverseMass`](@ref) over the `num_warmup` iterations that the adaptation
holding it gives it (as for [`LowRankMassAdaptation`](@ref)) by the estimate of
[`LowRankMassAdaptation`](@ref) (with its `gamma`, `eigval_cutoff`, `max_rank`, `max_wide`,
`stiff` and `vecs_eltype`), refit at fixed iterations from the recent warmup history rather
than from windows:

- the draw of warmup iteration `i` (counting from 1) is a record when `i` is a multiple of
  `record_every`, unless, with `skip_unmoved`, it is the starting point of its transition, or
  within four macro steps of it when a macro step failed. Of the `N` records so far, a fit
  uses those after the first
  `max(min(3, round(N / 5)), ⌊discard N⌋)`, and always at least the latest `min_draws`
  stored;
- every `stride`-th record is stored, starting with `stride = 1`. Records the next fit cannot
  use are dropped, and when more than `capacity` remain, every other one, counted from the
  latest, is dropped and `stride` doubles, so the store spans the records a fit uses evenly;
- a fit happens after iterations `first_fit`, `first_fit + early_every`, … up to
  `round(early_fraction num_warmup)`, and after every `late_every` iterations from
  `round(early_fraction num_warmup)` up to `round((1 - final_fraction) num_warmup)`, and is
  skipped while fewer than `min_draws` are stored. Each fit starts from scratch on the stored
  draws thinned evenly (rounding half to even) to at most `max_fit_draws`. The inverse mass
  is fixed after the last fit.

[`KineticSamplers.recorders`](@ref) records every `record_every`-th step on the host, less the
share `discard` of the oldest, and [`KineticSamplers.fit_inverse_mass!!`](@ref) fits the recorded
draws with the settings of the estimate, `min_draws` and `max_fit_draws`.

The draws and gradients live in fixed-size buffers of `capacity` columns, `2 d capacity`
numbers for `d` coordinates, so the estimate traces.

A [`PooledAdaptation`](@ref) keeps its records on the host with element type `store_eltype`,
by default that of the positions; `store_eltype = Float32` halves the memory of the records
for `Float64` positions. The fits convert the records to at least `Float64` and return the
inverse mass in the element type of the positions, but `Float32` records keep about 7
significant digits of each coordinate and gradient: a coordinate whose spread over the records
is below about `1e-6` times its mean loses its variance to rounding. Only a `PooledAdaptation`
takes `store_eltype`; the buffers of a sampler's own adaptation hold the positions' type.
"""
struct HistoryMassAdaptation{T, S, E, D}
    num_warmup::Int
    gamma::T
    eigval_cutoff::T
    early_fraction::T
    final_fraction::T
    max_rank::Int
    max_wide::Int
    record_every::Int
    discard::T
    min_draws::Int
    max_fit_draws::Int
    capacity::Int
    first_fit::Int
    early_every::Int
    early_end::Int
    late_every::Int
    last_fit::Int
    skip_unmoved::Bool
    stiff::S
end

function HistoryMassAdaptation(;
        gamma = 1.0e-5, eigval_cutoff = 2.0, max_rank = nothing,
        max_wide = nothing, record_every = 2, discard = 0.5, min_draws = 12,
        max_fit_draws = 192, capacity = 2 * ceil(Int, max_fit_draws / 0.75), first_fit = 100,
        early_every = 10, early_fraction = 0.3, late_every = 80, final_fraction = 0.15,
        skip_unmoved = true, stiff = nothing, vecs_eltype = nothing, store_eltype = nothing
    )
    gamma > 0 || throw(ArgumentError("gamma must be positive, got $gamma"))
    eigval_cutoff > 1 ||
        throw(ArgumentError("eigval_cutoff must be greater than 1, got $eigval_cutoff"))
    isnothing(max_rank) || max_rank >= 1 ||
        throw(ArgumentError("max_rank must be at least 1 or nothing, got $max_rank"))
    check_max_wide(max_wide)
    for (name, value) in (
            (:record_every, record_every), (:first_fit, first_fit),
            (:early_every, early_every), (:late_every, late_every),
        )
        value >= 1 || throw(ArgumentError("$name must be at least 1, got $value"))
    end
    0 <= discard < 1 || throw(ArgumentError("discard must be in [0, 1), got $discard"))
    min_draws >= 4 || throw(ArgumentError("min_draws must be at least 4, got $min_draws"))
    max_fit_draws >= min_draws || throw(
        ArgumentError("max_fit_draws must be at least min_draws = $min_draws, got $max_fit_draws")
    )
    capacity >= max_fit_draws || throw(
        ArgumentError("capacity must be at least max_fit_draws = $max_fit_draws, got $capacity")
    )
    0 <= early_fraction <= 1 ||
        throw(ArgumentError("early_fraction must be in [0, 1], got $early_fraction"))
    0 <= final_fraction <= 1 - early_fraction || throw(
        ArgumentError("final_fraction must be in [0, 1 - early_fraction], got $final_fraction")
    )
    check_stiff(stiff)
    E = column_eltype_parameter(vecs_eltype)
    D = column_eltype_parameter(store_eltype, :store_eltype)
    T = float(promote_type(typeof(gamma), typeof(eigval_cutoff), typeof(discard)))
    return HistoryMassAdaptation{T, typeof(stiff), E, D}(
        0, gamma, eigval_cutoff, early_fraction, final_fraction, unbounded(max_rank),
        unbounded(max_wide), record_every, discard, min_draws, max_fit_draws, capacity,
        first_fit, early_every, 0, late_every, 0, skip_unmoved, stiff
    )
end

function scheduled_mass(ha::HistoryMassAdaptation, num_warmup)
    check_schedule_length(ha, num_warmup)
    return with_fields(
        ha, (;
            num_warmup, early_end = round(Int, ha.early_fraction * num_warmup),
            last_fit = round(Int, (1 - ha.final_fraction) * num_warmup),
        )
    )
end

estimate_columns(ha::HistoryMassAdaptation) = ha.max_fit_draws

vecs_eltype(::HistoryMassAdaptation{T, S, E}, default) where {T, S, E} = column_eltype(E, default)

# The element type of the records of a `PooledAdaptation`, or `default`.
store_eltype(::HistoryMassAdaptation{T, S, E, D}, default) where {T, S, E, D} =
    column_eltype(D, default)

check_store_eltype(ha::HistoryMassAdaptation{T, S, E, D}) where {T, S, E, D} =
    D === Nothing || throw(
    ArgumentError(
        "store_eltype = $D sets the element type of the records of a PooledAdaptation; " *
            "a sampler's own history adaptation stores the positions' element type"
    )
)

"""
    fit_due(ha::HistoryMassAdaptation, done)

Whether a fit is scheduled after `done` warmup iterations.
"""
function fit_due(ha::HistoryMassAdaptation, done)
    early = (ha.first_fit <= done) & (done <= ha.early_end) &
        (rem(done - ha.first_fit, ha.early_every) == 0)
    late = (ha.early_end <= done) & (done <= ha.last_fit) &
        (rem(done - ha.early_end, ha.late_every) == 0)
    return (early | late) & (done < ha.num_warmup)
end

"""
    window_start(ha::HistoryMassAdaptation, records)

The first record number a fit can use after `records` records.
"""
window_start(ha::HistoryMassAdaptation, records) =
    max(min((2 * records + 5) ÷ 10, 3), unsafe_trunc(Int, floor(ha.discard * records))) + 1

"""
    HistoryMassState

The stored draws and gradients of a [`HistoryMassAdaptation`](@ref) (the columns of `draws`
and `grads` whose entry in `records`, their record number, is positive; `slots` holds the
column numbers), the number of records so far, the stride, the current
[`LowRankInverseMass`](@ref), and in `stiff` the summary of the stiff directions of the latest
fit (see `stiff_correction` and `initial_stiff_summary`).
"""
struct HistoryMassState{M, S, I, L, F}
    draws::M
    grads::M
    slots::S
    records::S
    nrecords::I
    stride::I
    inverse_mass::L
    stiff::F
end

function fresh_mass(ha::HistoryMassAdaptation, θ, inverse_mass)
    Base.require_one_based_indexing(θ)
    check_scheduled(ha)
    check_store_eltype(ha)
    check_stiff_products(ha.stiff)
    d, capacity = length(θ), ha.capacity
    draws = fill!(similar(θ, (d, capacity)), 0)
    slots = fill!(similar(θ, Int, capacity), 0) .+ (1:capacity)
    low_rank = initial_low_rank(ha, inverse_mass, θ)
    return HistoryMassState(
        draws, zero(draws), slots, zero(slots), traced(0), traced(1), low_rank,
        initial_stiff_summary(ha.stiff, low_rank)
    )
end

Base.copy(ms::HistoryMassState) = HistoryMassState(
    copy(ms.draws), copy(ms.grads), ms.slots, copy(ms.records), copy(ms.nrecords),
    copy(ms.stride), copy(ms.inverse_mass), map(copy, ms.stiff)
)

mass_estimate(ms::HistoryMassState) = ms.inverse_mass

function mass_freeze_iteration(ha::HistoryMassAdaptation)
    last = findlast(done -> fit_due(ha, done), 1:(ha.num_warmup - 1))
    return isnothing(last) ? nothing : last - 1
end

# For each column, the number of stored records at most as old as its own.
function record_order(records, stored)
    later_or_same = (reshape(records, 1, :) .<= records) .& reshape(stored, 1, :)
    return vec(sum(later_or_same; dims = 2))
end

"""
    thin_records(ha::HistoryMassAdaptation, records, nrecords, stride, recording, K)

The thinning of a store of records of `K` draws each (see [`HistoryMassAdaptation`](@ref)), whose
slots hold the record numbers `records` (0 for none), after `nrecords` records at the stride
`stride`, when one more arrives if `recording`. Returns `(; stored, storing, nrecords, stride)`:
which slots keep their record, whether the new one is stored, and the new count and stride. It
drops the oldest records a fit can no longer use, keeping at least `min_draws` draws, and then, if
the store is full, every other one.
"""
function thin_records(ha::HistoryMassAdaptation, records, nrecords, stride, recording, K)
    nrecords = nrecords + ifelse(recording, 1, 0)
    storing = recording & (rem(nrecords, stride) == 0)
    new = ifelse(storing, 1, 0)
    stored = records .> 0
    total = sum(stored) + new
    age = record_order(records, stored)
    dropped = stored .& (records .< window_start(ha, nrecords)) .&
        (age .<= total - cld(ha.min_draws, K))
    stored = stored .& .!dropped
    halving = sum(stored) + new > store_capacity(ha, K)
    newer = sum(stored) .- record_order(records, stored) .+ new
    stored = stored .& (.!halving .| (rem.(newer, 2) .== 0))
    return (; stored, storing, nrecords, stride = ifelse(halving, 2 * stride, stride))
end

function observe_mass(ha::HistoryMassAdaptation, ms::HistoryMassState, draw, θ, grad, kept)
    done = draw + 1
    keep = kept | !ha.skip_unmoved
    recording = keep & (done <= ha.last_fit) & (rem(done, ha.record_every) == 0)
    (; stored, storing, nrecords, stride) =
        thin_records(ha, ms.records, ms.nrecords, ms.stride, recording, 1)
    slot = min(minimum(ifelse.(stored, ha.capacity + 1, ms.slots)), ha.capacity)
    records = ifelse.(stored, ms.records, 0)
    records = ifelse.(storing .& (ms.slots .== slot), nrecords, records)
    # The buffers are updated in place: copying d × capacity arrays per draw is too costly.
    draws, grads = ms.draws, ms.grads
    draws[:, slot] = select(storing, θ, draws[:, slot])
    grads[:, slot] = select(storing, grad, grads[:, slot])
    count = sum(records .> 0)
    inverse_mass, stiff = ms.inverse_mass, ms.stiff
    @trace track_numbers = false if fit_due(ha, done) & (count >= ha.min_draws)
        inverse_mass, stiff = fit_from_history(
            ha, draws, grads, ms.slots, records, inverse_mass, draw, stiff
        )
    end
    return HistoryMassState(
        draws, grads, ms.slots, records, nrecords, stride, inverse_mass, stiff
    )
end

"""
    fit_from_history(ha::HistoryMassAdaptation, draws, grads, slots, records, previous, draw,
                     previous_stiff)

The [`LowRankInverseMass`](@ref) and stiff summary fit at warmup draw `draw` from the stored
draws and gradients (the columns with a positive record number in `records`), thinned evenly in
record order to at most `ha.max_fit_draws`; see `fit_low_rank`.
"""
function fit_from_history(
        ha::HistoryMassAdaptation, draws, grads, slots, records, previous, draw, previous_stiff
    )
    stored = records .> 0
    positions = record_order(records, stored) .* stored
    n = sum(stored)
    m = min(ha.max_fit_draws, n)
    k = Base.OneTo(ha.max_fit_draws)
    # The `k`-th of `m` evenly spaced positions in `1:n`, rounded half to even.
    spacing = max(m - 1, 1)
    below = 1 .+ ((k .- 1) .* (n - 1)) .÷ spacing
    twice_remainder = 2 .* rem.((k .- 1) .* (n - 1), spacing)
    targets = below .+ ifelse.(
        (twice_remainder .> spacing) .| ((twice_remainder .== spacing) .& isodd.(below)), 1, 0
    )
    selected = k .<= m
    steps = vec(sum(slots .* (positions .== reshape(targets, 1, :)); dims = 1))
    steps = ifelse.(selected, steps, 1)
    return fit_low_rank(
        ha, one_chain(draws), one_chain(grads), steps, m, previous, draw, previous_stiff
    )
end
