"""
    KineticSamplers.init_inverse_mass(rule, target, inverse_mass)

The fit the mass rule `rule` starts from, given the starting `inverse_mass` (the diagonal, a
position like the chains', or the inverse mass the kernel was built with, on the chains'
backend), with which it shares no memory. `target` is that of the fits (see
[`KineticSamplers.fit_inverse_mass!!`](@ref)). Every later fit of `rule` must have the same type and
array sizes, so that the programs of a Reactant target compile once. A fit is the inverse mass
itself, on the host or on the chains' backend, or a value on the host that holds it with whatever
else the next fit needs (see [`KineticSamplers.fitted_mass`](@ref)). By default it is a copy of
`inverse_mass`.

Experimental, as part of the interface of new mass rules (see [Mass rules](@ref)).
"""
init_inverse_mass(rule, target, inverse_mass) = copy(inverse_mass)

"""
    KineticSamplers.fit_inverse_mass!!(rule, target, recorded, previous)

The fit of the mass rule `rule` from `previous`, the fit before (see
[`KineticSamplers.init_inverse_mass`](@ref)); a rule with too few draws returns `previous`. It may
write into the memory of `previous`, which is not valid afterward, so use what it returns.
`target` is a [`KineticSamplers.Target`](@ref) or a log density. `recorded` holds the results of
the rule's own recorders (see [`KineticSamplers.recorders`](@ref)) under their names, as
[`KineticSamplers.run!`](@ref) or [`KineticSamplers.recorded`](@ref) of a
[`KineticSamplers.Recording`](@ref) returns them, and may hold others; in a
warmup they are those of the segment's blocks since it started.

A rule defines this method. It is experimental, as part of the interface of new mass rules (see
[Mass rules](@ref)).
"""
function fit_inverse_mass!! end

"""
    KineticSamplers.fitted_mass(fit)

The inverse mass of a fit of a mass rule (see [`KineticSamplers.fit_inverse_mass!!`](@ref)): `fit`
itself by default. A rule whose fit holds more than the inverse mass adds a method.

Experimental, as part of the interface of new mass rules (see [Mass rules](@ref)).
"""
fitted_mass(fit) = fit

"""
    KineticSamplers.recorders(rule, alg, params, Θ)
    KineticSamplers.recorders(rule, alg)

The recorders (see [`KineticSamplers.run!`](@ref)) of the mass or trajectory rule `rule` for
the sampler `alg`, as a named tuple, made whenever they start
afresh, for blocks run with the parameters `params` (on the host) from chains at the positions
`Θ` on the host: the columns of a matrix for vector positions, and otherwise a position whose
arrays have a trailing chain dimension. By default the two-argument method, which by default gives none. An
[`KineticSamplers.InverseMassTuner`](@ref) holds those of a mass rule in a
[`KineticSamplers.Recording`](@ref), and a [`KineticSamplers.TrajectoryTuner`](@ref) those of a
trajectory rule; they start afresh at the start of each segment that fits the rule's field. Every
call for a rule must give recorders of the same types and array sizes, so that the warmup's
programs, compiled from the first, run them all. A recorder with
[`KineticSamplers.Device`](@ref)`()` storage accumulates on the chains' backend, so its buffer
must not have a steps dimension; one with [`KineticSamplers.Host`](@ref)`()` storage has its
blocks appended on the host.
"""
recorders(rule, alg, params, Θ) = recorders(rule, alg)
recorders(rule, alg) = (;)

"""
    KineticSamplers.InverseMassTuner

The tuner that [`KineticSamplers.tuner`](@ref) makes for a mass rule under `inverse_mass`. Its
[`KineticSamplers.recording`](@ref) records with the rule's recorders, and
[`KineticSamplers.fit!!`](@ref) fits what a recording holds by
[`KineticSamplers.fit_inverse_mass!!`](@ref). The first fit starts from the kernel's inverse
mass, which [`KineticSamplers.init_inverse_mass`](@ref) puts in the form of the rule's fits;
[`KineticSamplers.restart!!`](@ref) after the inverse mass changed starts the fits again from
it.
"""
mutable struct InverseMassTuner{R}
    const rule::R
    # The most steps per chain any of its recordings holds (`nothing`: not known).
    const longest::Union{Int, Nothing}
    # Not of one type: a rule may start from a host array and fit on the device.
    fit::Any
end

# `kernel` with the tuner's current inverse mass on the backend of `target`, laid out on the
# devices as the kernel's is.
function with_fitted_mass(kernel, tuner::InverseMassTuner, target)
    like = scale_position(kernel.params.inverse_mass)
    mass = arrays_on(as_target(target).backend, fitted_mass(tuner.fit), like)
    return with_params(kernel, (; inverse_mass = mass))
end

# The part of the inverse mass that is like a position.
scale_position(inverse_mass::AbstractVector) = inverse_mass
scale_position(inverse_mass::LowRankInverseMass) = inverse_mass.stds

# The fit of a `LowRankMassAdaptation`: the inverse mass and the summary of its stiff directions,
# which the next fit starts from.
struct LowRankFit{L, S}
    inverse_mass::L
    hessian::S
end

fitted_mass(fit::LowRankFit) = fit.inverse_mass

# The columns `V`, positions with a trailing dimension, as a matrix whose rows are those of their
# arrays one after another.
joined_rows(V) = vcat(map(direction_columns, leaves(V))...)

# The rows of `x` as a position like `like`, each of its arrays followed by the trailing
# dimensions of `x`.
split_rows(x, like) = split_rows(array_layout(like), x, like)
split_rows(::WholeArray, x, like) = reshape(x, size(like)..., Base.tail(size(x))...)
function split_rows(layout, x, like)
    Base.require_one_based_indexing(x)
    parts = map(leaves(like), cumsum(map(length, leaves(like)))) do a, last_row
        rows = selectdim(x, 1, (last_row - length(a) + 1):last_row)
        reshape(copy(rows), size(a)..., Base.tail(size(x))...)
    end
    return rebuild_from(like, parts)
end

"""
    KineticSamplers.VarianceMass()

Fits a diagonal inverse mass, the params field it is given for, to the variances of the draws,
pooled over the chains and regularized as in Stan: `n / (n + 5) var + 1e-3 · 5 / (n + 5)` for
`n` draws. It records the moments of the draws on the chains' backend, centered at the chains'
mean when its recording starts, so `Float32` draws keep their precision.
"""
struct VarianceMass end

"""
    DiagonalMassAdaptation(; init_count = 4)

Fits a diagonal inverse mass to `sqrt(var θ / var ∇log p)` from discounted moments of the
draws and their gradients, as walnutpie does: the inverse mass at the start of the recording
counts as `init_count` draws, and the past is discounted by `1 - 1 / (init_count + t)` before
the draw `t` (from 0). With several chains, each chain has its own moments and the fit pools
them.
"""
struct DiagonalMassAdaptation{T}
    init_count::T
    function DiagonalMassAdaptation{T}(init_count) where {T}
        isfinite(init_count) && init_count > 0 ||
            throw(ArgumentError("init_count must be finite and positive, got $init_count"))
        return new{T}(init_count)
    end
end

DiagonalMassAdaptation(; init_count = 4) =
    DiagonalMassAdaptation{float(typeof(init_count))}(init_count)

"""
    LowRankMassAdaptation(; gamma = 1e-5, eigval_cutoff = 2.0, max_wide = 80, hessian = nothing,
                             storage = KineticSamplers.Host(), store_eltype = nothing,
                             record_every = nothing, discard = 0.5, min_draws = 12,
                             max_fit_draws = 192)

Fits the [`LowRankInverseMass`](@ref) of the params, keeping its rank and the element type of its
columns; start the params from `LowRankInverseMass(diagonal; rank)`. The estimate, as in nutpie
(see [The inverse mass](@ref)), is the diagonal scale `(var(θ) / var(∇log p))^(1/4)`, then, in
that scale, the geometric mean of the draw covariance and the inverse gradient covariance, each
regularized toward the identity with weight `gamma`. Its eigenvalues between `1 / eigval_cutoff`
and `eigval_cutoff` are set to 1; of the directions with the largest `|log λ|` it keeps as many as
the rank holds, at most `max_wide` of them with `λ > 1` (`nothing`: no limit), and at most `d`, or
`2 max_fit_draws` for `d > 2 max_fit_draws`. `hessian = HessianConditioning(...)` also shrinks the
inverse mass along stiff directions, which take `hessian.directions` of the columns; this keyword
is experimental (see [`HessianConditioning`](@ref)).

It records the positions, minus the chains' mean when a recording starts, and the gradients in
element type `store_eltype` (by default that of the positions). The fits compute in at least
`Float64`, so `Float32` records halve the memory of `Float64` positions at little loss. With
`storage = KineticSamplers.Host()` the records are kept on the host, and a fit with a Reactant
target copies them to the devices a few at a time; with
[`KineticSamplers.Device`](@ref)`()` they stay on the chains' backend, laid out like the
positions, which takes about `4 max_fit_draws` arrays of the size of a position there. A fit drops
the oldest share `discard` of the blocks, uses at most `max_fit_draws ÷ K` evenly spaced steps of
`K` chains, and keeps the inverse mass it starts from with fewer than `min_draws` draws.

With `record_every = nothing`, a recording of `steps` steps has the spacing
`s = ⌈(1 - discard) steps / ⌈2 max_fit_draws / K⌉⌉`. Every recording records every `m`-th step
of a block, with `m` the largest divisor of the block not above the `s` of the longest
recording (the `steps` given to [`KineticSamplers.tuner`](@ref); without it, `m` is the block),
and keeps a block once per `s · block / m` steps, so it holds at most about
`⌈2 max_fit_draws / K⌉` steps per chain. With `record_every = k`, it records every `k`-th step
of every block, and `k` must divide the block.

With a Reactant target the fits run compiled programs on the devices, except for a dimension
`d <= 2 max_fit_draws` without `hessian`, for which they run on the host.
"""
struct LowRankMassAdaptation{T, S, D, H}
    gamma::T
    eigval_cutoff::T
    max_wide::Int
    hessian::S
    storage::H
    record_every::Union{Int, Nothing}
    discard::T
    min_draws::Int
    max_fit_draws::Int
end

function LowRankMassAdaptation(;
        gamma = 1.0e-5, eigval_cutoff = 2.0, max_wide = 80, hessian = nothing, storage = Host(),
        store_eltype = nothing, record_every = nothing, discard = 0.5, min_draws = 12,
        max_fit_draws = 192
    )
    gamma > 0 || throw(ArgumentError("gamma must be positive, got $gamma"))
    eigval_cutoff > 1 ||
        throw(ArgumentError("eigval_cutoff must be greater than 1, got $eigval_cutoff"))
    check_max_wide(max_wide)
    isnothing(record_every) || record_every >= 1 ||
        throw(ArgumentError("record_every must be at least 1 or nothing, got $record_every"))
    0 <= discard < 1 || throw(ArgumentError("discard must be in [0, 1), got $discard"))
    min_draws >= 4 || throw(ArgumentError("min_draws must be at least 4, got $min_draws"))
    max_fit_draws >= min_draws || throw(
        ArgumentError("max_fit_draws must be at least min_draws = $min_draws, got $max_fit_draws")
    )
    storage in (Host(), Device()) || throw(
        ArgumentError(
            "storage must be KineticSamplers.Host() or KineticSamplers.Device(), got $storage; " *
                "the rule's own discard sets the share of the blocks left out"
        )
    )
    D = column_eltype_parameter(store_eltype, :store_eltype)
    T = float(promote_type(typeof(gamma), typeof(eigval_cutoff), typeof(discard)))
    return LowRankMassAdaptation{T, typeof(hessian), D, typeof(storage)}(
        gamma, eigval_cutoff, unbounded(max_wide), hessian, storage, record_every,
        discard, min_draws, max_fit_draws
    )
end

estimate_columns(rule::LowRankMassAdaptation) = rule.max_fit_draws
store_eltype(::LowRankMassAdaptation{<:Any, <:Any, D}, default) where {D} =
    column_eltype(D, default)

# Every fit of the rule corrects the stiff directions: the schedule decides when fits happen.

function diagonal_mass(rule, inverse_mass)
    inverse_mass isa AbstractVector || throw(
        ArgumentError(
            "$(nameof(typeof(rule))) fits a diagonal inverse mass, but the kernel's is a " *
                "$(nameof(typeof(inverse_mass)))"
        )
    )
    eltype(inverse_mass) <: AbstractFloat || throw(
        ArgumentError(
            "$(nameof(typeof(rule))) fits a floating-point inverse mass, but the kernel's has " *
                "element type $(eltype(inverse_mass))"
        )
    )
    return copy(inverse_mass)
end

init_inverse_mass(rule::Union{VarianceMass, DiagonalMassAdaptation}, target, inverse_mass) =
    diagonal_mass(rule, inverse_mass)

recorders(::VarianceMass, alg, params, Θ) =
    (; moments = RecordMoments(; center = chain_mean(Θ)))

fit_inverse_mass!!(::VarianceMass, target, recorded, previous) =
    fit_diagonal(variance_mass!, target, previous, recorded.moments)

function variance_mass!(mass, previous, moments)
    variance, n = pooled_variance(moments)
    foreach(leaves(mass), leaves(previous), leaves(variance)) do m, p, v
        m .= ifelse.(n >= 2, n / (n + 5) .* v .+ 1.0e-3 * 5 / (n + 5), p)
    end
    return nothing
end

# A new inverse mass, laid out on the devices as `previous`, that `fit!(mass, previous, moments)`
# fills: under a Reactant target one compiled program, whose mutated arguments keep their layout.
function fit_diagonal(fit!, target, previous, moments)
    target = as_target(target)
    previous = to_backend(target.backend, previous)
    mass = map_arrays(similar, previous)
    run_fit!(fit!, target, mass, previous, moments)
    return mass
end

# Calls `fit!(args...)`, which writes into arrays of `args` that no other argument shares.
run_fit!(fit!::F, ::Target{<:Any, Nothing}, args::Vararg{Any, N}) where {F, N} = fit!(args...)

# The sample variance of the draws of all chains together, from their `RecordMoments`, and the
# number of draws.
function pooled_variance(moments)
    (; sums, square_sums, steps) = moments
    n = sum(steps)
    variance = map_arrays(over_chains(sums, steps), over_chains(square_sums, steps)) do s, q
        (q .- n .* (s ./ n) .^ 2) ./ (n - 1)
    end
    return variance, n
end

# The sum of `x` over the chains, which have one entry each in `per_chain`; `x` for one chain.
over_chains(x, per_chain::AbstractArray{<:Any, 0}) = x
over_chains(x, per_chain::AbstractVector) = chain_sum(x)

"""
    DiscountedDraws(init_count, inverse_mass, storage = Device())

Records per chain the discounted moments of the positions (`draw_mean`, `draw_sum_sq_dev`) and
of the gradients (`score_mean`, `score_sum_sq_dev`), with their weight `weight` and the steps
`steps` recorded, starting from `init_count` draws with mean 0 and variances `inverse_mass`
and `1 ./ inverse_mass` (see [`DiagonalMassAdaptation`](@ref)).
"""
struct DiscountedDraws{T, M, S}
    init_count::T
    inverse_mass::M
    storage::S
end

DiscountedDraws(init_count, inverse_mass) = DiscountedDraws(init_count, inverse_mass, Device())

function init_buffer(recorder::DiscountedDraws, state, info, capacity)
    (; init_count, inverse_mass) = recorder
    repeated(x) = map_arrays((a, v) -> repeat_chains!(similar(a), v), state.θ, x)
    return (;
        weight = fill!(similar(state.logp), init_count),
        steps = fill!(similar(state.logp, Int), 0),
        draw_mean = zeros_like(state.θ), draw_sum_sq_dev = repeated(init_count .* inverse_mass),
        score_mean = zeros_like(state.θ), score_sum_sq_dev = repeated(init_count ./ inverse_mass),
    )
end

# Writes the array `x` of one chain into each chain of `a`. The Reactant extension adds a method:
# broadcast assignment onto a device array outside a compiled function replaces its buffers by
# those of the right-hand side, whatever their size and layout.
repeat_chains!(a, x) = a .= x

function record!(recorder::DiscountedDraws, buffer, i, state, info)
    discount = 1 .- 1 ./ (recorder.init_count .+ buffer.steps)
    weight = discount .* buffer.weight .+ 1
    observe!(buffer.draw_mean, buffer.draw_sum_sq_dev, discount, weight, state.θ)
    observe!(buffer.score_mean, buffer.score_sum_sq_dev, discount, weight, state.grad)
    buffer.weight .= weight
    buffer.steps .+= 1
    return nothing
end

observe!(means, sums, discount, weight, Y) =
    foreach(leaves(means), leaves(sums), leaves(Y)) do mean, sum_sq_dev, y
    delta = y .- mean
    mean .+= delta ./ chain_row(weight, y)
    sum_sq_dev .= chain_row(discount, y) .* sum_sq_dev .+ delta .* (y .- mean)
end

storage(recorder::DiscountedDraws) = recorder.storage

recorders(rule::DiagonalMassAdaptation, alg, params, Θ) =
    (; moments = DiscountedDraws(rule.init_count, diagonal_mass(rule, params.inverse_mass)))

fit_inverse_mass!!(::DiagonalMassAdaptation, target, recorded, previous) =
    fit_diagonal(discounted_mass!, target, previous, recorded.moments)

function discounted_mass!(mass, previous, moments)
    (; weight) = moments
    draws = mixture_variance(moments.draw_mean, moments.draw_sum_sq_dev, weight)
    scores = mixture_variance(moments.score_mean, moments.score_sum_sq_dev, weight)
    foreach((m, v, s) -> m .= sqrt.(v ./ s), leaves(mass), leaves(draws), leaves(scores))
    return nothing
end

# The variance of the equal mixture of the chains, each with the mean `means` and the variance
# `sums ./ weight`.
function mixture_variance(means, sums, weight)
    K = length(weight)
    return map_arrays(means, sums) do mean, sum_sq_dev
        center = over_chains(mean, weight) ./ K
        spread = sum_sq_dev ./ chain_row(weight, mean) .+ (mean .- center) .^ 2
        over_chains(spread, weight) ./ K
    end
end

# Compiles the program of the fits of `tuner` from the buffers of the started `recording`.
compile_fit(tuner, recording, target) = nothing
function compile_fit(
        tuner::InverseMassTuner{<:Union{VarianceMass, DiagonalMassAdaptation}}, recording, target
    )
    fit_inverse_mass!!(tuner.rule, target, recording.buffers, tuner.fit)
    return nothing
end

"""
    StoredSteps{T}(field, center, thin, storage, most = typemax(Int))

Records the state's `field` (`:θ` or `:grad`), minus the position `center` unless it is `nothing`,
every `thin` steps in element type `T` (`Nothing`: that of the field), as
[`KineticSamplers.RecordPositions`](@ref) does; `thin = 0` records every `m`-th step of each
block, with `m` the largest divisor of the block not above `most`. Its result is a `KeptSteps`.
"""
struct StoredSteps{T, C, S}
    field::Symbol
    center::C
    thin::Int
    storage::S
    most::Int
end

StoredSteps{T}(field, center, thin, storage, most = typemax(Int)) where {T} =
    StoredSteps{T, typeof(center), typeof(storage)}(field, center, thin, storage, most)

with_thinning(r::StoredSteps{T}, thin, most = typemax(Int)) where {T} =
    StoredSteps{T}(r.field, r.center, thin, r.storage, most)

constructor(::Type{<:StoredSteps{T}}) where {T} = StoredSteps{T}

# The largest divisor of `n` not above `most`.
block_thinning(n, most) = findlast(m -> n % m == 0, 1:min(n, most))

for_block(recorder::StoredSteps, n) = recorder.thin == 0 ?
    with_thinning(recorder, block_thinning(n, recorder.most)) : recorder

chosen_steps(recorder::StoredSteps, n) = recorder.thin == 0 ? n ÷ block_thinning(n, recorder.most) : 1

# `recorder` thinning its blocks to the largest divisor not above `most` steps.
within_block(recorder, most) = recorder
within_block(recorder::StoredSteps, most) =
    recorder.thin == 0 ? with_thinning(recorder, 0, most) : recorder

# `run!` returns every step, on the backend for `DeviceBlocks`.
for_run(recorder::StoredSteps{T, <:Any, DeviceBlocks}) where {T} = recorder.storage.discard == 0 ?
    StoredSteps{T}(recorder.field, recorder.center, recorder.thin, Device(), recorder.most) :
    throw(ArgumentError("run! keeps every step it records on the devices: set discard = 0, or pass a Recording"))

recorder_result(recorder::StoredSteps, result) =
    KeptSteps([result], isnothing(recorder.center) ? nothing : copy(recorder.center))

stored_eltype(::StoredSteps{Nothing}, x) = eltype(x)
stored_eltype(::StoredSteps{T}, x) where {T} = T

function init_buffer(recorder::StoredSteps, state, info, capacity)
    recorder.thin >= 1 || throw(ArgumentError("a StoredSteps with thin = 0 records only in a Recording"))
    x = getproperty(state, recorder.field)
    m = thinned_capacity(recorder.thin, capacity)
    return steps_buffer(v -> stored_eltype(recorder, v), x, state, m)
end

function record!(recorder::StoredSteps, buffer, i, state, info)
    x = stored(eltype(buffer), getproperty(state, recorder.field), recorder.center)
    record_step!(buffer, thinned_step(i, recorder.thin), x, state)
    return nothing
end

stored(::Type{T}, x, ::Nothing) where {T} = eltype(x) === T ? x : T.(x)
stored(::Type{T}, x, center) where {T} = map_arrays((y, c) -> T.(y .- c), x, center)

storage(recorder::StoredSteps) = recorder.storage

check_fit_chains(rule::LowRankMassAdaptation, K) = K <= rule.max_fit_draws || throw(
    ArgumentError(
        "the fits hold at most max_fit_draws = $(rule.max_fit_draws) draws, fewer than one " *
            "per chain for $K chains"
    )
)

function recorders(rule::LowRankMassAdaptation, alg, params, Θ)
    d = mass_dimension(params.inverse_mass)
    check_fit_chains(rule, length(Θ) ÷ d)
    storage = rule.storage isa Host ? Host(; discard = rule.discard) : DeviceBlocks(rule.discard)
    T = store_eltype(rule, eltype(Θ))
    thin = something(rule.record_every, 0)
    one_chain = ndims(first(leaves(Θ))) == ndims(first(leaves(scale_position(params.inverse_mass))))
    center = one_chain ? copy(Θ) : chain_mean(Θ)
    return (;
        draws = StoredSteps{T}(:θ, center, thin, storage),
        grads = StoredSteps{T}(:grad, nothing, thin, storage),
    )
end

# The steps per chain a recording of the rule aims to hold; an explicit `record_every` may
# hold up to 4 times as many.
held_bound(rule::LowRankMassAdaptation, K) = cld(2 * rule.max_fit_draws, K)

# The spacing, in steps, between the blocks a recording of `steps` steps of `K` chains of
# dimension `d` keeps on the host.
record_spacing(rule, d, K, steps) = 1
record_spacing(rule, d, K, ::Nothing) = 1
function record_spacing(rule::LowRankMassAdaptation, d, K, steps::Integer)
    kept = (1 - rule.discard) * steps
    isnothing(rule.record_every) && return max(1, ceil(Int, kept / held_bound(rule, K)))
    held = kept / rule.record_every
    T = store_eltype(rule, Float64)
    held <= 4 * held_bound(rule, K) || throw(
        ArgumentError(
            "record_every = $(rule.record_every) holds about $(round(Int, held)) steps per chain " *
                "of $steps, $(Base.format_bytes(round(Int, 2 * held * K * d * sizeof(T)))) " *
                "of positions and gradients, more than 4 times the " *
                "$(held_bound(rule, K)) of max_fit_draws = $(rule.max_fit_draws) for $K chains; " *
                "raise record_every or leave it nothing"
        )
    )
    return 1
end

# The most steps between the records within a block: the spacing of the longest recording, so
# that every recording of the rule records the same steps of a block.
thinning_most(rule, d, K, longest) = record_spacing(rule, d, K, longest)
thinning_most(rule, d, K, ::Nothing) = typemax(Int)

# The recording of `rule`'s recorders, from the chains of `state` and the params of `kernel`, for
# `steps` steps, of a tuner whose longest recording has `longest` steps.
function mass_recording(rule, kernel, state, steps, longest)
    Θ = host_positions(state)
    d, K = state_dimension(state), state_chains(state)
    most = thinning_most(rule, d, K, longest)
    made = map(r -> within_block(r, most), recorders(rule, kernel.alg, to_host(kernel.params), Θ))
    return spaced_recording(made, record_spacing(rule, d, K, steps))
end

# The draws of `K` chains of dimension `d` that the last fit of a recording of `steps` steps, in
# blocks of `block`, gives `rule`, and the draws its fits need; `nothing` for a rule that needs
# no count.
held_draws(rule, d, K, steps, block, longest) = nothing
function held_draws(rule::LowRankMassAdaptation, d, K, steps, block, longest)
    per_block = isnothing(rule.record_every) ?
        block ÷ block_thinning(block, thinning_most(rule, d, K, longest)) :
        block ÷ rule.record_every
    spacing = record_spacing(rule, d, K, steps) * (isnothing(rule.record_every) ? per_block : 1)
    kept = count(j -> keeps_block(j * block, block, spacing), 1:(steps ÷ block))
    held = kept - discarded_blocks(Host(; discard = rule.discard), kept)
    return (; draws = held * per_block * K, needed = rule.min_draws)
end


function warn_unfit(tuner::InverseMassTuner, state, steps, block)
    held = held_draws(tuner.rule, state_dimension(state), state_chains(state), steps, block, tuner.longest)
    (isnothing(held) || held.draws >= held.needed) && return nothing
    @warn "the fits of the inverse mass over $steps steps in blocks of $block hold at most " *
        "$(held.draws) draws, fewer than the $(held.needed) its rule needs, so they keep the " *
        "inverse mass the segment starts with"
    return nothing
end

# The fields of the chains' state that the recorders of `rule` read besides the positions.
recorded_state(rule) = ()
recorded_state(::Union{DiagonalMassAdaptation, LowRankMassAdaptation}) = (:grad,)

function mass_tuner(rule, kernel::KineticKernel, state, target, steps)
    for field in recorded_state(rule)
        hasproperty(state, field) || throw(
            ArgumentError(
                "$(nameof(typeof(rule))) records the chains' $field, which the state of " *
                    "$(nameof(typeof(kernel.alg))) does not have"
            )
        )
    end
    hasmethod(fit_inverse_mass!!, Tuple{typeof(rule), Any, Any, Any}) || throw(
        ArgumentError(
            "$(nameof(typeof(rule))) under inverse_mass needs a method of " *
                "KineticSamplers.fit_inverse_mass!!"
        )
    )
    mass_recording(rule, kernel, state, steps, steps)
    (; backend) = as_target(target)
    placed = arrays_on(backend, kernel.params.inverse_mass, one_position(state))
    kernel = with_params(kernel, (; inverse_mass = placed))
    made = InverseMassTuner(rule, steps, init_inverse_mass(rule, target, kernel.params.inverse_mass))
    return with_fitted_mass(kernel, made, target), made
end

function recording(tuner::InverseMassTuner, kernel, state; steps = nothing, block = nothing)
    made = mass_recording(tuner.rule, kernel, state, steps, tuner.longest)
    isnothing(steps) || isnothing(block) || warn_unfit(tuner, state, steps, block)
    return made
end

online(::InverseMassTuner) = false

function fit!!(kernel, tuner::InverseMassTuner, recording, target)
    (; rule, fit) = tuner
    tuner.fit = fit_inverse_mass!!(rule, target, fit_recorded(rule, recording), fit)
    return with_fitted_mass(kernel, tuner, target)
end

function restart!!(kernel, tuner::InverseMassTuner, recording, state, target, changed)
    :inverse_mass in changed && (tuner.fit = init_inverse_mass(tuner.rule, target, kernel.params.inverse_mass))
    return kernel
end

# What a fit of `rule` reads of `recording`.
fit_recorded(rule, recording::Recording) = recorded(recording)
function fit_recorded(::LowRankMassAdaptation, recording::Recording)
    recording.steps > 0 || throw(ArgumentError("no run! has recorded into the recording"))
    return map((r, blocks) -> KeptSteps(blocks, r.center), recording.recorders, recording.blocks)
end

function init_inverse_mass(rule::LowRankMassAdaptation, target, inverse_mass)
    inverse_mass isa LowRankInverseMass || throw(
        ArgumentError(
            "LowRankMassAdaptation fits a LowRankInverseMass, but the kernel's inverse_mass " *
                "has type $(typeof(inverse_mass)): start from LowRankInverseMass(diagonal; rank)"
        )
    )
    d, rank = mass_dimension(inverse_mass), length(inverse_mass.vals)
    slots = hessian_slots(rule.hessian)
    most = full_space(rule, d) ? d : 2 * estimate_columns(rule)
    1 <= rank - slots <= most || throw(
        ArgumentError(
            "the inverse mass has rank $rank, but LowRankMassAdaptation needs between " *
                "$(slots + 1) and $(slots + most): $slots stiff directions and at most $most " *
                "fit from the draws"
        )
    )
    fitted = map_arrays(copy, inverse_mass)
    return LowRankFit(fitted, initial_hessian_summary(rule.hessian, as_target(target), fitted))
end

function fit_inverse_mass!!(rule::LowRankMassAdaptation, target, recorded, previous)
    draws, grads = kept_steps(recorded.draws), kept_steps(recorded.grads)
    isempty(draws.blocks) && return previous
    like = previous.inverse_mass.stds
    per_block, K = block_size(draws, like)
    held = length(draws.blocks) * per_block
    check_fit_chains(rule, K)
    held * K >= rule.min_draws || return previous
    picks = chain_columns(draws, like, fit_selection(held, min(rule.max_fit_draws ÷ K, held)))
    place = fit_target(rule, as_target(target), length(like))
    if isnothing(place.backend)
        draws, grads = host_steps(draws), host_steps(grads)
        previous = LowRankFit(on_host(previous.inverse_mass), previous.hessian)
    else
        previous = LowRankFit(arrays_on(place.backend, previous.inverse_mass, like), previous.hessian)
    end
    fitted = fit_low_rank(rule, place, draws, grads, picks, previous.inverse_mass, previous.hessian)
    return LowRankFit(fitted...)
end

# The target whose backend the fits of `rule` in dimension `d` run on. A small fit without stiff
# directions, which need the Hessian on the backend, runs on the host and compiles nothing.
fit_target(rule, target, d) =
    full_space(rule, d) && isnothing(rule.hessian) ? Target(nothing) : target

function compile_fit(tuner::InverseMassTuner{<:LowRankMassAdaptation}, recording, target)
    (; rule, fit) = tuner
    like = fit.inverse_mass.stds
    place = fit_target(rule, target, length(like))
    isnothing(place.backend) && return nothing
    kept = map(recording.recorders, recording.buffers) do r, x
        keep!(storage(r), kept_blocks(storage(r), x, recording.block), x)
    end
    draws, grads = map((r, blocks) -> KeptSteps(blocks, r.center), recording.recorders, kept)
    picks = [(; block = 1, step = 1, chain = 1)]
    fit_low_rank(rule, Compiling(place), draws, grads, picks, fit.inverse_mass, fit.hessian)
    foreach((r, blocks) -> release_kept!(storage(r), blocks), recording.recorders, kept)
    return nothing
end

to_host(tuner::InverseMassTuner) = deepcopy(
    InverseMassTuner(
        tuner.rule, tuner.longest,
        host_fit(tuner.fit)
    )
)
host_fit(fit) = fitted_mass(fit) === fit ? on_host(fit) : fit
host_fit(fit::LowRankFit) = on_host(fit)

# A fit of a rule of the user's stays on the host: only the rule knows where it reads it.
arrays_on(backend, tuner::InverseMassTuner, like) = tuner
arrays_on(
    backend, tuner::InverseMassTuner{<:Union{VarianceMass, DiagonalMassAdaptation, LowRankMassAdaptation}}, like
) = InverseMassTuner(tuner.rule, tuner.longest, arrays_on(backend, tuner.fit, like))

# The summary of the stiff directions stays on the host: a fit moves the arrays it needs.
arrays_on(backend, fit::LowRankFit, like) =
    LowRankFit(arrays_on(backend, fit.inverse_mass, like), fit.hessian)
