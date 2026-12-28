"""
    KineticSamplers.init_inverse_mass(rule, inverse_mass)

The fit the mass rule `rule` starts from, given the starting `inverse_mass` (the diagonal, a
position like the chains', or the inverse mass the kernel was built with, on the chains'
backend), with which it shares no memory. Every later fit of `rule` must have the same
type and array sizes, so that the programs of a Reactant target compile once. A fit is the inverse
mass itself, on the host or on the chains' backend, or a value on the host that holds it with
whatever else the next fit needs (see [`KineticSamplers.fitted_mass`](@ref)). By default it is a
copy of `inverse_mass`.
"""
init_inverse_mass(rule, inverse_mass) = copy(inverse_mass)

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

A rule defines this method.
"""
function fit_inverse_mass!! end

"""
    KineticSamplers.fitted_mass(fit)

The inverse mass of a fit of a mass rule (see [`KineticSamplers.fit_inverse_mass!!`](@ref)): `fit`
itself by default. A rule whose fit holds more than the inverse mass adds a method.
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

# The fit of a `LowRankMassAdaptation`: the inverse mass of the joined positions (see
# `joined_mass`), the summary of its stiff directions, which the next fit starts from, and a
# host position of one chain (`like`) that the inverse mass is split into.
struct LowRankFit{L, S, P}
    inverse_mass::L
    stiff::S
    like::P
end

fitted_mass(fit::LowRankFit) = split_mass(fit.inverse_mass, fit.like)

# The low-rank inverse mass of positions joined into one vector, their arrays one after
# another, and back. For vector positions both share the memory of `m`.
joined_mass(m::LowRankInverseMass{<:Any, <:AbstractMatrix}) = m
joined_mass(m::LowRankInverseMass) = LowRankInverseMass(
    vcat(map(vec, leaves(m.stds))...), joined_rows(m.vecs), m.vals
)
joined_rows(V) = vcat(map(direction_columns, leaves(V))...)
split_mass(m::LowRankInverseMass, like) =
    LowRankInverseMass(split_rows(m.stds, like), split_rows(m.vecs, like), m.vals)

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
    LowRankMassAdaptation(; gamma = 1e-5, eigval_cutoff = 2.0, max_wide = 80, stiff = nothing,
                             store_eltype = nothing, record_every = nothing, discard = 0.5,
                             min_draws = 12, max_fit_draws = 192)

Fits the [`LowRankInverseMass`](@ref) of the params, keeping its rank and the element type of its
columns; start the params from `LowRankInverseMass(diagonal; rank)`. The estimate, as in nutpie
(see [The inverse mass](@ref)), is the diagonal scale `(var(θ) / var(∇log p))^(1/4)`, then, in
that scale, the geometric mean of the draw covariance and the inverse gradient covariance, each
regularized toward the identity with weight `gamma`. Its eigenvalues between `1 / eigval_cutoff`
and `eigval_cutoff` are set to 1; of the directions with the largest `|log λ|` it keeps as many as
the rank holds, at most `max_wide` of them with `λ > 1` (`nothing`: no limit), and at most `d`, or
`2 max_fit_draws` for `d > 2 max_fit_draws`. `stiff = StiffDirections(...)` also shrinks the
inverse mass along stiff directions, which take `stiff.directions` of the columns.

It records positions and gradients on the host in element type `store_eltype` (by default that
of the positions). The fits compute in at least `Float64`; `Float32` records halve the memory of
`Float64` positions, but a coordinate whose spread is below about `1e-6` times its mean loses its
variance to rounding. A fit drops the oldest share `discard` of the blocks, uses at most
`max_fit_draws ÷ K` evenly spaced steps of `K` chains, and keeps the inverse mass it starts from
with fewer than `min_draws` draws.

With `record_every = nothing`, a recording of `steps` steps has the spacing
`s = ⌈(1 - discard) steps / ⌈2 max_fit_draws / K⌉⌉`. Every recording records every `m`-th step
of a block, with `m` the largest divisor of the block not above the `s` of the longest
recording (the `steps` given to [`KineticSamplers.tuner`](@ref); without it, `m` is the block),
and keeps a block once per `s · block / m` steps, so it holds at most about
`⌈2 max_fit_draws / K⌉` steps per chain. With `record_every = k`, it records every `k`-th step
of every block, and `k` must divide the block.

For positions made of several arrays, a fit joins the arrays of each recorded draw and gradient
into one vector on the host, and the inverse mass it gives is split back into their arrays.
"""
struct LowRankMassAdaptation{T, S, D}
    gamma::T
    eigval_cutoff::T
    max_wide::Int
    stiff::S
    record_every::Union{Int, Nothing}
    discard::T
    min_draws::Int
    max_fit_draws::Int
end

function LowRankMassAdaptation(;
        gamma = 1.0e-5, eigval_cutoff = 2.0, max_wide = 80, stiff = nothing, store_eltype = nothing,
        record_every = nothing, discard = 0.5, min_draws = 12, max_fit_draws = 192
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
    check_stiff(stiff)
    D = column_eltype_parameter(store_eltype, :store_eltype)
    T = float(promote_type(typeof(gamma), typeof(eigval_cutoff), typeof(discard)))
    return LowRankMassAdaptation{T, typeof(stiff), D}(
        gamma, eigval_cutoff, unbounded(max_wide), stiff, record_every,
        discard, min_draws, max_fit_draws
    )
end


estimate_columns(rule::LowRankMassAdaptation) = rule.max_fit_draws
store_eltype(::LowRankMassAdaptation{T, S, D}, default) where {T, S, D} =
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

init_inverse_mass(rule::Union{VarianceMass, DiagonalMassAdaptation}, inverse_mass) =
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

run_fit!(fit!, ::Target{<:Any, Nothing}, args...) = fit!(args...)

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
    StoredSteps{T}(field, thin, storage, most = typemax(Int))

Records the state's `field` (`:θ` or `:grad`) every `thin` steps in element type `T` (`Nothing`:
that of the field), as [`KineticSamplers.RecordPositions`](@ref) does; `thin = 0` records every
`m`-th step of each block, with `m` the largest divisor of the block not above `most`.
"""
struct StoredSteps{T, S}
    field::Symbol
    thin::Int
    storage::S
    most::Int
end

StoredSteps{T}(field, thin, storage, most = typemax(Int)) where {T} =
    StoredSteps{T, typeof(storage)}(field, thin, storage, most)

# The largest divisor of `n` not above `most`.
block_thinning(n, most) = findlast(m -> n % m == 0, 1:min(n, most))

for_block(recorder::StoredSteps{T}, n) where {T} = recorder.thin == 0 ?
    StoredSteps{T}(recorder.field, block_thinning(n, recorder.most), recorder.storage) : recorder

chosen_steps(recorder::StoredSteps, n) = recorder.thin == 0 ? n ÷ block_thinning(n, recorder.most) : 1

# `recorder` thinning its blocks to the largest divisor not above `most` steps.
within_block(recorder, most) = recorder
within_block(recorder::StoredSteps{T}, most) where {T} =
    recorder.thin == 0 ? StoredSteps{T}(recorder.field, 0, recorder.storage, most) : recorder

stored_eltype(::StoredSteps{Nothing}, x) = eltype(x)
stored_eltype(::StoredSteps{T}, x) where {T} = T

function init_buffer(recorder::StoredSteps, state, info, capacity)
    recorder.thin >= 1 || throw(ArgumentError("a StoredSteps with thin = 0 records only in a Recording"))
    x = getproperty(state, recorder.field)
    m = thinned_capacity(recorder.thin, capacity)
    return steps_buffer(v -> stored_eltype(recorder, v), x, state, m)
end

function record!(recorder::StoredSteps, buffer, i, state, info)
    x = getproperty(state, recorder.field)
    T = eltype(buffer)
    record_step!(buffer, thinned_step(i, recorder.thin), eltype(x) === T ? x : T.(x), state)
    return nothing
end

storage(recorder::StoredSteps) = recorder.storage

check_fit_chains(rule::LowRankMassAdaptation, K) = K <= rule.max_fit_draws || throw(
    ArgumentError(
        "the fits hold at most max_fit_draws = $(rule.max_fit_draws) draws, fewer than one " *
            "per chain for $K chains"
    )
)

function recorders(rule::LowRankMassAdaptation, alg, params, Θ)
    check_fit_chains(rule, length(Θ) ÷ mass_dimension(params.inverse_mass))
    storage = Host(; discard = rule.discard)
    T = store_eltype(rule, eltype(Θ))
    thin = something(rule.record_every, 0)
    return (; draws = StoredSteps{T}(:θ, thin, storage), grads = StoredSteps{T}(:grad, thin, storage))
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
    made = InverseMassTuner(rule, steps, init_inverse_mass(rule, kernel.params.inverse_mass))
    compile_products(as_target(target), rule, placed)
    return with_fitted_mass(kernel, made, target), made
end

compile_products(target, rule, inverse_mass) = nothing
function compile_products(target, rule::LowRankMassAdaptation, inverse_mass)
    (; stiff) = rule
    (isnothing(target.backend) || !(stiff isa StiffDirections{Nothing})) && return nothing
    like = scale_position(inverse_mass)
    θ = map_arrays(a -> zeros(eltype(a), size(a)), like)
    V = map_arrays(a -> zeros(eltype(a), size(a)..., stiff.block), like)
    return compile_hessian_products(target, θ, V, like)
end

# `rule` with its Hessian-vector products from `target`, laid out on the devices as the position
# `like`.
rule_with_products(rule, target, like) = rule
function rule_with_products(
        rule::LowRankMassAdaptation{T, <:StiffDirections{Nothing}, D}, target, like
    ) where {T, D}
    stiff = stiff_with_products(rule.stiff, as_target(target), like)
    return LowRankMassAdaptation{T, typeof(stiff), D}(
        rule.gamma, rule.eigval_cutoff, rule.max_wide, stiff, rule.record_every, rule.discard,
        rule.min_draws, rule.max_fit_draws
    )
end

function recording(tuner::InverseMassTuner, kernel, state; steps = nothing, block = nothing)
    made = mass_recording(tuner.rule, kernel, state, steps, tuner.longest)
    isnothing(steps) || isnothing(block) || warn_unfit(tuner, state, steps, block)
    return made
end

online(::InverseMassTuner) = false

function fit!!(kernel, tuner::InverseMassTuner, recording, target)
    (; fit) = tuner
    rule = rule_with_products(tuner.rule, target, scale_position(kernel.params.inverse_mass))
    tuner.fit = fit_inverse_mass!!(rule, target, fit_recorded(rule, recording), fit)
    return with_fitted_mass(kernel, tuner, target)
end

function restart!!(kernel, tuner::InverseMassTuner, recording, state, target, changed)
    :inverse_mass in changed && (tuner.fit = init_inverse_mass(tuner.rule, kernel.params.inverse_mass))
    return kernel
end

"""
    KeptSteps(blocks)

The steps a recording kept on the host of a recorder of positions: the positions `blocks`,
oldest first, whose arrays have a dimension of the steps of a block after their own, and for
several chains one of the chains after it.
"""
struct KeptSteps{A}
    blocks::Vector{A}
end

# The arrays of each block of the recorded positions `x`, each as rows × steps × chains. The
# position `like` of one chain tells the dimensions of its arrays from those of steps and chains.
step_rows(x::KeptSteps, like) = map(b -> array_rows(b, like), x.blocks)
step_rows(x, like) = [array_rows(x, like)]
array_rows(block, like) = map(leaves(block), leaves(like)) do a, l
    reshape(a, length(l), size(a, ndims(l) + 1), size(a, ndims(l) + 2))
end

# Of the `blocks` of `step_rows`: the steps per chain, the chains, and the steps `selected`, in
# order, as one `d × length(selected) × K` array of the rows of the arrays one after another.
held_steps(blocks) = sum(b -> size(first(b), 2), blocks; init = 0)
held_chains(blocks) = size(first(first(blocks)), 3)
function select_steps(blocks, selected)
    arrays = first(blocks)
    per_block, K = size(first(arrays), 2), held_chains(blocks)
    ends = cumsum(map(a -> size(a, 1), arrays))
    joined = Array{mapreduce(eltype, promote_type, arrays)}(undef, last(ends), length(selected), K)
    for k in 1:K, (n, j) in pairs(selected)
        foreach(blocks[cld(j, per_block)], ends) do a, last_row
            step = view(a, :, mod1(j, per_block), k)
            copyto!(view(joined, (last_row - length(step) + 1):last_row, n, k), step)
        end
    end
    return joined
end

# What a fit of `rule` reads of `recording`.
fit_recorded(rule, recording::Recording) = recorded(recording)
function fit_recorded(::LowRankMassAdaptation, recording::Recording)
    recording.steps > 0 || throw(ArgumentError("no run! has recorded into the recording"))
    return map(KeptSteps, recording.blocks)
end

function init_inverse_mass(rule::LowRankMassAdaptation, inverse_mass)
    inverse_mass isa LowRankInverseMass || throw(
        ArgumentError(
            "LowRankMassAdaptation fits a LowRankInverseMass, but the kernel's inverse_mass " *
                "has type $(typeof(inverse_mass)): start from LowRankInverseMass(diagonal; rank)"
        )
    )
    d, rank = mass_dimension(inverse_mass), length(inverse_mass.vals)
    stiff = stiff_slots(rule.stiff)
    most = full_space(rule, d) ? d : 2 * estimate_columns(rule)
    1 <= rank - stiff <= most || throw(
        ArgumentError(
            "the inverse mass has rank $rank, but LowRankMassAdaptation needs between " *
                "$(stiff + 1) and $(stiff + most): $stiff stiff directions and at most $most " *
                "fit from the draws"
        )
    )
    host = copy(on_host(inverse_mass))
    low_rank = joined_mass(host)
    return LowRankFit(low_rank, initial_stiff_summary(rule.stiff, low_rank), host.stds)
end

function fit_inverse_mass!!(rule::LowRankMassAdaptation, target, recorded, previous)
    draws, grads = step_rows(recorded.draws, previous.like), step_rows(recorded.grads, previous.like)
    held = held_steps(draws)
    held == 0 && return previous
    K = held_chains(draws)
    check_fit_chains(rule, K)
    held * K >= rule.min_draws || return previous
    selected = fit_selection(held, min(rule.max_fit_draws ÷ K, held))
    stiff = stiff_with_products(rule.stiff, isnothing(target) ? nothing : as_target(target), previous.like)
    return LowRankFit(
        fit_low_rank(
            rule, select_steps(draws, selected), select_steps(grads, selected),
            collect(eachindex(selected)), length(selected), previous.inverse_mass,
            previous.stiff; stiff = on_joined(stiff, previous.like), value_type = eltype(previous.inverse_mass.stds)
        )..., previous.like
    )
end

to_host(tuner::InverseMassTuner) = deepcopy(
    InverseMassTuner(
        tuner.rule, tuner.longest,
        host_fit(tuner.fit)
    )
)
host_fit(fit) = fitted_mass(fit) === fit ? on_host(fit) : fit
host_fit(fit::LowRankFit) = fit
function to_backend(target::Target, tuner::InverseMassTuner)
    host = to_host(tuner)
    return InverseMassTuner(
        host.rule, host.longest, host.fit
    )
end
