const DEFAULT_REFITS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

"""
    PooledAdaptation(num_warmup; block=nothing, refits=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                     0.6, 0.7), mass=nothing, step_size=nothing, target=nothing,
                     trajectory_steps=10, record_length=nothing, min_refit_blocks=10,
                     window=nothing, window_coordinates=1000, trajectory_factor=0.4)

Adaptation of one set of parameters shared by `K` [`Chains`](@ref) over `num_warmup` gradients
per chain, run by [`Walnuts.warmup`](@ref) on the host between compiled runs of `block` steps
of all chains: steps for [`MCLMC`](@ref), transitions for [`MAMS`](@ref) and draws for
[`WALNUTS`](@ref). By default `block` gives about 300 blocks per warmup (see
[`block_length`](@ref)), and consecutive refits must be at least `min_refit_blocks` blocks
apart. After each block, [`observe_block!`](@ref):

- updates the step size from the block's steps of all chains by `step_size`: by default
  [`EnergyNewton`](@ref) for MCLMC, with `target` the energy error variance per dimension
  (`2.6e-4` by default), and for MAMS and WALNUTS [`DualAveraging`](@ref) with `gamma = 0.5`,
  starting at the current step size, with gradient `target - mean(α)` (the acceptance
  probability with `target = 0.9` for MAMS, the acceptance statistic with `target = 0.8` for
  WALNUTS). An Optimisers.jl rule for MCLMC takes the gradient
  `clamp(log(mean(ΔE²) / (d target)), -5, 5) / 6`, plus `1/2` if a step diverged;
- records the energy statistics of the block (see [`energy_statistics`](@ref));
- until the last refit, stores the chains' last positions and gradients as one record once
  the dynamics have advanced a time of at least `record_length` (by default `√d`) since the
  last record: every `record_length / h` steps for MCLMC, every
  `⌈record_length / (trajectory_steps h)⌉` transitions for MAMS, and every draw for WALNUTS;
- once the gradients per chain reach a fraction in `refits` of `num_warmup`, refits the
  inverse mass from the stored records, after which the step-size rule restarts from the
  current step size and the chains restart at their positions with fresh velocities. A refit
  whose records hold fewer than `mass.min_draws` draws is skipped with a warning.

The records are kept as [`HistoryMassAdaptation`](@ref) `mass` (by default with
`max_rank = 100` and `max_wide = 80`) keeps its draws, with each record counted as one draw
for the window and the stride and as `K` draws for `min_draws`, `max_fit_draws` and `capacity`,
so a record's draws are kept or dropped together. A fit uses evenly spaced records, at most
`max_fit_draws ÷ K`, by the estimate of `mass` (its `stiff` directions included), and its
inverse mass has the same number of columns at every fit. The schedule settings of `mass`
are not used, and `mass.num_warmup` must equal `num_warmup`, which `mass.stiff.from` refers to.

The trajectory length is `trajectory_steps` times the step size for MAMS, and `√d` for MCLMC
during adaptation. For MCLMC, a window of `window` gradients per chain (by default 15% of
`num_warmup`) then runs at the adapted step size `h` and `√d`, recording `window_coordinates`
evenly spaced coordinates at every step, and the trajectory length is `trajectory_factor h τ`,
where `τ` is the median over chains of the median over the recorded coordinates of the
integrated autocorrelation time in steps (see [`autocorrelation_times`](@ref)).
"""
struct PooledAdaptation{T, H, R}
    num_warmup::Int
    block::Union{Int, Nothing}
    refits::Vector{T}
    mass::H
    step_size::R
    target::Union{T, Nothing}
    trajectory_steps::T
    record_length::Union{T, Nothing}
    min_refit_blocks::Int
    window::Int
    window_coordinates::Int
    trajectory_factor::T
end

function PooledAdaptation(
        num_warmup::Integer; block = nothing, refits = DEFAULT_REFITS, mass = nothing,
        step_size = nothing, target = nothing, trajectory_steps = 10, record_length = nothing,
        min_refit_blocks = 10, window = nothing, window_coordinates = 1000,
        trajectory_factor = 0.4
    )
    num_warmup >= 1 || throw(ArgumentError("num_warmup must be at least 1, got $num_warmup"))
    isnothing(block) || block >= 1 ||
        throw(ArgumentError("block must be at least 1 or nothing, got $block"))
    all(f -> 0 < f < 1, refits) && issorted(refits) ||
        throw(ArgumentError("refits must be increasing fractions in (0, 1), got $refits"))
    mass = something(mass, HistoryMassAdaptation(num_warmup; max_rank = 100, max_wide = 80))
    mass isa HistoryMassAdaptation ||
        throw(ArgumentError("mass must be a HistoryMassAdaptation, got $mass"))
    mass.num_warmup == num_warmup || throw(
        ArgumentError(
            "mass.num_warmup must equal num_warmup = $num_warmup, got $(mass.num_warmup)"
        )
    )
    isnothing(step_size) || step_size isa EnergyNewton || check_step_size_rule(step_size)
    isnothing(target) || target > 0 ||
        throw(ArgumentError("target must be positive or nothing, got $target"))
    trajectory_steps > 0 ||
        throw(ArgumentError("trajectory_steps must be positive, got $trajectory_steps"))
    isnothing(record_length) || record_length > 0 ||
        throw(ArgumentError("record_length must be positive or nothing, got $record_length"))
    min_refit_blocks isa Integer && min_refit_blocks >= 0 || throw(
        ArgumentError("min_refit_blocks must be a nonnegative integer, got $min_refit_blocks")
    )
    window = something(window, round(Int, 0.15 * num_warmup))
    window >= 0 || throw(ArgumentError("window must be nonnegative, got $window"))
    window_coordinates >= 1 ||
        throw(ArgumentError("window_coordinates must be at least 1, got $window_coordinates"))
    trajectory_factor > 0 ||
        throw(ArgumentError("trajectory_factor must be positive, got $trajectory_factor"))
    T = float(
        promote_type(
            eltype(refits), typeof(trajectory_steps), typeof(trajectory_factor)
        )
    )
    return PooledAdaptation{T, typeof(mass), typeof(step_size)}(
        num_warmup, block, collect(T, refits), mass, step_size, target, trajectory_steps,
        record_length, min_refit_blocks, window, window_coordinates, trajectory_factor
    )
end

const BLOCKS_PER_WARMUP = 300
# The gradients of a WALNUTS draw vary with the trajectory; this is a typical count.
const WALNUTS_GRADIENTS_PER_DRAW = 32

"""
    block_length(adapt::PooledAdaptation, alg)

The steps (MCLMC), transitions (MAMS) or draws (WALNUTS) of a block: `adapt.block`, or by
default the length that gives about 300 blocks in `num_warmup` gradients per chain, from the
gradients per step of the integrator, `trajectory_steps` steps per MAMS transition and an
assumed 32 gradients per WALNUTS draw, within 10 to 1000 steps for MCLMC and 1 to 100 otherwise.
"""
block_length(adapt::PooledAdaptation, alg) =
    something(adapt.block, default_block_length(adapt, alg))

default_block_length(adapt, alg::MCLMC) = clamp(
    round(Int, adapt.num_warmup / (BLOCKS_PER_WARMUP * unit_gradients(adapt, alg))), 10, 1000
)
default_block_length(adapt, alg) = clamp(
    round(Int, adapt.num_warmup / (BLOCKS_PER_WARMUP * unit_gradients(adapt, alg))), 1, 100
)

# The gradients per chain of one step, transition or draw, as `block_length` counts them.
unit_gradients(adapt, alg::MCLMC) = gradients_per_step(alg)
unit_gradients(adapt, alg::MAMS) = adapt.trajectory_steps * gradients_per_step(alg)
unit_gradients(adapt, ::WALNUTS) = WALNUTS_GRADIENTS_PER_DRAW

function check_refit_spacing(adapt::PooledAdaptation, alg)
    isempty(adapt.refits) && return nothing
    gradients = adapt.num_warmup * minimum(diff([0; adapt.refits]))
    blocks = gradients / (block_length(adapt, alg) * unit_gradients(adapt, alg))
    minimum_blocks = adapt.min_refit_blocks
    blocks >= minimum_blocks || blocks ≈ minimum_blocks || throw(
        ArgumentError(
            "the closest refits are about $(round(blocks; digits = 1)) blocks of " *
                "$(block_length(adapt, alg)) apart, fewer than min_refit_blocks = " *
                "$minimum_blocks, so the step " *
                "size cannot settle between them; use a shorter block or refits further apart"
        )
    )
    return nothing
end

block_target(adapt::PooledAdaptation, ::MCLMC) = something(adapt.target, 2.6e-4)
block_target(adapt::PooledAdaptation, ::MAMS) = something(adapt.target, 0.9)
block_target(adapt::PooledAdaptation, ::WALNUTS) = something(adapt.target, 0.8)

step_size_rule(adapt::PooledAdaptation, alg) = something(adapt.step_size, default_rule(alg))
default_rule(::MCLMC) = EnergyNewton()
default_rule(alg) = DualAveraging(; gamma = 0.5, shift = 0)

"""
    EnergyNewton(; exponent=6, max_factor=2, winsor=100, divergence_shrink=1.25)

A step-size rule for MCLMC in a [`PooledAdaptation`](@ref), from the energy errors of a
block's steps of all chains. With `ξ` the mean of `min(ΔE² / d, winsor target)` over the steps
that did not diverge and have a finite energy error, the log step size moves by
`-(log ξ - log target) / exponent`, limited to a factor of `max_factor` per block: the step
that reaches the target if `ξ` grows as `h^exponent`. If a step of the block diverged, the
next step size is also at most the block's divided by `divergence_shrink`; a block without
usable steps changes the step size only by that. The adapted step size is the geometric mean
of the step sizes since the rule last started, over the newer half of them.

The energy error variance of a second-order integrator grows as `h⁶` where the integration
error is small, so with `exponent = 6` the rule reaches the target in a few blocks from any
start, and the averaging removes the scatter of single blocks.
"""
struct EnergyNewton{T}
    exponent::T
    max_factor::T
    winsor::T
    divergence_shrink::T
    function EnergyNewton{T}(exponent, max_factor, winsor, divergence_shrink) where {T}
        exponent > 0 || throw(ArgumentError("exponent must be positive, got $exponent"))
        max_factor > 1 ||
            throw(ArgumentError("max_factor must be greater than 1, got $max_factor"))
        winsor > 0 || throw(ArgumentError("winsor must be positive, got $winsor"))
        divergence_shrink >= 1 || throw(
            ArgumentError("divergence_shrink must be at least 1, got $divergence_shrink")
        )
        return new{T}(exponent, max_factor, winsor, divergence_shrink)
    end
end

function EnergyNewton(exponent, max_factor, winsor, divergence_shrink)
    T = float(
        promote_type(
            typeof(exponent), typeof(max_factor), typeof(winsor), typeof(divergence_shrink)
        )
    )
    return EnergyNewton{T}(exponent, max_factor, winsor, divergence_shrink)
end

EnergyNewton(; exponent = 6, max_factor = 2, winsor = 100, divergence_shrink = 1.25) =
    EnergyNewton(exponent, max_factor, winsor, divergence_shrink)

"""
    EnergyNewtonAdapter

The state of an [`EnergyNewton`](@ref) rule: the rule and the log step sizes since it started,
the last being the current one.
"""
struct EnergyNewtonAdapter{R, T}
    rule::R
    log_step_sizes::Vector{T}
end

step_size(adapter::EnergyNewtonAdapter) = exp(last(adapter.log_step_sizes))

function adapted_step_size(adapter::EnergyNewtonAdapter)
    newer = adapter.log_step_sizes[(end ÷ 2 + 1):end]
    return exp(mean_of(newer))
end

# The step-size adapter of `rule` starting at step size `h`.
block_adapter(rule::EnergyNewton, h) = EnergyNewtonAdapter(rule, [log(float(h))])
block_adapter(rule, h) = StepSizeAdapter(h, rule)

"""
    update_block(adapter, adapt::PooledAdaptation, alg, trace, d)

The step-size adapter after a block's `trace` of all chains on `d` coordinates, and the
block's statistic for the history: the gradient of the log step size for an Optimisers.jl
rule, and `log(ξ / target)` for [`EnergyNewton`](@ref).
"""
function update_block(adapter::StepSizeAdapter, adapt::PooledAdaptation, alg, trace, d)
    error = block_error(adapt, alg, trace, d)
    return descend(adapter, error), error
end

function update_block(
        adapter::EnergyNewtonAdapter, adapt::PooledAdaptation, alg::MCLMC, trace, d
    )
    rule = adapter.rule
    target = block_target(adapt, alg)
    errors, diverged = Array(trace.energy_error), Array(trace.diverged)
    usable = filter(isfinite, errors[.!diverged])
    ξ = isempty(usable) ? oftype(target, NaN) :
        mean_of(min.(abs2.(usable) ./ d, rule.winsor * target))
    current = last(adapter.log_step_sizes)
    limit = log(rule.max_factor)
    step = isnan(ξ) ? zero(current) :
        clamp((log(ξ) - log(target)) / rule.exponent, -limit, limit)
    next = current - step
    if any(diverged)
        next = min(next, current - log(rule.divergence_shrink))
    end
    return EnergyNewtonAdapter(rule, [adapter.log_step_sizes; next]), log(ξ / target)
end

"""
    block_error(adapt::PooledAdaptation, alg, trace, d)

The gradient of the log step size from a block's `trace` of all chains on `d` coordinates (see
[`PooledAdaptation`](@ref)): positive when the step size should shrink.
"""
function block_error(adapt::PooledAdaptation, alg::MCLMC, trace, d)
    errors = filter(isfinite, Array(trace.energy_error))
    ξ = isempty(errors) ? Inf : sum(abs2, errors) / (length(errors) * d)
    penalty = any(Array(trace.diverged)) ? 0.5 : 0.0
    return clamp(log(ξ / block_target(adapt, alg)), -5, 5) / 6 + penalty
end

block_error(adapt::PooledAdaptation, alg::MAMS, trace, d) =
    block_target(adapt, alg) - mean_of(Array(trace.accept_prob))

block_error(adapt::PooledAdaptation, alg::WALNUTS, trace, d) =
    block_target(adapt, alg) - mean_of(Array(trace.accept_stat))

"""
    energy_statistics(trace, d)

The energy statistics of the trace of one or more blocks of MCLMC or MAMS on `d` coordinates
(a vector of traces for several), pooled over the steps of all chains: `energy_var`, the mean of
`ΔE² / d` over the steps that did not diverge and have a finite energy error; `divergent`, the
fraction of steps that diverged (0 for MAMS); and `mean_energy_error`, the mean `ΔE` over the
same steps as `energy_var`. For MAMS a step is a transition and `ΔE` that of its proposal.

At stationarity the mean energy error of MCLMC is the divergence from the target that the
velocity refresh removes per step, and it is not negative; with `max_step_halvings > 0` the
step map depends on the state and the mean energy error loses that meaning (see
[Stiff modes in MCLMC](@ref)).
"""
function energy_statistics(trace, d)
    errors = vec(Array(trace.energy_error))
    diverged = haskey(trace, :diverged) ? vec(Array(trace.diverged)) : falses(length(errors))
    return pooled_energy(errors, diverged, d)
end

function energy_statistics(traces::AbstractVector, d)
    isempty(traces) && throw(ArgumentError("there are no traces to take energy statistics of"))
    errors = reduce(vcat, (vec(Array(trace.energy_error)) for trace in traces))
    diverged = reduce(
        vcat,
        (
            haskey(trace, :diverged) ? vec(Array(trace.diverged)) :
                falses(length(trace.energy_error)) for trace in traces
        )
    )
    return pooled_energy(errors, diverged, d)
end

function pooled_energy(errors, diverged, d)
    usable = filter(isfinite, errors[.!diverged])
    T = float(eltype(errors))
    energy_var = isempty(usable) ? T(NaN) : mean_of(abs2.(usable)) / d
    mean_energy_error = isempty(usable) ? T(NaN) : mean_of(usable)
    return (; energy_var, divergent = T(mean_of(diverged)), mean_energy_error)
end

"""
    check_energy(trace, d; target=2.6e-4, factor=4, max_divergent=0.01)

The [`energy_statistics`](@ref) of `trace` (or a vector of traces), after checking them:
throws if more than a fraction `max_divergent` of the steps diverged, or if the energy error
variance per dimension exceeds `factor` times `target`. Between blocks of sampling, it stops a
run whose step size has become too large for where the chains are, instead of letting it
continue with biased draws; [`Walnuts.warmup`](@ref) applies it at the end of an MCLMC warmup.

Where the variance follows `h⁶`, `factor = 4` is a step size about 26% above the one that
reaches the target, beyond the scatter of a block of a few hundred steps. A diverged step keeps
its position, so at `max_divergent = 0.01` the chains stall at one step in a hundred.
"""
function check_energy(trace, d; target = 2.6e-4, factor = 4, max_divergent = 0.01)
    statistics = energy_statistics(trace, d)
    (; energy_var, divergent) = statistics
    divergent <= max_divergent || error(
        "a fraction $divergent of the steps diverged, above max_divergent = $max_divergent"
    )
    energy_var <= factor * target || error(
        "the energy error variance per dimension is $energy_var, above factor × target = " *
            "$(factor * target): the step size is too large where the chains are"
    )
    return statistics
end

block_energy(alg::Union{MCLMC, MAMS}, trace, d) = energy_statistics(trace, d)
block_energy(alg, trace, d) = (; energy_var = NaN, divergent = NaN, mean_energy_error = NaN)

mean_of(x) = sum(x) / length(x)

function median_of(x)
    isempty(x) && throw(ArgumentError("the median of no values is undefined"))
    s = sort(vec(x))
    n = length(s)
    return isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

"""
    PooledMassStore

The records of a [`PooledAdaptation`](@ref) on the host: for each stored record, its number
and the chains' positions and gradients (`d × K` matrices), oldest first, the number of
records so far, and the stride (see [`HistoryMassAdaptation`](@ref)).
"""
mutable struct PooledMassStore{M}
    positions::Vector{M}
    grads::Vector{M}
    records::Vector{Int}
    nrecords::Int
    stride::Int
end

PooledMassStore(Θ::AbstractMatrix) =
    PooledMassStore(Matrix{eltype(Θ)}[], Matrix{eltype(Θ)}[], Int[], 0, 1)

store_capacity(ha::HistoryMassAdaptation, K) = ha.capacity ÷ K
fit_records(ha::HistoryMassAdaptation, K) = ha.max_fit_draws ÷ K

"""
    observe!(store::PooledMassStore, ha::HistoryMassAdaptation, Θ, G)

Counts the chains' positions `Θ` and gradients `G` as one record of `store`, stored if the
stride selects it, after dropping the records a fit can no longer use and, if the store is
full, every other one (see [`HistoryMassAdaptation`](@ref)).
"""
function observe!(store::PooledMassStore, ha::HistoryMassAdaptation, Θ, G)
    K = size(Θ, 2)
    store.nrecords += 1
    storing = rem(store.nrecords, store.stride) == 0
    held = length(store.records)
    before_window = count(<(window_start(ha, store.nrecords)), store.records)
    drop = max(min(before_window, held + storing - cld(ha.min_draws, K)), 0)
    keep = (1:held) .> drop
    if count(keep) + storing > store_capacity(ha, K)
        kept = findall(keep)
        newer = length(kept) .- (1:length(kept)) .+ storing
        keep[kept[isodd.(newer)]] .= false
        store.stride *= 2
    end
    store.positions = store.positions[keep]
    store.grads = store.grads[keep]
    store.records = store.records[keep]
    if storing
        push!(store.positions, Matrix(Θ))
        push!(store.grads, Matrix(G))
        push!(store.records, store.nrecords)
    end
    return store
end

"""
    fit_selection(n, m)

`m` evenly spaced positions in `1:n`, rounded half to even, as Comrade's `FisherLowRank` thins
its draws.
"""
function fit_selection(n, m)
    spacing = max(m - 1, 1)
    return map(1:m) do k
        below = 1 + ((k - 1) * (n - 1)) ÷ spacing
        twice_remainder = 2 * rem((k - 1) * (n - 1), spacing)
        below + ((twice_remainder > spacing) | ((twice_remainder == spacing) & isodd(below)))
    end
end

"""
    fit_pooled(store::PooledMassStore, ha::HistoryMassAdaptation, previous, gradients,
               previous_stiff)

The [`LowRankInverseMass`](@ref) and stiff summary fit from the evenly spaced records of `store`
(see [`PooledAdaptation`](@ref)) at `gradients` gradients per chain, or `nothing` while it holds
fewer than `ha.min_draws` draws.
"""
function fit_pooled(store::PooledMassStore, ha::HistoryMassAdaptation, previous, gradients,
        previous_stiff)
    held = length(store.records)
    held == 0 && return nothing
    K = size(first(store.positions), 2)
    held * K >= ha.min_draws || return nothing
    selected = fit_selection(held, min(fit_records(ha, K), held))
    draws = reduce(hcat, store.positions[selected])
    grads = reduce(hcat, store.grads[selected])
    n = size(draws, 2)
    columns = [1:n; fill(1, estimate_columns(ha) - n)]
    return fit_low_rank(ha, draws, grads, columns, n, previous, gradients, previous_stiff)
end

"""
    PooledState

The host state of a [`PooledAdaptation`](@ref): the sampler, the step-size adapter, the inverse
mass and its stiff summary, the store of records, the trajectory length during adaptation (for
MCLMC), the gradients per chain so far, the record length (see [`PooledAdaptation`](@ref)) and
the time the dynamics have advanced since the last record, the index of the next refit, and the history of the blocks: the step size each
ran with, its statistic for the step-size rule (see [`update_block`](@ref)), its
[`energy_statistics`](@ref) (`NaN` for WALNUTS), the gradients per chain after it, and whether
a record was stored and a refit followed after it.
"""
mutable struct PooledState{G, A, L, S, M, T}
    alg::G
    step_size::A
    inverse_mass::L
    stiff::S
    store::M
    trajectory_length::T
    gradients::Int
    record_length::T
    since_record::T
    next_refit::Int
    history::NamedTuple{
        (
            :step_size, :error, :energy_var, :divergent, :mean_energy_error, :gradients,
            :record, :refit,
        ),
        Tuple{
            Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{Int}, Vector{Bool},
            Vector{Bool},
        },
    }
end

"""
    Walnuts.init(adapt::PooledAdaptation, alg, Θ; step_size=nothing, inverse_mass=nothing)

The [`PooledState`](@ref) for chains at the columns of `Θ` (on the host), starting from
`step_size` (by default `√d / 5` for MAMS, `√d / 4` for MCLMC and 1 for WALNUTS) and
`inverse_mass` (ones by default, or a vector holding the diagonal, or a
[`LowRankInverseMass`](@ref) of the rank of the fits).
"""
function init(
        adapt::PooledAdaptation, alg::Sampler, Θ::AbstractMatrix; step_size = nothing,
        inverse_mass = nothing
    )
    d, K = size(Θ)
    K <= adapt.mass.max_fit_draws || throw(
        ArgumentError(
            "the fits hold at most mass.max_fit_draws = $(adapt.mass.max_fit_draws) draws, " *
                "fewer than one per chain for $K chains"
        )
    )
    rule = step_size_rule(adapt, alg)
    rule isa EnergyNewton && !(alg isa MCLMC) &&
        throw(ArgumentError("EnergyNewton adapts the step size of MCLMC only, got $alg"))
    check_refit_spacing(adapt, alg)
    h = float(something(step_size, default_step_size(alg, d)))
    θ = Θ[:, begin]
    low_rank = initial_low_rank(adapt.mass, something(inverse_mass, ones(eltype(θ), d)), θ)
    T = typeof(h)
    return PooledState(
        alg, block_adapter(rule, h), low_rank,
        initial_stiff_summary(adapt.mass.stiff, low_rank), PooledMassStore(Θ),
        sqrt(T(d)), 0, T(something(adapt.record_length, sqrt(T(d)))), zero(T),
        firstindex(adapt.refits),
        (;
            step_size = T[], error = T[], energy_var = T[], divergent = T[],
            mean_energy_error = T[], gradients = Int[], record = Bool[], refit = Bool[],
        )
    )
end

default_step_size(::MAMS, d) = sqrt(d) / 5
default_step_size(::MCLMC, d) = sqrt(d) / 4
default_step_size(::WALNUTS, d) = 1.0

"""
    current_parameters(adapt::PooledAdaptation, pstate::PooledState)

The parameters the next block runs with: the current step size, the inverse mass and, for MAMS
and MCLMC, the trajectory length.
"""
current_parameters(adapt::PooledAdaptation, pstate::PooledState) =
    sampler_parameters(adapt, pstate, step_size(pstate.step_size))

"""
    Walnuts.parameters(adapt::PooledAdaptation, pstate::PooledState)

The parameters reached: the adapted step size (see [`adapted_step_size`](@ref)), the inverse
mass and, for MAMS and MCLMC, the trajectory length during adaptation.
"""
parameters(adapt::PooledAdaptation, pstate::PooledState) =
    sampler_parameters(adapt, pstate, adapted_step_size(pstate.step_size))

sampler_parameters(adapt, pstate::PooledState{<:WALNUTS}, h) =
    WalnutsParameters(h, pstate.inverse_mass)
sampler_parameters(adapt, pstate::PooledState{<:MAMS}, h) =
    IsokineticParameters(h, adapt.trajectory_steps * h, pstate.inverse_mass)
sampler_parameters(adapt, pstate::PooledState{<:MCLMC}, h) =
    IsokineticParameters(h, pstate.trajectory_length, pstate.inverse_mass)

refit_gradients(adapt::PooledAdaptation, i) = adapt.refits[i] * adapt.num_warmup

"""
    observe_block!(pstate::PooledState, adapt::PooledAdaptation, chains::Chains, trace)

Updates `pstate` with a block's `trace` and the `chains` it ended at (see
[`PooledAdaptation`](@ref)). Returns whether the inverse mass was refit, in which case the
chains must restart at their positions with fresh velocities.
"""
function observe_block!(pstate::PooledState, adapt::PooledAdaptation, chains::Chains, trace)
    Θ = Array(chains.state.θ)
    d, K = size(Θ)
    alg = pstate.alg
    h = step_size(pstate.step_size)
    pstate.step_size, error = update_block(pstate.step_size, adapt, alg, trace, d)
    energy = block_energy(alg, trace, d)
    pstate.gradients += round(Int, sum(Array(trace.num_grads)) / K)
    pstate.since_record += block_time(adapt, alg, h, size(trace.positions, 2))
    record = !isempty(adapt.refits) &&
        pstate.gradients <= refit_gradients(adapt, lastindex(adapt.refits)) &&
        pstate.since_record >= pstate.record_length
    if record
        observe!(pstate.store, adapt.mass, Θ, Array(chains.state.grad))
        pstate.since_record = zero(pstate.since_record)
    end
    refit = false
    if pstate.next_refit <= lastindex(adapt.refits) &&
            pstate.gradients >= refit_gradients(adapt, pstate.next_refit)
        pstate.next_refit += 1
        fit = fit_pooled(
            pstate.store, adapt.mass, pstate.inverse_mass, pstate.gradients, pstate.stiff
        )
        if isnothing(fit)
            held_draws = length(pstate.store.records) * K
            @warn "skipped the refit at $(adapt.refits[pstate.next_refit - 1]) of the " *
                "warmup ($(pstate.gradients) gradients per chain): its records hold " *
                "$held_draws draws, fewer than mass.min_draws = $(adapt.mass.min_draws)"
        else
            pstate.inverse_mass, pstate.stiff = fit
            pstate.step_size = block_adapter(
                step_size_rule(adapt, alg), step_size(pstate.step_size)
            )
            refit = true
        end
    end
    push!(pstate.history.step_size, h)
    push!(pstate.history.error, error)
    push!(pstate.history.energy_var, energy.energy_var)
    push!(pstate.history.divergent, energy.divergent)
    push!(pstate.history.mean_energy_error, energy.mean_energy_error)
    push!(pstate.history.gradients, pstate.gradients)
    push!(pstate.history.record, record)
    push!(pstate.history.refit, refit)
    return refit
end

# The time the dynamics advance in a block of `n` steps or transitions at step size `h`; a
# WALNUTS block always completes a record's spacing.
block_time(adapt, ::MCLMC, h, n) = n * h
block_time(adapt, ::MAMS, h, n) = n * adapt.trajectory_steps * h
block_time(adapt, ::WALNUTS, h, n) = oftype(h, Inf)

"""
    host_rows(positions, rows)

The rows `rows` of the `d × n × K` array `positions`, on the host.
"""
host_rows(positions, rows) = Array(positions[rows, :, :])

"""
    window_trajectory_length(adapt::PooledAdaptation, positions, h)

The MCLMC trajectory length from the window's `positions` (coordinates × steps × chains) at
step size `h` (see [`PooledAdaptation`](@ref)).
"""
function window_trajectory_length(adapt::PooledAdaptation, positions, h)
    τ = map(axes(positions, 3)) do k
        times = filter(isfinite, autocorrelation_times(view(positions, :, :, k)))
        isempty(times) && throw(
            ArgumentError("no recorded coordinate of chain $k varies over the window")
        )
        median_of(times)
    end
    return adapt.trajectory_factor * h * median_of(τ)
end

"""
    Walnuts.warmup(rngs, adapt::PooledAdaptation, alg, ℓ, Θ; step_size=nothing,
                   inverse_mass=nothing, run=Walnuts.run,
                   start=(rngs, Θ) -> Walnuts.init_chains(alg, ℓ, Θ; rngs), device=identity,
                   between_blocks=nothing, check=true)

All phases of `adapt` for chains started at the columns of `Θ` (on the host), chain `k`
drawing from `rngs[k]`. Each block is `run(rngs, alg, ℓ, params, chains, n)` with `n` the block
length, chains (re)start as `start(rngs, device(Θ))`, and the parameters are passed as
`device(params)`; for a compiled run, `run` and `start` are compiled functions and `device`
moves arrays to the device. After each block, `between_blocks(chains, (; phase, block,
gradients))`, if given, returns the chains to continue with; `phase` is `:adaptation` or
`:window`.

With `check`, the MCLMC warmup ends with [`check_energy`](@ref) at the adaptation's target
on the blocks of the window, which run at the adapted step size, or without a window on the
adaptation blocks after the last refit, and throws if they fail it.

Returns `(chains, params, history)`: the chains reached, the parameters to sample with, and the
block history of the [`PooledState`](@ref) with the window's trajectory length.
"""
function warmup(
        rngs, adapt::PooledAdaptation, alg::Sampler, ℓ, Θ::AbstractMatrix;
        step_size = nothing, inverse_mass = nothing, run = Walnuts.run,
        start = (rngs, Θ) -> init_chains(alg, ℓ, Θ; rngs), device = identity,
        between_blocks = nothing, check = true
    )
    pstate = init(adapt, alg, Θ; step_size, inverse_mass)
    d = size(Θ, 1)
    n = block_length(adapt, alg)
    hook(chains, phase, block, gradients) = isnothing(between_blocks) ? chains :
        between_blocks(chains, (; phase, block, gradients))
    chains = start(rngs, device(Θ))
    block = 0
    # The energy errors of the blocks since the last refit.
    energies = []
    while pstate.gradients < adapt.num_warmup
        block += 1
        chains, trace = run(rngs, alg, ℓ, device(current_parameters(adapt, pstate)), chains, n)
        if observe_block!(pstate, adapt, chains, trace)
            chains = start(rngs, device(Array(chains.state.θ)))
            empty!(energies)
        else
            alg isa MCLMC && push!(energies, host_energy(trace))
        end
        chains = hook(chains, :adaptation, block, pstate.gradients)
    end
    params = parameters(adapt, pstate)
    if !(alg isa MCLMC && adapt.window > 0)
        alg isa MCLMC && check && check_energy(energies, d; target = block_target(adapt, alg))
        return chains, params, pstate.history
    end
    rows = unique(round.(Int, range(1, d; length = min(adapt.window_coordinates, d))))
    window_params = IsokineticParameters(
        params.step_size, sqrt(oftype(params.step_size, d)), params.inverse_mass
    )
    recorded = Array{eltype(Θ), 3}[]
    empty!(energies)
    gradients = 0
    while gradients < adapt.window
        block += 1
        chains, trace = run(rngs, alg, ℓ, device(window_params), chains, n)
        push!(recorded, host_rows(trace.positions, rows))
        push!(energies, host_energy(trace))
        gradients += round(Int, sum(Array(trace.num_grads)) / size(Θ, 2))
        chains = hook(chains, :window, block, gradients)
    end
    check && check_energy(energies, d; target = block_target(adapt, alg))
    L = window_trajectory_length(adapt, cat(recorded...; dims = 2), params.step_size)
    params = IsokineticParameters(params.step_size, L, params.inverse_mass)
    return chains, params, merge(pstate.history, (; trajectory_length = L))
end

host_energy(trace) = (; energy_error = Array(trace.energy_error), diverged = Array(trace.diverged))
