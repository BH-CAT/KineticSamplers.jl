"""
    KineticSampler(alg; adaptation, n, recorder = RecordPositions())

The configuration of `K` chains of the sampler `alg` that [`KineticSamplers.step`](@ref)
advances one block of `n` integrator steps at a time. `adaptation` holds the sampler's
parameters: fixed [`WalnutsParameters`](@ref) for [`WALNUTS`](@ref) or
[`IsokineticParameters`](@ref) for [`MAMS`](@ref) and [`MCLMC`](@ref). With fixed parameters
there is no warmup: [`KineticSamplers.warmup_done`](@ref) is always true and
[`KineticSamplers.step_warmup`](@ref) is [`KineticSamplers.step`](@ref). `recorder` decides
what a block's transition holds: [`RecordPositions`](@ref)`()` the positions of its steps,
`d × n × K`, and [`NoPositions`](@ref)`()` none (`nothing`).

The sampler holds no chain values: positions, parameters in use, counters and buffers live in
the [`KineticState`](@ref) that the steps return. The functions of the stepping interface,
[`KineticSamplers.step`](@ref), [`KineticSamplers.step_warmup`](@ref),
[`KineticSamplers.warmup_done`](@ref), [`KineticSamplers.getparams`](@ref),
[`KineticSamplers.getstats`](@ref) and [`KineticSamplers.setparams!!`](@ref), have the names
and meanings of those of ComradeSamplers.
"""
struct KineticSampler{A <: AbstractKineticSampler, P, R <: Union{RecordPositions, NoPositions}}
    alg::A
    adaptation::P
    n::Int
    recorder::R
    function KineticSampler{A, P, R}(alg, adaptation, n, recorder) where {A, P, R}
        n >= 1 || throw(ArgumentError("the block length n must be at least 1, got $n"))
        check_adaptation(alg, adaptation)
        return new{A, P, R}(alg, adaptation, n, recorder)
    end
end

KineticSampler(alg; adaptation, n, recorder = RecordPositions()) =
    KineticSampler{typeof(alg), typeof(adaptation), typeof(recorder)}(
    alg, adaptation, n, recorder
)

check_adaptation(::WALNUTS, ::WalnutsParameters) = nothing
check_adaptation(::AbstractIsokinetic, ::IsokineticParameters) = nothing
check_adaptation(alg, adaptation) = throw(
    ArgumentError(
        "$(nameof(typeof(alg))) cannot take an adaptation of type " *
            "$(nameof(typeof(adaptation))): give WalnutsParameters for WALNUTS and " *
            "IsokineticParameters for MAMS and MCLMC"
    )
)

const FixedSampler = KineticSampler{<:Any, <:Union{WalnutsParameters, IsokineticParameters}}

"""
    KineticState

The state of the chains of a [`KineticSampler`](@ref): its sampler `alg`, the chains, the
trace of the last block (uninitialized before the first), the parameters the next block runs
with, the phase (`:sampling` with fixed parameters), and the blocks and integrator steps per
chain taken in it. Its type stays the same from step to step. Read it with
[`KineticSamplers.getparams`](@ref), [`KineticSamplers.getstats`](@ref) and
[`KineticSamplers.parameters`](@ref); a step or [`KineticSamplers.setparameters!!`](@ref) may
reuse its memory, after which only the state returned may be used.
"""
struct KineticState{A <: AbstractKineticSampler, C <: Chains, T, P}
    alg::A
    chains::C
    trace::T
    params::P
    phase::Symbol
    block::Int
    steps::Int
end

"""
    KineticSamplers.step(rngs, target, sampler::KineticSampler; initial_params)
    KineticSamplers.step(rngs, target, sampler::KineticSampler, state)

Returns `(transition, state′)`. The first form starts the chains at the columns of
`initial_params` (`d × K`), one chain per generator in `rngs`, and its transition is
`nothing`. The second runs one block of `sampler.n` integrator steps of every chain from
`state` with the parameters of `state` (see [`KineticSamplers.parameters`](@ref)); its
transition holds what `sampler.recorder` records.

`target` is a [`KineticSamplers.Target`](@ref) or a log density, run as `Target(ℓ)`. With
Reactant, a block writes the chains and the trace into the memory of `state`, which must not
be used afterward, and the transition and [`KineticSamplers.getparams`](@ref) share that memory
until the next step: copy them to keep them. Host generators in `rngs` seed the device
generators afresh at every step; device generators from
[`KineticSamplers.backend_rngs`](@ref) advance in place.
"""
function step(rngs, ℓ, sampler::KineticSampler; initial_params)
    target = as_target(ℓ)
    chains = init_chains(rngs, target, sampler.alg, initial_params)
    params = to_backend(target.backend, sampler.adaptation)
    trace = block_trace(target.backend, sampler.recorder, sampler.alg, chains, sampler.n, params)
    return nothing, KineticState(sampler.alg, chains, trace, params, :sampling, 0, 0)
end

function step(rngs, ℓ, sampler::KineticSampler, state::KineticState)
    target = as_target(ℓ)
    (; alg, n, recorder) = sampler
    state.alg == alg || throw(
        ArgumentError("a state of $(nameof(typeof(state.alg))) cannot take a step of $(nameof(typeof(alg)))")
    )
    chains, trace = run_block(rngs, target, alg, state.params, state.chains, state.trace, n, recorder)
    next = KineticState(alg, chains, trace, state.params, state.phase, state.block + 1, state.steps + n)
    return transition(recorder, trace), next
end

transition(::RecordPositions, trace) = trace.positions
transition(::NoPositions, trace) = nothing

"""
    KineticSamplers.step_warmup(rngs, target, sampler::KineticSampler, state)

One block of `sampler`'s warmup from `state`, as `(transition, state′)` like
[`KineticSamplers.step`](@ref). With fixed parameters there is nothing to adapt and it is
[`KineticSamplers.step`](@ref).
"""
step_warmup(rngs, ℓ, sampler::FixedSampler, state::KineticState) = step(rngs, ℓ, sampler, state)

"""
    KineticSamplers.warmup_done(sampler::KineticSampler, state)

Whether the warmup of `sampler` from `state` has ended, so that the caller stops calling
[`KineticSamplers.step_warmup`](@ref). Always true with fixed parameters.
"""
warmup_done(::FixedSampler, ::KineticState) = true

"""
    KineticSamplers.getparams(state::KineticState)

The chains' positions, `d × K`. They may share memory with `state` until the next step.
"""
getparams(state::KineticState) = state.chains.state.θ

"""
    KineticSamplers.setparams!!(target, state::KineticState, Θ)

`state` with its chains at the columns of `Θ` (`d × K`), written into the memory of the chains
of `state` together with the log density and gradient of `target` at them. Isokinetic chains
keep their velocities, which are independent of the position in the dynamics' stationary
distribution, so this suits a move that leaves the target invariant in the position alone.
Only the state returned may be used afterward; arrays from
[`KineticSamplers.getparams`](@ref) and [`KineticSamplers.getstats`](@ref) of `state` hold the
new values.
"""
function setparams!!(ℓ, state::KineticState, Θ)
    target = as_target(ℓ)
    d, K = size(getparams(state))
    size(Θ, 2) == K || throw(DimensionMismatch("$(size(Θ, 2)) positions for $K chains"))
    size(Θ, 1) == d || throw(
        DimensionMismatch("positions of length $(size(Θ, 1)) for chains of dimension $d")
    )
    # Under Reactant the chains' memory is donated, so it cannot also be read as `Θ`.
    Θ === getparams(state) && return state
    reposition_chains!(target, state.chains, Θ)
    return state
end

"""
    KineticSamplers.getstats(state::KineticState)

The named tuple `(; phase, block, steps, step_size, trajectory_length, statistic..., logp)`:
the phase of `state`, the blocks and integrator steps per chain taken in it, the step size and
trajectory length of its parameters (`nothing` for [`WALNUTS`](@ref), which has none), the
block's mean statistic, and the log density of each chain at its position. The statistic is
`acceptance` for an adjusted sampler (the mean `accept_prob` of [`MAMS`](@ref), the mean
`accept_stat` of [`WALNUTS`](@ref)) and `energy_variance` for [`MCLMC`](@ref) (the mean
squared energy error per coordinate), both `NaN` before the first block. `logp` may share
memory with `state` until the next step.
"""
function getstats(state::KineticState)
    (; alg, params) = state
    step_size = host_leaf(params.step_size)
    trajectory_length = host_trajectory_length(params)
    trace = state.block == 0 ? nothing : state.trace
    statistic = block_statistic(adjustment(alg), alg, trace, size(getparams(state), 1), step_size)
    return (;
        state.phase, state.block, state.steps, step_size, trajectory_length, statistic...,
        logp = state.chains.state.logp,
    )
end

host_trajectory_length(::WalnutsParameters) = nothing
host_trajectory_length(params::IsokineticParameters) = host_leaf(params.trajectory_length)

block_statistic(::Adjusted, ::WALNUTS, trace, d, h) =
    (; acceptance = block_mean(x -> x, trace, :accept_stat, h))
block_statistic(::Adjusted, alg, trace, d, h) =
    (; acceptance = block_mean(x -> x, trace, :accept_prob, h))
block_statistic(::Unadjusted, alg, trace, d, h) =
    (; energy_variance = block_mean(x -> abs2(x) / d, trace, :energy_error, h))

block_mean(f, ::Nothing, name, h) = oftype(h, NaN)
block_mean(f, trace, name, h) = mean_of(f.(Array(getfield(trace, name))))

"""
    KineticSamplers.parameters(state::KineticState)

The parameters the next block from `state` runs with, on the target's backend.
"""
parameters(state::KineticState) = state.params

"""
    KineticSamplers.setparameters!!(target, state::KineticState, params)

`state` with the parameters `params` for the next blocks, moved to the backend of `target`.
They must have the type of [`KineticSamplers.parameters`](@ref)`(state)` once moved, which
keeps the compiled programs of the earlier blocks in use under Reactant (where numbers are
device numbers): for example, override the step size with
`IsokineticParameters(h, L, inverse_mass)` and the same number types. Only the state returned
may be used afterward.
"""
function setparameters!!(ℓ, state::KineticState, params)
    target = as_target(ℓ)
    moved = to_backend(target.backend, params)
    typeof(moved) == typeof(state.params) || throw(
        ArgumentError(
            "the parameters must keep the type $(typeof(state.params)) of the state's, got " *
                "$(typeof(moved))"
        )
    )
    return KineticState(state.alg, state.chains, state.trace, moved, state.phase, state.block, state.steps)
end
