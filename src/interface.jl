"""
    KineticSampler(alg; adaptation, n = nothing, recorder = RecordPositions(), check = true)

The configuration of `K` chains of the sampler `alg` that [`KineticSamplers.step`](@ref)
advances one block of `n` integrator steps at a time. `adaptation` is either the sampler's
fixed parameters, [`WalnutsParameters`](@ref) for [`WALNUTS`](@ref) or
[`IsokineticParameters`](@ref) for [`MAMS`](@ref) and [`MCLMC`](@ref), or a
[`PooledAdaptation`](@ref) that [`KineticSamplers.step_warmup`](@ref) runs one block at a time.
With fixed parameters there is no warmup: [`KineticSamplers.warmup_done`](@ref) is always true,
[`KineticSamplers.step_warmup`](@ref) is [`KineticSamplers.step`](@ref), and `n` must be given.
With a `PooledAdaptation`, `n` is its block length (see `block_length`), and with `check` the
MCLMC warmup ends with [`check_energy`](@ref) as in [`KineticSamplers.warmup`](@ref). `recorder`
decides what a sampling block's transition holds: [`RecordPositions`](@ref)`()` the positions
of its steps, `d × n × K`, and [`NoPositions`](@ref)`()` none (`nothing`); warmup blocks record
none.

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
    check::Bool
    function KineticSampler{A, P, R}(alg, adaptation, n, recorder, check) where {A, P, R}
        check_adaptation(alg, adaptation)
        n = sampler_block_length(alg, adaptation, n)
        n >= 1 || throw(ArgumentError("the block length n must be at least 1, got $n"))
        return new{A, P, R}(alg, adaptation, n, recorder, check)
    end
end

KineticSampler(alg; adaptation, n = nothing, recorder = RecordPositions(), check = true) =
    KineticSampler{typeof(alg), typeof(adaptation), typeof(recorder)}(
    alg, adaptation, n, recorder, check
)

check_adaptation(::WALNUTS, ::WalnutsParameters) = nothing
check_adaptation(::AbstractIsokinetic, ::IsokineticParameters) = nothing
check_adaptation(alg, ::PooledAdaptation) = nothing
check_adaptation(alg, adaptation) = throw(
    ArgumentError(
        "$(nameof(typeof(alg))) cannot take an adaptation of type " *
            "$(nameof(typeof(adaptation))): give WalnutsParameters for WALNUTS, " *
            "IsokineticParameters for MAMS and MCLMC, or a PooledAdaptation"
    )
)

sampler_block_length(alg, adaptation, n) = isnothing(n) ?
    throw(ArgumentError("give the block length n of a sampler with fixed parameters")) : n
function sampler_block_length(alg, adapt::PooledAdaptation, n)
    m = block_length(adapt, alg)
    something(n, m) == m || throw(
        ArgumentError(
            "the block length n = $n differs from the PooledAdaptation's, $m: set it with " *
                "the adaptation's `block`"
        )
    )
    return m
end

const FixedSampler = KineticSampler{<:Any, <:Union{WalnutsParameters, IsokineticParameters}}
const PooledSampler = KineticSampler{<:Any, <:PooledAdaptation}

"""
    KineticState

The state of the chains of a [`KineticSampler`](@ref): its sampler `alg`, the chains, the
trace of the last sampling block (uninitialized before the first), the parameters the next
block runs with, the phase (`:adaptation` in the warmup of a [`PooledAdaptation`](@ref), then
`:sampling` from the first sampling step on, and always `:sampling` with fixed parameters), the
blocks and integrator steps per chain taken in it, and the warmup's adaptation state and
buffers (`nothing` with fixed parameters). Its type stays the same from step to step. Read it
with [`KineticSamplers.getparams`](@ref), [`KineticSamplers.getstats`](@ref) and
[`KineticSamplers.parameters`](@ref); a step or [`KineticSamplers.setparameters!!`](@ref) may
reuse its memory, after which only the state returned may be used.
"""
struct KineticState{A <: AbstractKineticSampler, C <: Chains, T, P, W}
    alg::A
    chains::C
    trace::T
    params::P
    phase::Symbol
    block::Int
    steps::Int
    warmup::W
end

"""
    PooledWarmup

The warmup of a [`PooledAdaptation`](@ref) in a [`KineticState`](@ref): the `PooledState`, the
inverse mass on the target's backend, the trace of the last warmup block, host buffers for the
chains' positions at the start and end of a block and for the gradients of a record, the
energy errors that [`check_energy`](@ref) checks at the end, and whether the warmup is done.
"""
mutable struct PooledWarmup{S <: PooledState, M, T, H, G}
    const pstate::S
    mass::M
    trace::T
    const from::H
    const ends::H
    const grads::G
    const energies::Vector{Any}
    done::Bool
end

"""
    KineticSamplers.step(rngs, target, sampler::KineticSampler; initial_params)
    KineticSamplers.step(rngs, target, sampler::KineticSampler, state)

Returns `(transition, state′)`. The first form starts the chains at the columns of
`initial_params` (`d × K`), one chain per generator in `rngs`, and its transition is
`nothing`; with a [`PooledAdaptation`](@ref) it also starts the adaptation (see
[`KineticSamplers.init`](@ref)). The second runs one sampling block of `sampler.n` integrator
steps of every chain from `state` with the parameters of `state` (see
[`KineticSamplers.parameters`](@ref)); its transition holds what `sampler.recorder` records. A
sampling step from a state whose warmup is not done samples with the parameters adapted so far
and ends the warmup: [`KineticSamplers.step_warmup`](@ref) throws afterward.

`target` is a [`KineticSamplers.Target`](@ref) or a log density, run as `Target(ℓ)`. With
Reactant, a block writes the chains and the trace into the memory of `state`, which must not
be used afterward, and the transition and [`KineticSamplers.getparams`](@ref) share that memory
until the next step: copy them to keep them. Host generators in `rngs` seed the device
generators afresh at every step; device generators from
[`KineticSamplers.backend_rngs`](@ref) advance in place.
"""
function step(rngs, ℓ, sampler::FixedSampler; initial_params)
    target = as_target(ℓ)
    chains = init_chains(rngs, target, sampler.alg, initial_params)
    params = to_backend(target.backend, sampler.adaptation)
    trace = block_trace(target.backend, sampler.recorder, sampler.alg, chains, sampler.n, params)
    return nothing, KineticState(sampler.alg, chains, trace, params, :sampling, 0, 0, nothing)
end

function step(rngs, ℓ, sampler::PooledSampler; initial_params)
    target = as_target(ℓ)
    (; alg, adaptation, n) = sampler
    check_no_windows(adaptation, alg)
    pstate = init(adaptation, alg, initial_params)
    chains = init_chains(rngs, target, alg, initial_params)
    mass = to_backend(target.backend, pstate.inverse_mass)
    params = to_backend(target.backend, current_parameters(adaptation, pstate, mass))
    backend = target.backend
    warmup = PooledWarmup(
        pstate, mass, block_trace(backend, NoPositions(), alg, chains, n, params),
        host_matrix(chains.state.θ), host_matrix(chains.state.θ), host_matrix(chains.state.grad),
        Any[], false
    )
    trace = block_trace(backend, sampler.recorder, alg, chains, n, params)
    return nothing, KineticState(alg, chains, trace, params, :adaptation, 0, 0, warmup)
end

function check_no_windows(adapt::PooledAdaptation, alg)
    has_window(adapt, alg) || refit_window_length(adapt, alg) > 0 || return nothing
    throw(
        ArgumentError(
            "a KineticSampler does not run the windows of a PooledAdaptation yet: set " *
                "`window = 0` and no `refit_window`"
        )
    )
end

function step(rngs, ℓ, sampler::KineticSampler, state::KineticState)
    target = as_target(ℓ)
    (; alg, n, recorder) = sampler
    check_state_alg(alg, state)
    chains, trace = run_block(rngs, target, alg, state.params, state.chains, state.trace, n, recorder)
    block, steps = state.phase === :sampling ? (state.block, state.steps) : (0, 0)
    next = KineticState(alg, chains, trace, state.params, :sampling, block + 1, steps + n, state.warmup)
    return transition(recorder, trace), next
end

check_state_alg(alg, state) = state.alg == alg || throw(
    ArgumentError("a state of $(nameof(typeof(state.alg))) cannot take a step of $(nameof(typeof(alg)))")
)

transition(::RecordPositions, trace) = trace.positions
transition(::NoPositions, trace) = nothing

"""
    KineticSamplers.step_warmup(rngs, target, sampler::KineticSampler, state)

One block of `sampler`'s warmup from `state`, as `(transition, state′)` like
[`KineticSamplers.step`](@ref). With fixed parameters there is nothing to adapt and it is
[`KineticSamplers.step`](@ref). With a [`PooledAdaptation`](@ref) it runs a block of the
adaptation, records no positions (the transition is `nothing`) and updates the adaptation as
[`KineticSamplers.warmup`](@ref) does after each block, restarting chains in the memory of the
chains of `state`. The call that ends the warmup also caps the step size, checks the energy
(see [`KineticSampler`](@ref)) and sets the parameters of `state′` to those reached. It throws
once the warmup is done or a sampling step has been taken.
"""
step_warmup(rngs, ℓ, sampler::FixedSampler, state::KineticState) = step(rngs, ℓ, sampler, state)

function step_warmup(rngs, ℓ, sampler::PooledSampler, state::KineticState)
    target = as_target(ℓ)
    (; alg, adaptation, n) = sampler
    check_state_alg(alg, state)
    state.phase === :sampling && throw(
        ArgumentError("the warmup has ended: the state has taken a sampling step")
    )
    warmup = state.warmup
    warmup.done && throw(
        ArgumentError("the warmup is done (see warmup_done): take sampling steps")
    )
    pstate = warmup.pstate
    backend = target.backend
    rngs = backend_rngs(backend, rngs)
    copyto!(warmup.from, state.chains.state.θ)
    chains, warmup.trace = run_block(
        rngs, target, alg, state.params, state.chains, warmup.trace, n, NoPositions()
    )
    restart = observe_block!(
        pstate, adaptation, warmup.from, chains, warmup.trace;
        stiff = stiff_with_products(adaptation.mass.stiff, target), target,
        positions = copyto!(warmup.ends, chains.state.θ), warmup.grads
    )
    isnothing(restart) || restart_chains!(rngs, target, alg, chains, restart)
    if last(pstate.history.refit)
        warmup.mass = to_backend(backend, pstate.inverse_mass)
        empty!(warmup.energies)
    else
        metropolis_adjusted(alg) || push!(warmup.energies, host_energy(warmup.trace))
    end
    if pstate.steps >= adaptation.num_warmup
        end_adaptation!(warmup, sampler, target, size(chains.state.θ, 1))
        params = sampler_parameters(adaptation, pstate, capped_step_size(pstate), warmup.mass)
    else
        params = current_parameters(adaptation, pstate, warmup.mass)
    end
    next = KineticState(
        alg, chains, state.trace, to_backend(backend, params), :adaptation, state.block + 1,
        pstate.steps, warmup
    )
    return nothing, next
end

# The end of a warmup without windows, as in `warmup`.
function end_adaptation!(warmup::PooledWarmup, sampler, target, d)
    (; alg, adaptation) = sampler
    pstate = warmup.pstate
    if curvature_capped(adaptation, alg) && isnothing(pstate.last_fit)
        if !isempty(pstate.store.records)
            cap_step_size!(pstate, adaptation, target)
        elseif isnothing(pstate.curvature)
            @warn "the step size has no curvature cap: the adaptation stored no records"
        end
    end
    release_records!(pstate.store)
    warn_restarts(pstate.history)
    !metropolis_adjusted(alg) && sampler.check &&
        check_energy(warmup.energies, d; desired_energy_var = block_target(adaptation, alg))
    warmup.done = true
    return warmup
end

"""
    KineticSamplers.warmup_done(sampler::KineticSampler, state)

Whether the warmup of `sampler` from `state` has ended, so that the caller stops calling
[`KineticSamplers.step_warmup`](@ref). Always true with fixed parameters.
"""
warmup_done(::FixedSampler, ::KineticState) = true
warmup_done(::PooledSampler, state::KineticState) = state.phase === :sampling || state.warmup.done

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
    trace = state.block == 0 ? nothing : last_trace(state)
    statistic = block_statistic(adjustment(alg), alg, trace, size(getparams(state), 1), step_size)
    return (;
        state.phase, state.block, state.steps, step_size, trajectory_length, statistic...,
        logp = state.chains.state.logp,
    )
end

last_trace(state::KineticState) = state.phase === :sampling ? state.trace : state.warmup.trace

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
`IsokineticParameters(h, L, inverse_mass)` and the same number types. In the warmup of a
[`PooledAdaptation`](@ref) they hold for the next block only, after which the adaptation sets
the parameters again. Only the state returned may be used afterward.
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
    return KineticState(
        state.alg, state.chains, state.trace, moved, state.phase, state.block, state.steps,
        state.warmup
    )
end
