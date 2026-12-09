"""
    KineticSampler(alg; adaptation, n = nothing, recorder = RecordPositions(), check = true, warmup_alg = alg)

The configuration of `K` chains of the algorithm `alg` that [`KineticSamplers.initialize`](@ref)
starts and [`KineticSamplers.step`](@ref) advances one block of `n` integrator steps at a time. `adaptation` is either the algorithm's
fixed parameters, [`WalnutsParameters`](@ref) for [`WALNUTS`](@ref) or
[`IsokineticParameters`](@ref) for [`MAMS`](@ref) and [`MCLMC`](@ref), or a
[`PooledAdaptation`](@ref) that [`KineticSamplers.step_warmup`](@ref) runs one block at a time
with the algorithm `warmup_alg`, of the type of `alg` (for example [`MCLMC`](@ref) without step
halvings). With fixed parameters there is no warmup: [`KineticSamplers.warmup_done`](@ref) is always true,
[`KineticSamplers.step_warmup`](@ref) is [`KineticSamplers.step`](@ref), `n` must be given
and `warmup_alg` must be `alg`. With a `PooledAdaptation`, `n` is its block length for
`warmup_alg` (see `block_length`), and with `check` the MCLMC warmup ends with
[`check_energy`](@ref) on the blocks of its last phase. `recorder`
decides what a sampling block's transition holds: [`RecordPositions`](@ref)`()` the positions
of its steps, `d × n × K`, and [`NoPositions`](@ref)`()` none (`nothing`); warmup blocks record
none.

The sampler holds no chain values: positions, parameters in use, counters and buffers live in
the [`KineticState`](@ref) that `initialize` and the steps return. The functions of the
stepping interface, [`KineticSamplers.initialize`](@ref), [`KineticSamplers.step`](@ref), [`KineticSamplers.step_warmup`](@ref),
[`KineticSamplers.warmup_done`](@ref), [`KineticSamplers.getparams`](@ref),
[`KineticSamplers.getstats`](@ref) and [`KineticSamplers.setparams!!`](@ref), run on the host;
[`KineticSamplers.step!`](@ref) runs a sampling block inside a function the caller compiles.
"""
struct KineticSampler{A <: AbstractKineticAlgorithm, P, R <: Union{RecordPositions, NoPositions}}
    alg::A
    adaptation::P
    n::Int
    recorder::R
    check::Bool
    warmup_alg::A
    function KineticSampler{A, P, R}(alg, adaptation, n, recorder, check, warmup_alg) where {A, P, R}
        n = sampler_block_length(adaptation, alg, warmup_alg, n)
        n >= 1 || throw(ArgumentError("the block length n must be at least 1, got $n"))
        return new{A, P, R}(alg, adaptation, n, recorder, check, warmup_alg)
    end
end

KineticSampler(alg; adaptation, n = nothing, recorder = RecordPositions(), check = true, warmup_alg = alg) =
    KineticSampler{typeof(alg), typeof(adaptation), typeof(recorder)}(
    alg, adaptation, n, recorder, check, warmup_alg
)

function sampler_block_length(adapt::PooledAdaptation, alg, warmup_alg, n)
    m = block_length(adapt, warmup_alg)
    something(n, m) == m || throw(ArgumentError("n = $n differs from the PooledAdaptation's block length $m"))
    return m
end

sampler_block_length(params::WalnutsParameters, alg::WALNUTS, warmup_alg, n) =
    fixed_block_length(alg, warmup_alg, n)
sampler_block_length(params::IsokineticParameters, alg::AbstractIsokinetic, warmup_alg, n) =
    fixed_block_length(alg, warmup_alg, n)

function fixed_block_length(alg, warmup_alg, n)
    warmup_alg == alg || throw(ArgumentError("with fixed parameters, warmup_alg must be alg"))
    return n
end

const FixedSampler = KineticSampler{<:Any, <:Union{WalnutsParameters, IsokineticParameters}}
const PooledSampler = KineticSampler{<:Any, <:PooledAdaptation}

"""
    KineticState

The state of the chains of a [`KineticSampler`](@ref): the algorithm of its last block (its
`warmup_alg` in the warmup, its `alg` from the first sampling step on), the chains, the
trace of the last sampling block (uninitialized before the first), the parameters the next
block runs with, the phase, the blocks and integrator steps per chain taken in it, and the
warmup's adaptation state and buffers (`nothing` with fixed parameters). With fixed parameters
the phase is always `:sampling`. In the warmup of a [`PooledAdaptation`](@ref) it is that of
the last block: `:adaptation` (with
the adaptation's steps per chain), `:window` (a window, with the window's steps per chain) or
`:final` (with the final phase's steps per chain), and the blocks count all warmup blocks; it
is `:sampling` from the first sampling step on, which counts blocks and steps afresh. Its type stays the same from step to step. Read it
with [`KineticSamplers.getparams`](@ref), [`KineticSamplers.getstats`](@ref) and
[`KineticSamplers.parameters`](@ref); a step or [`KineticSamplers.setparameters!!`](@ref) may
reuse its memory, after which only the state returned may be used.
"""
struct KineticState{A <: AbstractKineticAlgorithm, C <: Chains, T, P, W}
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

The warmup of a [`PooledAdaptation`](@ref) in a [`KineticState`](@ref): the adaptation, the
`PooledState`, the inverse mass on the target's backend, the trace of the last adaptation or final block and that
of the last window block, host buffers for the chains' positions at the start and end of a
block and for the gradients of a record, the energy errors that [`check_energy`](@ref) checks
at the end, the stage of the schedule (`:adaptation`, `:window` or
`:final`), the window rows (`nothing` until the first block of a window computes them from the
chains' positions), the window in progress, the windows completed, the steps per chain of the
final stage, and whether the warmup is done.
"""
mutable struct PooledWarmup{A <: PooledAdaptation, S <: PooledState, M, T, H, G}
    const adaptation::A
    const pstate::S
    mass::M
    trace::T
    window_trace::Any
    const from::H
    const ends::H
    const grads::G
    energies::Vector{Any}
    stage::Symbol
    rows::Any
    window::Union{WindowRun, Nothing}
    const windows::Vector{Any}
    final_steps::Int
    done::Bool
end

"""
    KineticSamplers.initialize(rngs, target, sampler::KineticSampler, Θ)

The [`KineticState`](@ref) of chains of `sampler` started at the columns of `Θ` (`d × K`), one
chain per generator in `rngs`; with a [`PooledAdaptation`](@ref) it also starts the adaptation
(see [`KineticSamplers.init`](@ref)). `target` is as for [`KineticSamplers.step`](@ref).

With a Reactant target it also compiles the programs the warmup and sampling steps run (the
blocks of each phase, the restart of stuck chains, and the curvature and Hessian-vector
products the warmup computes), so that no step waits on a first compile. The program of
[`KineticSamplers.setparams!!`](@ref) compiles on its first call.
"""
function initialize(rngs, ℓ, sampler::FixedSampler, Θ)
    target = as_target(ℓ)
    chains = init_chains(rngs, target, sampler.alg, Θ)
    params = to_backend(target.backend, sampler.adaptation)
    trace = block_trace(target.backend, sampler.recorder, sampler.alg, chains, sampler.n, params)
    state = KineticState(sampler.alg, chains, trace, params, :sampling, 0, 0, nothing)
    compile_programs(rngs, target, sampler, state)
    return state
end

function initialize(rngs, ℓ, sampler::PooledSampler, Θ)
    target = as_target(ℓ)
    (; adaptation, n) = sampler
    alg = sampler.warmup_alg
    pstate = init(adaptation, alg, Θ)
    chains = init_chains(rngs, target, alg, Θ)
    mass = to_backend(target.backend, pstate.inverse_mass)
    params = to_backend(target.backend, current_parameters(adaptation, pstate, mass))
    backend = target.backend
    warmup = PooledWarmup(
        adaptation, pstate, mass, block_trace(backend, NoPositions(), alg, chains, n, params), nothing,
        host_matrix(chains.state.θ), host_matrix(chains.state.θ), host_matrix(chains.state.grad),
        Any[], :adaptation, nothing, nothing, Any[], 0, false
    )
    trace = block_trace(backend, sampler.recorder, sampler.alg, chains, n, params)
    state = KineticState(alg, chains, trace, params, :adaptation, 0, 0, warmup)
    compile_programs(rngs, target, sampler, state)
    return state
end

# Compiles, without running them, the programs that the steps of `sampler` from `state` run
# with the backend of `target`, from arguments of the types and shapes the steps pass.
function compile_programs(rngs, target, sampler::FixedSampler, state)
    (; backend) = target
    isnothing(backend) && return nothing
    (; alg, n, recorder) = sampler
    compile_block(backend, rngs, target, alg, state.params, state.chains, state.trace, n, recorder)
    return nothing
end

function compile_programs(rngs, target, sampler::PooledSampler, state)
    (; backend) = target
    isnothing(backend) && return nothing
    (; adaptation, n) = sampler
    alg = sampler.warmup_alg
    (; chains, params, warmup) = state
    (; pstate) = warmup
    compile_block(backend, rngs, target, alg, params, chains, warmup.trace, n, NoPositions())
    compile_block(
        backend, rngs, target, sampler.alg, params, chains, state.trace, n, sampler.recorder
    )
    compile_restart(backend, rngs, target, alg, chains, warmup.ends)
    if has_window(adaptation, alg)
        rows = window_rows(adaptation, alg, target, pstate.inverse_mass, chains, n)
        window = window_parameters(alg, current_step_size(pstate), pstate.trajectory_length, warmup.mass)
        compile_block(
            backend, rngs, target, alg, to_backend(backend, window), chains, nothing, n,
            rows.recorder
        )
    end
    d, K = size(warmup.ends)
    S = position_eltype(pstate.store)
    curvature_capped(adaptation, alg) && compile_curvature(
        backend, target, warmup.mass, zeros(S, d, K), zeros(float(S), d, K),
        adaptation.curvature_iterations
    )
    stiff = adaptation.mass.stiff
    stiff isa StiffDirections{Nothing} &&
        compile_hessian_products(backend, target, zeros(S, d), zeros(S, d, stiff.block))
    return nothing
end

# The Reactant extension adds the methods: each compiles the program that the matching run
# (`run_block`, `restart_chains!`, `curvature_coefficients`, `negative_hessian_products`) runs
# for these arguments.
function compile_block end
function compile_restart end
function compile_curvature end
function compile_hessian_products end

"""
    KineticSamplers.step(rngs, target, sampler::KineticSampler, state)

Returns `(transition, state′)`: one sampling block of `sampler.n` integrator steps of every
chain from `state` (see [`KineticSamplers.initialize`](@ref)) with the parameters of `state`
(see [`KineticSamplers.parameters`](@ref)); the transition holds what `sampler.recorder`
records. A sampling step from a state whose warmup is not done samples with the parameters adapted so far
and ends the warmup: [`KineticSamplers.step_warmup`](@ref) throws afterward.

`target` is a [`KineticSamplers.Target`](@ref) or a log density, run as `Target(ℓ)`. With a
Reactant target the steps compile their programs themselves and keep them in the target, so
call them outside `Reactant.@compile`; inside it, use [`KineticSamplers.step!`](@ref). A block writes the chains and the trace into the memory of `state`, which must not
be used afterward, and the transition and [`KineticSamplers.getparams`](@ref) share that memory
until the next step: copy them to keep them. Host generators in `rngs` seed the device
generators afresh at every step; device generators from
[`KineticSamplers.backend_rngs`](@ref) advance in place.
"""
function step(rngs, ℓ, sampler::KineticSampler, state::KineticState)
    target = as_target(ℓ)
    (; alg, n, recorder) = sampler
    check_state_alg(sampler, state)
    chains, trace = run_block(rngs, target, alg, state.params, state.chains, state.trace, n, recorder)
    block, steps = state.phase === :sampling ? (state.block, state.steps) : (0, 0)
    next = KineticState(alg, chains, trace, state.params, :sampling, block + 1, steps + n, state.warmup)
    return transition(recorder, trace), next
end

"""
    KineticSamplers.step!(rngs, state::KineticState, ℓ, sampler::KineticSampler)

The sampling block of [`KineticSamplers.step`](@ref), written into the memory of `state`, for
use inside a function the caller compiles with `Reactant.@compile`, where it traces with the
rest of that function. Returns the transition, which shares memory with `state`. `ℓ` is the
log density (a [`KineticSamplers.Target`](@ref) is run as its log density, without its
backend). The phase, block and step counters of `state` stay as they were, and from a state
whose warmup is not done the block samples with the parameters adapted so far without ending
the warmup. Device generators in `rngs` advance in place.

The compiled function should not return `state`: Reactant then writes the results back into
the buffers of `state` instead of allocating new ones on each call. Called
outside `Reactant.@compile` with device arrays, or inside it with host generators, it throws.
On the host it runs as plain Julia.
"""
function step!(rngs, state::KineticState, ℓ, sampler::KineticSampler)
    (; alg, n, recorder) = sampler
    check_state_alg(sampler, state)
    check_traceable(rngs, getparams(state))
    chains, trace = run_recorded(rngs, as_target(ℓ).ℓ, alg, state.params, state.chains, n, recorder)
    foreach(copyto!, leaves(state.chains), leaves(chains))
    foreach(copyto!, leaves(state.trace), leaves(trace))
    return transition(recorder, state.trace)
end

# Throws where `step!` cannot run its block: the Reactant extension adds the methods.
check_traceable(rngs, θ) = nothing

check_state_alg(alg, state) =
    state.alg == alg || throw(ArgumentError("the state's algorithm $(state.alg) is not $alg"))
check_state_alg(sampler::KineticSampler, state) =
    check_state_alg(state.phase === :sampling ? sampler.alg : sampler.warmup_alg, state)

with_chains(state::KineticState, chains) = KineticState(
    state.alg, chains, state.trace, state.params, state.phase, state.block, state.steps, state.warmup
)

transition(::RecordPositions, trace) = trace.positions
transition(::NoPositions, trace) = nothing

"""
    KineticSamplers.step_warmup(rngs, target, sampler::KineticSampler, state)

One block of `sampler`'s warmup from `state`, as `(transition, state′)` like
[`KineticSamplers.step`](@ref). With fixed parameters there is nothing to adapt and it is
[`KineticSamplers.step`](@ref). With a [`PooledAdaptation`](@ref) it runs the next block of
its schedule (adaptation, window or final phase) with transition `nothing`, updates the
adaptation and restarts stuck chains in place. A window takes its rows
from the chains' positions at the start of its first block, after any
[`KineticSamplers.setparams!!`](@ref) since the block before. The call that ends the warmup
also checks the energy (see [`KineticSampler`](@ref)) and sets the parameters of `state′` to
those reached. It throws once the warmup is done or a sampling step has been taken.
"""
step_warmup(rngs, ℓ, sampler::FixedSampler, state::KineticState) = step(rngs, ℓ, sampler, state)

function step_warmup(rngs, ℓ, sampler::PooledSampler, state::KineticState)
    target = as_target(ℓ)
    (; adaptation, n) = sampler
    alg = sampler.warmup_alg
    warmup_done(sampler, state) && throw(ArgumentError("the warmup is done"))
    check_state_alg(alg, state)
    warmup = state.warmup
    backend = target.backend
    rngs = backend_rngs(backend, rngs)
    chains = state.chains
    d = size(chains.state.θ, 1)
    if !isnothing(warmup.window)
        isnothing(warmup.rows) && (
            warmup.rows = window_rows(adaptation, alg, target, warmup.pstate.inverse_mass, chains, n)
        )
        chains = window_block!(warmup, rngs, target, alg, state.params, chains, n)
        phase, steps = :window, warmup.window.steps
    elseif warmup.stage === :adaptation
        chains = adaptation_block!(warmup, rngs, target, sampler, state.params, chains)
        phase, steps = :adaptation, warmup.pstate.steps
    else
        chains = final_block!(warmup, rngs, target, sampler, state.params, chains, d)
        phase, steps = :final, warmup.final_steps
    end
    params = advance!(warmup, sampler, target, d, phase)
    next = KineticState(
        alg, chains, state.trace, to_backend(backend, params), phase, state.block + 1, steps,
        warmup
    )
    return nothing, next
end

function adaptation_block!(warmup::PooledWarmup, rngs, target, sampler, params, chains)
    (; adaptation, n) = sampler
    alg = sampler.warmup_alg
    pstate = warmup.pstate
    copyto!(warmup.from, chains.state.θ)
    chains, warmup.trace = run_block(rngs, target, alg, params, chains, warmup.trace, n, NoPositions())
    restart = observe_block!(
        pstate, adaptation, warmup.from, chains, warmup.trace;
        stiff = stiff_with_products(adaptation.mass.stiff, target), target,
        positions = copyto!(warmup.ends, chains.state.θ), warmup.grads
    )
    isnothing(restart) || restart_chains!(rngs, target, alg, chains, restart)
    if last(pstate.history.refit)
        warmup.mass = to_backend(target.backend, pstate.inverse_mass)
        empty!(warmup.energies)
    else
        metropolis_adjusted(alg) || push!(warmup.energies, host_energy(warmup.trace))
    end
    return chains
end

function window_block!(warmup::PooledWarmup, rngs, target, alg, params, chains, n)
    (; rows, window) = warmup
    trace = reusable_trace(warmup.window_trace, rows, warmup.mass)
    chains, warmup.window_trace = run_block(rngs, target, alg, params, chains, trace, n, rows.recorder)
    observe_window!(rows, warmup.window_trace)
    push!(window.energies, host_energy(warmup.window_trace))
    window.steps += n
    return chains
end

function final_block!(warmup::PooledWarmup, rngs, target, sampler, params, chains, d)
    (; adaptation, n) = sampler
    alg = sampler.warmup_alg
    pstate = warmup.pstate
    chains, warmup.trace = run_block(rngs, target, alg, params, chains, warmup.trace, n, NoPositions())
    pstate.step_size, _ = update_block(pstate.step_size, adaptation, alg, warmup.trace, d)
    pstate.step_size = capped_adapter(pstate.step_size, step_size_cap(pstate))
    push!(warmup.energies, host_energy(warmup.trace))
    warmup.final_steps += n
    return chains
end

# Moves the schedule past the block of `phase` just run, as `warmup` does, and returns the
# parameters of the next block. Work that reads the chains' positions (the window rows) waits
# for the next `step_warmup`, so that it follows the caller's `setparams!!`.
function advance!(warmup::PooledWarmup, sampler, target, d, phase)
    (; adaptation) = sampler
    alg = sampler.warmup_alg
    pstate = warmup.pstate
    window = warmup.window
    if !isnothing(window)
        window.steps < window.length && return window_parameters(alg, window.h, window.L, warmup.mass)
        end_window!(warmup, adaptation, alg)
    end
    if warmup.stage === :adaptation
        refit_window = refit_window_length(adaptation, alg)
        if phase === :adaptation && last(pstate.history.refit) && refit_window > 0
            return start_window!(warmup, alg, current_step_size(pstate), pstate.trajectory_length, refit_window)
        end
        pstate.steps < adaptation.num_warmup && return current_parameters(adaptation, pstate, warmup.mass)
        end_adaptation!(pstate, sampler, target)
        has_window(adaptation, alg) || return end_warmup!(warmup, sampler, d)
        warmup.stage = :window
        return start_window!(warmup, alg, capped_step_size(pstate), pstate.trajectory_length, adaptation.window)
    end
    windows = warmup.windows
    if warmup.stage === :window
        if length(windows) < adaptation.window_iterations
            L = last(windows).trajectory_length
            return start_window!(warmup, alg, capped_step_size(pstate), L, adaptation.window)
        end
        end_windows!(warmup, adaptation, alg)
    end
    warmup.final_steps < final_length(adaptation, alg) &&
        return current_parameters(adaptation, pstate, warmup.mass)
    return end_warmup!(warmup, sampler, d)
end

function start_window!(warmup::PooledWarmup, alg, h, L, len)
    warmup.window = WindowRun(h, L, len)
    return window_parameters(alg, warmup.window.h, warmup.window.L, warmup.mass)
end

# The end of a refit window in the adaptation, or of a window of the window stage, whose rows
# carry over to the next window of the stage.
function end_window!(warmup::PooledWarmup, adapt, alg)
    (; pstate, rows, window) = warmup
    (; h, L) = window
    times = window_times(rows)
    if warmup.stage === :adaptation
        estimate = window_trajectory_length(adapt, alg, times, h, L)
        s = adapt.refit_trajectory_step
        pstate.trajectory_length = L^(1 - s) * estimate^s
        push!(
            pstate.refit_windows,
            (; steps = pstate.steps, times..., estimate, trajectory_length = pstate.trajectory_length)
        )
        warmup.rows = nothing
    else
        push!(
            warmup.windows, (;
                times..., steps = window_steps(rows),
                trajectory_length = window_trajectory_length(adapt, alg, times, h, L),
            )
        )
        warmup.energies = window.energies
    end
    warmup.window = nothing
    return warmup
end

function end_windows!(warmup::PooledWarmup, adapt, alg)
    pstate = warmup.pstate
    windows = warmup.windows
    warmup.rows = nothing
    warn_window_limited(adapt, alg, last(windows), last(windows).steps)
    pstate.trajectory_length = last(windows).trajectory_length
    pstate.tied = false
    warmup.stage = :final
    if final_length(adapt, alg) > 0
        pstate.step_size = block_adapter(step_size_rule(adapt, alg), capped_step_size(pstate))
        warmup.energies = []
    end
    return warmup
end

function end_adaptation!(pstate::PooledState, sampler, target)
    (; adaptation) = sampler
    alg = sampler.warmup_alg
    if curvature_capped(adaptation, alg) && isnothing(pstate.last_fit)
        if !isempty(pstate.store.records)
            cap_step_size!(pstate, adaptation, target)
        elseif isnothing(pstate.curvature)
            @warn "the step size has no curvature cap: the adaptation stored no records"
        end
    end
    release_records!(pstate.store)
    return pstate
end

# Ends the warmup and returns the parameters reached.
function end_warmup!(warmup::PooledWarmup, sampler, d)
    (; adaptation) = sampler
    alg = sampler.warmup_alg
    pstate = warmup.pstate
    warn_restarts(pstate.history)
    !metropolis_adjusted(alg) && sampler.check &&
        check_energy(warmup.energies, d; desired_energy_var = block_target(adaptation, alg))
    warmup.done = true
    return sampler_parameters(adaptation, pstate, capped_step_size(pstate), warmup.mass)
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
new values. With `ℓ` the log density itself rather than a Reactant target, it traces inside a
function the caller compiles, like [`KineticSamplers.step!`](@ref).
"""
function setparams!!(ℓ, state::KineticState, Θ)
    target = as_target(ℓ)
    size(Θ) == size(getparams(state)) ||
        throw(DimensionMismatch("positions of size $(size(Θ)) for chains of size $(size(getparams(state)))"))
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
`acceptance` for an adjusted algorithm (the mean `accept_prob` of [`MAMS`](@ref), the mean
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

last_trace(state::KineticState) = state.phase === :sampling ? state.trace :
    state.phase === :window ? state.warmup.window_trace : state.warmup.trace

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
    energy_statistics(state::KineticState)

The energy statistics of the last block of `state` (see [`KineticSamplers.getstats`](@ref)),
whose algorithm must record energy errors (MCLMC or MAMS).
"""
energy_statistics(state::KineticState) =
    energy_statistics(last_trace_checked(state), size(getparams(state), 1))

"""
    check_energy(state::KineticState; kwargs...)

[`check_energy`](@ref) of the last block of `state`, as for
[`energy_statistics`](@ref)`(state)`. Between sampling steps, or after overriding the
parameters with [`KineticSamplers.setparameters!!`](@ref) and taking a step, it checks the
parameters where the chains are.
"""
check_energy(state::KineticState; kwargs...) =
    check_energy(last_trace_checked(state), size(getparams(state), 1); kwargs...)

last_trace_checked(state::KineticState) =
    state.block == 0 ? throw(ArgumentError("the state has run no block")) : last_trace(state)

"""
    KineticSamplers.parameters(state::KineticState)

The parameters the next block from `state` runs with, on the target's backend.
"""
parameters(state::KineticState) = state.params

"""
    KineticSamplers.warmup_history(state::KineticState)

The warmup history of a [`PooledAdaptation`](@ref) in `state` so far: the history per block
(see `PooledState`), the curvature cap `curvature` (`nothing` without one), the caps, the
refit windows, the trajectory length and the windows completed with their autocorrelation
times.
"""
function warmup_history(state::KineticState)
    warmup = state.warmup
    pstate = warmup.pstate
    return merge(warmup_history(pstate), (; pstate.trajectory_length, windows = Tuple(warmup.windows)))
end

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
    typeof(moved) == typeof(state.params) ||
        throw(ArgumentError("the parameters must keep the type $(typeof(state.params))"))
    return KineticState(
        state.alg, state.chains, state.trace, moved, state.phase, state.block, state.steps,
        state.warmup
    )
end

"""
    KineticSamplers.to_host(state::KineticState)

A host copy of `state`, sharing no memory with it, that serializes. Save the generators
beside it (see [`KineticSamplers.saved_generator`](@ref)).
"""
function to_host(state::KineticState)
    return KineticState(
        state.alg, to_host(state.chains), to_host(state.trace), to_host(state.params),
        state.phase, state.block, state.steps, host_warmup(state.warmup)
    )
end

host_warmup(::Nothing) = nothing
host_warmup(warmup::PooledWarmup) = deepcopy(on_backend(to_host, warmup))

"""
    KineticSamplers.to_backend(target, sampler::KineticSampler, state::KineticState)

`state` from [`KineticSamplers.to_host`](@ref) on the backend of `target`, to continue with
`sampler`. Throws unless `sampler` has the adaptation `state` started with. The result may
share memory with `state`.
"""
function to_backend(ℓ, sampler::KineticSampler, state::KineticState)
    backend = as_target(ℓ).backend
    check_adaptation(sampler.adaptation, state.warmup)
    move(x) = to_backend(backend, x)
    warmup = isnothing(state.warmup) ? nothing : on_backend(move, state.warmup)
    return KineticState(
        state.alg, move(state.chains), move(state.trace), move(state.params), state.phase,
        state.block, state.steps, warmup
    )
end

check_adaptation(adaptation, ::Nothing) = nothing
check_adaptation(adaptation, warmup::PooledWarmup) =
    same_settings(adaptation, warmup.adaptation) || throw(
    ArgumentError("the state's adaptation differs from the sampler's in $(differing_fields(adaptation, warmup.adaptation))")
)

# `warmup` with its device values moved by `move`.
on_backend(move, warmup::PooledWarmup) = PooledWarmup(
    warmup.adaptation, warmup.pstate, move(warmup.mass), move(warmup.trace), move(warmup.window_trace),
    warmup.from, warmup.ends, warmup.grads, warmup.energies, warmup.stage,
    rows_on(move, warmup.rows), warmup.window, warmup.windows, warmup.final_steps, warmup.done
)
