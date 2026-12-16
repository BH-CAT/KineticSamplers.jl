"""
    KineticSamplers.init_adaptation(rngs, target, kernel::KineticKernel, adaptation::PooledAdaptation,
                                    state; check = true, record = (;))

The adapter of the warmup of `adaptation` for the `K` chains of `state`, one per generator in
`rngs`, starting from the step size and inverse mass of `kernel.params` and, for
[`MAMS`](@ref) and [`MCLMC`](@ref), its trajectory length. The warmup blocks run
`adaptation.warmup_alg`, by default `kernel.alg`, and the kernels the adapter returns have
`kernel.alg`. Pass it to [`KineticSamplers.step_warmup!`](@ref) or
[`KineticSamplers.warmup!`](@ref) with the same `state`. With `check`, the block that ends the
warmup calls [`KineticSamplers.warmup_check`](@ref).

`record` is a named tuple of recorders (see [`KineticSamplers.run!`](@ref)) that record every
step of the warmup blocks, read with [`KineticSamplers.recorded`](@ref). Their buffers hold
one block: a recorder with [`KineticSamplers.Host`](@ref)`()` storage starts each block afresh
and its blocks are appended on the host; one with [`KineticSamplers.Device`](@ref)`()` storage
accumulates over each phase of the warmup on the chains' backend, so its buffer must not have a
steps dimension (a sum or a maximum; it throws otherwise).

`target` is a [`KineticSamplers.Target`](@ref) or a log density, run as `Target(ℓ)`, and
`state` lives on its backend (see [`KineticSamplers.init`](@ref)). With a Reactant target it
also compiles the programs the warmup runs (the blocks of each phase, the restart of stuck
chains, and the curvature and Hessian-vector products), so that no block waits on a first
compile.
"""
function init_adaptation(
        rngs, ℓ, kernel::KineticKernel, adaptation::PooledAdaptation, state; check = true,
        record = (;)
    )
    target = as_target(ℓ)
    (; backend) = target
    alg = something(adaptation.warmup_alg, kernel.alg)
    typeof(alg) == typeof(kernel.alg) || throw(
        ArgumentError("the warmup_alg $alg does not have the type of the kernel's algorithm $(kernel.alg)")
    )
    start = to_host(kernel.params)
    Θ = host_matrix(state.θ)
    copyto!(Θ, state.θ)
    adapter = init(
        adaptation, alg, Θ; start.step_size, start.inverse_mass,
        trajectory_length = host_trajectory_length(start)
    )
    adapter.check = check
    adapter.mass = to_backend(backend, fitted_mass(adapter.fit))
    params = to_backend(backend, current_parameters(adaptation, adapter))
    adapter.kernel = KineticKernel(kernel.alg, params)
    info = info_prototype(alg, state.θ)
    n = block_length(adaptation, alg)
    adapter.trace = init_buffer(BLOCK_STATS, state, info, n)
    adapter.unmoved_buffer = init_buffer(UnmovedChains(), state, info, n)
    adapter.record = settings_on(backend, record)
    # Throws here for a recorder that no phase could keep.
    recording_host(adapter.record, state, info, n)
    adapter.mass_record = mass_recording(adapter, backend, Θ, state, n)
    compile_programs(rngs, target, adapter, state)
    return adapter
end

# Compiles, without running them, the programs that the warmup blocks of `adapter` from
# `state` run with the backend of `target`, from arguments of the types and shapes the blocks
# pass.
function compile_programs(rngs, target, adapter::PooledState, state)
    (; backend) = target
    isnothing(backend) && return nothing
    (; adaptation, alg) = adapter
    params = adapter.kernel.params
    n = block_length(adaptation, alg)
    user = user_recording(adapter, backend, state, n).buffers
    compile_block(
        rngs, state, target, KineticKernel(alg, params), block_record(adapter),
        block_buffers(adapter, user), n
    )
    compile_restart(rngs, target, alg, state, collect(axes(adapter.ends, 2)))
    if has_window(adaptation, alg)
        h, L = current_step_size(adapter), adapter.trajectory_length
        recording = window_recording(adapter, backend, h, L, state, n)
        window = window_parameters(alg, h, L, adapter.mass)
        compile_block(
            rngs, state, target, KineticKernel(alg, to_backend(backend, window)),
            block_record(adapter, recording.recorders),
            block_buffers(adapter, user, recording.buffers), n
        )
    end
    d, K = size(adapter.ends)
    S = position_eltype(adapter.store)
    curvature_capped(adaptation, alg) && compile_curvature(
        target, adapter.mass, zeros(S, d, K), adaptation.curvature_iterations
    )
    stiff = rule_stiff(adaptation.mass)
    stiff isa StiffDirections{Nothing} &&
        compile_hessian_products(target, zeros(S, d), zeros(S, d, stiff.block))
    return nothing
end

# The Reactant extension adds the methods: each compiles the program that the matching run
# (`run_block!`, `restart_chains!`, `curvature_coefficients`, `negative_hessian_products`) runs
# for these arguments.
function compile_block end
function compile_restart end
function compile_curvature end
function compile_hessian_products end

"""
    KineticSamplers.step_warmup!(rngs, adapter, state, target) -> kernel

One block of the warmup of `adapter` (see [`KineticSamplers.init_adaptation`](@ref)): the next
block of its schedule (adaptation, window or final phase) runs the chains of `state` in place,
then the adaptation updates `adapter` on the host and restarts stuck chains in `state`.
Returns the kernel with the parameters of the next block, on the backend of `target`; after the
block that ends the warmup, the parameters reached.

Between calls the caller may move the chains with [`KineticSamplers.setparams!!`](@ref), under
a new log density as well: `adapter` holds no positions. The trajectory rule's recorders of a
window are made from the chains' positions at the start of its first block (see
[`KineticSamplers.recorders`](@ref)). It throws once the warmup is done.
"""
function step_warmup!(rngs, adapter::PooledState, state, ℓ)
    adapter.done && throw(ArgumentError("the warmup is done"))
    target = as_target(ℓ)
    (; backend) = target
    (; adaptation, alg) = adapter
    n = block_length(adaptation, alg)
    rngs = backend_rngs(backend, rngs)
    d = size(state.θ, 1)
    if !isnothing(adapter.window)
        if isnothing(adapter.window_record)
            (; h, L) = adapter.window
            adapter.window_record = window_recording(adapter, backend, h, L, state, n)
        end
        window_block!(adapter, rngs, target, state, n)
        phase, steps = :window, adapter.window.steps
    elseif adapter.stage === :adaptation
        adaptation_block!(adapter, rngs, target, state, n)
        phase, steps = :adaptation, adapter.steps
    else
        final_block!(adapter, rngs, target, state, d, n)
        phase, steps = :final, adapter.final_steps
    end
    params = next_parameters!(adapter, target, d, phase)
    adapter.kernel = KineticKernel(adapter.kernel.alg, to_backend(backend, params))
    adapter.phase, adapter.block, adapter.phase_steps = phase, adapter.block + 1, steps
    return adapter.kernel
end

"""
    KineticSamplers.warmup!(rngs, adapter, state, target) -> kernel

[`KineticSamplers.step_warmup!`](@ref) until [`KineticSamplers.warmup_done`](@ref)`(adapter)`:
the kernel with the parameters the warmup reached, and the chains of `state` at the end of the
warmup.
"""
function warmup!(rngs, adapter::PooledState, state, ℓ)
    while !warmup_done(adapter)
        step_warmup!(rngs, adapter, state, ℓ)
    end
    return adapter.kernel
end

function adaptation_block!(adapter::PooledState, rngs, target, state, n)
    (; adaptation, alg) = adapter
    user = phase_recording!(adapter, :adaptation, target.backend, state, n)
    run_block!(
        rngs, state, target, KineticKernel(alg, adapter.kernel.params), block_record(adapter),
        block_buffers(adapter, user.buffers), 0, n
    )
    keep_block!(user)
    keep_block!(adapter.mass_record)
    burn_in = adapter.burn_in
    sources = observe_block!(
        adapter, adaptation, Array(adapter.unmoved_buffer.unmoved), state, adapter.trace; target,
        mass_recorded = () -> recorded(adapter.mass_record)
    )
    if last(adapter.history.refit) || burn_in && !adapter.burn_in
        adapter.mass_record = mass_recording(
            adapter, target.backend, copyto!(adapter.ends, state.θ), state, n
        )
    end
    isnothing(sources) || restart_chains!(rngs, target, alg, state, sources)
    if last(adapter.history.refit)
        empty!(adapter.energies)
    else
        metropolis_adjusted(alg) || push!(adapter.energies, to_host(adapter.trace))
    end
    return adapter
end

function window_block!(adapter::PooledState, rngs, target, state, n)
    (; alg, window, window_record) = adapter
    user = phase_recording!(adapter, :window, target.backend, state, n)
    run_block!(
        rngs, state, target, KineticKernel(alg, adapter.kernel.params),
        block_record(adapter, window_record.recorders),
        block_buffers(adapter, user.buffers, window_record.buffers), 0, n
    )
    keep_block!(user)
    keep_block!(window_record)
    push!(window.energies, to_host(adapter.trace))
    window.steps += n
    return adapter
end

# The recording of the trajectory rule for a window at step size `h` and trajectory length
# `L`, from the chains of `state`.
function window_recording(adapter::PooledState, backend, h, L, state, n)
    (; adaptation, alg) = adapter
    mass = host_mass(adapter)
    made = recorders(
        trajectory_rule(adaptation, alg), alg, window_parameters(alg, h, L, mass), Array(state.θ)
    )
    return rule_recording(made, adapter, backend, mass, state, n)
end

# The recording of the mass rule, from chains at the columns of the host matrix `Θ`; empty for a
# rule that fits the schedule's records.
function mass_recording(adapter::PooledState, backend, Θ, state, n)
    (; adaptation, alg) = adapter
    mass = host_mass(adapter)
    params = current_parameters(adaptation, adapter, mass)
    made = reads_records(adaptation.mass) ? (;) : recorders(adaptation.mass, alg, params, Θ)
    return rule_recording(made, adapter, backend, mass, state, n)
end

# The recorders of a warmup block: the log densities and info of its steps, those of the
# trajectory rule in windows, and outside them those of the mass rule and which chains did not
# move, and the user's.
const BLOCK_STATS = RecordStats(1, Host())
block_record(adapter) = (;
    stats = BLOCK_STATS, unmoved = UnmovedChains(), mass = adapter.mass_record.recorders,
    user = adapter.record,
)
block_record(adapter, window) = (; stats = BLOCK_STATS, window, user = adapter.record)
block_buffers(adapter, user) = (;
    stats = adapter.trace, unmoved = adapter.unmoved_buffer, mass = adapter.mass_record.buffers, user,
)
block_buffers(adapter, user, window) = (; stats = adapter.trace, window, user)

# The recording of the rule's recorders `made` for blocks of `n` steps of `state`. Settings that are
# arrays of `mass`, the inverse mass on the host, become those of `adapter.mass`, so that the
# backend holds one copy.
function rule_recording(made, adapter::PooledState, backend, mass, state, n)
    record = map_settings(sharing(x -> to_backend(backend, x), mass, adapter.mass), made)
    return start_recording!(Recording(record), backend, adapter.alg, state, n)
end

# The function that maps each array of `from` to that at the same place in `to`, and any other
# `x` to `move(x)`.
function sharing(move, from, to)
    pairs = map(=>, leaves(from), leaves(to))
    return function (x)
        i = findfirst(pair -> first(pair) === x, pairs)
        return isnothing(i) ? move(x) : last(pairs[i])
    end
end

# The inverse mass of the fit on the host, without a copy if it is there.
host_mass(adapter::PooledState) = on_host(fitted_mass(adapter.fit))
on_host(mass) = rebuild_from(mass, map(x -> convert(Array, x), leaves(mass)))

user_recording(adapter::PooledState, backend, state, n) =
    start_recording!(Recording(adapter.record), backend, adapter.alg, state, n)

# The recording of the user's recorders for the blocks of `phase`, made at its first block.
function phase_recording!(adapter::PooledState, phase, backend, state, n)
    haskey(adapter.recordings, phase) && return adapter.recordings[phase]
    recording = user_recording(adapter, backend, state, n)
    adapter.recordings = merge(adapter.recordings, NamedTuple{(phase,)}((recording,)))
    return recording
end

function final_block!(adapter::PooledState, rngs, target, state, d, n)
    (; adaptation, alg) = adapter
    user = phase_recording!(adapter, :final, target.backend, state, n)
    run_block!(
        rngs, state, target, KineticKernel(alg, adapter.kernel.params), block_record(adapter),
        block_buffers(adapter, user.buffers), 0, n
    )
    keep_block!(user)
    adapter.step_size, _ = update_block(
        adapter.step_size, alg, adapter.trace, d, adaptation_target(adaptation, alg)
    )
    adapter.step_size = capped_adapter(adapter.step_size, step_size_cap(adapter))
    push!(adapter.energies, to_host(adapter.trace))
    adapter.final_steps += n
    return adapter
end

# Moves the schedule past the block of `phase` just run and returns the parameters of the next
# block. Work that reads the chains' positions (the trajectory rule's recorders) waits for the
# next `step_warmup!`, so that it follows the caller's `setparams!!`.
function next_parameters!(adapter::PooledState, target, d, phase)
    (; adaptation, alg, window) = adapter
    if !isnothing(window)
        window.steps < window.length &&
            return window_parameters(alg, window.h, window.L, adapter.mass)
        end_window!(adapter)
    end
    if adapter.stage === :adaptation
        refit_window = refit_window_length(adaptation, alg)
        if phase === :adaptation && last(adapter.history.refit) && refit_window > 0
            return start_window!(adapter, current_step_size(adapter), adapter.trajectory_length, refit_window)
        end
        adapter.steps < adaptation.num_warmup && return current_parameters(adaptation, adapter)
        end_adaptation!(adapter, target)
        has_window(adaptation, alg) || return end_warmup!(adapter)
        adapter.stage = :window
        return start_window!(adapter, capped_step_size(adapter), adapter.trajectory_length, window_length(adaptation))
    end
    windows = adapter.windows
    if adapter.stage === :window
        if length(windows) < adaptation.window_iterations
            L = last(windows).trajectory_length
            return start_window!(adapter, capped_step_size(adapter), L, window_length(adaptation))
        end
        end_windows!(adapter)
    end
    adapter.final_steps < final_length(adaptation, alg) &&
        return current_parameters(adaptation, adapter)
    return end_warmup!(adapter)
end

function start_window!(adapter::PooledState, h, L, len)
    adapter.window = WindowRun(h, L, len)
    return window_parameters(adapter.alg, adapter.window.h, adapter.window.L, adapter.mass)
end

# The end of a refit window in the adaptation, or of a window of the window stage, whose
# recorders carry over to the next window of the stage.
function end_window!(adapter::PooledState)
    (; adaptation, alg, window_record, window) = adapter
    (; h, L) = window
    params = window_parameters(alg, h, L, host_mass(adapter))
    fit = window_fit(trajectory_rule(adaptation, alg), alg, recorded(window_record), params)
    reported = Base.structdiff(fit, NamedTuple{(:trajectory_length,)})
    if adapter.stage === :adaptation
        estimate = fit.trajectory_length
        s = adaptation.refit_trajectory_step
        adapter.trajectory_length = L^(1 - s) * estimate^s
        push!(
            adapter.refit_windows, (;
                steps = adapter.steps, estimate, trajectory_length = adapter.trajectory_length,
                reported,
            )
        )
        adapter.window_record = nothing
    else
        push!(
            adapter.windows,
            (; steps = window_record.steps, fit.trajectory_length, reported)
        )
        adapter.energies = window.energies
    end
    adapter.window = nothing
    return adapter
end

function end_windows!(adapter::PooledState)
    (; adaptation, alg, windows) = adapter
    adapter.window_record = nothing
    window = last(windows)
    warn_window_limited(trajectory_rule(adaptation, alg), alg, window.reported, window.steps)
    adapter.trajectory_length = last(windows).trajectory_length
    adapter.stage = :final
    if final_length(adaptation, alg) > 0
        adapter.step_size = block_adapter(step_size_rule(adaptation, alg), capped_step_size(adapter))
        adapter.energies = []
    end
    return adapter
end

function end_adaptation!(adapter::PooledState, target)
    (; adaptation, alg) = adapter
    if curvature_capped(adaptation, alg) && isnothing(adapter.last_fit)
        if !isempty(adapter.store.records)
            cap_step_size!(adapter, adaptation, target)
        elseif isnothing(adapter.curvature)
            @warn "the step size has no curvature cap: the adaptation stored no records"
        end
    end
    # A window sets the trajectory length from the one it runs at, so it starts at the adaptation's.
    adapter.tied && (adapter.trajectory_length = adaptation.trajectory_steps * capped_step_size(adapter))
    adapter.tied = false
    release_records!(adapter.store)
    foreach(kept -> isnothing(kept) || empty!(kept), adapter.mass_record.blocks)
    return adapter
end

# Ends the warmup and returns the parameters reached.
function end_warmup!(adapter::PooledState)
    (; adaptation, alg) = adapter
    warn_restarts(adapter.history)
    adapter.check && warmup_check(alg, adapter)
    adapter.done = true
    return sampler_parameters(adaptation, adapter, capped_step_size(adapter), adapter.mass)
end

"""
    KineticSamplers.warmup_check(alg, adapter)

Called by the [`KineticSamplers.step_warmup!`](@ref) that ends the warmup of `adapter` with
`alg`, unless [`KineticSamplers.init_adaptation`](@ref) was called with `check = false`; it
warns if the warmup reached parameters `alg` should not sample with. By default it does nothing.
For [`MCLMC`](@ref) it warns if the blocks of the warmup's last phase (the windows, the final
phase, or the adaptation blocks after the last refit) are beyond the limits of
[`check_energy`](@ref), for the adaptation's `target_energy_var`.
"""
warmup_check(alg, adapter) = nothing
function warmup_check(alg::MCLMC, adapter::PooledState)
    problem = energy_problem(
        energy_statistics(adapter.energies, size(adapter.ends, 1));
        target_energy_var = adaptation_target(adapter.adaptation, alg)
    )
    isnothing(problem) ||
        @warn "sampling at the warmup's step size may give biased draws: in its last phase, $problem"
    return nothing
end

"""
    KineticSamplers.warmup_done(adapter)

Whether the warmup of `adapter` has ended, so that the caller stops calling
[`KineticSamplers.step_warmup!`](@ref).
"""
warmup_done(adapter::PooledState) = adapter.done

"""
    KineticSamplers.getstats(adapter)

The named tuple `(; phase, block, steps, step_size, trajectory_length, statistic...)` of the
warmup of `adapter`: the phase of the last block (`:adaptation`, `:window` or `:final`), the
warmup blocks taken, the steps per chain taken in the phase (in the adaptation, those of all
its blocks; in a window, those of the window), the step size and trajectory length of the next block (`nothing` for an algorithm
without one, such as [`WALNUTS`](@ref)), and the last block's mean statistic: `acceptance` for
an adjusted algorithm (the mean `accept_prob`, or the mean `accept_stat` of [`WALNUTS`](@ref))
and `energy_variance` for an unadjusted one (the mean squared energy error per coordinate),
`NaN` before the first block.
"""
function getstats(adapter::PooledState)
    (; alg) = adapter
    params = adapter.kernel.params
    step_size = host_leaf(params.step_size)
    trajectory_length = host_trajectory_length(params)
    trace = adapter.block == 0 ? nothing : adapter.trace
    statistic = block_statistic(adjustment(alg), alg, trace, size(adapter.ends, 1), step_size)
    return (;
        adapter.phase, adapter.block, steps = adapter.phase_steps, step_size, trajectory_length,
        statistic...,
    )
end

host_trajectory_length(params) = nothing
host_trajectory_length(params::IsokineticParams) = host_leaf(params.trajectory_length)

block_statistic(::Adjusted, ::WALNUTS, trace, d, h) =
    (; acceptance = block_mean(x -> x, trace, :accept_stat, h))
block_statistic(::Adjusted, alg, trace, d, h) =
    (; acceptance = block_mean(x -> x, trace, :accept_prob, h))
block_statistic(::Unadjusted, alg, trace, d, h) =
    (; energy_variance = block_mean(x -> abs2(x) / d, trace, :energy_error, h))

block_mean(f, ::Nothing, name, h) = oftype(h, NaN)
block_mean(f, trace, name, h) = mean_of(f.(Array(getfield(trace, name))))

"""
    KineticSamplers.warmup_history(adapter)

The history of the warmup of `adapter` so far: the history per block (see `PooledState`), the
curvature cap `curvature` (`nothing` without one), the caps, the refit windows, the trajectory
length of the kernel (`nothing` for an algorithm without one) and the windows completed. A window
holds its `trajectory_length`, what the trajectory rule `reported` besides it (see
[`KineticSamplers.fit_trajectory_length`](@ref)) and `steps`: for a window of the window stage, the
steps per chain it recorded, and for a refit window, the steps per chain of the adaptation at its
refit. A refit window also holds its `estimate`, the trajectory length the rule fit, which
`trajectory_length` moves toward.
"""
warmup_history(adapter::PooledState) = merge(
    adapter.history, (;
        adapter.curvature, caps = copy(adapter.caps), refit_windows = Tuple(adapter.refit_windows),
        trajectory_length = host_trajectory_length(adapter.kernel.params),
        windows = Tuple(adapter.windows),
    )
)

"""
    KineticSamplers.recorded(adapter)

Returns what the `record` recorders of [`KineticSamplers.init_adaptation`](@ref) have recorded
so far, split by warmup phase, e.g. `recorded(adapter).adaptation.positions`. Each phase that
has run (`:adaptation`, `:window`, `:final`, as in [`KineticSamplers.getstats`](@ref)) maps to
a named tuple with the keys of `record`. The results are copies.
"""
recorded(adapter::PooledState) = map(recorded, adapter.recordings)

"""
    KineticSamplers.to_host(adapter)
    KineticSamplers.to_host(kernel::KineticKernel)

A host copy of the adapter of a warmup, or of a kernel, sharing no memory with it, that
serializes. To checkpoint a warmup, save the host copies of the adapter and the chains' state
with the generators (see [`KineticSamplers.saved_generator`](@ref)); continue with
[`KineticSamplers.to_backend`](@ref) of the state and the adapter.
"""
to_host(adapter::PooledState) = deepcopy(on_backend(to_host, adapter))
to_host(kernel::KineticKernel) = KineticKernel(kernel.alg, to_host(kernel.params))

"""
    KineticSamplers.to_backend(target::Target, x)

`x`, an adapter or a state from [`KineticSamplers.to_host`](@ref), on the backend of `target`,
sharing no memory with `x`, so that one checkpoint can be resumed more than once.
"""
to_backend(target::Target, x) = to_backend(target.backend, to_host(x))
to_backend(target::Target, adapter::PooledState) =
    on_backend(x -> to_backend(target.backend, x), to_host(adapter))

# A copy of `adapter` that shares its host values and holds its device values moved by `move`.
# A fit that is the inverse mass itself may be on the device, and moves to the host.
function on_backend(move, adapter::PooledState)
    (; fit) = adapter
    mass = move(adapter.mass)
    move_shared = sharing(move, adapter.mass, mass)
    moved = (;
        fit = fitted_mass(fit) === fit ? on_host(fit) : fit, mass,
        kernel = kernel_on(move_shared, adapter.kernel), trace = move(adapter.trace),
        unmoved_buffer = move(adapter.unmoved_buffer),
        window_record = on_backend(move_shared, adapter.window_record),
        record = map_settings(move, adapter.record),
        recordings = map(r -> on_backend(move, r), adapter.recordings),
        mass_record = on_backend(move_shared, adapter.mass_record),
    )
    values = map(fieldnames(PooledState)) do name
        haskey(moved, name) ? moved[name] : getfield(adapter, name)
    end
    return PooledState(values...)
end

kernel_on(move, ::Nothing) = nothing
kernel_on(move, kernel::KineticKernel) =
    KineticKernel(kernel.alg, rebuild_from(kernel.params, map(move, leaves(kernel.params))))
