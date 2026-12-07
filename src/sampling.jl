"""
    KineticSamplers.run(rng, ℓ, alg::AbstractKineticAlgorithm, params, state, n)

`n` calls of [`KineticSamplers.kernel_step`](@ref) in one loop, which is one compiled program under
Reactant.

Returns `(state′, trace)`: `trace.positions` has one column per step, `trace.logp` holds the
log density at each of those positions, and the other fields of `trace` are vectors of the
`info` fields of [`KineticSamplers.kernel_step`](@ref).
"""
function run(rng, ℓ, alg::AbstractKineticAlgorithm, params, state, n::Integer)
    trace = sampler_trace(alg, state.θ, n)
    function advance(carried)
        next, info, carry = carried_step(rng, ℓ, alg, params, carried.state, carried.carry)
        return Carried(next, carry), info
    end
    start = Carried(copy(state), initial_carry(alg, params, state))
    carried, _ = record_steps!(trace, advance, start, traced(0), n)
    return carried.state, trace
end

"""
A sampler state with what a run with fixed parameters passes from one step to the next
besides it: for MCLMC, the whitened gradient, which saves one product with the inverse mass
per step; nothing for the other samplers.
"""
struct Carried{S, C}
    state::S
    carry::C
end

"""
    KineticSamplers.kernel_step(rng, ℓ, alg::AbstractKineticAlgorithm, params, state)

One step of `alg` from `state` for the log density `ℓ` (a LogDensityProblems object with
gradients). `rng` is an `AbstractRNG` or a `Reactant.ReactantRNG`.

Returns `(state′, info)`. The fields of `info` are listed in the docstring of each sampler.
"""
function kernel_step(rng, ℓ, alg::AbstractKineticAlgorithm, params, state)
    next, info, _ = carried_step(rng, ℓ, alg, params, state, initial_carry(alg, params, state))
    return next, info
end

"""
    KineticSamplers.initial_carry(alg, params, state)

What a step of `alg` from `state` receives besides it, which [`carried_step`](@ref) returns
updated for the next step: `()` by default; for [`MCLMC`](@ref), the whitened gradient.
"""
initial_carry(alg, params, state) = ()

"""
    KineticSamplers.carried_step(rng, ℓ, alg, params, state, carry)

One step of `alg` from `state` and its carry (see `Carried`), returning
`(state′, info, carry′)`. [`KineticSamplers.kernel_step`](@ref), [`KineticSamplers.run`](@ref) and
[`Chains`](@ref) step every sampler through this function. A sampler whose
[`stepping_style`](@ref) is `OnePieceStep()` defines a method for it. One whose style is
`LoopedStep()` defines instead the five functions of the loop

    m = start_step(rng, ℓ, alg, params, state, carry)
    while advancing(alg, m)
        m = advance_step(rng, ℓ, alg, params, m)
    end
    finish_step(rng, alg, params, state, carry, m)

where `m` holds the step in progress and the loop is left out when `may_advance(alg)` is
false. Each `advance_step` takes at most one integrator step, and `start_step`,
`advance_step` and `finish_step` have no loops or branches on traced values: the Reactant
extension batches each of them over chains and runs one loop for all chains, until none is
advancing, so every pass shares one batched gradient among the chains. A draw that only some
calls take uses the masked forms such as `draw_uniform(source, T, take)`.
"""
carried_step(rng, ℓ, alg::AbstractKineticAlgorithm, params, state, carry) =
    carried_step(stepping_style(alg), rng, ℓ, alg, params, state, carry)

"""
    KineticSamplers.start_step(rng, ℓ, alg, params, state, carry)

For a `LoopedStep` sampler, the step in progress at the start of a step from `state` and its
carry (see [`carried_step`](@ref)): a struct, tuple or named tuple of arrays and numbers.
"""
function start_step end

"""
    KineticSamplers.may_advance(alg)

Whether a step of the `LoopedStep` sampler `alg` can take [`advance_step`](@ref)s; when false,
[`carried_step`](@ref) leaves out the loop.
"""
function may_advance end

"""
    KineticSamplers.advancing(alg, m)

Whether the step in progress `m` of `alg` takes another [`advance_step`](@ref); traced under
Reactant.
"""
function advancing end

"""
    KineticSamplers.advance_step(rng, ℓ, alg, params, m)

The step in progress `m` of `alg` after at most one more integrator step.
"""
function advance_step end

"""
    KineticSamplers.finish_step(rng, alg, params, state, carry, m)

`(state′, info, carry′)` from the step in progress `m` of the step of `alg` from `state` and
`carry`.
"""
function finish_step end

function carried_step(::LoopedStep, rng, ℓ, alg, params, state, carry)
    m = start_step(rng, ℓ, alg, params, state, carry)
    if may_advance(alg)
        # A traced loop writes its final values into the objects it starts from.
        m = within_compile() ? rebuild_from(m, map(copy, leaves(m))) : m
        @trace track_numbers = false while advancing(alg, m)
            m = advance_step(rng, ℓ, alg, params, m)
        end
    end
    return finish_step(rng, alg, params, state, carry, m)
end

# `a` where `condition` holds and `b` elsewhere, leaf by leaf.
select_leaves(condition, a, b) =
    rebuild_from(b, map((x, y) -> select_leaf(condition, x, y), leaves(a), leaves(b)))

select_leaf(condition, x::AbstractArray, y) = select(condition, x, y)
select_leaf(condition, x, y) = ifelse(condition, x, y)

"""
The adaptation state a run advances: a copy of `astate`, or under Reactant `astate` itself,
whose buffers the compiled run updates in place so that Reactant reuses them for the result
instead of holding a second copy of the stored draws.
"""
working_copy(astate) = within_compile() ? astate : copy(astate)

sampler_trace(alg, θ, n) =
    (; positions = similar(θ, (axes(θ, 1), Base.OneTo(n))), step_trace(alg, θ, n)...)

"""
    KineticSamplers.info_vectors(alg, θ, indices)

A named tuple with one column per field of the `info` of a step of `alg`, for the steps
`indices`: `similar(θ, T, indices)` for a number of type `T`, `similar(θ, (axes(θ, 1), indices))`
for a vector with the axes of `θ`. [`KineticSamplers.run`](@ref) records each step's `info` in
these columns.
"""
function info_vectors end

# The trace of `n` steps without the positions.
function step_trace(alg, θ, n)
    indices = Base.OneTo(n)
    return (; logp = similar(θ, indices), info_vectors(alg, θ, indices)...)
end

function adaptation_trace(adapt, alg, θ, n)
    indices = Base.OneTo(n)
    return (;
        sampler_trace(alg, θ, n)..., step_size = similar(θ, indices),
        adaptation_vectors(adapt, θ, indices)...,
    )
end

"""
Steps `i + 1` to `stop` of `advance` (`state -> (state′, info)`) from `state`, recorded in
`trace`. Returns the last state and `stop`.
"""
function record_steps!(trace, advance, state, i, stop)
    @trace track_numbers = false while i < stop
        i += 1
        state, info = advance(state)
        record!(trace, i, chain_state(state), info)
    end
    return state, i
end

chain_state(state) = state
chain_state(carried::Carried) = chain_state(carried.state)

function record!(trace, i, state, info)
    trace.positions[:, i] = state.θ
    record_value!(trace.logp, i, state.logp)
    for name in keys(info)
        record_value!(getfield(trace, name), i, getfield(info, name))
    end
    return trace
end

record_value!(column::AbstractVector, i, x) = @allowscalar column[i] = x
record_value!(columns::AbstractMatrix, i, x) = columns[:, i] = x
