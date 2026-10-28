const Sampler = Union{WALNUTS, MAMS, MCLMC}

"""
    Walnuts.run(rng, alg::Union{WALNUTS, MAMS, MCLMC}, ℓ, params, state, n)

`n` calls of [`Walnuts.step`](@ref) in one loop, which is one compiled program under Reactant.

Returns `(state′, trace)`: `trace.positions` has one column per step, `trace.logp` holds the
log density at each of those positions, and the other fields of `trace` are vectors of the
`info` fields of [`Walnuts.step`](@ref).
"""
function run(rng, alg::Sampler, ℓ, params, state, n::Integer)
    trace = sampler_trace(alg, state.θ, n)
    function advance(carried)
        next, info, carry = carried_step(rng, alg, ℓ, params, carried.state, carried.carry)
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

initial_carry(alg, params, state) = ()
carried_step(rng, alg, ℓ, params, state, ::Tuple{}) = (step(rng, alg, ℓ, params, state)..., ())

"""
The adaptation state a run advances: a copy of `astate`, or under Reactant `astate` itself,
whose buffers the compiled run updates in place so that Reactant reuses them for the result
instead of holding a second copy of the stored draws.
"""
working_copy(astate) = within_compile() ? astate : copy(astate)

function sampler_trace(alg, θ, n)
    indices = Base.OneTo(n)
    return (;
        positions = similar(θ, (axes(θ, 1), indices)), logp = similar(θ, indices),
        info_vectors(alg, θ, indices)...,
    )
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

chain_state(state::Union{WalnutsState, IsokineticState}) = state
chain_state(astate) = chain_state(astate.state)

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
