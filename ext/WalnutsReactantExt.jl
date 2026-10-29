module WalnutsReactantExt

using Reactant: Reactant, ReactantRNG, TracedRArray, TracedRNumber, @allowscalar, @trace
using Walnuts: Walnuts

# Reactant's bit generator has no 1-bit type, so take the direction from the top bit of a UInt32.
Walnuts.draw_direction(rng::ReactantRNG) = rand(rng, UInt32) >= 0x80000000

Walnuts.draw_uniform(rng::ReactantRNG, ::Type{TracedRNumber{T}}) where {T} = rand(rng, T)

# Matrices created inside a compiled function are row-major, so levels are stored as rows to
# keep each one contiguous; see https://github.com/EnzymeAD/Reactant.jl/issues/3600.
Walnuts.level_stack(x::TracedRArray, T, levels) = similar(x, T, (levels, axes(x, 1)))
Walnuts.stack_level(stack::TracedRArray, k) = stack[k, :]
Walnuts.set_stack_level!(stack::TracedRArray, k, x) = (stack[k, :] = x; nothing)

chain_first(x) = ndims(x) <= 1 ? x : permutedims(x, (ndims(x), 1:(ndims(x) - 1)...))
chain_last(x) = ndims(x) <= 1 ? x : permutedims(x, (2:ndims(x)..., 1))
per_chain(x) = ndims(x) == 0 ? @allowscalar(x[]) : x

to_traced(x::Union{TracedRArray, TracedRNumber}) = x
to_traced(x::Number) = Reactant.promote_to(TracedRNumber{typeof(x)}, x)
to_traced(x::AbstractArray) = Reactant.promote_to(TracedRArray{eltype(x), ndims(x)}, x)

# `x` repeated for `K` chains along a new leading dimension.
repeat_chains(x, K) =
    Reactant.Ops.broadcast_in_dim(to_traced(x), collect(2:(ndims(x) + 1)), [K, size(x)...])

# `f(shared, args...)` for each of `K` chains as one batched program, where `shared` is the
# same for every chain and each of `stacked` holds the chains' values with a trailing chain
# dimension, as does the result. `shared` is passed as an input rather than captured by the
# batched function: captured traced values break `Ops.batch` inside a traced loop.
function batch_chains(f, K, shared, stacked...)
    shared_leaves = Walnuts.leaves(shared)
    inputs = TracedRArray[
        [repeat_chains(x, K) for x in shared_leaves];
        [chain_first(x) for x in Walnuts.leaves(stacked)]
    ]
    shared_template = Walnuts.skeleton(shared)
    template = Walnuts.skeleton(stacked)
    # The result's skeleton, which holds no traced values: `Ops.batch` scans this closure for
    # captured traced values after tracing it.
    result = Ref{Any}()
    outputs = Reactant.Ops.batch(inputs, [K]) do args...
        values = Iterators.Stateful(map(per_chain, args))
        own_shared = Walnuts.rebuild(shared_template, values)
        value = f(own_shared, Walnuts.rebuild(template, values)...)
        result[] = Walnuts.skeleton(value)
        return Walnuts.leaves(value)
    end
    return Walnuts.rebuild(result[], Iterators.Stateful(chain_last(x) for x in outputs))
end

# Each chain's random values for one step are drawn outside the batched program, from the
# chain's own generator: random draws inside `Ops.batch` all come from the first element's seed.
function Walnuts.step_chains(
        rngs::AbstractVector{<:ReactantRNG{<:TracedRArray}}, alg, ℓ, params, state, carry
    )
    d = size(state.θ, 1)
    num_normals, num_directions, num_uniforms = Walnuts.draws_per_step(alg)
    T = Reactant.unwrapped_eltype(state.θ)
    normals = [randn(rng, T, d, num_normals) for rng in rngs]
    directions = [rand(rng, UInt32, max(num_directions, 1)) .>= 0x80000000 for rng in rngs]
    uniforms = [rand(rng, T, max(num_uniforms, 1)) for rng in rngs]
    used = fill!(similar(state.θ, Int, (3, length(rngs))), 0)
    draws = (;
        normals = stack_traced(normals), directions = stack_traced(directions),
        uniforms = stack_traced(uniforms), used,
    )
    next_state, info, next_carry, _ = step_scripted(draws, alg, ℓ, params, state, carry)
    return next_state, info, next_carry
end

function Walnuts.step_chains(
        sources::AbstractVector{<:Walnuts.ScriptedDraws{<:TracedRArray}}, alg, ℓ, params, state,
        carry
    )
    draws = NamedTuple{DRAW_FIELDS}(
        map(name -> stack_traced([getfield(source, name) for source in sources]), DRAW_FIELDS)
    )
    state, info, carry, used = step_scripted(draws, alg, ℓ, params, state, carry)
    for (k, source) in enumerate(sources)
        copyto!(source.used, used[:, k])
    end
    return state, info, carry
end

const DRAW_FIELDS = (:normals, :directions, :uniforms, :used)

# One step of each chain, chain `k` reading its draws from the last dimension of the fields
# of `draws`, which are those of a `ScriptedDraws`. Returns the state, info and carry, and the
# draws each chain used.
step_scripted(draws, alg, ℓ, params, state, carry) =
    step_each_chain(draws, alg, ℓ, params, state, carry)

function step_each_chain(draws, alg, ℓ, params, state, carry)
    # The names here differ from the enclosing function's locals, which the closure would
    # otherwise capture: `Ops.batch` would find the traced values assigned to them.
    step_chain(shared, fields, start, start_carry) = let source = Walnuts.ScriptedDraws(fields...)
        next, chain_info, next_carry = Walnuts.carried_step(
            source, alg, ℓ, shared, start, start_carry
        )
        (next, map(to_traced, chain_info), next_carry, source.used)
    end
    return batch_chains(step_chain, size(state.θ, 2), params, draws, state, carry)
end

# MCLMC with step halving: the plain steps and the refreshes are batched over the chains, and
# the halving is one loop over all chains, which `Ops.batch` would split into a loop per chain.
function step_scripted(draws, alg::Walnuts.MCLMC, ℓ, params, state, carry)
    alg.max_step_halvings == 0 && return step_each_chain(draws, alg, ℓ, params, state, carry)
    K = size(state.θ, 2)
    first_chain(shared, fields, start_state, g) = let source = Walnuts.ScriptedDraws(fields...)
        (Walnuts.first_step(source, alg, ℓ, shared, start_state, g)..., source.used)
    end
    start, taken, used = batch_chains(first_chain, K, params, draws, state, carry)
    taken = halving_chains(alg, ℓ, params, start, carry, taken)
    finish_chain(shared, fields, last_state, g, step_taken) =
        let source = Walnuts.ScriptedDraws(fields...)
            next, chain_info, next_carry = Walnuts.finish_step(
                source, alg, shared, last_state, g, step_taken
            )
            (next, map(to_traced, chain_info), next_carry, source.used)
        end
    draws = merge(draws, (; used))
    return batch_chains(finish_chain, K, params, draws, state, carry, taken)
end

# `Walnuts.halving_step` of each chain's step `taken` (stacked), as one loop over all chains
# that runs while any of them needs halving. Every chain still halving has halved the same
# number of times, so each pass takes the same number of steps for all chains and keeps the
# results only for those chains.
function halving_chains(alg, ℓ, params, start, g, taken)
    K = size(start.θ, 2)
    d = size(start.θ, 1)
    integrate(shared, from, from_g) =
        Walnuts.isokinetic_step(alg, ℓ, shared.inverse_mass, from, shared.step, from_g)
    halving = Walnuts.needs_halving.(Ref(alg), taken.step_halvings, taken.energy_error, d)
    step_halvings = Walnuts.traced(0)
    num_micro_steps = Walnuts.traced(1)
    @trace track_numbers = false while any(halving)
        step_halvings += 1
        num_micro_steps *= 2
        shared = (; params.inverse_mass, step = params.step_size / num_micro_steps)
        moved, kinetic_change, g_moved = batch_chains(integrate, K, shared, start, g)
        i = Walnuts.traced(1)
        @trace track_numbers = false while i < num_micro_steps
            moved, more_change, g_moved = batch_chains(integrate, K, shared, moved, g_moved)
            kinetic_change = kinetic_change .+ more_change
            i += 1
        end
        redone = (;
            moved, energy_error = kinetic_change .- (moved.logp .- start.logp), g_moved,
            step_halvings, num_steps = taken.num_steps .+ num_micro_steps,
        )
        taken = select_chains(halving, redone, taken)
        halving = halving .&
            Walnuts.needs_halving.(Ref(alg), taken.step_halvings, taken.energy_error, d)
    end
    return taken
end

# `a` where `mask` holds for the chain and `b` elsewhere, leaf by leaf; a number leaf of `a` is
# the same for every chain.
select_chains(mask, a, b) = Walnuts.rebuild_from(
    b, map((x, y) -> ifelse.(chain_mask(mask, y), x, y), Walnuts.leaves(a), Walnuts.leaves(b))
)

chain_mask(mask, y) = reshape(mask, ntuple(_ -> 1, ndims(y) - 1)..., length(mask))

# The arrays `xs` stacked along a new trailing dimension.
stack_traced(xs) = cat((reshape(x, size(x)..., 1) for x in xs)...; dims = ndims(first(xs)) + 1)

end
