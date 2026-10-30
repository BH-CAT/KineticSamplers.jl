module WalnutsReactantExt

using ADTypes: AutoReactant
using LogDensityProblems: logdensity_and_gradient
using Random: AbstractRNG
using Reactant: Reactant, Enzyme, ReactantRNG, TracedRArray, TracedRNumber, @allowscalar,
    @compile, @trace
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
    # The result's skeleton and the output each of its leaves is, which hold no traced values:
    # `Ops.batch` scans this closure for captured traced values after tracing it. A value in
    # several leaves is one output, as `Ops.batch` returns it only once.
    result = Ref{Any}()
    outputs = Reactant.Ops.batch(inputs, [K]) do args...
        values = Iterators.Stateful(map(per_chain, args))
        own_shared = Walnuts.rebuild(shared_template, values)
        value = f(own_shared, Walnuts.rebuild(template, values)...)
        value_leaves = Walnuts.leaves(value)
        firsts = map(x -> findfirst(y -> y === x, value_leaves), value_leaves)
        kept = unique(firsts)
        result[] = (Walnuts.skeleton(value), map(k -> findfirst(==(k), kept), firsts))
        return map(k -> value_leaves[k], Tuple(kept))
    end
    value_skeleton, positions = result[]
    # Leaves that share an output get copies: a traced loop rejects aliased variables.
    batched = map(k -> chain_last(outputs[k]), positions)
    distinct = ntuple(
        i -> any(j -> positions[j] == positions[i], 1:(i - 1)) ? copy(batched[i]) : batched[i],
        length(batched)
    )
    return Walnuts.rebuild(value_skeleton, Iterators.Stateful(distinct))
end

# Each chain's random values for one step are drawn outside the batched program, from the
# chain's own generator: random draws inside `Ops.batch` all come from the first element's seed.
function Walnuts.step_chains(
        rngs::AbstractVector{<:ReactantRNG{<:TracedRArray}}, alg, ℓ, params, state, carry
    )
    d = size(state.θ, 1)
    num_normals, num_directions, num_uniforms = Walnuts.draws_per_step(alg)
    T = Reactant.unwrapped_eltype(state.θ)
    steps = shared_steps(rngs, alg, T)
    normals = [randn(rng, T, d, num_normals) for rng in rngs]
    directions = [rand(rng, UInt32, max(num_directions, 1)) .>= 0x80000000 for rng in rngs]
    uniforms = [rand(rng, T, max(num_uniforms, 1)) for rng in rngs]
    used = fill!(similar(state.θ, Int, (3, length(rngs))), 0)
    draws = (;
        normals = stack_traced(normals), directions = stack_traced(directions),
        uniforms = stack_traced(uniforms), used, steps...,
    )
    noise = langevin_noise(rngs, alg, T, d)
    next_state, info, next_carry, _ = step_scripted(draws, alg, ℓ, params, state, carry; noise)
    return next_state, info, next_carry
end

# For Langevin MAMS, a function giving each chain's noise for one pass of the batched loop,
# drawn from the chains' generators; `nothing` otherwise.
langevin_noise(rngs, alg, T, d) = nothing
langevin_noise(rngs, alg::Walnuts.MAMS, T, d) = alg.refresh === :langevin ?
    () -> stack_traced([randn(rng, T, d) for rng in rngs]) : nothing

function Walnuts.step_chains(
        sources::AbstractVector{<:Walnuts.ScriptedDraws{<:TracedRArray}}, alg, ℓ, params, state,
        carry
    )
    steps = shared_steps(sources, alg, Reactant.unwrapped_eltype(state.θ))
    draws = NamedTuple{DRAW_FIELDS}(
        map(name -> stack_traced([getfield(source, name) for source in sources]), DRAW_FIELDS)
    )
    draws = merge(draws, steps)
    state, info, carry, used = step_scripted(draws, alg, ℓ, params, state, carry)
    for (k, source) in enumerate(sources)
        copyto!(source.used, used[:, k])
    end
    return state, info, carry
end

const DRAW_FIELDS = (:normals, :directions, :uniforms, :used)

# The shared numbers of steps of a step's transitions (see `Walnuts.step_sources`), as a field
# `steps` holding them for each chain, drawn from the first chain's source; empty without them.
shared_steps(sources, alg, T) = (;)

function shared_steps(sources, alg::Walnuts.MAMS, T)
    alg.shared_steps && alg.refresh === :full || return (;)
    uniforms = shared_uniforms(first(sources), T, alg.thin)
    return (; steps = stack_traced([uniforms for _ in sources]))
end

shared_uniforms(rng::ReactantRNG, T, n) = rand(rng, T, n)

function shared_uniforms(source::Walnuts.ScriptedDraws, T, n)
    uniforms = similar(source.uniforms, T, n)
    for j in 1:n
        @allowscalar uniforms[j] = Walnuts.draw_uniform(source, TracedRNumber{T})
    end
    return uniforms
end

# A chain's source of draws from its fields of the stacked draws.
function chain_source(fields)
    source = Walnuts.ScriptedDraws(fields.normals, fields.directions, fields.uniforms, fields.used)
    haskey(fields, :steps) && return Walnuts.SharedSteps(source, fields.steps)
    haskey(fields, :noise) && return NoiseSource(source, fields.noise)
    return source
end

draws_used(source::Walnuts.ScriptedDraws) = source.used
draws_used(source::Walnuts.SharedSteps) = draws_used(source.source)

"""
A chain's draws from `source`, with `noise` the noise of its next partial refresh.
"""
struct NoiseSource{S, N}
    source::S
    noise::N
end

draws_used(source::NoiseSource) = draws_used(source.source)
Walnuts.draw_noise(s::NoiseSource, θ, take) = s.noise
Walnuts.draw_momentum(s::NoiseSource, θ) = Walnuts.draw_momentum(s.source, θ)
Walnuts.masked_momentum(s::NoiseSource, θ, take) = Walnuts.masked_momentum(s.source, θ, take)
Walnuts.draw_uniform(s::NoiseSource, ::Type{T}) where {T} = Walnuts.draw_uniform(s.source, T)
Walnuts.masked_uniform(s::NoiseSource, ::Type{T}, take) where {T} =
    Walnuts.masked_uniform(s.source, T, take)

# One step of each chain, chain `k` reading its draws from the last dimension of the fields
# of `draws`, which are those of a `ScriptedDraws`. Returns the state, info and carry, and the
# draws each chain used.
step_scripted(draws, alg, ℓ, params, state, carry; noise = nothing) =
    step_each_chain(draws, alg, ℓ, params, state, carry)

function step_each_chain(draws, alg, ℓ, params, state, carry)
    # The names here differ from the enclosing function's locals, which the closure would
    # otherwise capture: `Ops.batch` would find the traced values assigned to them.
    step_chain(shared, fields, start, start_carry) = let source = chain_source(fields)
        next, chain_info, next_carry = Walnuts.carried_step(
            source, alg, ℓ, shared, start, start_carry
        )
        (next, map(to_traced, chain_info), next_carry, draws_used(source))
    end
    return batch_chains(step_chain, size(state.θ, 2), params, draws, state, carry)
end

# A sampler stepped by the loop of `Walnuts.carried_step`: its start, each advance and its
# finish are batched over the chains, and the advances are one loop over all chains that runs
# until none is advancing, in which a chain that has stopped keeps its step in progress.
function step_scripted(draws, alg::Walnuts.StepMachine, ℓ, params, state, carry; noise = nothing)
    K = size(state.θ, 2)
    start_chain(shared, fields, from, from_carry) = let source = chain_source(fields)
        (Walnuts.start_step(source, alg, ℓ, shared, from, from_carry), draws_used(source))
    end
    m, used = batch_chains(start_chain, K, params, draws, state, carry)
    if Walnuts.may_advance(alg)
        advancing_chain(shared, step) = Walnuts.advancing(alg, step)
        advance_chain(shared, fields, step) = let source = chain_source(fields)
            (Walnuts.advance_step(source, alg, ℓ, shared, step), draws_used(source))
        end
        running = batch_chains(advancing_chain, K, params, m)
        @trace track_numbers = false while any(running)
            fresh = isnothing(noise) ? (;) : (; noise = noise())
            advanced = batch_chains(advance_chain, K, params, merge(draws, (; used), fresh), m)
            m, used = select_chains(running, advanced, (m, used))
            running = batch_chains(advancing_chain, K, params, m)
        end
    end
    finish_chain(shared, fields, from, from_carry, step) =
        let source = chain_source(fields)
            next, chain_info, next_carry = Walnuts.finish_step(
                source, alg, shared, from, from_carry, step
            )
            (next, map(to_traced, chain_info), next_carry, draws_used(source))
        end
    draws = merge(draws, (; used))
    return batch_chains(finish_chain, K, params, draws, state, carry, m)
end

# A draw from `rng` after which its state has advanced only where `take` holds.
function masked_draw(draw, rng, take)
    seed = copy(rng.seed)
    value = draw(rng)
    copyto!(rng.seed, ifelse.(take, rng.seed, seed))
    return value
end

Walnuts.masked_momentum(rng::ReactantRNG, θ, take) =
    masked_draw(r -> Walnuts.draw_momentum(r, θ), rng, take)
Walnuts.masked_uniform(rng::ReactantRNG, ::Type{T}, take) where {T} =
    masked_draw(r -> Walnuts.draw_uniform(r, T), rng, take)

# `a` where `mask` holds for the chain and `b` elsewhere, leaf by leaf; a number leaf of `a` is
# the same for every chain.
select_chains(mask, a, b) = Walnuts.rebuild_from(
    b, map((x, y) -> ifelse.(chain_mask(mask, y), x, y), Walnuts.leaves(a), Walnuts.leaves(b))
)

chain_mask(mask, y) = reshape(mask, ntuple(_ -> 1, ndims(y) - 1)..., length(mask))

# Arrays and numbers moved to the device leaf by leaf, keeping those already there: `to_rarray`
# copies arrays that are.
device(x) = all(on_device, Walnuts.leaves(x)) ? x :
    Walnuts.rebuild_from(x, map(device_leaf, Walnuts.leaves(x)))

device_leaf(x) = on_device(x) ? x : Reactant.to_rarray(x; track_numbers = Number)

on_device(x) = x isa Union{Reactant.ConcreteRArray, Reactant.ConcreteRNumber}

# What a compiled program depends on in its arguments: their types and array shapes.
signature(rngs::AbstractVector{<:ReactantRNG}) =
    (typeof(rngs), map(rng -> size(rng.seed), rngs))
signature(x) = (typeof(x), map(size, Walnuts.leaves(x)))

# The program for `key`, compiled by `compile()` the first time it is needed and then kept in
# the target.
compiled!(compile, target, key) = get!(compile, target.programs, key)

Walnuts.backend_rngs(::AutoReactant, rngs) = map(device_rng, rngs)

function device_rng(rng::ReactantRNG)
    rng.seed isa Reactant.ConcreteRArray && return rng
    throw(
        ArgumentError(
            "with the backend AutoReactant a ReactantRNG must have its seed on the device"
        )
    )
end

device_rng(rng::AbstractRNG) = ReactantRNG(Reactant.to_rarray(rand(rng, UInt64, 2)))

function Walnuts.start_chains(backend::AutoReactant, target, alg, Θ, rngs)
    rngs = isnothing(rngs) ? nothing : Walnuts.backend_rngs(backend, rngs)
    args = (rngs, device(Θ))
    key = (:start, alg, isnothing(rngs) ? nothing : signature(rngs), signature(args[2]))
    program = compiled!(target, key) do
        ℓ = target.ℓ
        chains_at(rngs, Θ) = Walnuts.init_chains(alg, ℓ, Θ; rngs)
        @compile chains_at(args...)
    end
    return program(args...)
end

function Walnuts.run_chains(backend::AutoReactant, target, rngs, alg, params, chains, n)
    rngs = Walnuts.backend_rngs(backend, rngs)
    args = (rngs, device(params), device(chains))
    key = (:run, alg, n, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        block(rngs, params, chains) = Walnuts.run(rngs, alg, ℓ, params, chains, n)
        @compile block(args...)
    end
    return program(args...)
end

# The block writes its results into the memory of `chains` and `trace` with `copyto!`, so the
# compiled program donates them and reuses their memory for its outputs.
function Walnuts.run_block_chains(
        backend::AutoReactant, target, rngs, alg, params, chains, trace, n, recorder
    )
    rngs = Walnuts.backend_rngs(backend, rngs)
    params, chains, recorder = device(params), device(chains), device(recorder)
    if isnothing(trace)
        Θ = Array{Reactant.unwrapped_eltype(chains.state.θ)}(undef, size(chains.state.θ))
        trace = device(Walnuts.chains_trace(recorder, alg, Θ, n, params))
    end
    args = (rngs, params, chains, trace, recorder)
    key = (:block, alg, n, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        function block!(rngs, params, chains, trace, recorder)
            next, next_trace = Walnuts.run_recorded(rngs, alg, ℓ, params, chains, n, recorder)
            foreach(copyto!, Walnuts.leaves(chains), Walnuts.leaves(next))
            foreach(copyto!, Walnuts.leaves(trace), Walnuts.leaves(next_trace))
            return nothing
        end
        @compile block!(args...)
    end
    program(args...)
    return chains, trace
end

Walnuts.to_backend(::AutoReactant, x) = device(x)

function Walnuts.curvature_coefficients(
        ::AutoReactant, target, inverse_mass, X, start, iterations
    )
    args = (device(X), device(start), device(inverse_mass))
    key = (:curvature, iterations, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        mode = Walnuts.forward_mode(target.backend)
        coefficients(X, start, inverse_mass) = Walnuts.lanczos_coefficients(
            whitened_hessian(ℓ, mode, inverse_mass, X), start, iterations
        )
        @compile coefficients(args...)
    end
    return map(host_array, program(args...))
end

# `Array` of a reshaped device array compiles a new program on every call, so the reshape is
# undone on the host.
host_array(x::Base.ReshapedArray) = reshape(Array(parent(x)), size(x))
host_array(x) = Array(x)

# The function `V ->` the matrix whose column `p` is `Lᵀ H(x_p) L V[:, p]` (see
# `Walnuts.whitened_hessian_products`), with the products of all columns batched.
whitened_hessian(ℓ, mode, inverse_mass, X) = function (V)
    U = Walnuts.unwhitened(inverse_mass, V)
    HU = batch_chains((_, x, u) -> hessian_product(ℓ, mode, x, u), size(X, 2), (;), X, U)
    return Walnuts.whitened(inverse_mass, -HU)
end

function Walnuts.negative_hessian_products(::AutoReactant, target)
    ℓ = target.ℓ
    return function (θ, V)
        args = (device(θ), device(V))
        key = (:hvp, map(signature, args)...)
        program = compiled!(target, key) do
            mode = Walnuts.forward_mode(target.backend)
            negative_products(θ, V) = -batch_chains(
                (shared, v) -> hessian_product(ℓ, mode, shared.θ, v), size(V, 2), (; θ), V
            )
            @compile negative_products(args...)
        end
        return Array(program(args...))
    end
end

function Walnuts.forward_mode(backend::AutoReactant)
    mode = backend.mode.mode
    isnothing(mode) && return Enzyme.Forward
    mode isa Enzyme.ForwardMode || throw(
        ArgumentError(
            "the mode of the AutoEnzyme of $backend differentiates the gradient in " *
                "Hessian-vector products and must be a forward mode, got $mode"
        )
    )
    return mode
end

# The product of the Hessian of the log density at `x` with `u`: the log density's own, or
# forward-mode differentiation in `mode` of its gradient.
function hessian_product(ℓ, mode, x, u)
    Walnuts.has_hessian_vector_product(ℓ) &&
        return last(Walnuts.logdensity_and_hessian_vector_product(ℓ, x, u))
    gradient_at(θ) = last(logdensity_and_gradient(ℓ, θ))
    return only(Enzyme.autodiff(mode, gradient_at, Enzyme.Duplicated(x, u)))
end

# The arrays `xs` stacked along a new trailing dimension.
stack_traced(xs) = cat((reshape(x, size(x)..., 1) for x in xs)...; dims = ndims(first(xs)) + 1)

end
