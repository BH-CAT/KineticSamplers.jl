module KineticSamplersReactantExt

using ADTypes: AutoReactant
using LogDensityProblems: logdensity_and_gradient
using Random: AbstractRNG
using Reactant: Reactant, Enzyme, ReactantRNG, TracedRArray, TracedRNumber, @allowscalar,
    @compile, @trace
using KineticSamplers: KineticSamplers, batch_chains

# Reactant's bit generator has no 1-bit type, so take the direction from the top bit of a UInt32.
KineticSamplers.draw_direction(rng::ReactantRNG) = rand(rng, UInt32) >= 0x80000000

KineticSamplers.draw_uniform(rng::ReactantRNG, ::Type{TracedRNumber{T}}) where {T} =
    rand(rng, T)

# Matrices created inside a compiled function are row-major, so levels are stored as rows to
# keep each one contiguous; see https://github.com/EnzymeAD/Reactant.jl/issues/3600.
KineticSamplers.level_stack(x::TracedRArray, T, levels) = similar(x, T, (levels, axes(x, 1)))
KineticSamplers.stack_level(stack::TracedRArray, k) = stack[k, :]
KineticSamplers.set_stack_level!(stack::TracedRArray, k, x) = (stack[k, :] = x; nothing)

chain_first(x) = ndims(x) <= 1 ? x : permutedims(x, (ndims(x), 1:(ndims(x) - 1)...))
chain_last(x) = ndims(x) <= 1 ? x : permutedims(x, (2:ndims(x)..., 1))
per_chain(x) = ndims(x) == 0 ? @allowscalar(x[]) : x

to_traced(x::Union{TracedRArray, TracedRNumber}) = x
to_traced(x::Number) = Reactant.promote_to(TracedRNumber{typeof(x)}, x)
to_traced(x::AbstractArray) = Reactant.promote_to(TracedRArray{eltype(x), ndims(x)}, x)

# `x` repeated for `K` chains along a new leading dimension.
repeat_chains(x, K) =
    Reactant.Ops.broadcast_in_dim(to_traced(x), collect(2:(ndims(x) + 1)), [K, size(x)...])

# `shared` is passed as an input rather than captured by the batched function: captured traced
# values break `Ops.batch` inside a traced loop.
function KineticSamplers.batch_chains(f, K, shared, stacked...)
    shared_leaves = KineticSamplers.leaves(shared)
    inputs = TracedRArray[
        [repeat_chains(x, K) for x in shared_leaves];
        [chain_first(x) for x in KineticSamplers.leaves(stacked)]
    ]
    shared_template = KineticSamplers.skeleton(shared)
    template = KineticSamplers.skeleton(stacked)
    # The result's skeleton and the output each of its leaves is, which hold no traced values:
    # `Ops.batch` scans this closure for captured traced values after tracing it. A value in
    # several leaves is one output, as `Ops.batch` returns it only once.
    result = Ref{Any}()
    outputs = Reactant.Ops.batch(inputs, [K]) do args...
        values = Iterators.Stateful(map(per_chain, args))
        own_shared = KineticSamplers.rebuild(shared_template, values)
        value = f(own_shared, KineticSamplers.rebuild(template, values)...)
        value_leaves = KineticSamplers.leaves(value)
        firsts = map(x -> findfirst(y -> y === x, value_leaves), value_leaves)
        kept = unique(firsts)
        result[] = (KineticSamplers.skeleton(value), map(k -> findfirst(==(k), kept), firsts))
        return map(k -> value_leaves[k], Tuple(kept))
    end
    value_skeleton, positions = result[]
    # Leaves that share an output get copies: a traced loop rejects aliased variables.
    batched = map(k -> chain_last(outputs[k]), positions)
    distinct = ntuple(
        i -> any(j -> positions[j] == positions[i], 1:(i - 1)) ? copy(batched[i]) : batched[i],
        length(batched)
    )
    return KineticSamplers.rebuild(value_skeleton, Iterators.Stateful(distinct))
end

# Each chain's random values for one step are drawn outside the batched program, from the
# chain's own generator: random draws inside `Ops.batch` all come from the first element's seed.
function KineticSamplers.step_chains(
        rngs::AbstractVector{<:ReactantRNG{<:TracedRArray}}, ℓ, alg, params, state, carry
    )
    d = size(state.θ, 1)
    num_normals, num_directions, num_uniforms = KineticSamplers.draws_per_step(alg)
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
    next_state, info, next_carry, _ = step_scripted(draws, ℓ, alg, params, state, carry; noise)
    return next_state, info, next_carry
end

# For Langevin MAMS, a function giving each chain's noise for one pass of the batched loop,
# drawn from the chains' generators; `nothing` otherwise.
langevin_noise(rngs, alg, T, d) = nothing
langevin_noise(rngs, alg::KineticSamplers.MAMS, T, d) =
    KineticSamplers.draws_step_noise(alg.refresh) ?
    () -> stack_traced([randn(rng, T, d) for rng in rngs]) : nothing

function KineticSamplers.step_chains(
        sources::AbstractVector{<:KineticSamplers.ScriptedDraws{<:TracedRArray}}, ℓ, alg,
        params, state,
        carry
    )
    steps = shared_steps(sources, alg, Reactant.unwrapped_eltype(state.θ))
    draws = NamedTuple{DRAW_FIELDS}(
        map(name -> stack_traced([getfield(source, name) for source in sources]), DRAW_FIELDS)
    )
    draws = merge(draws, steps)
    state, info, carry, used = step_scripted(draws, ℓ, alg, params, state, carry)
    for (k, source) in enumerate(sources)
        copyto!(source.used, used[:, k])
    end
    return state, info, carry
end

const DRAW_FIELDS = (:normals, :directions, :uniforms, :used)

# The shared numbers of steps of a step's transitions (see `KineticSamplers.step_sources`), as a
# field `steps` holding them for each chain, drawn from the first chain's source; empty without
# them.
shared_steps(sources, alg, T) = (;)

function shared_steps(sources, alg::KineticSamplers.MAMS, T)
    alg.shared_steps && KineticSamplers.random_step_count(alg.refresh) || return (;)
    uniforms = shared_uniforms(first(sources), T, alg.thin)
    return (; steps = stack_traced([uniforms for _ in sources]))
end

shared_uniforms(rng::ReactantRNG, T, n) = rand(rng, T, n)

function shared_uniforms(source::KineticSamplers.ScriptedDraws, T, n)
    uniforms = similar(source.uniforms, T, n)
    for j in 1:n
        @allowscalar uniforms[j] = KineticSamplers.draw_uniform(source, TracedRNumber{T})
    end
    return uniforms
end

# A chain's source of draws from its fields of the stacked draws.
function chain_source(fields)
    source =
        KineticSamplers.ScriptedDraws(
        fields.normals, fields.directions, fields.uniforms,
        fields.used
    )
    haskey(fields, :steps) && return KineticSamplers.SharedSteps(source, fields.steps)
    haskey(fields, :noise) && return NoiseSource(source, fields.noise)
    return source
end

draws_used(source::KineticSamplers.ScriptedDraws) = source.used
draws_used(source::KineticSamplers.SharedSteps) = draws_used(source.source)

"""
A chain's draws from `source`, with `noise` the noise of its next partial refresh.
"""
struct NoiseSource{S, N}
    source::S
    noise::N
end

draws_used(source::NoiseSource) = draws_used(source.source)
KineticSamplers.draw_noise(s::NoiseSource, θ, take) = s.noise
KineticSamplers.draw_momentum(s::NoiseSource, θ) = KineticSamplers.draw_momentum(s.source, θ)
KineticSamplers.masked_momentum(s::NoiseSource, θ, take) =
    KineticSamplers.masked_momentum(s.source, θ, take)
KineticSamplers.draw_uniform(s::NoiseSource, ::Type{T}) where {T} =
    KineticSamplers.draw_uniform(s.source, T)
KineticSamplers.masked_uniform(s::NoiseSource, ::Type{T}, take) where {T} =
    KineticSamplers.masked_uniform(s.source, T, take)

# One step of each chain, chain `k` reading its draws from the last dimension of the fields
# of `draws`, which are those of a `ScriptedDraws`. Returns the state, info and carry, and the
# draws each chain used.
step_scripted(draws, ℓ, alg, params, state, carry; noise = nothing) =
    step_scripted(KineticSamplers.stepping_style(alg), draws, ℓ, alg, params, state, carry; noise)

step_scripted(::KineticSamplers.OnePieceStep, draws, ℓ, alg, params, state, carry; noise) =
    step_each_chain(draws, ℓ, alg, params, state, carry)

function step_each_chain(draws, ℓ, alg, params, state, carry)
    # The names here differ from the enclosing function's locals, which the closure would
    # otherwise capture: `Ops.batch` would find the traced values assigned to them.
    step_chain(shared, fields, start, start_carry) = let source = chain_source(fields)
        next, chain_info, next_carry = KineticSamplers.carried_step(
            source, ℓ, alg, shared, start, start_carry
        )
        (next, map(to_traced, chain_info), next_carry, draws_used(source))
    end
    return batch_chains(step_chain, size(state.θ, 2), params, draws, state, carry)
end

# A sampler with `LoopedStep` stepping (see `KineticSamplers.carried_step`): its start, each
# advance and its finish are batched over the chains, and the advances are one loop over all
# chains that runs until none is advancing, in which a chain that has stopped keeps its step in
# progress.
function step_scripted(::KineticSamplers.LoopedStep, draws, ℓ, alg, params, state, carry; noise)
    K = size(state.θ, 2)
    start_chain(shared, fields, from, from_carry) = let source = chain_source(fields)
        (
            KineticSamplers.start_step(source, ℓ, alg, shared, from, from_carry),
            draws_used(source),
        )
    end
    m, used = batch_chains(start_chain, K, params, draws, state, carry)
    if KineticSamplers.may_advance(alg)
        advancing_chain(shared, step) = KineticSamplers.advancing(alg, step)
        advance_chain(shared, fields, step) = let source = chain_source(fields)
            (KineticSamplers.advance_step(source, ℓ, alg, shared, step), draws_used(source))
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
        next, chain_info, next_carry = KineticSamplers.finish_step(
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

KineticSamplers.masked_momentum(rng::ReactantRNG, θ, take) =
    masked_draw(r -> KineticSamplers.draw_momentum(r, θ), rng, take)
KineticSamplers.masked_uniform(rng::ReactantRNG, ::Type{T}, take) where {T} =
    masked_draw(r -> KineticSamplers.draw_uniform(r, T), rng, take)

# `a` where `mask` holds for the chain and `b` elsewhere, leaf by leaf; a number leaf of `a` is
# the same for every chain.
select_chains(mask, a, b) = KineticSamplers.rebuild_from(
    b,
    map(
        (x, y) -> ifelse.(chain_mask(mask, y), x, y), KineticSamplers.leaves(a),
        KineticSamplers.leaves(b)
    )
)

chain_mask(mask, y) = reshape(mask, ntuple(_ -> 1, ndims(y) - 1)..., length(mask))

# Arrays and numbers moved to the device leaf by leaf, keeping those already there: `to_rarray`
# copies arrays that are.
device(x) = all(on_device, KineticSamplers.leaves(x)) ? x :
    KineticSamplers.rebuild_from(x, map(device_leaf, KineticSamplers.leaves(x)))

device_leaf(x) = on_device(x) ? x : Reactant.to_rarray(x; track_numbers = Number)

on_device(x) = x isa Union{Reactant.ConcreteRArray, Reactant.ConcreteRNumber}

# What a compiled program depends on in its arguments: their types and array shapes.
signature(rngs::AbstractVector{<:ReactantRNG}) =
    (typeof(rngs), map(rng -> size(rng.seed), rngs))
signature(x) = (typeof(x), map(size, KineticSamplers.leaves(x)))

# The program for `key`, compiled by `compile()` the first time it is needed and then kept in
# the target.
compiled!(compile, target, key) = get!(compile, target.programs, key)

KineticSamplers.backend_rngs(::AutoReactant, rngs) = map(device_rng, rngs)

function device_rng(rng::ReactantRNG)
    rng.seed isa Reactant.ConcreteRArray && return rng
    throw(
        ArgumentError(
            "with the backend AutoReactant a ReactantRNG must have its seed on the device"
        )
    )
end

device_rng(rng::AbstractRNG) = ReactantRNG(Reactant.to_rarray(rand(rng, UInt64, 2)))

# Device generators of the types `backend_rngs` gives for `rngs`, without advancing `rngs`.
compile_rngs(backend, rngs) =
    KineticSamplers.backend_rngs(backend, map(rng -> rng isa ReactantRNG ? rng : copy(rng), rngs))

KineticSamplers.check_traceable(rngs, ::Reactant.ConcreteRArray) = throw(
    ArgumentError("step! on device arrays runs only inside Reactant.@compile; outside it, call step")
)

KineticSamplers.check_traceable(rngs, ::TracedRArray) = throw(
    ArgumentError(
        "inside Reactant.@compile, step! needs a ReactantRNG per chain: the draws of a host " *
            "generator would be fixed when the program compiles"
    )
)
KineticSamplers.check_traceable(::AbstractVector{<:ReactantRNG}, ::TracedRArray) = nothing

KineticSamplers.saved_generator(rng::ReactantRNG) =
    KineticSamplers.SavedDeviceRNG(Array(rng.seed), rng.algorithm)

function KineticSamplers.restore_generator!(
        rng::ReactantRNG, saved::KineticSamplers.SavedDeviceRNG
    )
    copyto!(rng.seed, saved.seed)
    return rng
end

KineticSamplers.restored_generator(saved::KineticSamplers.SavedDeviceRNG) =
    ReactantRNG(Reactant.to_rarray(saved.seed), saved.algorithm)

KineticSamplers.host_leaf(x::Reactant.ConcreteRNumber) = Reactant.to_number(x)

function KineticSamplers.start_chains(backend::AutoReactant, rngs, target, alg, Θ)
    rngs = KineticSamplers.backend_rngs(backend, rngs)
    args = (rngs, device(Θ))
    key = (:start, alg, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        chains_at(rngs, Θ) = KineticSamplers.init_chains(rngs, ℓ, alg, Θ)
        @compile chains_at(args...)
    end
    return program(args...)
end

# The program writes the new positions into the memory of `chains` with `copyto!`, so it donates
# them and reuses their memory.
function KineticSamplers.reposition_backend_chains!(::AutoReactant, target, chains, Θ)
    args = (device(chains), device(Θ))
    key = (:reposition, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        function reposition!(chains, Θ)
            KineticSamplers.reposition_chains!(ℓ, chains, Θ)
            return nothing
        end
        @compile reposition!(args...)
    end
    program(args...)
    return first(args)
end

# The program writes the restarted chains into the memory of `chains` with `copyto!`, so it
# donates them and reuses their memory.
function KineticSamplers.restart_backend_chains!(backend::AutoReactant, rngs, target, alg, chains, Θ)
    args = (KineticSamplers.backend_rngs(backend, rngs), device(chains), device(Θ))
    restart_program(target, alg, args)(args...)
    return args[2]
end

KineticSamplers.compile_restart(backend::AutoReactant, rngs, target, alg, chains, Θ) =
    restart_program(target, alg, (compile_rngs(backend, rngs), device(chains), device(Θ)))

function restart_program(target, alg, args)
    key = (:restart, alg, map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        function restart!(rngs, chains, Θ)
            KineticSamplers.restart_chains!(rngs, ℓ, alg, chains, Θ)
            return nothing
        end
        @compile restart!(args...)
    end
end

function KineticSamplers.run_chains(backend::AutoReactant, rngs, target, alg, params, chains, n)
    rngs = KineticSamplers.backend_rngs(backend, rngs)
    args = (rngs, device(params), device(chains))
    key = (:run, alg, n, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        block(rngs, params, chains) = KineticSamplers.run(rngs, ℓ, alg, params, chains, n)
        @compile block(args...)
    end
    return program(args...)
end

# The block writes its results into the memory of `chains` and `trace` with `copyto!`, so the
# compiled program donates them and reuses their memory for its outputs.
function KineticSamplers.run_block_chains(
        backend::AutoReactant, rngs, target, alg, params, chains, trace, n, recorder
    )
    args = block_args(backend, KineticSamplers.backend_rngs(backend, rngs), alg, params, chains, trace, n, recorder)
    block_program(target, alg, n, args)(args...)
    return args[3], args[4]
end

function KineticSamplers.compile_block(
        backend::AutoReactant, rngs, target, alg, params, chains, trace, n, recorder
    )
    args = block_args(backend, compile_rngs(backend, rngs), alg, params, chains, trace, n, recorder)
    return block_program(target, alg, n, args)
end

function block_args(backend, rngs, alg, params, chains, trace, n, recorder)
    params, chains, recorder = device(params), device(chains), device(recorder)
    if isnothing(trace)
        trace = KineticSamplers.block_trace(backend, recorder, alg, chains, n, params)
    end
    return (rngs, params, chains, trace, recorder)
end

function block_program(target, alg, n, args)
    key = (:block, alg, n, map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        function block!(rngs, params, chains, trace, recorder)
            next, next_trace =
                KineticSamplers.run_recorded(rngs, ℓ, alg, params, chains, n, recorder)
            foreach(copyto!, KineticSamplers.leaves(chains), KineticSamplers.leaves(next))
            foreach(copyto!, KineticSamplers.leaves(trace), KineticSamplers.leaves(next_trace))
            return nothing
        end
        @compile block!(args...)
    end
end

function KineticSamplers.block_trace(::AutoReactant, recorder, alg, chains, n, params)
    params, recorder = device(params), device(recorder)
    Θ = Array{Reactant.unwrapped_eltype(chains.state.θ)}(undef, size(chains.state.θ))
    return device(KineticSamplers.chains_trace(recorder, alg, Θ, n, params))
end

KineticSamplers.to_backend(::AutoReactant, x) = device(x)

function KineticSamplers.curvature_coefficients(
        ::AutoReactant, target, inverse_mass, X, start, iterations
    )
    args = (device(X), device(start), device(inverse_mass))
    return map(host_array, curvature_program(target, iterations, args)(args...))
end

KineticSamplers.compile_curvature(::AutoReactant, target, inverse_mass, X, start, iterations) =
    curvature_program(target, iterations, (device(X), device(start), device(inverse_mass)))

function curvature_program(target, iterations, args)
    key = (:curvature, iterations, map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        mode = KineticSamplers.forward_mode(target.backend)
        coefficients(X, start, inverse_mass) = KineticSamplers.lanczos_coefficients(
            whitened_hessian(ℓ, mode, inverse_mass, X), start, iterations
        )
        @compile coefficients(args...)
    end
end

# `Array` of a reshaped device array compiles a new program on every call, so the reshape is
# undone on the host.
host_array(x::Base.ReshapedArray) = reshape(Array(parent(x)), size(x))
host_array(x) = Array(x)

# The function `V ->` the matrix whose column `p` is `Lᵀ H(x_p) L V[:, p]` (see
# `KineticSamplers.whitened_hessian_products`), with the products of all columns batched.
whitened_hessian(ℓ, mode, inverse_mass, X) = function (V)
    U = KineticSamplers.unwhitened(inverse_mass, V)
    HU = batch_chains((_, x, u) -> hessian_product(ℓ, mode, x, u), size(X, 2), (;), X, U)
    return KineticSamplers.whitened(inverse_mass, -HU)
end

function KineticSamplers.negative_hessian_products(::AutoReactant, target)
    return function (θ, V)
        args = (device(θ), device(V))
        return Array(hessian_products_program(target, args)(args...))
    end
end

KineticSamplers.compile_hessian_products(::AutoReactant, target, θ, V) =
    hessian_products_program(target, (device(θ), device(V)))

function hessian_products_program(target, args)
    key = (:hvp, map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        mode = KineticSamplers.forward_mode(target.backend)
        negative_products(θ, V) = -batch_chains(
            (shared, v) -> hessian_product(ℓ, mode, shared.θ, v), size(V, 2), (; θ), V
        )
        @compile negative_products(args...)
    end
end

function KineticSamplers.forward_mode(backend::AutoReactant)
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
    KineticSamplers.has_hessian_vector_product(ℓ) &&
        return last(KineticSamplers.logdensity_and_hessian_vector_product(ℓ, x, u))
    gradient_at(θ) = last(logdensity_and_gradient(ℓ, θ))
    return only(Enzyme.autodiff(mode, gradient_at, Enzyme.Duplicated(x, u)))
end

# The arrays `xs` stacked along a new trailing dimension.
stack_traced(xs) = cat((reshape(x, size(x)..., 1) for x in xs)...; dims = ndims(first(xs)) + 1)

end
