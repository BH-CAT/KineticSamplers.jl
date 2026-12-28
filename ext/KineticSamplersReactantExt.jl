module KineticSamplersReactantExt

using ADTypes: AutoReactant
using LogDensityProblems: logdensity_and_gradient
using Random: AbstractRNG, Xoshiro
using Reactant: Reactant, Enzyme, ReactantRNG, Sharding, TracedRArray, TracedRNumber,
    @allowscalar, @compile, @trace
using KineticSamplers: KineticSamplers, batch_chains

# Reactant's bit generator has no 1-bit type, so take the direction from the top bit of a UInt32.
KineticSamplers.draw_direction(rng::ReactantRNG) = rand(rng, UInt32) >= 0x80000000

KineticSamplers.draw_uniform(rng::ReactantRNG, ::Type{TracedRNumber{T}}) where {T} =
    rand(rng, T)

# Arrays created inside a compiled function are row-major, so the levels are the leading
# dimension to keep each one contiguous; see https://github.com/EnzymeAD/Reactant.jl/issues/3600.
KineticSamplers.levels_like(a::TracedRArray, T, levels) =
    KineticSamplers.similar_axes(axs -> (levels, axs...), a, T)
KineticSamplers.level(s::TracedRArray, k) = s[k, ntuple(_ -> Colon(), ndims(s) - 1)...]
KineticSamplers.set_level!(s::TracedRArray, k, a) =
    (s[k, ntuple(_ -> Colon(), ndims(s) - 1)...] = a; nothing)

chain_first(x) = ndims(x) <= 1 ? x : permutedims(x, (ndims(x), 1:(ndims(x) - 1)...))
chain_last(x) = ndims(x) <= 1 ? x : permutedims(x, (2:ndims(x)..., 1))
per_chain(x) = ndims(x) == 0 ? @allowscalar(x[]) : x

to_traced(x::Union{TracedRArray, TracedRNumber}) = x
to_traced(x::Number) = Reactant.promote_to(TracedRNumber{typeof(x)}, x)
to_traced(x::AbstractArray) = Reactant.promote_to(TracedRArray{eltype(x), ndims(x)}, x)

KineticSamplers.value_eltype(x::Union{TracedRArray, TracedRNumber}) = Reactant.unwrapped_eltype(x)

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
        own_shared, rest = KineticSamplers.rebuild(shared_template, map(per_chain, args))
        value = f(own_shared, first(KineticSamplers.rebuild(template, rest))...)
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
    return first(KineticSamplers.rebuild(value_skeleton, distinct))
end

# Each chain's random values for one step are drawn outside the batched program, from the
# chain's own generator: random draws inside `Ops.batch` all come from the first element's seed.
function KineticSamplers.step_chains!(
        rngs::AbstractVector{<:ReactantRNG{<:TracedRArray}}, state, ℓ, kernel
    )
    T = Reactant.unwrapped_eltype(state.logp)
    steps = shared_steps(rngs, kernel.alg, T)
    sources = [drawn_ahead(rng, kernel.alg, T, state.θ) for rng in rngs]
    noise = langevin_noise(rngs, kernel.alg, T, state.θ)
    info, _ = step_drawn!(sources, steps, state, ℓ, kernel; noise)
    return info
end

function KineticSamplers.step_chains!(
        sources::AbstractVector{<:KineticSamplers.ScriptedDraws{<:Any, <:TracedRArray}}, state, ℓ,
        kernel
    )
    steps = shared_steps(sources, kernel.alg, Reactant.unwrapped_eltype(state.logp))
    info, used = step_drawn!(sources, steps, state, ℓ, kernel)
    foreach((source, k) -> copyto!(source.used, used[:, k]), sources, axes(used, 2))
    return info
end

# The most random values one step of `alg` takes (see `KineticSamplers.draws_per_step`) for one
# of the chains at `Θ`, drawn from `rng`.
function drawn_ahead(rng, alg, T, Θ)
    num_normals, num_directions, num_uniforms = KineticSamplers.draws_per_step(alg)
    normals = KineticSamplers.map_arrays(a -> randn(rng, T, Base.front(size(a))..., num_normals), Θ)
    directions = rand(rng, UInt32, max(num_directions, 1)) .>= 0x80000000
    uniforms = rand(rng, T, max(num_uniforms, 1))
    used = fill!(similar(uniforms, Int, 3), 0)
    return KineticSamplers.ScriptedDraws(normals, directions, uniforms, used)
end

# One step of the chains of `state`, chain `k` drawing from `sources[k]`, written into
# `state`; returns the info and the draws each chain used.
function step_drawn!(sources, steps, state, ℓ, kernel; noise = nothing)
    stacked(name) = stack_traced([getfield(source, name) for source in sources])
    draws = (;
        normals = stacked(:normals), directions = stacked(:directions),
        uniforms = stacked(:uniforms), used = stacked(:used), steps...,
    )
    next, info, used = step_scripted(draws, ℓ, kernel.alg, kernel.params, state; noise)
    KineticSamplers.assign_leaves!(state, next)
    return info, used
end

# For Langevin MAMS, a function giving each chain's noise for one pass of the batched loop,
# drawn from the chains' generators; `nothing` otherwise.
langevin_noise(rngs, alg, T, Θ) = nothing
langevin_noise(rngs, alg::KineticSamplers.MAMS, T, Θ) =
    KineticSamplers.draws_step_noise(alg.refresh) ? () -> stack_traced(
        [KineticSamplers.map_arrays(a -> randn(rng, T, Base.front(size(a))...), Θ) for rng in rngs]
    ) : nothing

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
# of `draws`, which are those of a `ScriptedDraws`. Returns the new state and info, and the
# draws each chain used.
step_scripted(draws, ℓ, alg, params, state; noise = nothing) =
    step_scripted(KineticSamplers.stepping_style(alg), draws, ℓ, alg, params, state; noise)

function step_scripted(::KineticSamplers.WholeStep, draws, ℓ, alg, params, state; noise)
    # The names here differ from the enclosing function's locals, which the closure would
    # otherwise capture: `Ops.batch` would find the traced values assigned to them.
    step_chain(shared, fields, start) = let source = chain_source(fields)
        chain = in_place_form(start)
        chain_info = KineticSamplers.step_single!(
            source, chain, ℓ, KineticSamplers.KineticKernel(alg, shared)
        )
        (KineticSamplers.scalar_leaves(chain), map(to_traced, chain_info), draws_used(source))
    end
    return batch_chains(step_chain, KineticSamplers.chain_count(state.θ), params, draws, state)
end

# A chain's state as `step_single!` writes it: its numbers as 0-dimensional arrays.
in_place_form(chain) = KineticSamplers.rebuild_from(
    chain, map(x -> x isa Number ? KineticSamplers.zero_dim(x, chain.θ) : x, KineticSamplers.leaves(chain))
)

# A sampler with `SplitStep` stepping (see `KineticSamplers.step_single!`): its start, each
# advance and its finish are batched over the chains, and the advances are one loop over all
# chains that runs until none is advancing, in which a chain that has stopped keeps its step in
# progress.
function step_scripted(::KineticSamplers.SplitStep, draws, ℓ, alg, params, state; noise)
    K = KineticSamplers.chain_count(state.θ)
    start_chain(shared, fields, from) = let source = chain_source(fields)
        (KineticSamplers.start_step(source, ℓ, alg, shared, from), draws_used(source))
    end
    m, used = batch_chains(start_chain, K, params, draws, state)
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
    finish_chain(shared, fields, from, step) = let source = chain_source(fields)
        next, chain_info = KineticSamplers.finish_step(source, alg, shared, from, step)
        (next, map(to_traced, chain_info), draws_used(source))
    end
    draws = merge(draws, (; used))
    return batch_chains(finish_chain, K, params, draws, state, m)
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
        (x, y) -> ifelse.(KineticSamplers.chain_row(mask, y), x, y), KineticSamplers.leaves(a),
        KineticSamplers.leaves(b)
    )
)

# Arrays and numbers moved to the device leaf by leaf, keeping those already there: `to_rarray`
# copies arrays that are.
device(x) = all(on_device, KineticSamplers.leaves(x)) ? x :
    KineticSamplers.rebuild_from(x, map(device_leaf, KineticSamplers.leaves(x)))

device_leaf(x) = on_device(x) ? x : Reactant.to_rarray(x; track_numbers = Number)

on_device(x) = x isa Union{Reactant.ConcreteRArray, Reactant.ConcreteRNumber}

# What a compiled program depends on in its arguments: their types and the shapes and layouts
# on the devices of their arrays.
signature(rngs::AbstractVector{<:ReactantRNG}) =
    (typeof(rngs), map(rng -> size(rng.seed), rngs))
signature(x) = (typeof(x), map(a -> (size(a), slices(a)), KineticSamplers.leaves(x)))

slices(a) = a.sharding.device_to_array_slices

# The program for `key`, compiled by `compile()` the first time it is needed and then kept in
# the target.
compiled!(compile, target, key) = get!(compile, target.programs, key)

# Which of the arrays of `x` are the same array, as the index of the first equal one. A program
# compiled with one array in two arguments reads and writes both as one, so its key includes this.
function shared_arrays(x)
    arrays = KineticSamplers.leaves(x)
    return map(a -> findfirst(b -> b === a, arrays), arrays)
end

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
    ArgumentError("step! on device arrays runs only inside Reactant.@compile; outside it, call run!")
)

KineticSamplers.check_traceable(rngs, ::TracedRArray) = throw(
    ArgumentError(
        "inside Reactant.@compile, step! needs a ReactantRNG per chain: the draws of a host " *
            "generator would be fixed when the program compiles"
    )
)
const TraceableSource = Union{ReactantRNG, KineticSamplers.ScriptedDraws}
KineticSamplers.check_traceable(
    ::Union{TraceableSource, AbstractVector{<:TraceableSource}}, ::TracedRArray
) = nothing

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

const ReactantTarget = KineticSamplers.Target{<:Any, <:AutoReactant}

function KineticSamplers.init_state(rngs, target::ReactantTarget, alg, Θ)
    rngs = KineticSamplers.chain_generators(target.backend, rngs)
    args = (rngs, device(Θ))
    key = (:start, alg, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        state_at(rngs, Θ) = KineticSamplers.start_state(rngs, ℓ, alg, Θ)
        @compile state_at(args...)
    end
    return placed_like(target, program(args...), args[2])
end

# `state` with each field whose arrays have the sizes of the arrays of the position `Θ` (the
# position, the gradient, a velocity) in arrays laid out on the devices as those of `Θ`.
# Arrays that a program makes, such as drawn velocities, take the shardings that sharding
# propagation chooses, and the step programs keep them. The copy writes into arrays allocated
# like those of `Θ`, which a program's mutated arguments keep.
function placed_like(target, state, Θ)
    likes = KineticSamplers.leaves(Θ)
    fields = map(KineticSamplers.fields(state)) do x
        xs = KineticSamplers.leaves(x)
        map(size, xs) == map(size, likes) || return x
        KineticSamplers.rebuild_from(
            x, map((a, l) -> slices(a) == slices(l) ? a : similar(l, eltype(a)), xs, likes)
        )
    end
    placed = KineticSamplers.constructor(typeof(state))(fields...)
    pairs = zip(KineticSamplers.leaves(placed), KineticSamplers.leaves(state))
    moves = filter(((d, s),) -> d !== s, collect(pairs))
    isempty(moves) && return state
    dests, srcs = Tuple(map(first, moves)), Tuple(map(last, moves))
    program = compiled!(target, (:place, map(signature, (dests, srcs))...)) do
        # The barrier makes each copied value a new one: a value passed through from an input
        # would be given the input's buffers, laid out as the input is.
        function place!(dests, srcs)
            foreach((d, s) -> copyto!(d, only(Reactant.Ops.optimization_barrier(s))), dests, srcs)
            return nothing
        end
        @compile place!(dests, srcs)
    end
    program(dests, srcs)
    return placed
end

const ConcreteArray = Union{Reactant.ConcretePJRTArray, Reactant.ConcreteIFRTArray}

KineticSamplers.similar_axes(f, a::ConcreteArray, T) =
    similar_sharded(f, a, T, Sharding.unwrap_shardinfo(a.sharding))

similar_sharded(f, a, T, sharding) = similar(a, T, f(axes(a)))

function similar_sharded(f, a, T, s::Sharding.NamedSharding)
    dims = map(length, f(axes(a)))
    sharding = mapped_sharding(f, s)
    return KineticSamplers.constructor(typeof(a)){T}(undef, dims; client = Reactant.XLA.client(a), sharding)
end

# The sharding of the array with the dimensions `f(dims)` of an array with the sharding `s`:
# the dimensions taken from it keep their sharding, and added dimensions are replicated.
function mapped_sharding(f, s::Sharding.NamedSharding)
    from = f(ntuple(identity, length(s.partition_spec)))
    kept(field, added) = map(d -> d isa Int ? field[d] : added, from)
    return Sharding.NamedSharding(
        s.mesh, kept(s.partition_spec, nothing);
        subaxes = collect(kept(s.subaxes, Union{Nothing, Dims{2}}[nothing])),
        is_closed = kept(s.is_closed, true), priority = kept(s.priority, -1)
    )
end
mapped_sharding(f, s) = s

KineticSamplers.step_density(::ReactantTarget) = throw(
    ArgumentError(
        "with a Reactant target, call step! inside Reactant.@compile with the log density target.ℓ"
    )
)

# The programs below write into the memory of their `chains` and `trace` arguments with
# `copyto!`, so they donate them and reuse their memory.
function KineticSamplers.reposition!(target::ReactantTarget, state, Θ)
    args = (state, device(Θ))
    key = (:reposition, map(signature, args)...)
    program = compiled!(target, key) do
        ℓ = target.ℓ
        function moved!(state, Θ)
            KineticSamplers.reposition!(ℓ, state, Θ)
            return nothing
        end
        @compile moved!(args...)
    end
    program(args...)
    return state
end

function KineticSamplers.restart_chains!(
        rngs, target::ReactantTarget, alg, state, sources
    )
    args = (KineticSamplers.backend_rngs(target.backend, rngs), state, device(sources))
    restart_program(target, alg, args)(args...)
    return state
end

KineticSamplers.compile_restart(rngs, target::ReactantTarget, alg, chains, sources) =
    restart_program(target, alg, (compile_rngs(target.backend, rngs), chains, device(sources)))

function restart_program(target, alg, args)
    key = (:restart, alg, map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        function restart!(rngs, state, sources)
            KineticSamplers.restart_chains!(rngs, ℓ, alg, state, sources)
            return nothing
        end
        @compile restart!(args...)
    end
end

function KineticSamplers.run_block!(
        rngs, state, target::ReactantTarget, kernel, record, buffers, offset, block
    )
    all(on_device, KineticSamplers.leaves((state, buffers))) || throw(
        ArgumentError(
            "with a Reactant target, the chains and the recorders' buffers must be on the " *
                "device: make the chains with KineticSamplers.init"
        )
    )
    args = block_args(rngs, state, kernel, record, buffers, offset)
    block_program(target, kernel.alg, block, record, args)(args...)
    return nothing
end

KineticSamplers.compile_block(rngs, state, target::ReactantTarget, kernel, record, buffers, block) =
    block_program(
    target, kernel.alg, block, record,
    block_args(compile_rngs(target.backend, rngs), state, kernel, record, buffers, 0)
)

block_args(rngs, state, kernel, record, buffers, offset) = (
    rngs, state, device(kernel.params), device(KineticSamplers.settings_arrays(record)),
    buffers, Reactant.ConcreteRNumber(offset),
)

function block_program(target, alg, block, record, args)
    settings = KineticSamplers.settings_skeleton(record)
    _, _, params, arrays = args
    key = (:block, alg, block, settings, shared_arrays((params, arrays)), map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        function run_block!(rngs, state, params, arrays, buffers, offset)
            KineticSamplers.block_steps!(
                rngs, state, ℓ, KineticSamplers.KineticKernel(alg, params),
                KineticSamplers.with_settings(settings, arrays), buffers, offset, block
            )
            return nothing
        end
        @compile run_block!(args...)
    end
end

KineticSamplers.to_backend(::AutoReactant, x) = device(x)

# An array with the size of `like`, or with one more trailing dimension, as the directions of a
# low-rank inverse mass have, is laid out like `like`, the trailing dimension replicated.
function KineticSamplers.position_on(::AutoReactant, x, like)
    xs, likes = KineticSamplers.leaves(x), KineticSamplers.leaves(like)
    all(on_device, xs) && return x
    length(xs) == length(likes) && all(map(sizes_like, xs, likes)) && all(on_device, likes) ||
        return device(x)
    return KineticSamplers.rebuild_from(x, map(laid_out, xs, likes))
end

sizes_like(x, like) = size(x) == size(like) ||
    ndims(x) == ndims(like) + 1 && Base.front(size(x)) == size(like)

laid_out(x, like) = on_device(x) ? x :
    Reactant.to_rarray(convert(Array, x); sharding = sharding_like(x, like))

function sharding_like(x, like)
    s = Sharding.unwrap_shardinfo(like.sharding)
    return ndims(x) == ndims(like) ? s : mapped_sharding(dims -> (dims..., nothing), s)
end

function KineticSamplers.repeat_chains!(a::ConcreteArray, x)
    # The barrier is the one of `placed_like`.
    repeated!(a, x) = (a .= only(Reactant.Ops.optimization_barrier(x)); nothing)
    Reactant.@jit repeated!(a, device(x))
    return a
end

function KineticSamplers.run_fit!(fit!, target::ReactantTarget, args...)
    args = map(device, args)
    fit_program(fit!, target, args)(args...)
    return nothing
end

function KineticSamplers.run_fit!(fit!, compiling::KineticSamplers.Compiling{<:ReactantTarget}, args...)
    fit_program(fit!, compiling.target, map(device, args))
    return nothing
end

# Compiled for arguments that share no arrays, the program also serves arguments that share arrays
# it only reads.
fit_program(fit!, target, args) = compiled!(target, (:fit, fit!, map(signature, args)...)) do
    args = unshared(args)
    @compile fit!(args...)
end

function unshared(x)
    arrays, firsts = KineticSamplers.leaves(x), shared_arrays(x)
    return KineticSamplers.rebuild_from(x, ntuple(i -> firsts[i] == i ? arrays[i] : copy(arrays[i]), length(arrays)))
end

KineticSamplers.slice(a::TracedRArray, indices...) = a[indices...]

KineticSamplers.device_array(::ConcreteArray) = true
KineticSamplers.release_array!(a::Reactant.ConcretePJRTArray) = foreach(x -> finalize(x.buffer), a.data)
KineticSamplers.release_array!(a::Reactant.ConcreteIFRTArray) = finalize(a.data.buffer)

function KineticSamplers.curvature_coefficients(
        target::ReactantTarget, inverse_mass, positions, slot, rng, iterations
    )
    args = (positions, Reactant.ConcreteRNumber(slot), rng, inverse_mass)
    return map(host_array, curvature_program(target, iterations, args)(args...))
end

function KineticSamplers.compile_curvature(target::ReactantTarget, inverse_mass, positions, iterations)
    args = (positions, Reactant.ConcreteRNumber(1), device_rng(Xoshiro(1)), device(inverse_mass))
    return curvature_program(target, iterations, args)
end

function curvature_program(target, iterations, args)
    key = (:curvature, iterations, map(signature, args)...)
    return compiled!(target, key) do
        ℓ = target.ℓ
        mode = KineticSamplers.forward_mode(target.backend)
        function coefficients(positions, slot, rng, inverse_mass)
            X = KineticSamplers.slot_positions(
                positions, slot, KineticSamplers.scale_position(inverse_mass)
            )
            return KineticSamplers.lanczos_coefficients(
                whitened_hessian(ℓ, mode, inverse_mass, X), KineticSamplers.normal_like(rng, X),
                iterations
            )
        end
        @compile coefficients(args...)
    end
end

# `Array` of a reshaped device array compiles a new program on every call, so the reshape is
# undone on the host.
host_array(x::Base.ReshapedArray) = reshape(Array(parent(x)), size(x))
host_array(x) = Array(x)

# The function `KineticSamplers.whitened_hessian_products` gives, with the products of all chains
# batched.
function whitened_hessian(ℓ, mode, inverse_mass, X)
    products(U) = batch_chains(
        (_, x, u) -> -hessian_product(ℓ, mode, x, u), KineticSamplers.chain_count(X), (;), X, U
    )
    return V -> KineticSamplers.whitened_products(products, inverse_mass, V)
end

function KineticSamplers.negative_hessian_products(target::ReactantTarget)
    ℓ = target.ℓ
    mode = KineticSamplers.forward_mode(target.backend)
    return (θ, V) -> batch_chains(
        (shared, v) -> -hessian_product(ℓ, mode, shared.θ, v), KineticSamplers.chain_count(V), (; θ), V
    )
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

# The values `xs`, stacked array by array along a new trailing dimension.
function stack_traced(xs)
    chains = map(KineticSamplers.leaves, xs)
    stacked = ntuple(length(first(chains))) do i
        cat((reshape(c[i], size(c[i])..., 1) for c in chains)...; dims = ndims(first(chains)[i]) + 1)
    end
    return KineticSamplers.rebuild_from(first(xs), stacked)
end

end
