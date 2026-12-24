"""
    KineticSamplers.init(rng, ℓ, kernel::KineticKernel, θ)
    KineticSamplers.init(rngs::AbstractVector, ℓ, kernel::KineticKernel, Θ)

The state of `kernel`'s algorithm at `θ` for the log density `ℓ`, one chain, with its log
density as a 0-dimensional array so that [`KineticSamplers.step!`](@ref) can write it in place.
With a vector `rngs`, `K` chains started at the columns of `Θ` (`d × K`), one per generator,
held as one state whose arrays have a trailing chain dimension: a position vector of each chain
becomes a `d × K` matrix, and the log density of each chain a vector of length `K`. `ℓ` is a log
density or a [`KineticSamplers.Target`](@ref), whose backend the state is made on.
"""
init(rng, ℓ, kernel::KineticKernel, Θ) = init_state(rng, ℓ, kernel.alg, Θ)

# The state at `Θ` on the backend of a target; `src/target.jl` and the Reactant extension add
# the methods of targets.
init_state(rng, ℓ, alg, Θ) = start_state(rng, ℓ, alg, Θ)

function start_state(rng, ℓ, alg, θ)
    # `step!` writes into the state's arrays, which must not be the caller's.
    state = init(rng, ℓ, alg, copy(θ))
    return rebuild_from(state, map(l -> l isa Number ? zero_dim(l, θ) : l, leaves(state)))
end

function start_state(rngs::AbstractVector, ℓ, alg, Θ)
    length(rngs) == size(Θ, 2) || throw(
        DimensionMismatch("$(length(rngs)) generators for $(size(Θ, 2)) chains")
    )
    columns = axes(Θ, 2)
    # `ntuple` keeps the chain index a plain integer under Reactant, which traces `map`.
    states = ntuple(
        j -> init(rngs[firstindex(rngs) + j - 1], ℓ, alg, Θ[:, columns[j]]), length(columns)
    )
    return stack_chains(states)
end

zero_dim(x::Number, like) = fill!(similar(like, typeof(x), ()), x)

"""
    KineticSamplers.getparams(state)

The positions of the chains of `state`: `d`, or `d × K` for `K` chains. They share memory with
`state`.
"""
getparams(state) = state.θ

"""
    KineticSamplers.setparams!!(ℓ, state, Θ)

`state` with its chains at `Θ` (`d`, or `d × K` for `K` chains), written into its memory
together with the log density and gradient of `ℓ` at them; returns `state`. Isokinetic chains
keep their velocities, which are independent of the position in the dynamics' stationary
distribution, so this suits a move that leaves the target invariant in the position alone. `Θ`
may be [`KineticSamplers.getparams`](@ref)`(state)` itself, which recomputes the log density
and gradient under a new `ℓ`. With a Reactant [`KineticSamplers.Target`](@ref) it runs a program
compiled on its first call and kept in the target; with the log density itself it traces
inside a function the caller compiles.
"""
function setparams!!(ℓ, state, Θ)
    size(Θ) == size(state.θ) ||
        throw(DimensionMismatch("positions of size $(size(Θ)) for chains of size $(size(state.θ))"))
    # Under Reactant the chains' memory is donated, so it cannot also be read as `Θ`.
    reposition!(ℓ, state, Θ === state.θ ? copy(Θ) : Θ)
    return state
end

# Writes `Θ`, with its log densities and gradients under `ℓ`, into the memory of `state`; the
# Reactant extension adds the method of its target.
function reposition!(ℓ, state, Θ)
    moved = ndims(Θ) == 1 ? log_density_state(ℓ, Θ) : stack_chains(
            # `ntuple` keeps the chain index a plain integer under Reactant, which traces `map`.
            ntuple(j -> log_density_state(ℓ, Θ[:, axes(Θ, 2)[j]]), size(Θ, 2))
        )
    foreach(assign_leaf!, (state.θ, state.logp, state.grad), (moved.θ, moved.logp, moved.grad))
    return state
end

# Restarts each chain `k` of `state` at the position of chain `sources[k]`, with a fresh velocity
# from `rngs`, in the memory of `state`.
function restart_chains!(rngs, ℓ, alg, state, sources)
    fresh = start_state(rngs, ℓ, alg, state.θ[:, sources])
    foreach(copyto!, leaves(state), leaves(fresh))
    return state
end

"""
    KineticSamplers.draws_per_step(alg)

Upper bounds on the random values one transition of `alg` draws, as
`(momenta, directions, uniforms)`: momentum vectors, trajectory directions and uniform numbers.
For [`MAMS`](@ref) with [`LangevinRefresh`](@ref), the noise of the partial refreshes comes in
addition, one momentum vector per integrator step (see `draw_noise`). Under Reactant, each
transition of `K` chains gets exactly this many values drawn before it, and a transition that
needs more repeats the last of them, so the bounds must hold for every transition.
"""
draws_per_step(alg::MCLMC) = (2, 0, 0)
draws_per_step(alg::MAMS) = (alg.thin, 0, (1 + random_step_count(alg.refresh)) * alg.thin)
draws_per_step(alg::WALNUTS) = (1, alg.max_depth, 2^(alg.max_depth + 1) + alg.max_depth)

# One transition of each of the chains of `state`, written into its memory, returning the
# chains' info; the Reactant extension batches the chains.
function step_chains!(rngs, state, ℓ, kernel)
    sources = step_sources(rngs, kernel.alg, eltype(state.logp))
    infos = map(eachindex(sources), axes(state.θ, 2)) do i, k
        chain = rebuild_from(state, map(l -> copy(chain_slice(l, k)), leaves(state)))
        info = step_single!(sources[i], chain, ℓ, kernel)
        foreach((l, x) -> copyto!(chain_slice(l, k), x), leaves(state), leaves(chain))
        info
    end
    return stack_chains(infos)
end

chain_slice(x, k) = selectdim(x, ndims(x), k)

"""
    step_sources(rngs, alg, T)

The sources of the chains' draws for one step: `rngs`, or for [`MAMS`](@ref) with
`shared_steps` each wrapped as a `SharedSteps` with `alg.thin` uniform draws of type
`T` from the first generator.
"""
step_sources(rngs, alg, T) = rngs

function step_sources(rngs, alg::MAMS, ::Type{T}) where {T}
    alg.shared_steps && random_step_count(alg.refresh) || return rngs
    uniforms = shared_uniforms(rngs[firstindex(rngs)], T, alg.thin)
    return map(rng -> SharedSteps(rng, uniforms), rngs)
end

shared_uniforms(source, ::Type{T}, n) where {T} = T[draw_uniform(source, T) for _ in 1:n]

# A value's array and number leaves, in order, and its skeleton: the same structure with
# each leaf replaced by `Leaf()`. Chains stack and batch values leaf by leaf.
struct Leaf end

fields(x) = ntuple(i -> getfield(x, i), fieldcount(typeof(x)))

leaves(x::Union{AbstractArray, Number}) = (x,)
leaves(x) = leaves_of(fields(x))
leaves_of(t::Tuple) = isempty(t) ? () : (leaves(first(t))..., leaves_of(Base.tail(t))...)

# The skeleton of a struct: its type's constructor `W`, a type parameter so that inference
# knows it, and the skeletons of its fields.
struct Rebuilt{W, F}
    fields::F
end
Rebuilt{W}(fields::F) where {W, F} = Rebuilt{W, F}(fields)

skeleton(x::Union{AbstractArray, Number}) = Leaf()
skeleton(x::Tuple) = map(skeleton, x)
skeleton(x::NamedTuple{K}) where {K} = NamedTuple{K}(map(skeleton, values(x)))
skeleton(x) = isempty(leaves(x)) ? x : Rebuilt{constructor(typeof(x))}(map(skeleton, fields(x)))

constructor(::Type{T}) where {T} = Base.typename(T).wrapper

# The value of `skeleton` with its leaves taken in order from the tuple `leaves`, and the
# leaves left over. Any other value in `skeleton` is kept as it is.
rebuild(::Leaf, leaves) = (first(leaves), Base.tail(leaves))
rebuild(t::Tuple, leaves) = rebuild_each(t, leaves)
function rebuild(t::NamedTuple{K}, leaves) where {K}
    values, rest = rebuild_each(Tuple(t), leaves)
    return NamedTuple{K}(values), rest
end
function rebuild(t::Rebuilt{W}, leaves) where {W}
    values, rest = rebuild_each(t.fields, leaves)
    return W(values...), rest
end
rebuild(x, leaves) = (x, leaves)

rebuild_each(::Tuple{}, leaves) = ((), leaves)
function rebuild_each(t::Tuple, leaves)
    value, rest = rebuild(first(t), leaves)
    values, rest = rebuild_each(Base.tail(t), rest)
    return (value, values...), rest
end

# Rebuild the structure `template` from `new_leaves`, in the order of `leaves(template)`.
rebuild_from(template, new_leaves) = first(rebuild(skeleton(template), Tuple(new_leaves)))

# `x` with host copies of its array leaves and its number leaves as host numbers.
to_host(x) = isempty(leaves(x)) ? x : rebuild_from(x, map(host_leaf, leaves(x)))
host_leaf(x::AbstractArray) = Array(x)
host_leaf(x::Number) = x

# `mass` with its arrays on the host, without a copy of those already there.
on_host(mass) = rebuild_from(mass, map(x -> convert(Array, x), leaves(mass)))

# The values of `xs`, one per chain, stacked leaf by leaf along a new trailing dimension.
function stack_chains(xs)
    chains = map(leaves, xs)
    n = length(first(chains))
    return rebuild_from(first(xs), map(i -> stack_leaf(chains, i), ntuple(Val, Val(n))))
end

stack_leaf(chains, ::Val{i}) where {i} = stack(map(c -> c[i], chains))

# Chain `k` of a stacked value: a number from a vector leaf, a slice of the others.
unstack_chain(x, k) = rebuild_from(
    x, map(l -> ndims(l) == 1 ? l[k] : copy(selectdim(l, ndims(l), k)), leaves(x))
)
