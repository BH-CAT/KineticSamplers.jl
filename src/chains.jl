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

# Writes chains started at the columns of `Θ`, with fresh velocities from `rngs`, into the
# memory of `state`.
function restart_chains!(rngs, ℓ, alg, state, Θ)
    fresh = start_state(rngs, ℓ, alg, Θ)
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

"""
    KineticSamplers.run(rngs, ℓ, alg::AbstractKineticAlgorithm, params, state, n)

`n` transitions of the `K` chains of `state` (one generator per chain in `rngs`) in one loop,
which is one compiled program under Reactant. Returns `(state′, trace)`, where each field of
`trace` is that of a single chain's [`KineticSamplers.run`](@ref) with a trailing chain
dimension: `trace.positions` is `d × n × K` and `trace.logp` is `n × K`.
"""
run(rngs::AbstractVector, ℓ, alg::AbstractKineticAlgorithm, params, state, n::Integer) =
    run_recorded(rngs, ℓ, alg, params, state, n, RecordPositions())

"""
    run_recorded(rngs, ℓ, alg, params, state, n, recorder)

The [`KineticSamplers.run`](@ref) of the chains of `state`, with a trace whose positions are
recorded as `recorder` says: `RecordPositions`, `NoPositions`, `RecordWindow` or
`RecordMoments`.
"""
function run_recorded(rngs::AbstractVector, ℓ, alg::AbstractKineticAlgorithm, params, state, n, recorder)
    check_generators(rngs, state)
    trace = start_recording!(chains_trace(recorder, alg, state.θ, n, params), recorder)
    kernel = KineticKernel(alg, params)
    # A traced loop writes its final values into the objects it starts from.
    state = copy(state)
    i = traced(0)
    @trace track_numbers = false while i < n
        i += 1
        info = step!(rngs, state, ℓ, kernel)
        record_chains!(trace, i, state, info, recorder, params)
    end
    return state, trace
end

"""
    RecordPositions()

Records the chains' positions in the trace of a run as `positions`, `d × n × K`.
"""
struct RecordPositions end

"""
    NoPositions()

Records no positions in the trace of a run.
"""
struct NoPositions end

"""
    RecordWindow(rows)

Records in the trace of a run, in place of the positions, the coordinates `rows` of the
positions as `coordinates`, `length(rows) × n × K`, and their projections on the directions of
the low-rank inverse mass of the parameters as `projections`, `r × n × K` (see
`window_projections`).
"""
struct RecordWindow{R}
    rows::R
end

"""
    RecordMoments(center = nothing)

Records in the trace of a run, in place of the positions, the sums over its steps of the
chains' monitored coordinates (see `monitored_coordinates`) minus `center`, a vector of length
`J` or `nothing` for none, as `moment_sums` and of their squares as `square_sums`, `J × K`. A
center near the chains keeps the square sums from losing precision to large means.
"""
struct RecordMoments{C}
    center::C
end
RecordMoments() = RecordMoments(nothing)

"""
    monitored_coordinates(inverse_mass, Θ)

The columns of `Θ` scaled by the standard deviations of `inverse_mass`, followed for a
[`LowRankInverseMass`](@ref) by their coordinates along its directions (see
`window_projections`).
"""
monitored_coordinates(inverse_mass::AbstractVector, Θ) = Θ ./ sqrt.(inverse_mass)
monitored_coordinates(inverse_mass::LowRankInverseMass, Θ) =
    vcat(Θ ./ inverse_mass.stds, window_projections(inverse_mass, Θ))

monitored_count(inverse_mass::AbstractVector) = length(inverse_mass)
monitored_count(inverse_mass::LowRankInverseMass) =
    length(inverse_mass.stds) + size(inverse_mass.vecs, 2)

"""
    chains_trace(recorder, alg, Θ, n, params)

The uninitialized trace of `n` steps of chains at the positions `Θ` (`d × K`), with the
positions recorded as `recorder` says.
"""
function chains_trace(recorder, alg, Θ, n, params)
    template = recorded_trace(recorder, alg, Θ[:, begin], n, params)
    return rebuild_from(
        template, map(x -> similar(x, (axes(x)..., axes(Θ, 2))), leaves(template))
    )
end

recorded_trace(::RecordPositions, alg, θ, n, params) = sampler_trace(alg, θ, n)
recorded_trace(::NoPositions, alg, θ, n, params) = step_trace(alg, θ, n)

function recorded_trace(::RecordMoments, alg, θ, n, params)
    monitored = Base.OneTo(monitored_count(params.inverse_mass))
    return (;
        moment_sums = similar(θ, monitored), square_sums = similar(θ, monitored),
        step_trace(alg, θ, n)...,
    )
end

# The trace of a run before its first step: the sums of `RecordMoments` start at zero.
start_recording!(trace, recorder) = trace
function start_recording!(trace, ::RecordMoments)
    fill!(trace.moment_sums, 0)
    fill!(trace.square_sums, 0)
    return trace
end

function recorded_trace(recorder::RecordWindow, alg, θ, n, params)
    indices = Base.OneTo(n)
    directions = axes(params.inverse_mass.vecs, 2)
    return (;
        coordinates = similar(θ, (axes(recorder.rows, 1), indices)),
        projections = similar(θ, (directions, indices)), step_trace(alg, θ, n)...,
    )
end

"""
    window_projections(inverse_mass::LowRankInverseMass, Θ)

The coordinates of the columns of `Θ`, scaled by `inverse_mass.stds`, along the orthonormal
columns of `inverse_mass.vecs`.
"""
window_projections(inverse_mass::LowRankInverseMass, Θ) =
    inverse_mass.vecs' * (Θ ./ inverse_mass.stds)

function record_chains!(trace, i, state, info, recorder, params)
    record_positions!(trace, i, state.θ, recorder, params)
    record_step!(trace.logp, i, state.logp)
    for name in keys(info)
        record_step!(getfield(trace, name), i, getfield(info, name))
    end
    return trace
end

record_positions!(trace, i, Θ, ::RecordPositions, params) = record_step!(trace.positions, i, Θ)
record_positions!(trace, i, Θ, ::NoPositions, params) = nothing

function record_positions!(trace, i, Θ, recorder::RecordWindow, params)
    record_step!(trace.coordinates, i, Θ[recorder.rows, :])
    record_step!(trace.projections, i, window_projections(params.inverse_mass, Θ))
    return nothing
end

function record_positions!(trace, i, Θ, recorder::RecordMoments, params)
    Y = centered(monitored_coordinates(params.inverse_mass, Θ), recorder.center)
    trace.moment_sums .+= Y
    trace.square_sums .+= Y .^ 2
    return nothing
end

centered(Y, ::Nothing) = Y
centered(Y, center) = Y .- center

# Write the chains' values `x` at step `i` of `steps`, whose last two dimensions are the
# steps and the chains.
record_step!(steps, i, x) = steps[ntuple(_ -> Colon(), ndims(steps) - 2)..., i, :] = x

# A value's array and number leaves, in order, and its skeleton: the same structure with
# each leaf replaced by `Leaf()`. Chains stack and batch values leaf by leaf.
struct Leaf end

fields(x) = ntuple(i -> getfield(x, i), fieldcount(typeof(x)))

leaves(x::Union{AbstractArray, Number}) = (x,)
leaves(x) = leaves_of(fields(x))
leaves_of(t::Tuple) = isempty(t) ? () : (leaves(first(t))..., leaves_of(Base.tail(t))...)

skeleton(x::Union{AbstractArray, Number}) = Leaf()
skeleton(x::Tuple) = map(skeleton, x)
skeleton(x::NamedTuple{K}) where {K} = NamedTuple{K}(map(skeleton, values(x)))
skeleton(x) = (typeof(x).name.wrapper, map(skeleton, fields(x)))

rebuild(::Leaf, leaves) = popfirst!(leaves)
rebuild(t::Tuple{UnionAll, Tuple}, leaves) = t[1](map(f -> rebuild(f, leaves), t[2])...)
rebuild(t::Tuple, leaves) = map(f -> rebuild(f, leaves), t)
rebuild(t::NamedTuple{K}, leaves) where {K} = NamedTuple{K}(map(f -> rebuild(f, leaves), values(t)))

# Rebuild the structure `template` from `new_leaves`, in the order of `leaves(template)`.
rebuild_from(template, new_leaves) = rebuild(skeleton(template), Iterators.Stateful(new_leaves))

# `x` with host copies of its array leaves and its number leaves as host numbers.
to_host(x) = isempty(leaves(x)) ? x : rebuild_from(x, map(host_leaf, leaves(x)))
host_leaf(x::AbstractArray) = Array(x)
host_leaf(x::Number) = x

# The values of `xs`, one per chain, stacked leaf by leaf along a new trailing dimension.
stack_chains(xs) =
    rebuild_from(first(xs), map(stack, zip(map(leaves, xs)...)))

# Chain `k` of a stacked value: a number from a vector leaf, a slice of the others.
unstack_chain(x, k) = rebuild_from(
    x, map(l -> ndims(l) == 1 ? l[k] : copy(selectdim(l, ndims(l), k)), leaves(x))
)
