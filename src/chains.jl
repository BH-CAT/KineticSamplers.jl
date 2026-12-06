"""
    Chains(state)

`K` chains of one sampler held as a single state of its type, whose arrays have a trailing
chain dimension: a position vector of each chain becomes a `d × K` matrix, and a number of
each chain (such as the log density) a vector of length `K`. Make one with
[`KineticSamplers.init_chains`](@ref) and advance it with [`KineticSamplers.run`](@ref) and a
vector of random number generators, one per chain. [`KineticSamplers.chain`](@ref) extracts one
chain's state.
"""
struct Chains{S}
    state::S
end

Base.copy(chains::Chains) = Chains(copy(chains.state))

num_chains(chains::Chains) = size(chains.state.θ, 2)

"""
    KineticSamplers.init_chains(rngs, ℓ, alg, Θ)

[`Chains`](@ref) started at the columns of `Θ`, one chain per column, each from
[`KineticSamplers.init`](@ref) with its generator in `rngs`.
"""
function init_chains(rngs, ℓ, alg, Θ)
    length(rngs) == size(Θ, 2) || throw(
        DimensionMismatch("$(length(rngs)) generators for $(size(Θ, 2)) chains")
    )
    columns = axes(Θ, 2)
    # `ntuple` keeps the chain index a plain integer under Reactant, which traces `map`.
    states = ntuple(
        j -> init(rngs[firstindex(rngs) + j - 1], ℓ, alg, Θ[:, columns[j]]), length(columns)
    )
    return Chains(stack_chains(states))
end

"""
    KineticSamplers.reposition_chains(ℓ, alg, chains::Chains, Θ)

`chains` moved to the columns of `Θ`, one per chain, with the log density and gradient of `ℓ`
at the new positions and the rest of each chain's state kept: an isokinetic chain keeps its
velocity, which is independent of the position in the dynamics' stationary distribution, and a
WALNUTS state has no other part. Use it after a move that leaves the target invariant in the
position alone, so the move does not refresh the velocity.
"""
function reposition_chains(ℓ, alg, chains::Chains, Θ)
    size(Θ, 2) == num_chains(chains) || throw(
        DimensionMismatch("$(size(Θ, 2)) positions for $(num_chains(chains)) chains")
    )
    size(Θ, 1) == size(chains.state.θ, 1) || throw(
        DimensionMismatch("positions of length $(size(Θ, 1)) for chains of dimension $(size(chains.state.θ, 1))")
    )
    columns = axes(Θ, 2)
    # `ntuple` keeps the chain index a plain integer under Reactant, which traces `map`.
    states = ntuple(j -> log_density_state(ℓ, Θ[:, columns[j]]), length(columns))
    return Chains(with_position(alg, chains.state, stack_chains(states)))
end

# The stacked chain state `state` with the position, log density and gradient of the stacked
# `WalnutsState` `moved`.
with_position(::AbstractIsokinetic, state::IsokineticState, moved) =
    IsokineticState(moved.θ, copy(state.u), moved.logp, moved.grad)
with_position(::WALNUTS, ::WalnutsState, moved) = moved

"""
    KineticSamplers.chain(chains::Chains, k)

The state of chain `k`.
"""
chain(chains::Chains, k) = unstack_chain(chains.state, k)

"""
    KineticSamplers.kernel_step(rngs, ℓ, alg::AbstractKineticSampler, params, chains::Chains)

One [`KineticSamplers.kernel_step`](@ref) of each chain in `chains`, chain `k` drawing from `rngs[k]`,
with the shared parameters `params`. Returns `(chains′, info)`, where each field of `info` holds
the chains' values of that field of a single chain's `info`, as a vector. Under Reactant, the
chains step together in one batched program.
"""
function kernel_step(rngs::AbstractVector, ℓ, alg::AbstractKineticSampler, params, chains::Chains)
    length(rngs) == num_chains(chains) || throw(
        DimensionMismatch("$(length(rngs)) generators for $(num_chains(chains)) chains")
    )
    carry = initial_carry(alg, params, chains.state)
    state, info, _ = step_chains(rngs, ℓ, alg, params, chains.state, carry)
    return Chains(state), info
end

kernel_step(rng, ℓ, alg::AbstractKineticSampler, params, ::Chains) = throw(one_generator_for_chains(rng))

one_generator_for_chains(rng) =
    ArgumentError("Chains need a vector of generators, one per chain, got a $(typeof(rng))")

"""
    KineticSamplers.draws_per_step(alg)

Upper bounds on the random values one [`KineticSamplers.kernel_step`](@ref) of `alg` draws, as
`(momenta, directions, uniforms)`: momentum vectors, trajectory directions and uniform numbers.
For [`MAMS`](@ref) with [`LangevinRefresh`](@ref), the noise of the partial refreshes comes in
addition, one momentum vector per integrator step (see `draw_noise`). Under Reactant, each
step of [`Chains`](@ref) gets exactly this many values drawn before it, and a step that needs
more repeats the last of them, so the bounds must hold for every step.
"""
draws_per_step(alg::MCLMC) = (2, 0, 0)
draws_per_step(alg::MAMS) = (alg.thin, 0, (1 + random_step_count(alg.refresh)) * alg.thin)
draws_per_step(alg::WALNUTS) = (1, alg.max_depth, 2^(alg.max_depth + 1) + alg.max_depth)

# One step of each chain, with the stacked carry of each (see `Carried`).
function step_chains(rngs, ℓ, alg, params, state, carry)
    sources = step_sources(rngs, alg, eltype(state.logp))
    steps = map(eachindex(sources), axes(state.θ, 2)) do i, k
        carried_step(sources[i], ℓ, alg, params, unstack_chain(state, k), unstack_chain(carry, k))
    end
    return ntuple(j -> stack_chains(getindex.(steps, j)), 3)
end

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
    KineticSamplers.run(rngs, ℓ, alg::AbstractKineticSampler, params, chains::Chains, n)

`n` calls of the [`KineticSamplers.kernel_step`](@ref) of `chains` in one loop, which is one compiled
program under Reactant. Returns `(chains′, trace)`, where each field of `trace` is that of a
single chain's [`KineticSamplers.run`](@ref) with a trailing chain dimension: `trace.positions`
is `d × n × K` and `trace.logp` is `n × K`.
"""
run(rngs::AbstractVector, ℓ, alg::AbstractKineticSampler, params, chains::Chains, n::Integer) =
    run_recorded(rngs, ℓ, alg, params, chains, n, RecordPositions())
run(rng, ℓ, alg::AbstractKineticSampler, params, ::Chains, n::Integer) =
    throw(one_generator_for_chains(rng))

"""
    run_recorded(rngs, ℓ, alg, params, chains::Chains, n, recorder)

The [`KineticSamplers.run`](@ref) of `chains`, with a trace whose positions are recorded as
`recorder` says: `RecordPositions`, `NoPositions`, `RecordWindow` or `RecordMoments`.
"""
function run_recorded(rngs::AbstractVector, ℓ, alg::AbstractKineticSampler, params, chains::Chains, n, recorder)
    length(rngs) == num_chains(chains) || throw(
        DimensionMismatch("$(length(rngs)) generators for $(num_chains(chains)) chains")
    )
    trace = start_recording!(chains_trace(recorder, alg, chains.state.θ, n, params), recorder)
    state = copy(chains.state)
    carry = initial_carry(alg, params, state)
    i = traced(0)
    @trace track_numbers = false while i < n
        i += 1
        state, info, carry = step_chains(rngs, ℓ, alg, params, state, carry)
        record_chains!(trace, i, state, info, recorder, params)
    end
    return Chains(state), trace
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
