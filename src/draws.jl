"""
    ScriptedDraws(normals, directions, uniforms)

A source of pre-drawn random values for a sampler, consumed in order:

- one slice of `normals` along its last dimension per momentum draw (standard normal, one
  entry per dimension): `normals` is a `d × n` matrix for vector positions, and for a position
  made of several arrays (see [`KineticSamplers.arrays`](@ref)) a position like it whose arrays
  have a trailing dimension of `n` draws,
- one element of `directions` per trajectory doubling (`true` extends forward in time),
- one element of `uniforms` per point selection (uniform on (0, 1)).

Running out of any of the three streams throws an error. Under Reactant compilation the
check cannot run inside the compiled program; call `check_draws` on the result instead.
"""
struct ScriptedDraws{N, D <: AbstractVector, U <: AbstractVector, C <: AbstractVector}
    normals::N
    directions::D
    uniforms::U
    used::C
end

ScriptedDraws(normals, directions, uniforms) =
    ScriptedDraws(normals, directions, uniforms, zeros(Int, 3))

"""
    check_draws(source::ScriptedDraws)

Throw an error if more values were requested from `source` than it holds.
"""
function check_draws(source::ScriptedDraws)
    counts = Array(source.used)
    available = (length(trailing_axis(source.normals)), length(source.directions), length(source.uniforms))
    for (name, used, n) in zip(("momentum", "direction", "uniform"), counts, available)
        used <= n || error("ScriptedDraws: $used $name draws requested but only $n available")
    end
    return source
end

function next_index!(source::ScriptedDraws, stream, available, name)
    k = @allowscalar source.used[stream] + 1
    within_compile() || k <= available ||
        error("ScriptedDraws: all $available $name draws are used")
    @allowscalar source.used[stream] = k
    return k
end

"""
    KineticSamplers.draw_momentum(source, θ)

Return a vector of independent standard normal draws with the same axes as `θ`.
"""
draw_momentum(rng::AbstractRNG, θ) = map_arrays(a -> randn!(rng, similar(a, float(eltype(a)))), θ)

function draw_momentum(source::ScriptedDraws, θ)
    draw_sizes = map(a -> Base.front(size(a)), leaves(source.normals))
    draw_sizes == map(size, leaves(θ)) || throw(
        DimensionMismatch(
            "ScriptedDraws: momentum draws have sizes $draw_sizes but θ has sizes " *
                "$(map(size, leaves(θ)))"
        )
    )
    k = next_index!(source, 1, length(trailing_axis(source.normals)), "momentum")
    return drawn_momentum(source, θ, k)
end

# The `k`-th momentum draw of `source`, with the axes of `θ`; `k` may be traced.
function drawn_momentum(source, θ, k)
    j = first(trailing_axis(source.normals)) + k - 1
    draw(a, x) = copyto!(similar(a, eltype(x)), x[trailing_indices(x, j)...])
    return rebuild_from(θ, map(draw, leaves(θ), leaves(source.normals)))
end

"""
    KineticSamplers.draw_direction(source)

Return `true` to extend the trajectory forward in time and `false` to extend it backward,
each with probability 1/2.
"""
draw_direction(rng::AbstractRNG) = rand(rng, Bool)

function draw_direction(source::ScriptedDraws)
    k = next_index!(source, 2, length(source.directions), "direction")
    return @allowscalar source.directions[firstindex(source.directions) + k - 1]
end

"""
    KineticSamplers.draw_uniform(source, T)

Return a draw of type `T` from the uniform distribution on (0, 1).
"""
draw_uniform(rng::AbstractRNG, ::Type{T}) where {T} = rand(rng, T)

function draw_uniform(source::ScriptedDraws, ::Type{T}) where {T}
    k = next_index!(source, 3, length(source.uniforms), "uniform")
    return convert(T, @allowscalar source.uniforms[firstindex(source.uniforms) + k - 1])
end

"""
    KineticSamplers.draw_momentum(source, θ, take)
    KineticSamplers.draw_uniform(source, T, take)

A draw that is taken only where `take` holds: otherwise `source` is unchanged and the value is
meaningless. `take` is a `Bool`, or traced under Reactant, where the draw is masked rather
than branched on, so that a batched program has no branch per chain.
"""
draw_momentum(source, θ, take::Bool) =
    take ? draw_momentum(source, θ) : map_arrays(a -> fill!(similar(a, float(eltype(a))), 0), θ)
draw_momentum(source, θ, take) = masked_momentum(source, θ, take)

draw_uniform(source, ::Type{T}, take::Bool) where {T} = take ? draw_uniform(source, T) : zero(T)
draw_uniform(source, ::Type{T}, take) where {T} = masked_uniform(source, T, take)

# The index of the next draw of `stream`, which counts as used only where `take` holds.
function masked_index!(source::ScriptedDraws, stream, available, take)
    used = @allowscalar source.used[stream]
    @allowscalar source.used[stream] = ifelse(take, used + 1, used)
    return min(used + 1, available)
end

function masked_momentum(source::ScriptedDraws, θ, take)
    k = masked_index!(source, 1, length(trailing_axis(source.normals)), take)
    return drawn_momentum(source, θ, k)
end

function masked_uniform(source::ScriptedDraws, ::Type{T}, take) where {T}
    k = masked_index!(source, 3, length(source.uniforms), take)
    return convert(T, @allowscalar source.uniforms[firstindex(source.uniforms) + k - 1])
end

"""
    SharedSteps(source, uniforms)

A source of a chain's draws for one [`MAMS`](@ref) step whose numbers of integrator steps come
from `uniforms`, which several chains share: the `j`-th transition of the step draws its
number of steps from `uniforms[j]` (see `step_count_uniform`) and every other value
from `source`.
"""
struct SharedSteps{S, U <: AbstractVector}
    source::S
    uniforms::U
end

draw_momentum(s::SharedSteps, θ) = draw_momentum(s.source, θ)
masked_momentum(s::SharedSteps, θ, take) = masked_momentum(s.source, θ, take)
draw_direction(s::SharedSteps) = draw_direction(s.source)
draw_uniform(s::SharedSteps, ::Type{T}) where {T} = draw_uniform(s.source, T)
masked_uniform(s::SharedSteps, ::Type{T}, take) where {T} = masked_uniform(s.source, T, take)

"""
    step_count_uniform(source, T, take, j)

The uniform draw of type `T` that sets the number of integrator steps of the `j`-th transition
of a [`MAMS`](@ref) step, taken only where `take` holds (see `draw_uniform`): from
`source`, or the shared `uniforms[j]` of a `SharedSteps`.
"""
step_count_uniform(source, ::Type{T}, take, j) where {T} = draw_uniform(source, T, take)

step_count_uniform(s::SharedSteps, ::Type{T}, take::Bool, j) where {T} =
    take ? shared_uniform(s, T, j) : zero(T)
step_count_uniform(s::SharedSteps, ::Type{T}, take, j) where {T} =
    shared_uniform(s, T, min(j, length(s.uniforms)))

shared_uniform(s::SharedSteps, ::Type{T}, j) where {T} =
    convert(T, @allowscalar s.uniforms[firstindex(s.uniforms) + j - 1])

"""
    draw_noise(source, θ, take)

The standard normal noise of a partial velocity refresh with the axes of `θ`, taken only where
`take` holds: a momentum draw from `source` (see `draw_momentum`).
"""
draw_noise(source, θ, take) = draw_momentum(source, θ, take)
