"""
    ScriptedDraws(normals, directions, uniforms)

A source of pre-drawn random values for a sampler, consumed in order:

- one column of `normals` per momentum draw (standard normal, one entry per dimension),
- one element of `directions` per trajectory doubling (`true` extends forward in time),
- one element of `uniforms` per point selection (uniform on (0, 1)).

Running out of any of the three streams throws an error. Under Reactant compilation the
check cannot run inside the compiled program; call [`check_draws`](@ref) on the result instead.
"""
struct ScriptedDraws{N <: AbstractMatrix, D <: AbstractVector, U <: AbstractVector, C <: AbstractVector}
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
    available = (size(source.normals, 2), length(source.directions), length(source.uniforms))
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
    draw_momentum(source, θ)

Return a vector of independent standard normal draws with the same axes as `θ`.
"""
draw_momentum(rng::AbstractRNG, θ) = randn!(rng, similar(θ, float(eltype(θ))))

function draw_momentum(source::ScriptedDraws, θ)
    size(source.normals, 1) == length(θ) || throw(
        DimensionMismatch(
            "ScriptedDraws: momentum draws have length $(size(source.normals, 1)) " *
                "but θ has length $(length(θ))"
        )
    )
    k = next_index!(source, 1, size(source.normals, 2), "momentum")
    column = source.normals[:, firstindex(source.normals, 2) + k - 1]
    return copyto!(similar(θ, eltype(column)), column)
end

"""
    draw_direction(source)

Return `true` to extend the trajectory forward in time and `false` to extend it backward,
each with probability 1/2.
"""
draw_direction(rng::AbstractRNG) = rand(rng, Bool)

function draw_direction(source::ScriptedDraws)
    k = next_index!(source, 2, length(source.directions), "direction")
    return @allowscalar source.directions[firstindex(source.directions) + k - 1]
end

"""
    draw_uniform(source, T)

Return a draw of type `T` from the uniform distribution on (0, 1).
"""
draw_uniform(rng::AbstractRNG, ::Type{T}) where {T} = rand(rng, T)

function draw_uniform(source::ScriptedDraws, ::Type{T}) where {T}
    k = next_index!(source, 3, length(source.uniforms), "uniform")
    return convert(T, @allowscalar source.uniforms[firstindex(source.uniforms) + k - 1])
end
