"""
    LowRankInverseMass(stds, vecs, vals)
    LowRankInverseMass(diagonal; rank, vecs_eltype = eltype(diagonal))

The inverse mass matrix `Σ = D (I + U (Λ - I) Uᵀ) D`, with `D = Diagonal(stds)`, `U = vecs`
(orthonormal columns) and `Λ = Diagonal(vals)`: a diagonal scaling with a correction in the
span of `U`. A column with eigenvalue 1 leaves `Σ` unchanged. Products with `U` are computed
in the element type of `vecs`, which may be narrower than that of `stds`, such as `Float32`
columns for `Float64` positions. Use it as the `inverse_mass` of [`WalnutsParams`](@ref);
a vector there is the diagonal of the inverse mass.

The second form is the diagonal inverse mass `diagonal` with `rank` columns of element type
`vecs_eltype` and eigenvalue 1, the start of a fit of that rank.
"""
struct LowRankInverseMass{V, M, W}
    stds::V
    vecs::M
    vals::W
    function LowRankInverseMass{V, M, W}(stds, vecs, vals) where {V, M, W}
        axes(vecs, 1) == axes(stds, 1) || throw(
            DimensionMismatch(
                "the rows of vecs must match stds: $(axes(vecs, 1)), $(axes(stds, 1))"
            )
        )
        axes(vecs, 2) == axes(vals, 1) || throw(
            DimensionMismatch(
                "the columns of vecs must match vals: $(axes(vecs, 2)), $(axes(vals, 1))"
            )
        )
        return new{V, M, W}(stds, vecs, vals)
    end
end

LowRankInverseMass(stds, vecs, vals) =
    LowRankInverseMass{typeof(stds), typeof(vecs), typeof(vals)}(stds, vecs, vals)

function LowRankInverseMass(diagonal::AbstractVector; rank::Integer, vecs_eltype::Type = eltype(diagonal))
    rank >= 1 || throw(ArgumentError("rank must be at least 1, got $rank"))
    vecs = fill!(similar(diagonal, vecs_eltype, (axes(diagonal, 1), Base.OneTo(rank))), 0)
    return LowRankInverseMass(sqrt.(diagonal), vecs, fill!(similar(diagonal, rank), 1))
end

Base.copy(inv_mass::LowRankInverseMass) =
    LowRankInverseMass(copy(inv_mass.stds), copy(inv_mass.vecs), copy(inv_mass.vals))

# The dimension of the positions that `inv_mass` is for.
mass_dimension(inv_mass::AbstractVector) = length(inv_mass)
mass_dimension(inv_mass::LowRankInverseMass) = length(inv_mass.stds)

"""
    mass_diagonal(inv_mass)

The diagonal of the inverse mass matrix.
"""
mass_diagonal(inv_mass::AbstractVector) = inv_mass
function mass_diagonal(inv_mass::LowRankInverseMass)
    (; stds, vecs, vals) = inv_mass
    return stds .^ 2 .* (1 .+ abs2.(vecs) * as_eltype(eltype(vecs), vals .- 1))
end

as_eltype(::Type{T}, x::AbstractArray{T}) where {T} = x
as_eltype(::Type{T}, x) where {T} = T.(x)

"""
    span_product(vecs, scales, x)

`U Diagonal(scales) Uᵀ x` for `U = vecs`, computed in the element type of `vecs`.
"""
function span_product(vecs, scales, x)
    T = eltype(vecs)
    return vecs * (as_eltype(T, scales) .* (vecs' * as_eltype(T, x)))
end

mass_axes(inv_mass::AbstractVector) = axes(inv_mass)
mass_axes(inv_mass::LowRankInverseMass) = axes(inv_mass.stds)

"""
    velocity(inv_mass, ρ)

`Σ ρ` for the inverse mass `Σ`.
"""
velocity(inv_mass::AbstractVector, ρ) = inv_mass .* ρ

function velocity(inv_mass::LowRankInverseMass, ρ)
    (; stds, vecs, vals) = inv_mass
    x = stds .* ρ
    return stds .* (x .+ span_product(vecs, vals .- 1, x))
end

# The position step and end velocity of a leapfrog step with momentum `ρ` and velocity `v`.
# The diagonal form uses `ρ`, which keeps it bitwise equal to walnutpie's leapfrog.
position_step(inv_mass::AbstractVector, step, ρ, v) = step .* inv_mass .* ρ
position_step(inv_mass::LowRankInverseMass, step, ρ, v) = step .* v

end_velocity(inv_mass::AbstractVector, ρ, v) = velocity(inv_mass, ρ)
end_velocity(inv_mass::LowRankInverseMass, ρ, v) = v

logp_momentum(ρ, inv_mass::AbstractVector) = -0.5 * sum(inv_mass .* ρ .^ 2)
logp_momentum(ρ, inv_mass::LowRankInverseMass) = -0.5 * dot(ρ, velocity(inv_mass, ρ))

# With the velocity `v = Σ ρ` already known; the diagonal form keeps its own arithmetic.
logp_momentum(ρ, v, inv_mass::AbstractVector) = logp_momentum(ρ, inv_mass)
logp_momentum(ρ, v, inv_mass::LowRankInverseMass) = -0.5 * dot(ρ, v)

"""
    momentum_dot(inv_mass, ρ, v, x)

`ρ ⋅ Σ x` for the momentum `ρ` with velocity `v = Σ ρ`: `v ⋅ x` for a low-rank inverse mass,
which needs no product with `Σ`, and in the diagonal form's own arithmetic otherwise.
"""
momentum_dot(inv_mass::AbstractVector, ρ, v, x) = dot(ρ, inv_mass .* x)
momentum_dot(inv_mass::LowRankInverseMass, ρ, v, x) = dot(v, x)

"""
    momentum(inv_mass, z)

A momentum with covariance `Σ⁻¹` from a standard normal `z`. For the low-rank form this is
`D⁻¹ (I + U (Λ^(-1/2) - I) Uᵀ) z`.
"""
momentum(inv_mass::AbstractVector, z) = inv.(sqrt.(inv_mass)) .* z

function momentum(inv_mass::LowRankInverseMass, z)
    (; stds, vecs, vals) = inv_mass
    return (z .+ span_product(vecs, inv.(sqrt.(vals)) .- 1, z)) ./ stds
end
