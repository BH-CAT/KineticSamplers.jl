"""
    MAMS(; integrator=:mclachlan)

The Metropolis-adjusted microcanonical sampler (Robnik, Cohn-Gordon and Seljak 2025). Each
transition draws a velocity uniformly on the unit sphere, takes `n` steps of isokinetic
dynamics, with `n` drawn independently of the state so that its mean is
`trajectory_length / step_size` (see [`IsokineticParameters`](@ref)), and accepts the end point
with probability `min(1, exp(-ΔE))`, where `ΔE` is the change in the energy that includes the
kinetic term of the isokinetic dynamics.

`integrator` is `:mclachlan` (McLachlan's minimal-norm scheme, two gradients per step) or
`:leapfrog` (one gradient per step). Sample with [`Walnuts.init`](@ref),
[`Walnuts.step`](@ref) and [`Walnuts.run`](@ref).
"""
struct MAMS
    integrator::Symbol
    function MAMS(integrator)
        check_integrator(integrator)
        return new(integrator)
    end
end

MAMS(; integrator = :mclachlan) = MAMS(integrator)

"""
    MCLMC(; integrator=:mclachlan)

Microcanonical Langevin Monte Carlo (Robnik, De Luca, Silverstein and Seljak 2023) without a
Metropolis correction: each step refreshes the velocity partially, by noise that decorrelates
it over a distance of about `trajectory_length`, takes one step of isokinetic dynamics, and
refreshes it again. Its draws are biased by the integration error, which a small enough
`step_size` controls.

`integrator` is as for [`MAMS`](@ref).
"""
struct MCLMC
    integrator::Symbol
    function MCLMC(integrator)
        check_integrator(integrator)
        return new(integrator)
    end
end

MCLMC(; integrator = :mclachlan) = MCLMC(integrator)

const Isokinetic = Union{MAMS, MCLMC}

function check_integrator(integrator)
    integrator in (:mclachlan, :leapfrog) || throw(
        ArgumentError("integrator must be :mclachlan or :leapfrog, got $(repr(integrator))")
    )
    return integrator
end

gradients_per_step(alg::Isokinetic) = alg.integrator === :mclachlan ? 2 : 1

"""
    IsokineticParameters(step_size, trajectory_length, inverse_mass)

The tuned parameters of [`MAMS`](@ref) and [`MCLMC`](@ref): the integrator step size, the
trajectory length (the mean distance of a MAMS trajectory, and the velocity decorrelation
distance of MCLMC), and the inverse mass (a vector holding its diagonal, or a
[`LowRankInverseMass`](@ref)). Distances are in the coordinates whitened by the inverse mass,
in which the velocity has unit length.
"""
struct IsokineticParameters{T, L, V}
    step_size::T
    trajectory_length::L
    inverse_mass::V
    function IsokineticParameters{T, L, V}(
            step_size, trajectory_length, inverse_mass
        ) where {T, L, V}
        step_size isa Real && !(isfinite(step_size) && step_size > 0) &&
            throw(ArgumentError("step_size must be finite and positive, got $step_size"))
        trajectory_length isa Real && !(trajectory_length > 0) && throw(
            ArgumentError("trajectory_length must be positive, got $trajectory_length")
        )
        return new{T, L, V}(step_size, trajectory_length, inverse_mass)
    end
end

IsokineticParameters(step_size, trajectory_length, inverse_mass) = IsokineticParameters{
    typeof(step_size), typeof(trajectory_length), typeof(inverse_mass),
}(step_size, trajectory_length, inverse_mass)

"""
    IsokineticState(θ, u, logp, grad)

A position `θ` with its unit velocity `u` (in the whitened coordinates), its log density `logp`
and the gradient `grad` of the log density. [`MCLMC`](@ref) carries the velocity from step to
step; [`MAMS`](@ref) draws a new one each transition.
"""
struct IsokineticState{V, T}
    θ::V
    u::V
    logp::T
    grad::V
end

Base.copy(state::IsokineticState) =
    IsokineticState(copy(state.θ), copy(state.u), copy(state.logp), copy(state.grad))

"""
    Walnuts.init(alg::Union{MAMS, MCLMC}, ℓ, θ; rng=Random.default_rng())

The [`IsokineticState`](@ref) at `θ` of the log density `ℓ`, with a velocity drawn from `rng`.
"""
function init(alg::Isokinetic, ℓ, θ; rng = default_rng())
    length(θ) >= 2 ||
        throw(ArgumentError("isokinetic dynamics need at least 2 dimensions, got $(length(θ))"))
    state = log_density_state(ℓ, θ)
    return IsokineticState(state.θ, unit_vector(draw_momentum(rng, θ)), state.logp, state.grad)
end

unit_vector(z) = z ./ norm(z)

function check_axes(state::IsokineticState, inv_mass)
    axes(state.θ) == axes(state.u) == axes(state.grad) == mass_axes(inv_mass) || throw(
        DimensionMismatch(
            "θ, u, grad and inv_mass must have the same axes: $(axes(state.θ)), " *
                "$(axes(state.u)), $(axes(state.grad)), $(mass_axes(inv_mass))"
        )
    )
    return state
end

"""
    whitened(inv_mass, x)

`Lᵀ x` for the factor `L = D (I + U (Λ^(1/2) - I) Uᵀ)` of the inverse mass `Σ = L Lᵀ` (`L` is
`Diagonal(sqrt.(inv_mass))` for a diagonal one), which takes a gradient to the whitened
coordinates.
"""
whitened(inv_mass::AbstractVector, x) = sqrt.(inv_mass) .* x

function whitened(inv_mass::LowRankInverseMass, x)
    (; stds, vecs, vals) = inv_mass
    y = stds .* x
    return y .+ vecs * ((sqrt.(vals) .- 1) .* (vecs' * y))
end

"""
    unwhitened(inv_mass, u)

`L u` (see [`whitened`](@ref)), which takes a velocity in the whitened coordinates to the
original ones.
"""
unwhitened(inv_mass::AbstractVector, u) = sqrt.(inv_mass) .* u

function unwhitened(inv_mass::LowRankInverseMass, u)
    (; stds, vecs, vals) = inv_mass
    return stds .* (u .+ vecs * ((sqrt.(vals) .- 1) .* (vecs' * u)))
end

"""
    isokinetic_velocity(inv_mass, u, grad, step)

The exact flow for time `step` of the velocity part of the isokinetic (ESH) dynamics of
Steeg and Galstyan (2021), in the form of Robnik et al. (2023) that has no overflowing
exponentials: the unit velocity `u` turns toward the whitened gradient. Returns the new
velocity and the change in kinetic energy, `(d - 1)` times the log of the factor by which the
flow stretches the velocity's length before normalization.
"""
function isokinetic_velocity(inv_mass, u, grad, step)
    g = whitened(inv_mass, grad)
    g_norm = norm(g)
    e = ifelse(g_norm > 0, one(g_norm) / g_norm, zero(g_norm)) .* g
    ue = dot(u, e)
    d1 = length(u) - 1
    δ = step * g_norm / d1
    ζ = exp(-δ)
    raw = ((1 - ζ) * (1 + ζ + ue * (1 - ζ))) .* e .+ (2 * ζ) .* u
    stretch = ifelse(
        ζ^2 <= 1, (1 + ue) * (1 - ζ^2) + 2 * ζ^2, (1 - ue) * (ζ^2 - 1) + 2
    )
    return unit_vector(raw), (δ - log(oftype(δ, 2)) + log(stretch)) * d1
end

function isokinetic_position(ℓ, inv_mass, θ, u, step)
    θ = θ .+ step .* unwhitened(inv_mass, u)
    logp, grad = logdensity_and_gradient(ℓ, θ)
    return θ, logp, grad
end

const MCLACHLAN_B = 0.1931833275037836

"""
    isokinetic_step(alg, ℓ, inv_mass, state::IsokineticState, step)

One step of the integrator `alg.integrator` from `state`. Returns the new state and the change
in kinetic energy across it.
"""
function isokinetic_step(alg, ℓ, inv_mass, state, step)
    (; θ, u, grad) = state
    if alg.integrator === :mclachlan
        u, k1 = isokinetic_velocity(inv_mass, u, grad, MCLACHLAN_B * step)
        θ, _, grad = isokinetic_position(ℓ, inv_mass, θ, u, step / 2)
        u, k2 = isokinetic_velocity(inv_mass, u, grad, (1 - 2 * MCLACHLAN_B) * step)
        θ, logp, grad = isokinetic_position(ℓ, inv_mass, θ, u, step / 2)
        u, k3 = isokinetic_velocity(inv_mass, u, grad, MCLACHLAN_B * step)
        return IsokineticState(θ, u, logp, grad), k1 + k2 + k3
    else
        u, k1 = isokinetic_velocity(inv_mass, u, grad, step / 2)
        θ, logp, grad = isokinetic_position(ℓ, inv_mass, θ, u, step)
        u, k2 = isokinetic_velocity(inv_mass, u, grad, step / 2)
        return IsokineticState(θ, u, logp, grad), k1 + k2
    end
end

"""
    num_steps_scale(mean_steps)

The `s` for which `ceil(U * s)`, with `U` uniform on (0, 1), has mean `mean_steps` (at least 1).
"""
function num_steps_scale(mean_steps)
    μ = max(mean_steps, one(mean_steps))
    k = floor(2 * μ - 1)
    return k + k * (μ - (k + 1) / 2) / (k + 1 - μ)
end

"""
    Walnuts.step(rng, alg::MAMS, ℓ, params::IsokineticParameters, state::IsokineticState)

One MAMS transition from `state`. Returns `(state′, info)`; `info` has fields `num_steps`,
`num_grads`, `energy_error` (`ΔE` of the proposal), `accept_prob` and `accepted`. A proposal
with a non-finite `ΔE` is rejected.
"""
function step(rng, alg::MAMS, ℓ, params::IsokineticParameters, state::IsokineticState)
    h, inv_mass = params.step_size, params.inverse_mass
    check_axes(state, inv_mass)
    T = typeof(state.logp)
    u0 = unit_vector(draw_momentum(rng, state.θ))
    scale = num_steps_scale(params.trajectory_length / h)
    n = max(unsafe_trunc(Int, ceil(draw_uniform(rng, T) * scale)), 1)
    proposal = IsokineticState(copy(state.θ), u0, copy(state.logp), copy(state.grad))
    kinetic_change = traced(zero(T))
    i = traced(0)
    @trace track_numbers = false while i < n
        proposal, k = isokinetic_step(alg, ℓ, inv_mass, proposal, h)
        kinetic_change += k
        i += 1
    end
    raw_error = kinetic_change - (proposal.logp - state.logp)
    energy_error = ifelse(isnan(raw_error), oftype(raw_error, Inf), raw_error)
    accept_prob = min(one(T), exp(-energy_error))
    accepted = draw_uniform(rng, T) < accept_prob
    new_state = IsokineticState(
        select(accepted, proposal.θ, state.θ), proposal.u,
        ifelse(accepted, proposal.logp, state.logp), select(accepted, proposal.grad, state.grad)
    )
    info = (;
        num_steps = n, num_grads = gradients_per_step(alg) * n, energy_error, accept_prob,
        accepted,
    )
    return new_state, info
end

"""
    partial_refresh(rng, u, step, trajectory_length)

`u` moved by Gaussian noise that decorrelates the velocity over a distance of
`trajectory_length` and renormalized.
"""
function partial_refresh(rng, u, step, trajectory_length)
    ν = sqrt(expm1(2 * step / trajectory_length) / length(u))
    return unit_vector(u .+ ν .* draw_momentum(rng, u))
end

"""
    Walnuts.step(rng, alg::MCLMC, ℓ, params::IsokineticParameters, state::IsokineticState)

One MCLMC step from `state`. Returns `(state′, info)`; `info` has fields `num_grads`,
`energy_error` (the change in energy across the step, which the step-size adaptation uses) and
`diverged`. A step that reaches a non-finite log density or energy keeps `state`'s position
and reports `diverged`.
"""
function step(rng, alg::MCLMC, ℓ, params::IsokineticParameters, state::IsokineticState)
    h, L, inv_mass = params.step_size, params.trajectory_length, params.inverse_mass
    check_axes(state, inv_mass)
    u = partial_refresh(rng, state.u, h / 2, L)
    moved, kinetic_change = isokinetic_step(
        alg, ℓ, inv_mass, IsokineticState(state.θ, u, state.logp, state.grad), h
    )
    u = partial_refresh(rng, moved.u, h / 2, L)
    energy_error = kinetic_change - (moved.logp - state.logp)
    diverged = !isfinite(energy_error)
    new_state = IsokineticState(
        select(diverged, state.θ, moved.θ), select(diverged, state.u, u),
        ifelse(diverged, state.logp, moved.logp), select(diverged, state.grad, moved.grad)
    )
    info = (; num_grads = gradients_per_step(alg), energy_error, diverged)
    return new_state, info
end

"""
    Walnuts.run(rng, alg::Union{MAMS, MCLMC}, ℓ, params::IsokineticParameters,
                state::IsokineticState, n)

`n` calls of [`Walnuts.step`](@ref) in one loop, which is one compiled program under Reactant.

Returns `(state′, trace)`: `trace.positions` has one column per step, and the other fields of
`trace` are vectors of the `info` fields of [`Walnuts.step`](@ref).
"""
function run(
        rng, alg::Isokinetic, ℓ, params::IsokineticParameters, state::IsokineticState,
        n::Integer
    )
    θ = state.θ
    indices = Base.OneTo(n)
    trace = (; positions = similar(θ, (axes(θ, 1), indices)), isokinetic_info_vectors(alg, θ, indices)...)
    state = copy(state)
    i = traced(0)
    @trace track_numbers = false while i < n
        i += 1
        state, info = step(rng, alg, ℓ, params, state)
        record!(trace, i, state.θ, info)
    end
    return state, trace
end

isokinetic_info_vectors(::MAMS, θ, indices) = (;
    num_steps = similar(θ, Int, indices), num_grads = similar(θ, Int, indices),
    energy_error = similar(θ, indices), accept_prob = similar(θ, indices),
    accepted = similar(θ, Bool, indices),
)

isokinetic_info_vectors(::MCLMC, θ, indices) = (;
    num_grads = similar(θ, Int, indices), energy_error = similar(θ, indices),
    diverged = similar(θ, Bool, indices),
)
