"""
    KineticSamplers.IsokineticIntegrator

The supertype of the integrators of the isokinetic dynamics, [`Leapfrog`](@ref),
[`McLachlan`](@ref) and [`BAOAB`](@ref). An integrator `integrator` defines
`isokinetic_step(integrator, ℓ, inv_mass, state, step, g)` (see `isokinetic_step`) and
`integrator_gradients(integrator)`, its gradients per step; for [`MCLMC`](@ref) with a
[`KineticSamplers.CurvatureCap`](@ref), also `harmonic_mode_phase(integrator)` (see
`default_mode_phase`).
"""
abstract type IsokineticIntegrator end

"""
    Leapfrog()

The isokinetic leapfrog: a half step of the velocity, a full step of the position and another
half step of the velocity, one gradient per step.
"""
struct Leapfrog <: IsokineticIntegrator end

"""
    McLachlan()

McLachlan's minimal-norm second-order scheme for the isokinetic dynamics, two gradients per step.
"""
struct McLachlan <: IsokineticIntegrator end

"""
    BAOAB()

The isokinetic leapfrog with the partial velocity refresh of [`MCLMC`](@ref) between its two half
steps of the position, one gradient per step: a half step of the velocity, a half step of the
position, the refresh over the whole step, a half step of the position and a half step of the
velocity. On a harmonic mode at phase per step `x` (see [Stiff modes in MCLMC](@ref)) its
stationary positions have the target's variance for every `x` below the stability limit of 2,
where [`Leapfrog`](@ref) widens and [`McLachlan`](@ref) narrows them; near that limit, with a
slow refresh, it widens them somewhat. For MCLMC only; without the refresh, as in a halved step's
substeps, it is [`Leapfrog`](@ref).
"""
struct BAOAB <: IsokineticIntegrator end

integrator_gradients(::Leapfrog) = 1
integrator_gradients(::McLachlan) = 2
integrator_gradients(::BAOAB) = 1

"""
    KineticSamplers.MAMSRefresh

The supertype of the ways a [`MAMS`](@ref) transition refreshes the velocity,
[`FullRefresh`](@ref) and [`LangevinRefresh`](@ref). A refresh `refresh` defines
`random_step_count(refresh)`, whether each transition draws its number of steps;
`transition_steps(refresh, rng, params, T, take, j)`, that number;
`refresh_after_step(refresh, rng, params, state, take)`, the state after an integrator step
other than the last; `draws_step_noise(refresh)`, whether `refresh_after_step` draws noise (see
`draw_noise`); and `mams_trajectory_factor(refresh)` for the trajectory length from the
autocorrelation time (see [`AutocorrelationTrajectory`](@ref)).
"""
abstract type MAMSRefresh end

"""
    FullRefresh()

The [`MAMS`](@ref) refresh that draws a new velocity at the start of each transition only and
a number of steps `n` independently of the state, so that its mean is
`trajectory_length / step_size` (see [`IsokineticParams`](@ref)).
"""
struct FullRefresh <: MAMSRefresh end

"""
    LangevinRefresh()

The [`MAMS`](@ref) refresh that takes `n = round(trajectory_length / step_size)` steps (at
least 1) and, after each step but the last, refreshes the velocity partially, as
`(c₁ u + c₂ z / √d)` normalized with `z` standard normal, `c₁ = exp(-step_size / L_partial)`,
`c₂ = √(1 - c₁²)` and `L_partial = 1.25 trajectory_length`, the ratio of Robnik, Cohn-Gordon and
Seljak (2025). The refresh leaves the velocity's uniform distribution unchanged, so `ΔE` sums
the energy changes of the integrator steps only.
"""
struct LangevinRefresh <: MAMSRefresh end

"""
    MAMS(; integrator=McLachlan(), thin=1, shared_steps=true, refresh=FullRefresh())

The Metropolis-adjusted microcanonical sampler (Robnik, Cohn-Gordon and Seljak 2025). Each
transition draws a velocity uniformly on the unit sphere, takes `n` steps of isokinetic
dynamics, and accepts the end point with probability `min(1, exp(-ΔE))`, where `ΔE` is the
change in the energy that includes the kinetic term of the isokinetic dynamics; a rejected
transition stays at its start.

`refresh` is a [`KineticSamplers.MAMSRefresh`](@ref) that sets `n` and what happens to the
velocity between steps: [`FullRefresh`](@ref) draws `n` at random and leaves the velocity alone,
[`LangevinRefresh`](@ref) fixes `n` and refreshes the velocity partially after each step.

`integrator` is a [`KineticSamplers.IsokineticIntegrator`](@ref): [`McLachlan`](@ref) (two
gradients per step) or [`Leapfrog`](@ref) (one gradient per step). Sample with
[`KineticSamplers.init`](@ref), [`KineticSamplers.step!`](@ref) and [`KineticSamplers.run!`](@ref).

Each step's `info` has fields `num_steps`, `num_grads`, `energy_error` (`ΔE` of the
proposal), `accept_prob` and `accepted`. A proposal with a non-finite `ΔE` is rejected.

With `thin = K`, each [`KineticSamplers.step!`](@ref) is a block of `K` transitions, so
[`KineticSamplers.run!`](@ref) records every `K`-th state. `num_steps` and `num_grads` are then summed over the transitions,
`energy_error` and `accept_prob` averaged, and `accepted` is whether any proposal was accepted.

With `shared_steps`, `K` chains stepped together share each transition's number of steps: the first
chain's generator draws them at the start of each step, before its own draws, and every chain
uses them. The number is drawn independently of the states from
the same distribution as without sharing, so each chain on its own is a MAMS chain;
the chains are independent given the shared numbers. Every chain then takes the same number of
integrator steps, so chains stepped together in one batched program finish their transitions
together, where with separate numbers each pass runs until the longest transition of any chain
ends. A single chain draws its own numbers either way. With `LangevinRefresh()` every
transition has the same number of steps and `shared_steps` has no effect.
"""
struct MAMS{I <: IsokineticIntegrator, F <: MAMSRefresh} <: AbstractIsokinetic
    integrator::I
    thin::Int
    shared_steps::Bool
    refresh::F
    function MAMS{I, F}(integrator, thin, shared_steps, refresh) where {I, F}
        thin >= 1 || throw(ArgumentError("thin must be at least 1, got $thin"))
        integrator isa BAOAB && throw(
            ArgumentError(
                "BAOAB refreshes the velocity inside each MCLMC step, which MAMS does not; " *
                    "use Leapfrog() or McLachlan()"
            )
        )
        return new{I, F}(integrator, thin, shared_steps, refresh)
    end
end

function MAMS(;
        integrator::IsokineticIntegrator = McLachlan(), thin = 1, shared_steps = true,
        refresh::MAMSRefresh = FullRefresh()
    )
    return MAMS{typeof(integrator), typeof(refresh)}(integrator, thin, shared_steps, refresh)
end

# The ratio of the partial refresh's length to the trajectory length for Langevin MAMS.
const LANGEVIN_PARTIAL = 1.25

"""
    MCLMC(; integrator=McLachlan(), divergence_threshold=0.25, max_error=divergence_threshold,
          max_step_halvings=3)

Microcanonical Langevin Monte Carlo (Robnik, De Luca, Silverstein and Seljak 2023) without a
Metropolis correction: each step refreshes the velocity partially, by noise that decorrelates
it over a distance of about `trajectory_length`, takes one step of isokinetic dynamics, and
refreshes it again; with [`BAOAB`](@ref) the whole refresh is in the middle of the step
instead. Its draws are biased by the integration error, which a small enough
`step_size` controls.

A step is `n` integrator steps of `step_size / n`, with `n` the `substeps` of the
[`IsokineticParams`](@ref). A step whose energy error exceeds `max_error * √d` in
magnitude, or is not finite, is redone from the same start as `2^k n` integrator steps of
`step_size / (2^k n)`, for the smallest `k` up to `max_step_halvings` that brings the energy
error within `max_error * √d`. Every step advances the dynamics by the same time `step_size`,
so the velocity refreshes are unchanged. A step whose
final energy error exceeds `divergence_threshold * √d` in magnitude, or is not finite,
diverges: it keeps its starting position and draws a new velocity direction. The energy error
of a step grows as `√d` at a fixed error per dimension, which is what the step-size adaptation
targets; the default threshold is about 8 standard deviations at `target_energy_var = 1e-3`.
[Step halving in MCLMC](@ref) analyzes how halving changes the bias of the draws.

Each step's `info` has fields `num_grads`, `energy_error` (the change in energy across the step
as taken, which the step-size adaptation uses), `step_halvings` (the `k` of a step taken as
`2^k n` integrator steps) and `diverged`.

`integrator` is as for [`MAMS`](@ref), or [`BAOAB`](@ref). A BAOAB step of several
integrator steps refreshes the velocity once, at the middle of the step's time, with the noise
of the step's first try.
"""
struct MCLMC{T, I <: IsokineticIntegrator} <: AbstractIsokinetic
    integrator::I
    divergence_threshold::T
    max_error::T
    max_step_halvings::Int
    function MCLMC{T, I}(
            integrator, divergence_threshold, max_error, max_step_halvings
        ) where {T, I}
        divergence_threshold > 0 || throw(
            ArgumentError(
                "divergence_threshold must be positive, got $divergence_threshold"
            )
        )
        0 < max_error <= divergence_threshold || throw(
            ArgumentError(
                "max_error must be positive and at most divergence_threshold " *
                    "($divergence_threshold), got $max_error"
            )
        )
        max_step_halvings >= 0 || throw(
            ArgumentError("max_step_halvings must be nonnegative, got $max_step_halvings")
        )
        return new{T, I}(integrator, divergence_threshold, max_error, max_step_halvings)
    end
end

MCLMC{T}(integrator, divergence_threshold, max_error, max_step_halvings) where {T} =
    MCLMC{T, typeof(integrator)}(integrator, divergence_threshold, max_error, max_step_halvings)

MCLMC(integrator, divergence_threshold, max_error, max_step_halvings) =
    MCLMC{float(promote_type(typeof(divergence_threshold), typeof(max_error)))}(
    integrator, divergence_threshold, max_error, max_step_halvings
)
MCLMC(;
    integrator::IsokineticIntegrator = McLachlan(), divergence_threshold = 0.25, max_error = divergence_threshold,
    max_step_halvings = 3,
) = MCLMC(integrator, divergence_threshold, max_error, max_step_halvings)

metropolis_adjusted(::MCLMC) = false

default_adaptation(::MCLMC, num_warmup, block) = (;
    schedule = [
        refit_stage(num_warmup; block);
        trajectory_windows(whole_blocks(0.15 * num_warmup, block))
    ],
    rules = (;
        step_size = StepSize(; limit = CurvatureCap()), inverse_mass = LowRankMassAdaptation(),
        trajectory_length = AutocorrelationTrajectory(),
    ),
)

default_adaptation(::MAMS, num_warmup, block) = (;
    schedule = [
        refit_stage(num_warmup; block, step_size = StepSize(; trajectory_steps = 10));
        trajectory_windows(whole_blocks(0.15 * num_warmup, block));
        Segment(whole_blocks(0.1 * num_warmup, block), :step_size)
    ],
    rules = (;
        step_size = StepSize(), inverse_mass = LowRankMassAdaptation(),
        trajectory_length = AutocorrelationTrajectory(),
    ),
)

# A velocity is a unit vector in whitened coordinates, so it stays one under a new inverse mass.
# A fresh one would fail its first step far from the typical set, where the gradient aligns the
# chains' own velocities.
refresh_chains!(rngs, state, target, old::KineticKernel{<:AbstractIsokinetic}, new) = state

function warmup_check(alg::MCLMC, stats, adapter)
    tuner = get(final_tuners(adapter), :step_size, nothing)
    target_energy_var = tuner isa StepSizeTuner ? tuner.target : step_size_target(alg)
    problem = energy_problem(energy_statistics(stats, adapter.dimension); target_energy_var)
    isnothing(problem) ||
        @warn "sampling at the warmup's step size may give biased draws: in its last segment, $problem"
    return warn_unmoved(stats, block -> .!block.diverged)
end

warmup_check(::MAMS, stats, adapter) = warn_unmoved(stats, block -> block.accepted)

gradients_per_step(alg::AbstractIsokinetic) = integrator_gradients(alg.integrator)

"""
    max_energy_error(alg)

For an unadjusted sampler that reports `step_halvings`, the energy error per `√d` above which
it redoes a step with half the step size, which [`EnergyNewton`](@ref) counts for a halved step.
"""
max_energy_error(alg::MCLMC) = alg.max_error

"""
    IsokineticParams(step_size, trajectory_length, inverse_mass, substeps=1)
    IsokineticParams(params::IsokineticParams; step_size, trajectory_length, inverse_mass,
                     substeps)

The tuned parameters of [`MAMS`](@ref) and [`MCLMC`](@ref): the integrator step size, the
trajectory length (the mean distance of a MAMS trajectory, and the velocity decorrelation
distance of MCLMC), the inverse mass (a vector holding its diagonal, or a
[`LowRankInverseMass`](@ref)), and for MCLMC the number of integrator steps of
`step_size / substeps` in each step of time `step_size`; MAMS takes `substeps = 1`. Distances
are in the coordinates whitened by the inverse mass, in which the velocity has unit length.
The second form copies `params` with the fields given replaced.
"""
struct IsokineticParams{T, L, V, N}
    step_size::T
    trajectory_length::L
    inverse_mass::V
    substeps::N
    function IsokineticParams{T, L, V, N}(
            step_size, trajectory_length, inverse_mass, substeps
        ) where {T, L, V, N}
        step_size isa Real && !(isfinite(step_size) && step_size > 0) &&
            throw(ArgumentError("step_size must be finite and positive, got $step_size"))
        trajectory_length isa Real && !(trajectory_length > 0) && throw(
            ArgumentError("trajectory_length must be positive, got $trajectory_length")
        )
        (substeps isa AbstractFloat || substeps isa Integer && substeps < 1) && throw(ArgumentError("substeps must be a positive integer, got $substeps"))
        return new{T, L, V, N}(step_size, trajectory_length, inverse_mass, substeps)
    end
end

IsokineticParams(step_size, trajectory_length, inverse_mass, substeps = 1) =
    IsokineticParams{
    typeof(step_size), typeof(trajectory_length), typeof(inverse_mass), typeof(substeps),
}(step_size, trajectory_length, inverse_mass, substeps)

IsokineticParams(
    params::IsokineticParams; step_size = params.step_size,
    trajectory_length = params.trajectory_length, inverse_mass = params.inverse_mass,
    substeps = params.substeps,
) = IsokineticParams(step_size, trajectory_length, inverse_mass, substeps)

"""
    IsokineticState(θ, u, logp, grad)

A position `θ` with its unit velocity `u` (in the whitened coordinates), its log density `logp`
and the gradient `grad` of the log density. [`MCLMC`](@ref) carries the velocity from step to
step; [`MAMS`](@ref) draws a new one each transition.
"""
struct IsokineticState{V, T} <: AbstractKineticState
    θ::V
    u::V
    logp::T
    grad::V
end

Base.copy(state::IsokineticState) =
    IsokineticState(copy(state.θ), copy(state.u), copy(state.logp), copy(state.grad))

"""
    KineticSamplers.init(rng, ℓ, alg::AbstractIsokinetic, θ)

The [`IsokineticState`](@ref) at `θ` of the log density `ℓ`, with a velocity drawn from `rng`.
"""
function init(rng, ℓ, alg::AbstractIsokinetic, θ)
    length(θ) >= 2 ||
        throw(ArgumentError("isokinetic dynamics need at least 2 dimensions, got $(length(θ))"))
    state = log_density_state(ℓ, θ)
    return IsokineticState(state.θ, unit_vector(draw_momentum(rng, θ)), state.logp, state.grad)
end

unit_vector(z) = z ./ position_norm(z)

select_state(condition, a::IsokineticState, b::IsokineticState) = IsokineticState(
    select(condition, a.θ, b.θ), select(condition, a.u, b.u),
    ifelse(condition, a.logp, b.logp), select(condition, a.grad, b.grad)
)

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
whitened(inv_mass::AbstractVector, x) = map_arrays((a, m) -> sqrt.(m) .* a, x, inv_mass)

function whitened(inv_mass::LowRankInverseMass, x)
    (; stds, vecs, vals) = inv_mass
    y = map_arrays((a, s) -> s .* a, x, stds)
    return y .+ span_product(vecs, sqrt.(vals) .- 1, y)
end

"""
    unwhitened(inv_mass, u)

`L u` (see `whitened`), which takes a velocity in the whitened coordinates to the
original ones.
"""
unwhitened(inv_mass::AbstractVector, u) = whitened(inv_mass, u)

function unwhitened(inv_mass::LowRankInverseMass, u)
    (; stds, vecs, vals) = inv_mass
    return map_arrays((x, y, s) -> s .* (x .+ y), u, span_product(vecs, sqrt.(vals) .- 1, u), stds)
end

"""
    isokinetic_velocity(inv_mass, u, grad, step)
    isokinetic_velocity(u, g, step)

The exact flow for time `step` of the velocity part of the isokinetic (ESH) dynamics of
Steeg and Galstyan (2021), in the form of Robnik et al. (2023) that has no overflowing
exponentials: the unit velocity `u` turns toward the whitened gradient
`g = whitened(inv_mass, grad)`. Returns the new velocity and the change in kinetic energy,
`(d - 1)` times the log of the factor by which the flow stretches the velocity's length before
normalization.
"""
isokinetic_velocity(inv_mass, u, grad, step) =
    isokinetic_velocity(u, whitened(inv_mass, grad), step)

function isokinetic_velocity(u, g, step)
    g_norm = position_norm(g)
    e = ifelse(g_norm > 0, one(g_norm) / g_norm, zero(g_norm)) .* g
    # Rounding can put |u ⋅ e| above 1, which would make `stretch` negative.
    ue = clamp(position_dot(u, e), -one(g_norm), one(g_norm))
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
    isokinetic_step(integrator, ℓ, inv_mass, state::IsokineticState, step)
    isokinetic_step(integrator, ℓ, inv_mass, state::IsokineticState, step, g)

One step of `integrator` from `state`. Returns the new state and the change
in kinetic energy across it, and, given the whitened gradient `g` of `state`, that of the new
state: a trajectory that passes it on takes one product with the inverse mass fewer per step.
"""
function isokinetic_step(integrator, ℓ, inv_mass, state, step)
    next, kinetic_change, _ = isokinetic_step(
        integrator, ℓ, inv_mass, state, step, whitened(inv_mass, state.grad)
    )
    return next, kinetic_change
end

function isokinetic_step(::McLachlan, ℓ, inv_mass, state, step, g)
    (; θ, u) = state
    b = oftype(step, MCLACHLAN_B)
    u, k1 = isokinetic_velocity(u, g, b * step)
    θ, _, grad = isokinetic_position(ℓ, inv_mass, θ, u, step / 2)
    g = whitened(inv_mass, grad)
    u, k2 = isokinetic_velocity(u, g, (1 - 2b) * step)
    θ, logp, grad = isokinetic_position(ℓ, inv_mass, θ, u, step / 2)
    g = whitened(inv_mass, grad)
    u, k3 = isokinetic_velocity(u, g, b * step)
    return IsokineticState(θ, u, logp, grad), k1 + k2 + k3, g
end

function isokinetic_step(::Leapfrog, ℓ, inv_mass, state, step, g)
    (; θ, u) = state
    u, k1 = isokinetic_velocity(u, g, step / 2)
    θ, logp, grad = isokinetic_position(ℓ, inv_mass, θ, u, step)
    g = whitened(inv_mass, grad)
    u, k2 = isokinetic_velocity(u, g, step / 2)
    return IsokineticState(θ, u, logp, grad), k1 + k2, g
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

may_advance(::MAMS) = true

# The first transition from `state` started, and the sums of the transitions' info. `g_state`
# is the whitened gradient of `state` and `g` that of `proposal`.
function start_step(rng, ℓ, alg::MAMS, params, state)
    params.substeps isa Integer && params.substeps != 1 &&
        throw(ArgumentError("MAMS takes substeps = 1, got $(params.substeps)"))
    proposal, n = start_transition(rng, alg, params, state, true, 1)
    g_state = whitened(params.inverse_mass, state.grad)
    T = typeof(state.logp)
    return (;
        state, g_state, proposal, g = g_state, n, i = traced(0),
        kinetic_change = traced(zero(T)), transitions = traced(0), num_steps = traced(0),
        num_grads = traced(0), energy_total = traced(zero(T)), accept_total = traced(zero(T)),
        accepted = traced(false),
    )
end

advancing(alg::MAMS, m) = m.transitions < alg.thin

# One integrator step of the current transition; after its last step, the accept/reject and
# the start of the next transition, if any.
function advance_step(rng, ℓ, alg::MAMS, params, m)
    proposal, k, g = isokinetic_step(
        alg.integrator, ℓ, params.inverse_mass, m.proposal, params.step_size, m.g
    )
    kinetic_change = m.kinetic_change + k
    i = m.i + 1
    ends = i == m.n
    proposal = refresh_after_step(alg.refresh, rng, params, proposal, !ends)
    next, info = finish_transition(rng, alg, m.state, proposal, kinetic_change, m.n, ends)
    state = select_state(ends, next, m.state)
    g_state = select(ends & info.accepted, g, m.g_state)
    transitions = ifelse(ends, m.transitions + 1, m.transitions)
    starts = ends & (transitions < alg.thin)
    start, n = start_transition(rng, alg, params, state, starts, transitions + 1)
    return (;
        state, g_state, proposal = select_state(starts, start, proposal),
        g = select(starts, g_state, g), n = ifelse(starts, n, m.n), i = ifelse(starts, 0, i),
        kinetic_change = ifelse(starts, zero(kinetic_change), kinetic_change), transitions,
        num_steps = ifelse(ends, m.num_steps + info.num_steps, m.num_steps),
        num_grads = ifelse(ends, m.num_grads + info.num_grads, m.num_grads),
        energy_total = ifelse(ends, m.energy_total + info.energy_error, m.energy_total),
        accept_total = ifelse(ends, m.accept_total + info.accept_prob, m.accept_total),
        accepted = m.accepted | (ends & info.accepted),
    )
end

function finish_step(rng, alg::MAMS, params, state, m)
    info = (;
        m.num_steps, m.num_grads, energy_error = m.energy_total / alg.thin,
        accept_prob = m.accept_total / alg.thin, m.accepted,
    )
    return m.state, info
end

# The start of the `j`-th proposal of a step from `state`, a copy with a new velocity, and its
# number of integrator steps, drawn where `take` holds.
function start_transition(rng, alg::MAMS, params, state, take, j)
    h, inv_mass = params.step_size, params.inverse_mass
    check_axes(state, inv_mass)
    T = typeof(state.logp)
    u0 = unit_vector(draw_momentum(rng, state.θ, take))
    n = transition_steps(alg.refresh, rng, params, T, take, j)
    return IsokineticState(copy(state.θ), u0, copy(state.logp), copy(state.grad)), n
end

function transition_steps(::FullRefresh, rng, params, ::Type{T}, take, j) where {T}
    scale = num_steps_scale(params.trajectory_length / params.step_size)
    return max(unsafe_trunc(Int, ceil(step_count_uniform(rng, T, take, j) * scale)), 1)
end

transition_steps(::LangevinRefresh, rng, params, ::Type{T}, take, j) where {T} =
    max(unsafe_trunc(Int, round(params.trajectory_length / params.step_size)), 1)

random_step_count(::FullRefresh) = true
random_step_count(::LangevinRefresh) = false

draws_step_noise(::FullRefresh) = false
draws_step_noise(::LangevinRefresh) = true

refresh_after_step(::FullRefresh, rng, params, state, take) = state

# `state` with its velocity refreshed partially, where `take` holds.
function refresh_after_step(::LangevinRefresh, rng, params, state, take)
    noise = draw_noise(rng, state.u, take)
    L_partial = LANGEVIN_PARTIAL * params.trajectory_length
    u = select(take, refreshed(state.u, noise, params.step_size, L_partial), state.u)
    return IsokineticState(state.θ, u, state.logp, state.grad)
end

# The accept/reject of `proposal`, reached from `state` in `n` integrator steps that changed
# the kinetic energy by `kinetic_change`, drawn where `take` holds. Returns the new state and
# the transition's info.
function finish_transition(rng, alg::MAMS, state, proposal, kinetic_change, n, take = true)
    T = typeof(state.logp)
    raw_error = kinetic_change - (proposal.logp - state.logp)
    energy_error = ifelse(isnan(raw_error), oftype(raw_error, Inf), raw_error)
    accept_prob = min(one(T), exp(-energy_error))
    accepted = draw_uniform(rng, T, take) < accept_prob
    new_state = select_state(accepted, proposal, state)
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
partial_refresh(rng, u, step, trajectory_length) =
    refreshed(u, draw_momentum(rng, u), step, trajectory_length)

# `u` refreshed as by `partial_refresh`, with the standard Gaussian draw `noise`.
function refreshed(u, noise, step, trajectory_length)
    ν = sqrt(expm1(2 * step / trajectory_length) / length(u))
    return unit_vector(u .+ ν .* noise)
end

may_advance(::MCLMC) = true

# The velocity refresh and the first integrator step of time `h / n` from `state`, with `n`
# the substeps. `taken` is the step as taken so far: its end state, energy error, number of
# halvings and number of integrator steps, set once the first try of `n` integrator steps is done. The other fields are the try
# in progress, of `num_micro_steps` integrator steps of which `i` are done, its number of
# halvings, and the number of integrator steps of all tries.
function start_step(rng, ℓ, alg::MCLMC, params, state)
    h, L, inv_mass = params.step_size, params.trajectory_length, params.inverse_mass
    check_axes(state, inv_mass)
    g = whitened(inv_mass, state.grad)
    n = traced(params.substeps)
    noise = draw_momentum(rng, state.u)
    u = start_velocity(alg.integrator, state.u, noise, h, L)
    start = IsokineticState(state.θ, u, state.logp, state.grad)
    moved, kinetic_change, g_moved =
        mclmc_substep(alg.integrator, ℓ, inv_mass, start, h, 1, n, g, noise, L)
    energy_error = kinetic_change - (moved.logp - start.logp)
    taken = (; moved, energy_error, step_halvings = traced(0), num_steps = traced(1))
    return (;
        start, g, taken, moved, g_moved, kinetic_change, i = traced(1), num_micro_steps = n,
        halvings = traced(0), num_steps = traced(1), noise,
    )
end

# The velocity a step starts from: refreshed over half the step, or for BAOAB, whose refresh
# is inside the step, unchanged.
start_velocity(integrator, u, noise, h, L) = refreshed(u, noise, h / 2, L)
start_velocity(::BAOAB, u, noise, h, L) = u

# The velocity a step that did not diverge ends with.
end_velocity(integrator, u, noise, h, L) = refreshed(u, noise, h / 2, L)
end_velocity(::BAOAB, u, noise, h, L) = u

# Integrator step `i` of `n` of time `h / n` in a step of time `h`, refreshing the velocity
# with `noise` where the integrator does: for BAOAB, over the whole step at its middle, which
# is in the middle of integrator step `i` when `2i - 1 == n` and after it when `2i == n`.
mclmc_substep(integrator, ℓ, inv_mass, state, h, i, n, g, noise, L) =
    isokinetic_step(integrator, ℓ, inv_mass, state, h / n, g)

function mclmc_substep(::BAOAB, ℓ, inv_mass, state, h, i, n, g, noise, L)
    s = h / n
    u, k1 = isokinetic_velocity(state.u, g, s / 2)
    θ = state.θ .+ (s / 2) .* unwhitened(inv_mass, u)
    u = select(2 * i - 1 == n, refreshed(u, noise, h, L), u)
    θ, logp, grad = isokinetic_position(ℓ, inv_mass, θ, u, s / 2)
    g = whitened(inv_mass, grad)
    u, k2 = isokinetic_velocity(u, g, s / 2)
    u = select(2 * i == n, refreshed(u, noise, h, L), u)
    return IsokineticState(θ, u, logp, grad), k1 + k2, g
end

isokinetic_step(::BAOAB, ℓ, inv_mass, state, step, g) =
    isokinetic_step(Leapfrog(), ℓ, inv_mass, state, step, g)

advancing(alg::MCLMC, m) = (m.i < m.num_micro_steps) |
    needs_halving(alg, m.taken.step_halvings, m.taken.energy_error, length(m.start.θ))

needs_halving(alg::MCLMC, step_halvings, energy_error, d) =
    (step_halvings < alg.max_step_halvings) & !(abs(energy_error) <= alg.max_error * sqrt(d))

# One integrator step of the try in progress, or of a new try from `m.start` with twice the
# integrator steps once a try is done. A finished try replaces `m.taken`.
function advance_step(rng, ℓ, alg::MCLMC, params, m)
    (; start, g, taken) = m
    restart = m.i == m.num_micro_steps
    num_micro_steps = ifelse(restart, 2 * m.num_micro_steps, m.num_micro_steps)
    halvings = ifelse(restart, m.halvings + 1, m.halvings)
    i = ifelse(restart, 1, m.i + 1)
    moved, k, g_moved = mclmc_substep(
        alg.integrator, ℓ, params.inverse_mass, select_state(restart, start, m.moved),
        params.step_size, i, num_micro_steps, select(restart, g, m.g_moved), m.noise,
        params.trajectory_length
    )
    kinetic_change = ifelse(restart, k, m.kinetic_change + k)
    num_steps = m.num_steps + 1
    redone = (;
        moved, energy_error = kinetic_change - (moved.logp - start.logp),
        step_halvings = halvings, num_steps,
    )
    taken = select_leaves(i == num_micro_steps, redone, taken)
    return (;
        start, g, taken, moved, g_moved, kinetic_change, i, num_micro_steps, halvings, num_steps,
        m.noise,
    )
end

# The second velocity refresh after the step taken from `state` (none for BAOAB), or a new
# velocity if the step diverged. Returns the new state and the step's info.
function finish_step(rng, alg::MCLMC, params, state, m)
    h, L = params.step_size, params.trajectory_length
    (; moved, energy_error, step_halvings, num_steps) = m.taken
    noise = draw_momentum(rng, moved.u)
    diverged = !(abs(energy_error) <= alg.divergence_threshold * sqrt(length(state.θ)))
    # A diverged step must not keep its velocity: a slowly refreshed one would repeat it.
    new_state = select_state(
        diverged, IsokineticState(state.θ, unit_vector(noise), state.logp, state.grad),
        IsokineticState(
            moved.θ, end_velocity(alg.integrator, moved.u, noise, h, L), moved.logp, moved.grad
        )
    )
    num_grads = gradients_per_step(alg) * num_steps
    info = (; num_grads, energy_error, step_halvings, diverged)
    return new_state, info
end

info_prototype(::MAMS, θ) = (;
    num_steps = 0, num_grads = 0, energy_error = zero(eltype(θ)),
    accept_prob = zero(eltype(θ)), accepted = false,
)

info_prototype(::MCLMC, θ) =
    (; num_grads = 0, energy_error = zero(eltype(θ)), step_halvings = 0, diverged = false)
