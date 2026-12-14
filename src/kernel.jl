"""
    KineticSamplers.UTurnCriterion

The supertype of the no-U-turn criteria of [`WALNUTS`](@ref), [`GeneralizedUTurn`](@ref) and
[`EndpointUTurn`](@ref).
"""
abstract type UTurnCriterion end

"""
    GeneralizedUTurn()

Stan's no-U-turn criterion: the momentum at either end of a trajectory points against its
summed momenta, checked also across the boundary of each merge.
"""
struct GeneralizedUTurn <: UTurnCriterion end

"""
    EndpointUTurn()

walnutpie's no-U-turn criterion: the momentum at either end of a trajectory points against
the end-to-end displacement.
"""
struct EndpointUTurn <: UTurnCriterion end

"""
    KineticSamplers.StepSelection

The supertype of the ways a [`WALNUTS`](@ref) macro step picks its micro steps,
[`DeterministicSelection`](@ref) and [`RandomizedSelection`](@ref).
"""
abstract type StepSelection end

"""
    DeterministicSelection()

walnutpie's step selection, the paper's WALNUTS-D: a macro step takes the smallest count of
micro steps within `max_error` and ends the orbit unless the same count would be chosen
backward from the end. [`KineticSamplers.replay_failure`](@ref) needs it.
"""
struct DeterministicSelection <: StepSelection end

"""
    RandomizedSelection()

The paper's WALNUTS-R2P: a macro step takes the smallest count of micro steps within
`max_error` with probability 2/3 or twice it with probability 1/3, and weights each point by
the ratio of the backward to the forward probabilities of the counts on its path; the orbit
ends only where that ratio is 0. An adaptation opening, which relaxes each macro step, selects
deterministically.
"""
struct RandomizedSelection <: StepSelection end

"""
    KineticSamplers.WalnutsDynamics

The supertype of the dynamics of a [`WALNUTS`](@ref) orbit, [`EuclideanDynamics`](@ref) and
[`IsokineticDynamics`](@ref).
"""
abstract type WalnutsDynamics end

"""
    EuclideanDynamics()

Hamiltonian dynamics with the Gaussian kinetic energy of the inverse mass, integrated by
leapfrog, in a [`WALNUTS`](@ref) orbit.
"""
struct EuclideanDynamics <: WalnutsDynamics end

"""
    IsokineticDynamics()

The isokinetic dynamics of [`MAMS`](@ref) in a [`WALNUTS`](@ref) orbit, integrated by the
isokinetic leapfrog: the velocity has unit length in the coordinates whitened by the inverse
mass. Step sizes are distances in the whitened coordinates, about `√d` times the Euclidean
ones, and need at least 2 dimensions. A state's momentum is `L⁻ᵀ u` for its unit velocity `u`
in the whitened coordinates (see `whitened`), so the U-turn checks compare whitened
velocities, and its joint log density is the log density minus the kinetic energy gained since
the start of the orbit.
"""
struct IsokineticDynamics <: WalnutsDynamics end

"""
    WALNUTS(; max_error=0.5, max_step_halvings=5, max_depth=10, uturn=GeneralizedUTurn(),
            min_depth=0, step_selection=DeterministicSelection(), record_failures=false,
            dynamics=EuclideanDynamics())

The WALNUTS sampler (within-orbit adaptive leapfrog no-U-turn sampler) with these settings,
which are fixed in a compiled sampling loop:

- `max_error`: largest allowed absolute change in the joint log density across a macro step;
- `max_step_halvings`: number of attempts per macro step, each halving the micro step size and
  doubling the number of micro steps;
- `max_depth`: largest number of trajectory doublings;
- `uturn`: the no-U-turn criterion, a [`KineticSamplers.UTurnCriterion`](@ref):
  [`GeneralizedUTurn`](@ref) or [`EndpointUTurn`](@ref);
- `min_depth`: the U-turn criterion is not checked for subtrees of depth `min_depth` or less,
  so every orbit that does not fail spans at least `2^min_depth` macro steps;
- `step_selection`: how a macro step picks its micro steps, a
  [`KineticSamplers.StepSelection`](@ref): [`DeterministicSelection`](@ref) or
  [`RandomizedSelection`](@ref);
- `record_failures`: when true, each transition's `info` also holds `failure_θ`, `failure_ρ`
  and `failure_step`, the position, momentum and signed macro step size at the start of the
  macro step that failed, or NaN if none failed. [`KineticSamplers.replay_failure`](@ref)
  repeats that macro step;
- `dynamics`: a [`KineticSamplers.WalnutsDynamics`](@ref), [`EuclideanDynamics`](@ref) or
  [`IsokineticDynamics`](@ref).

The step size, inverse mass and micro steps per macro step are [`WalnutsParams`](@ref),
which [`WalnutsAdaptation`](@ref) tunes. Sample with [`KineticSamplers.init`](@ref),
[`KineticSamplers.step!`](@ref) and [`KineticSamplers.run!`](@ref). Each step is one transition,
whose `info` has fields `depth` (doublings kept), `trajectory_size` (`2^depth`),
`num_macro_steps`, `num_grads`, `accept_stat` (mean acceptance statistic over macro steps),
`leaf_failed` (whether a macro step failed) and `selected_index` (the position of the selected
point in the orbit, in macro steps from the start).
"""
struct WALNUTS{
        T, R, D <: WalnutsDynamics, U <: UTurnCriterion, S <: StepSelection,
    } <: AbstractKineticAlgorithm
    max_error::T
    max_step_halvings::Int
    max_depth::Int
    uturn::U
    min_depth::Int
    step_selection::S
    dynamics::D
    function WALNUTS{T, R, D, U, S}(
            max_error, max_step_halvings, max_depth, uturn, min_depth, step_selection,
            dynamics
        ) where {T, R, D, U, S}
        R isa Bool || throw(ArgumentError("record_failures must be a Bool, got $(repr(R))"))
        isfinite(max_error) && max_error > 0 ||
            throw(ArgumentError("max_error must be finite and positive, got $max_error"))
        max_step_halvings >= 1 ||
            throw(ArgumentError("max_step_halvings must be at least 1, got $max_step_halvings"))
        max_depth >= 1 || throw(ArgumentError("max_depth must be at least 1, got $max_depth"))
        0 <= min_depth <= max_depth || throw(
            ArgumentError("min_depth must be between 0 and max_depth = $max_depth, got $min_depth")
        )
        return new{T, R, D, U, S}(
            max_error, max_step_halvings, max_depth, uturn, min_depth, step_selection,
            dynamics
        )
    end
end

function WALNUTS(;
        max_error = 0.5, max_step_halvings = 5, max_depth = 10,
        uturn::UTurnCriterion = GeneralizedUTurn(), min_depth = 0,
        step_selection::StepSelection = DeterministicSelection(), record_failures = false,
        dynamics::WalnutsDynamics = EuclideanDynamics()
    )
    return WALNUTS{
        typeof(max_error), record_failures, typeof(dynamics), typeof(uturn),
        typeof(step_selection),
    }(
        max_error, max_step_halvings, max_depth, uturn, min_depth, step_selection, dynamics
    )
end

"""
    start_momentum(dynamics, inv_mass, z)

The momentum at the start of an orbit, from the standard normal `z`.
"""
start_momentum(::EuclideanDynamics, inv_mass, z) = momentum(inv_mass, z)
start_momentum(::IsokineticDynamics, inv_mass, z) = momentum(inv_mass, unit_vector(z))

"""
    logp_kinetic(dynamics, ρ, v, inv_mass)

The kinetic term of the joint log density at the start of an orbit.
"""
logp_kinetic(::EuclideanDynamics, ρ, v, inv_mass) = logp_momentum(ρ, v, inv_mass)
logp_kinetic(::IsokineticDynamics, ρ, v, inv_mass) = zero(eltype(ρ))

"""
    grad_velocity(dynamics, inv_mass, grad)

The term `dynamics` carry with each gradient: `Σ grad` for Euclidean dynamics, the gradient
itself for isokinetic dynamics, which do not use it.
"""
grad_velocity(::EuclideanDynamics, inv_mass, grad) = velocity(inv_mass, grad)
grad_velocity(::IsokineticDynamics, inv_mass, grad) = grad

"""
    integrate(dynamics, ℓ, inv_mass, step, num_steps, θ, ρ, v, grad, w, logp_pos, logp)

`num_steps` steps of size `step` of `dynamics` from `(θ, ρ)`, with velocity `v = Σ ρ` and
`w = grad_velocity(dynamics, inv_mass, grad)`, where `logp_pos` and `logp` are the log density
and the joint log density there. Returns the end's position, momentum, gradient, log density,
velocity, joint log density and `w`.
"""
function integrate(
        ::EuclideanDynamics, ℓ, inv_mass, step, num_steps, θ, ρ, v, grad, w, logp_pos, logp
    )
    θ, ρ, grad, logp_pos, v, w = leapfrog(
        ℓ, inv_mass, step, num_steps, θ, ρ, v, grad, w, logp_pos
    )
    return θ, ρ, grad, logp_pos, v, logp_pos + logp_momentum(ρ, v, inv_mass), w
end

function integrate(
        ::IsokineticDynamics, ℓ, inv_mass, step, num_steps, θ, ρ, v, grad, w, logp_pos, logp
    )
    state = IsokineticState(copy(θ), unit_vector(whitened(inv_mass, ρ)), copy(logp_pos), copy(grad))
    kinetic_change = traced(zero(logp))
    g = whitened(inv_mass, state.grad)
    n = traced(0)
    @trace track_numbers = false while n < num_steps
        state, k, g = isokinetic_step(Leapfrog(), ℓ, inv_mass, state, step, g)
        kinetic_change += k
        n += 1
    end
    (; θ, u) = state
    return θ, momentum(inv_mass, u), state.grad, state.logp, unwhitened(inv_mass, u),
        logp + (state.logp - logp_pos) - kinetic_change, copy(state.grad)
end

record_failures(::WALNUTS{T, R}) where {T, R} = R

"""
    WalnutsParams(step_size, inverse_mass; min_micro_steps=1)
    WalnutsParams(params::WalnutsParams; step_size, inverse_mass, min_micro_steps)

The tuned parameters of a WALNUTS transition: the macro step size, the inverse mass (a vector
holding its diagonal, or a [`LowRankInverseMass`](@ref)), and the number of micro steps in the
first attempt of each macro step. The second form copies `params` with the fields given
replaced.
"""
struct WalnutsParams{T, V, I}
    step_size::T
    inverse_mass::V
    min_micro_steps::I
    function WalnutsParams{T, V, I}(step_size, inverse_mass, min_micro_steps) where {T, V, I}
        step_size isa Real && !(isfinite(step_size) && step_size > 0) &&
            throw(ArgumentError("step_size must be finite and positive, got $step_size"))
        min_micro_steps isa Integer && min_micro_steps < 1 &&
            throw(ArgumentError("min_micro_steps must be at least 1, got $min_micro_steps"))
        return new{T, V, I}(step_size, inverse_mass, min_micro_steps)
    end
end

WalnutsParams(step_size, inverse_mass, min_micro_steps) = WalnutsParams{
    typeof(step_size), typeof(inverse_mass), typeof(min_micro_steps),
}(step_size, inverse_mass, min_micro_steps)
WalnutsParams(step_size, inverse_mass; min_micro_steps = 1) =
    WalnutsParams(step_size, inverse_mass, min_micro_steps)

WalnutsParams(
    params::WalnutsParams; step_size = params.step_size, inverse_mass = params.inverse_mass,
    min_micro_steps = params.min_micro_steps,
) = WalnutsParams(step_size, inverse_mass, min_micro_steps)

kernel_params(::WALNUTS, step_size, inverse_mass) = WalnutsParams(step_size, inverse_mass)

"""
    WalnutsState(θ, logp, grad)

A position `θ` with its log density `logp` and the gradient `grad` of the log density.
"""
struct WalnutsState{V, T}
    θ::V
    logp::T
    grad::V
end

Base.copy(state::WalnutsState) = WalnutsState(copy(state.θ), copy(state.logp), copy(state.grad))

"""
    KineticSamplers.init(rng, ℓ, ::WALNUTS, θ)

The [`WalnutsState`](@ref) at `θ` of the log density `ℓ`, which must implement
LogDensityProblems' `logdensity_and_gradient`. `rng` is not used: it is accepted so that all
samplers' states start from the same call.
"""
init(rng, ℓ, ::WALNUTS, θ) = log_density_state(ℓ, θ)

function log_density_state(ℓ, θ)
    order = capabilities(ℓ)
    order isa LogDensityOrder && order >= LogDensityOrder(1) || throw(
        ArgumentError(
            "the log density must implement LogDensityProblems with gradients, but its " *
                "capabilities are $order"
        )
    )
    dimension(ℓ) == length(θ) || throw(
        DimensionMismatch(
            "the log density has dimension $(dimension(ℓ)) but θ has length $(length(θ))"
        )
    )
    logp, grad = logdensity_and_gradient(ℓ, θ)
    return WalnutsState(θ, logp, grad)
end

"""
    NoAdaptation()

Step-size adapter that ignores the acceptance statistics it receives.
"""
struct NoAdaptation end

update(adapter::NoAdaptation, α) = adapter
Base.copy(adapter::NoAdaptation) = adapter

# Traced loops use `track_numbers = false`, so every number a loop updates starts from this.
traced(x) = within_compile() ? promote_to_traced(x) : x

function log_sum_exp(x1, x2)
    m = max(x1, x2)
    regular = m + log(exp(x1 - m) + exp(x2 - m))
    nonfinite = isinf(m) | isnan(x1 + x2)
    return ifelse(isnan(x1) | isnan(x2), oftype(m, NaN), ifelse(nonfinite, m, regular))
end

select(condition, a, b) = ifelse.(condition, a, b)

"""
    level_stack(x, T, levels)

A matrix of element type `T` holding one vector like `x` per level in `levels`, read with
`stack_level` and written with `set_stack_level!`. Each level's vector is contiguous: a column
here, and a row for a Reactant-traced `x` (see `KineticSamplersReactantExt`).
"""
level_stack(x, T, levels) = similar(x, T, (axes(x, 1), levels))
stack_level(stack, k) = stack[:, k]
set_stack_level!(stack, k, x) = (stack[:, k] = x; nothing)

"""
Whether the trajectory from `(θ_old, ρ_old)` to `(θ_new, ρ_new)`, built in direction
`forward`, makes a U-turn: the momentum at either end points against the end-to-end
displacement (in the metric of `inv_mass`). `v_old` and `v_new` are the velocities `Σ ρ`.
"""
function uturn(forward, inv_mass, θ_old, ρ_old, v_old, θ_new, ρ_new, v_new)
    diff = select(forward, θ_new .- θ_old, θ_old .- θ_new)
    fw = (select(forward, ρ_new, ρ_old), select(forward, v_new, v_old))
    bk = (select(forward, ρ_old, ρ_new), select(forward, v_old, v_new))
    return (momentum_dot(inv_mass, fw..., diff) < 0) | (momentum_dot(inv_mass, bk..., diff) < 0)
end

points_against(v_a, v_b, ρ_sum) = (dot(v_a, ρ_sum) <= 0) | (dot(v_b, ρ_sum) <= 0)

"""
Whether the trajectory made of subtree 1 followed (in build order) by subtree 2 makes a
generalized U-turn, where `ρ_beg`, `ρ_end` and `ρ_sum` are a subtree's first and last momenta
(in build order) and its summed momenta, and `v_beg` and `v_end` the velocities `Σ ρ` of its
first and last momenta: either end of the whole trajectory, of subtree 1 extended by the first
point of subtree 2, or of subtree 2 extended by the last point of subtree 1, points against
that trajectory's summed momenta.
"""
function generalized_uturn(
        v_beg1, ρ_end1, v_end1, ρ_sum1, ρ_beg2, v_beg2, v_end2, ρ_sum2
    )
    return points_against(v_beg1, v_end2, ρ_sum1 .+ ρ_sum2) |
        points_against(v_beg1, v_beg2, ρ_sum1 .+ ρ_beg2) |
        points_against(v_end1, v_end2, ρ_sum2 .+ ρ_end1)
end

"""
`num_steps` leapfrog steps of size `step` from `(θ, ρ)`, with velocity `v = Σ ρ` and
`w = Σ grad`. With a low-rank inverse mass the velocity moves with the momentum, by `Σ` times
each gradient, so each step takes one product with `Σ`; a diagonal one steps with `Σ ρ`
directly (see `position_step`). Returns the end's position, momentum, gradient, log density,
velocity and `Σ grad`.
"""
function leapfrog(ℓ, inv_mass, step, num_steps, θ, ρ, v, grad, w, logp_pos)
    half_step = 0.5 * step
    # A traced loop writes its final values into the objects it starts from, so start from
    # copies. num_steps ≥ 1, so the incoming logp_pos is always replaced.
    θ, ρ, v, grad, w = copy(θ), copy(ρ), copy(v), copy(grad), copy(w)
    logp_pos = copy(logp_pos)
    n = traced(0)
    @trace track_numbers = false while n < num_steps
        ρ = ρ .+ half_step .* grad
        v = v .+ half_step .* w
        θ = θ .+ position_step(inv_mass, step, ρ, v)
        logp_pos, grad = logdensity_and_gradient(ℓ, θ)
        w = velocity(inv_mass, grad)
        ρ = ρ .+ half_step .* grad
        v = v .+ half_step .* w
        n += 1
    end
    return θ, ρ, grad, logp_pos, end_velocity(inv_mass, ρ, v), w
end

const SEARCHING, REVERSING, SUCCEEDED, FAILED = 0, 1, 2, 3

"""
    macro_step(dynamics, ℓ, inv_mass, h, forward, max_error, min_micro_steps,
               max_step_halvings, θ, ρ, v, grad, w, logp_pos, logp, opening_logp_drop)

One macro step of `dynamics` of size `h` from `(θ, ρ)` in direction `forward`, where `v = Σ ρ` is the
velocity, `w` is `grad_velocity``(dynamics, inv_mass, grad)`, and `logp_pos` and `logp`
are the log density and the joint log density at the start. Tries
`min_micro_steps * 2^k` micro steps of size `h / 2^k` for `k = 0, 1, …, max_step_halvings - 1`
until the joint log density changes by at most `max_error`, then checks from the end state with
negated momentum that no coarser count would also pass. With a numeric
`opening_logp_drop` (instead of `nothing`) the macro step is relaxed: a count passes unless
the joint log density drops by more than `opening_logp_drop`, and reversibility is not
checked.

Returns `(ok, θ, ρ, v, grad, w, logp_pos, logp, α, num_grads)` where `ok` is false if no count
passed or the passing count was not reversible (the returned state is then meaningless), and
`α` is the acceptance statistic of the first attempt (`exp(-|ΔH|)`, or `min(1, exp(-ΔH))` when
relaxed).
"""
function macro_step(
        dynamics, ℓ, inv_mass, h, forward, max_error, min_micro_steps, max_step_halvings, θ,
        ρ, v, grad, w, logp_pos, logp, opening_logp_drop
    )
    relaxed = !isnothing(opening_logp_drop)
    signed_h = ifelse(forward, h, -h)
    max_num_steps = min_micro_steps * 2^(max_step_halvings - 1)
    num_steps = traced(copy(min_micro_steps))
    phase = traced(SEARCHING)
    α = traced(zero(logp))
    num_grads = traced(0)
    # The start of each attempt; once a count passes, its end state with negated momentum.
    θ_start, ρ_start, v_start, grad_start = copy(θ), copy(ρ), copy(v), copy(grad)
    w_start, logp_pos_start, logp_start = copy(w), copy(logp_pos), copy(logp)
    @trace track_numbers = false while phase < SUCCEEDED
        step = signed_h * (min_micro_steps / num_steps)
        θ_try, ρ_try, grad_try, logp_pos_try, v_try, logp_try, w_try = integrate(
            dynamics, ℓ, inv_mass, step, num_steps, θ_start, ρ_start, v_start, grad_start,
            w_start, logp_pos_start, logp_start
        )
        num_grads += num_steps
        energy_error = abs(logp_start - logp_try)
        within = relaxed ? logp_start - logp_try <= opening_logp_drop :
            energy_error <= max_error
        searching = phase == SEARCHING
        coarser_exists = num_steps > min_micro_steps

        first_attempt = searching & (num_steps == min_micro_steps)
        α_try = relaxed ? min(one(logp_try), exp(logp_try - logp_start)) : exp(-energy_error)
        α = ifelse(first_attempt, ifelse(isfinite(α_try), α_try, zero(α_try)), α)

        found = searching & within
        θ_start = select(found, θ_try, θ_start)
        ρ_start = select(found, -ρ_try, ρ_start)
        v_start = select(found, -v_try, v_start)
        grad_start = select(found, grad_try, grad_start)
        w_start = select(found, w_try, w_start)
        logp_pos_start = ifelse(found, logp_pos_try, logp_pos_start)
        logp_start = ifelse(found, logp_try, logp_start)

        # While reversing, a coarser count passing from the end state means the search would
        # not have chosen this count, so the step is not reversible.
        reversal_needed = coarser_exists & !relaxed
        succeeded = ifelse(searching, within & !reversal_needed, !within & !coarser_exists)
        failed = ifelse(searching, !within & (num_steps == max_num_steps), within)
        phase = ifelse(
            succeeded, SUCCEEDED,
            ifelse(failed, FAILED, ifelse(found, REVERSING, phase))
        )
        num_steps = ifelse(
            phase == REVERSING, num_steps ÷ 2,
            ifelse(phase == SEARCHING, 2 * num_steps, num_steps)
        )
    end
    return (
        phase == SUCCEEDED, θ_start, -ρ_start, -v_start, grad_start, w_start, logp_pos_start,
        logp_start, α, num_grads,
    )
end

"""
    micro_probability(count, smallest, max_num_steps)

The probability that a randomized macro step uses `count` micro steps when `smallest` is the
smallest count within the energy tolerance: 2/3 for `smallest` and 1/3 for `2 * smallest`, or 1
for `smallest` when `2 * smallest` exceeds `max_num_steps`. A `smallest` of 0 stands for a
count larger than `count`.
"""
function micro_probability(count, smallest, max_num_steps)
    two_point = 2 * smallest <= max_num_steps
    return ifelse(
        (count == smallest) & (smallest > 0), ifelse(two_point, 2 / 3, 1.0),
        ifelse((count == 2 * smallest) & (smallest > 0), 1 / 3, 0.0)
    )
end

"""
    macro_step_randomized(dynamics, ℓ, inv_mass, h, forward, max_error, min_micro_steps,
                          max_step_halvings, θ, ρ, v, grad, w, logp_pos, logp, u)

A randomized macro step (WALNUTS-R2P). Finds the smallest count `min_micro_steps * 2^k`
within `max_error` (the forward count), uses twice that count instead when `u < 1/3` and it
is at most `min_micro_steps * 2^(max_step_halvings - 1)`, and finds the smallest count within
`max_error` integrating backward from the end with negated momentum (the backward count).

Returns `(ok, θ, ρ, v, grad, w, logp_pos, logp, α, num_grads, log_ratio)`, where `log_ratio` is the
log of the backward over the forward probability of the count used (see
`micro_probability`), and `ok` is false if no forward count passed or that
probability ratio is 0. `α` is the acceptance statistic of the first attempt.
"""
function macro_step_randomized(
        dynamics, ℓ, inv_mass, h, forward, max_error, min_micro_steps, max_step_halvings, θ, ρ,
        v, grad, w, logp_pos, logp, u
    )
    signed_h = ifelse(forward, h, -h)
    max_num_steps = min_micro_steps * 2^(max_step_halvings - 1)
    num_grads = traced(0)
    α = traced(zero(logp))

    num_steps = traced(copy(min_micro_steps))
    found = traced(false)
    θ_end, ρ_end, v_end, grad_end = copy(θ), copy(ρ), copy(v), copy(grad)
    w_end, logp_pos_end, logp_end = copy(w), copy(logp_pos), copy(logp)
    @trace track_numbers = false while !found & (num_steps <= max_num_steps)
        θ_try, ρ_try, grad_try, logp_pos_try, v_try, logp_try, w_try = integrate(
            dynamics, ℓ, inv_mass, signed_h * (min_micro_steps / num_steps), num_steps, θ, ρ,
            v, grad, w, logp_pos, logp
        )
        num_grads += num_steps
        energy_error = abs(logp - logp_try)
        α_try = exp(-energy_error)
        α = ifelse(
            num_steps == min_micro_steps, ifelse(isfinite(α_try), α_try, zero(α_try)), α
        )
        found = energy_error <= max_error
        θ_end = select(found, θ_try, θ_end)
        ρ_end = select(found, ρ_try, ρ_end)
        v_end = select(found, v_try, v_end)
        grad_end = select(found, grad_try, grad_end)
        w_end = select(found, w_try, w_end)
        logp_pos_end = ifelse(found, logp_pos_try, logp_pos_end)
        logp_end = ifelse(found, logp_try, logp_end)
        num_steps = ifelse(found, num_steps, 2 * num_steps)
    end
    smallest_forward = ifelse(found, num_steps, 0)

    refine = found & (u < 1 / 3) & (2 * smallest_forward <= max_num_steps)
    count = ifelse(refine, 2 * smallest_forward, smallest_forward)
    count_within = traced(true)
    @trace track_numbers = false if refine
        θ_end, ρ_end, grad_end, logp_pos_end, v_end, logp_end, w_end = integrate(
            dynamics, ℓ, inv_mass, signed_h * (min_micro_steps / count), count, θ, ρ, v, grad,
            w, logp_pos, logp
        )
        num_grads += count
        count_within = abs(logp - logp_end) <= max_error
    end

    # Integrating `count` steps backward retraces the forward steps, so whether `count` is
    # within tolerance backward is known; only coarser counts are integrated.
    back_steps = traced(copy(min_micro_steps))
    back_found = traced(false)
    @trace track_numbers = false while found & !back_found & (back_steps < count)
        logp_back = integrate(
            dynamics, ℓ, inv_mass, signed_h * (min_micro_steps / back_steps), back_steps,
            θ_end, -ρ_end, -v_end, grad_end, w_end, logp_pos_end, logp_end
        )[6]
        num_grads += back_steps
        back_found = abs(logp_end - logp_back) <= max_error
        back_steps = ifelse(back_found, back_steps, 2 * back_steps)
    end
    smallest_backward = ifelse(back_found, back_steps, ifelse(count_within, count, 0))

    p_forward = micro_probability(count, smallest_forward, max_num_steps)
    p_backward = micro_probability(count, smallest_backward, max_num_steps)
    ok = found & (p_backward > 0)
    log_ratio = ifelse(ok, log(p_backward) - log(p_forward), zero(logp))
    return ok, θ_end, ρ_end, v_end, grad_end, w_end, logp_pos_end, logp_end, α, num_grads,
        log_ratio
end

"""
    transition(draws, ℓ, alg::WALNUTS, inv_mass, h, min_micro_steps, state, adapter;
               opening_logp_drop=nothing)

One WALNUTS transition from `state` with macro step size `h`, inverse mass `inv_mass` (see
[`WalnutsParams`](@ref)) and `min_micro_steps` micro steps in the first attempt of each
macro step. Random values come from `draws` (an `AbstractRNG` or a `ScriptedDraws`) in the order
momentum, then per doubling a direction and the point-selection uniforms. The acceptance
statistic of every macro step is passed to `update(adapter, α)`. A numeric
`opening_logp_drop` relaxes every macro step (see `macro_step`).

Returns `(state′, adapter′, info)` with `info` fields `depth` (doublings kept),
`trajectory_size` (`2^depth`), `num_macro_steps`, `num_grads`, `accept_stat` (mean acceptance
statistic over macro steps), `leaf_failed` (whether a macro step failed) and `selected_index`
(the position of the selected point in the orbit, in macro steps from the start).
"""
function transition(
        draws, ℓ, alg::WALNUTS, inv_mass, h, min_micro_steps, state::WalnutsState,
        adapter; opening_logp_drop = nothing
    )
    θ0, grad0, logp_pos0 = state.θ, state.grad, state.logp
    axes(θ0) == axes(grad0) == mass_axes(inv_mass) || throw(
        DimensionMismatch(
            "θ, grad and inv_mass must have the same axes: " *
                "$(axes(θ0)), $(axes(grad0)), $(mass_axes(inv_mass))"
        )
    )
    dynamics = alg.dynamics
    dynamics isa IsokineticDynamics && length(θ0) < 2 && throw(
        ArgumentError("isokinetic dynamics need at least 2 dimensions, got $(length(θ0))")
    )
    ρ0 = start_momentum(dynamics, inv_mass, draw_momentum(draws, θ0))
    # Each momentum travels with its velocity `Σ ρ`, which the U-turn checks reuse.
    v0 = velocity(inv_mass, ρ0)
    w0 = grad_velocity(dynamics, inv_mass, grad0)
    logp0 = logp_pos0 + logp_kinetic(dynamics, ρ0, v0, inv_mass)
    T = typeof(logp0)
    (; max_error, max_step_halvings, max_depth) = alg
    generalized = alg.uturn isa GeneralizedUTurn
    randomized = alg.step_selection isa RandomizedSelection && isnothing(opening_logp_drop)

    # The trajectory's backward and forward ends. The end being extended moves with each leaf.
    θ_bk, ρ_bk, v_bk, grad_bk = copy(θ0), copy(ρ0), copy(v0), copy(grad0)
    w_bk, logp_pos_bk, logp_bk = copy(w0), copy(logp_pos0), copy(logp0)
    θ_fw, ρ_fw, v_fw, grad_fw = copy(θ0), copy(ρ0), copy(v0), copy(grad0)
    w_fw, logp_pos_fw, logp_fw = copy(w0), copy(logp_pos0), copy(logp0)
    θ_select, grad_select = copy(θ0), copy(grad0)
    # Positions in the orbit in macro steps from the start: of the ends and of the selection.
    index_bk, index_fw, index_select = traced(0), traced(0), traced(0)
    logp_pos_select, logp_total = copy(logp_pos0), copy(logp0)
    ρ_sum_total = copy(ρ0)
    # Log of the product of backward-to-forward count probabilities from the start to each end.
    log_ratio_bk, log_ratio_fw = traced(zero(T)), traced(zero(T))
    # The momentum at the end of the trajectory that the subtree being built extends.
    ρ_join, v_join = copy(ρ0), copy(v0)
    adapter = copy(adapter)
    failure = failure_start(alg, θ0, ρ0, h)

    # Per level ℓ, the completed left half (2^(ℓ-1) leaves) of a subtree still being built.
    levels = Base.OneTo(max_depth)
    stack_θ_old = level_stack(θ0, T, levels)
    stack_ρ_old = similar(stack_θ_old)
    stack_v_old = similar(stack_θ_old)
    stack_ρ_end = similar(stack_θ_old)
    stack_v_end = similar(stack_θ_old)
    stack_ρ_sum = similar(stack_θ_old)
    stack_θ_select = similar(stack_θ_old)
    stack_index_select = similar(θ0, Int, levels)
    stack_grad_select = similar(stack_θ_old)
    stack_logp_pos_select = similar(θ0, T, levels)
    stack_logp = similar(θ0, T, levels)

    forward = traced(true)
    depth = traced(0)
    subtree_size = traced(1)
    leaf = traced(0)
    done = traced(false)
    leaf_failed = traced(false)
    num_macro_steps = traced(0)
    num_grads = traced(0)
    sum_accept = traced(zero(T))
    @trace track_numbers = false while !done
        @trace track_numbers = false if leaf == 0
            forward = draw_direction(draws)
        end
        start = (
            select(forward, θ_fw, θ_bk), select(forward, ρ_fw, ρ_bk),
            select(forward, v_fw, v_bk), select(forward, grad_fw, grad_bk),
            select(forward, w_fw, w_bk), ifelse(forward, logp_pos_fw, logp_pos_bk),
            ifelse(forward, logp_fw, logp_bk),
        )
        failure = failure_start(failure, start, forward, h)
        if randomized
            ok, θ_new, ρ_new, v_new, grad_new, w_new, logp_pos_new, logp_new, α, n, log_ratio =
                macro_step_randomized(
                dynamics, ℓ, inv_mass, h, forward, max_error, min_micro_steps, max_step_halvings,
                start..., draw_uniform(draws, T)
            )
            log_ratio_new = ifelse(forward, log_ratio_fw, log_ratio_bk) + log_ratio
            weight_new = logp_new + log_ratio_new
        else
            ok, θ_new, ρ_new, v_new, grad_new, w_new, logp_pos_new, logp_new, α, n = macro_step(
                dynamics, ℓ, inv_mass, h, forward, max_error, min_micro_steps, max_step_halvings,
                start..., opening_logp_drop
            )
            log_ratio_new = zero(T)
            weight_new = logp_new
        end
        ρ_join = select(leaf == 0, select(forward, ρ_fw, ρ_bk), ρ_join)
        v_join = select(leaf == 0, select(forward, v_fw, v_bk), v_join)
        adapter = update(adapter, α)
        num_macro_steps += 1
        num_grads += n
        sum_accept += α
        leaf_failed = !ok

        # Merge completed subtrees ending at this leaf, smallest first.
        θ_old, ρ_old, v_old = copy(θ_new), copy(ρ_new), copy(v_new)
        ρ_sum_sub = copy(ρ_new)
        θ_sub_select, grad_sub_select = copy(θ_new), copy(grad_new)
        index_sub_select = ifelse(forward, index_fw + 1, index_bk - 1)
        index_new = copy(index_sub_select)
        logp_pos_sub_select, logp_sub = copy(logp_pos_new), copy(weight_new)
        turned = traced(false)
        level = traced(0)
        width = traced(2)
        @trace track_numbers = false while ok & !turned & (level < depth) &
                (rem(leaf + 1, width) == 0)
            k = level + 1
            θ_left_old = stack_level(stack_θ_old, k)
            ρ_left_old = stack_level(stack_ρ_old, k)
            v_left_old = stack_level(stack_v_old, k)
            ρ_left_sum = stack_level(stack_ρ_sum, k)
            # A merge that makes a subtree of depth k is checked when k > min_depth.
            turned = (k > alg.min_depth) & if generalized
                generalized_uturn(
                    v_left_old, stack_level(stack_ρ_end, k), stack_level(stack_v_end, k),
                    ρ_left_sum, ρ_old, v_old, v_new, ρ_sum_sub
                )
            else
                uturn(forward, inv_mass, θ_left_old, ρ_left_old, v_left_old, θ_new, ρ_new, v_new)
            end
            u = one(logp_sub)
            @trace track_numbers = false if !turned
                u = draw_uniform(draws, T)
            end
            merging = !turned
            logp_merged = log_sum_exp(@allowscalar(stack_logp[k]), logp_sub)
            take_left = merging & !(log(u) < logp_sub - logp_merged)
            θ_sub_select = select(take_left, stack_level(stack_θ_select, k), θ_sub_select)
            grad_sub_select = select(take_left, stack_level(stack_grad_select, k), grad_sub_select)
            index_sub_select = ifelse(
                take_left, @allowscalar(stack_index_select[k]), index_sub_select
            )
            logp_pos_sub_select = ifelse(
                take_left, @allowscalar(stack_logp_pos_select[k]),
                logp_pos_sub_select
            )
            logp_sub = ifelse(merging, logp_merged, logp_sub)
            θ_old = select(merging, θ_left_old, θ_old)
            ρ_old = select(merging, ρ_left_old, ρ_old)
            v_old = select(merging, v_left_old, v_old)
            ρ_sum_sub = select(merging, ρ_left_sum .+ ρ_sum_sub, ρ_sum_sub)
            level = ifelse(merging, k, level)
            width = ifelse(merging, 2 * width, width)
        end

        # Level `level + 1` is only read after a later push to it, so it can always be written.
        complete = ok & !turned & (leaf + 1 == subtree_size)
        push_left = ok & !turned & !complete
        k = level + 1
        set_stack_level!(stack_θ_old, k, θ_old)
        set_stack_level!(stack_ρ_old, k, ρ_old)
        set_stack_level!(stack_v_old, k, v_old)
        set_stack_level!(stack_ρ_end, k, ρ_new)
        set_stack_level!(stack_v_end, k, v_new)
        set_stack_level!(stack_ρ_sum, k, ρ_sum_sub)
        set_stack_level!(stack_θ_select, k, θ_sub_select)
        set_stack_level!(stack_grad_select, k, grad_sub_select)
        @allowscalar stack_index_select[k] = index_sub_select
        @allowscalar stack_logp_pos_select[k] = logp_pos_sub_select
        @allowscalar stack_logp[k] = logp_sub
        leaf = ifelse(push_left, leaf + 1, leaf)

        span_turned = (depth + 1 > alg.min_depth) & if generalized
            generalized_uturn(
                select(forward, v_bk, v_fw), ρ_join, v_join, ρ_sum_total, ρ_old, v_old, v_new,
                ρ_sum_sub
            )
        else
            uturn(
                forward, inv_mass, select(forward, θ_bk, θ_fw), select(forward, ρ_bk, ρ_fw),
                select(forward, v_bk, v_fw), θ_new, ρ_new, v_new
            )
        end
        u = one(logp_total)
        @trace track_numbers = false if complete
            u = draw_uniform(draws, T)
        end
        logp_merged = log_sum_exp(logp_total, logp_sub)
        take_new = complete & (log(u) < logp_sub - logp_total)
        θ_select = select(take_new, θ_sub_select, θ_select)
        grad_select = select(take_new, grad_sub_select, grad_select)
        index_select = ifelse(take_new, index_sub_select, index_select)
        logp_pos_select = ifelse(take_new, logp_pos_sub_select, logp_pos_select)
        logp_total = ifelse(complete, logp_merged, logp_total)
        ρ_sum_total = select(complete, ρ_sum_total .+ ρ_sum_sub, ρ_sum_total)
        θ_fw = select(forward, θ_new, θ_fw)
        ρ_fw = select(forward, ρ_new, ρ_fw)
        v_fw = select(forward, v_new, v_fw)
        grad_fw = select(forward, grad_new, grad_fw)
        w_fw = select(forward, w_new, w_fw)
        logp_pos_fw = ifelse(forward, logp_pos_new, logp_pos_fw)
        logp_fw = ifelse(forward, logp_new, logp_fw)
        log_ratio_fw = ifelse(forward, log_ratio_new, log_ratio_fw)
        index_fw = ifelse(forward, index_new, index_fw)
        θ_bk = select(forward, θ_bk, θ_new)
        ρ_bk = select(forward, ρ_bk, ρ_new)
        v_bk = select(forward, v_bk, v_new)
        grad_bk = select(forward, grad_bk, grad_new)
        w_bk = select(forward, w_bk, w_new)
        logp_pos_bk = ifelse(forward, logp_pos_bk, logp_pos_new)
        logp_bk = ifelse(forward, logp_bk, logp_new)
        log_ratio_bk = ifelse(forward, log_ratio_bk, log_ratio_new)
        index_bk = ifelse(forward, index_bk, index_new)
        depth = ifelse(complete, depth + 1, depth)
        subtree_size = ifelse(complete, 2 * subtree_size, subtree_size)
        leaf = ifelse(complete, 0, leaf)
        done = !ok | turned | (complete & (span_turned | (depth == max_depth)))
    end

    info = (;
        depth, trajectory_size = subtree_size, num_macro_steps, num_grads,
        accept_stat = sum_accept / num_macro_steps, leaf_failed,
        selected_index = index_select, failure_info(failure, leaf_failed)...,
    )
    return WalnutsState(θ_select, logp_pos_select, grad_select), adapter, info
end

# The orbit ends at its first failed macro step, so the last macro step's start is the failure's.
failure_start(alg::WALNUTS, θ, ρ, h) = record_failures(alg) ?
    (; θ = copy(θ), ρ = copy(ρ), step = traced(oftype(float(h), NaN))) : nothing
failure_start(::Nothing, start, forward, h) = nothing
failure_start(::NamedTuple, start, forward, h) =
    (; θ = start[1], ρ = start[2], step = ifelse(forward, h, -h))

failure_info(::Nothing, failed) = (;)
failure_info(failure::NamedTuple, failed) = (;
    failure_θ = select(failed, failure.θ, oftype(failure.step, NaN)),
    failure_ρ = select(failed, failure.ρ, oftype(failure.step, NaN)),
    failure_step = ifelse(failed, failure.step, oftype(failure.step, NaN)),
)

"""
    KineticSamplers.replay_failure(ℓ, alg::WALNUTS, params::WalnutsParams, θ, ρ, step;
                           opening_logp_drop=nothing)

The macro step of signed size `step` from `(θ, ρ)` with `alg`'s deterministic step selection
and `params`' inverse mass and micro steps, as recorded by `record_failures` (see
[`WALNUTS`](@ref)); `opening_logp_drop` relaxes it as during an adaptation opening.

Returns `(; ok, num_steps, energy_change)`: whether the macro step succeeds, and for each of the
`max_step_halvings` attempts its number of micro steps and the change in the joint log density
across it.
"""
function replay_failure(
        ℓ, alg::WALNUTS, params::WalnutsParams, θ, ρ, step;
        opening_logp_drop = nothing
    )
    alg.step_selection isa DeterministicSelection || throw(
        ArgumentError("replay_failure needs step_selection = DeterministicSelection()")
    )
    inv_mass, m, dynamics = params.inverse_mass, params.min_micro_steps, alg.dynamics
    logp_pos, grad = logdensity_and_gradient(ℓ, θ)
    v, w = velocity(inv_mass, ρ), grad_velocity(dynamics, inv_mass, grad)
    logp = logp_pos + logp_kinetic(dynamics, ρ, v, inv_mass)
    ok = first(
        macro_step(
            dynamics, ℓ, inv_mass, abs(step), step > 0, alg.max_error, m,
            alg.max_step_halvings, θ, ρ, v, grad, w, logp_pos, logp, opening_logp_drop
        )
    )
    num_steps = [m * 2^k for k in 0:(alg.max_step_halvings - 1)]
    energy_change = map(num_steps) do n
        integrate(dynamics, ℓ, inv_mass, step * m / n, n, θ, ρ, v, grad, w, logp_pos, logp)[6] -
            logp
    end
    return (; ok, num_steps, energy_change)
end

function kernel_step(::OnePieceStep, rng, ℓ, alg::WALNUTS, params, state)
    state, _, info = transition(
        rng, ℓ, alg, params.inverse_mass, params.step_size,
        params.min_micro_steps, state, NoAdaptation()
    )
    return state, info
end

step_single!(rng, state, ℓ, kernel::KineticKernel{<:WALNUTS}) =
    step_in_place!(rng, state, ℓ, kernel)

info_vectors(alg::WALNUTS, θ, indices) =
    (;
    depth = similar(θ, Int, indices), trajectory_size = similar(θ, Int, indices),
    num_macro_steps = similar(θ, Int, indices), num_grads = similar(θ, Int, indices),
    accept_stat = similar(θ, indices), leaf_failed = similar(θ, Bool, indices),
    selected_index = similar(θ, Int, indices), failure_vectors(alg, θ, indices)...,
)

failure_vectors(alg, θ, indices) = record_failures(alg) ?
    (;
        failure_θ = similar(θ, (axes(θ, 1), indices)),
        failure_ρ = similar(θ, (axes(θ, 1), indices)), failure_step = similar(θ, indices),
    ) : (;)
