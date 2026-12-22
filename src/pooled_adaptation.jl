const DEFAULT_REFITS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

"""
    PooledAdaptation(num_warmup; block=nothing, refits=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                     0.6, 0.7), mass=nothing, step_size_rule=nothing, target_accept=nothing,
                     target_energy_var=nothing, burn_in_factor=1, burn_in_accept=nothing, trajectory_steps=10,
                     record_length=nothing, record_steps=nothing, min_refit_blocks=10,
                     trajectory=nothing, window=nothing, window_iterations=1,
                     refit_window=nothing, refit_trajectory_step=1, final=nothing,
                     curvature_cap=nothing, curvature_positions=200, curvature_iterations=12,
                     curvature_quantile=0.99, max_mode_phase=nothing, max_mode_bias=nothing,
                     warmup_alg=nothing)

Adaptation of one set of tuning parameters shared by `K` chains over `num_warmup` steps
per chain, run by [`KineticSamplers.step_warmup!`](@ref) on the host between compiled runs of
`block` steps of all chains (see [`KineticSamplers.init_adaptation`](@ref)). The blocks run
`warmup_alg`, by default the kernel's algorithm; it must have the algorithm's type (for
example [`MCLMC`](@ref) without step halvings). Every length and fraction of the schedule (`num_warmup`, `refits`,
`window`, `final`, `mass.num_warmup` and so `mass.stiff.from`) counts steps, calls of
[`KineticSamplers.step!`](@ref) (for MAMS, transitions),
whatever the number of gradients each one takes. By default `block` gives about 300 blocks per
warmup. If consecutive refits, or the last refit and the end of the adaptation, are fewer than
`min_refit_blocks` blocks apart, the warmup warns and runs refits later than scheduled, or not
at all. After each block, the adaptation:

- finds the stuck chains: a chain is stuck once its position, compared at the start and end
  of each block, has stayed the same over consecutive blocks of at least 10 steps in all, one
  block for MCLMC by default. Every MCLMC step of a stuck chain diverged, every MAMS transition
  was rejected, or every WALNUTS draw returned its start;
- updates the step size from the block's steps of the chains that are not stuck (of all
  chains if every chain is stuck) by `step_size_rule`: by default
  [`EnergyNewton`](@ref) for MCLMC, aiming at an energy error variance per dimension of
  `target_energy_var` (`2.6e-4` by default), and for MAMS and WALNUTS
  [`DualAveraging`](@ref) with `gamma = 0.5`, starting at the current step size, with gradient
  `target_accept - mean(α)` (the acceptance probability with `target_accept = 0.9` for MAMS,
  the acceptance statistic with `target_accept = 0.8` for WALNUTS, 0 for a draw whose orbit
  ended at a failed macro step). An Optimisers.jl rule for
  MCLMC takes the gradient `clamp(log(mean(ΔE²) / (d target_energy_var)), -5, 5) / 6`, plus
  `1/2` if a step diverged. [`KineticSamplers.init`](@ref) throws if the keyword the sampler
  does not use is set;
- records the energy statistics of the block over all chains (see
  [`energy_statistics`](@ref)) and its mean log density;
- unless every chain is stuck, restarts each stuck chain at the position, log density and
  gradient of a chain that is not stuck, the stuck chains in chain order taking the chains
  that are not stuck in turn. All chains then restart at their positions with fresh
  velocities, as after a refit. A stuck chain is expected far from the typical set; one
  after the burn-in points at a problem with the target or the step size, and the warmup
  ends with a warning that counts these restarts;
- after the burn-in and until the last refit, stores the chains' positions and gradients as
  one record once the dynamics have advanced a time of at least `record_length` (by default
  `√d`) since the last record: every `record_length / h` steps for MCLMC, every
  `⌈record_length / L⌉` transitions of trajectory length `L` for MAMS, and every draw for
  WALNUTS.
  Until the first fit, a record is also stored once `record_steps` steps per chain have run
  since the last one, by default the steps from the end of the burn-in at the latest to the
  first refit divided by twice the records `mass.min_draws` needs, so that a small step size
  far from the typical set does not delay the first fit; `record_steps = 0` turns this off. A
  block after which stuck chains restart stores no record, so that no position is in a
  record twice;
- once the steps per chain reach a fraction in `refits` of `num_warmup`, refits the
  inverse mass from the stored records, after which the step-size rule restarts from the current
  step size and the chains restart at their positions with fresh velocities. A due refit waits
  until the records hold at least `mass.min_draws` draws and at least `min_refit_blocks` blocks
  have run since the last fit, and the refits due by then run as one fit. If the records hold
  too few draws when the last refit falls due, no refit runs, a warning says so, and the inverse
  mass stays the initial one.

The warmup starts with a burn-in, whose draws are not stored. In it the step-size rule aims at
`burn_in_factor` times `target_energy_var` for MCLMC, and at `burn_in_accept` (if given and
lower than `target_accept`) for MAMS and WALNUTS. By default the burn-in target is the target:
far from the typical set the energy errors exceed any of these targets by orders of magnitude,
so the largest step the rule takes per block, and the divergences, set the step size there, and
a looser target does not bring chains started far out to the typical set in fewer steps. It
ends once the
mean log density of the blocks stops rising (the mean over the last 5 blocks is at most 2
standard errors above the mean over the 5 before), and at the latest half way to the first
refit, so that the first fit, which uses the newer half of the records, has its records. It does
not end after a block in which every chain is stuck, and such a block does not count toward the
mean log densities. The step-size rule then restarts from the current step size.

`mass` is the rule that fits the inverse mass at each refit: [`HistoryMassAdaptation`](@ref)
(by default with `max_rank = 100` and `max_wide = 80`), or any rule with a method of
[`KineticSamplers.fit_inverse_mass!!`](@ref), which reads the results of the rule's own recorders
(see [`KineticSamplers.recorders`](@ref)). Only a `HistoryMassAdaptation` and the curvature cap
read the records, so with another rule and no cap none are stored, and with another rule and the
cap they hold positions only, kept with the settings of the default `mass`.

The records are kept as [`HistoryMassAdaptation`](@ref) `mass` (by default with
`max_rank = 100` and `max_wide = 80`) keeps its draws, with each record counted as one draw
for the window and the stride and as `K` draws for `min_draws`, `max_fit_draws` and `capacity`,
so a record's draws are kept or dropped together. A fit uses evenly spaced records, at most
`max_fit_draws ÷ K`, by the estimate of `mass` (its `stiff` directions included, which
without `hvp` take the Hessian-vector product of the target; see
[`StiffDirections`](@ref)), and its inverse mass has the same number of columns at every
fit. The schedule settings of `mass` are not used; its schedule is set for `num_warmup`, which
`mass.stiff.from` refers to. The Hessian-vector products of the stiff directions do not count
toward `num_warmup`.

During adaptation the MAMS trajectory length is `trajectory_steps` times the step size, or with
`trajectory_steps = nothing` the kernel's; that of MCLMC is the kernel's. The rule `trajectory`
then sets the trajectory length the warmup ends with: [`FixedTrajectory`](@ref) runs no
window and keeps it, [`AutocorrelationTrajectory`](@ref) (the default for MAMS and MCLMC) sets
it from autocorrelation windows, and any rule with a method of
[`KineticSamplers.fit_trajectory_length`](@ref) sets it from what its recorders (see
[`KineticSamplers.recorders`](@ref)) record over a window. WALNUTS has no trajectory length
and takes `FixedTrajectory()` only, its default. For a rule other than `FixedTrajectory`:

- with `refit_window` positive (by default 0, no refit windows; MCLMC only), after each refit
  a refit window of `refit_window` steps per chain runs at the current step size and
  trajectory length, and the adaptation continues at the trajectory length the window gives,
  so that it explores at a trajectory length near the one it samples with: with
  `refit_trajectory_step = s` the trajectory length moves a fraction `s` of the way to the
  window's, on a log scale (`L^(1 - s) L_window^s`), which damps the scatter of windows
  shorter than the slowest autocorrelation times. The refit windows do not count toward
  `num_warmup`;
- `window_iterations` windows of `window` steps per chain each (by default 15% of
  `num_warmup`; `window = 0` runs none) then run at the adapted step size `h`, the first at the
  trajectory length the adaptation ended with and each later one at the trajectory length the
  one before gave. The rule's recorders start at the first and record over all of them, so
  each later window's trajectory length comes from it and all the windows before it.

Every window, refit windows included, is a phase `:window` for
[`KineticSamplers.getstats`](@ref). For MCLMC with `AutocorrelationTrajectory` the warmup
warns when the time of the row that sets the trajectory length is above a tenth of the last
window's steps or not resolved, or with the mean when the times above a tenth of the window's
steps make up more than half of the summed times, since the window length then sets the
trajectory length (see `warn_window_limited`); the times of such a window are then lower
bounds, and so is the trajectory length. A final phase of `final` steps per chain (by default
10% of `num_warmup` for MAMS and none for MCLMC) then adapts the step size again at that
trajectory length. The windows and the final phase come after the `num_warmup` steps.

With `curvature_cap` (on by default for MCLMC; MAMS and WALNUTS, whose draws are unbiased at any
step size, reject `curvature_cap = true`), the step size is also capped, by a cap computed after
every refit at the records' positions, or at the end of the adaptation if no fit ran (without
refits the records are stored over the whole adaptation after the burn-in). Before the first fit
the step size is not capped: the curvature in the coordinates the initial inverse mass whitens
can be orders of magnitude above that after a fit, and the draws before it are not kept. The
energy error per dimension does not see a few stiff directions among many until they diverge, so
without the cap the step-size rule raises the step size until they do. At up to
`curvature_positions` positions, the adaptation finds the largest eigenvalue `λ_max` of the
Hessian of the negative log density in the coordinates whitened by the inverse mass by
`curvature_iterations` Lanczos steps, and the cap is `x★ √d / √λ_q`, with `λ_q` the
`curvature_quantile` quantile of `λ_max` and `x★` the `max_mode_phase`. Without it, `x★` is the
largest phase at which the stationary variance of a harmonic mode is within `max_mode_bias` of
the target's (see [`KineticSamplers.mode_phase_for_bias`](@ref)), or by default 1.2 for
McLachlan's integrator and 0.2 for leapfrog, which keep it within about 1% (see
[Stiff modes in MCLMC](@ref)). At the cap a harmonic mode of curvature `λ_q` advances by a phase
`x★` per step. The step size of every later block and the adapted step size are
at most the cap in force, so the windows and the final phase run at the capped step size. Each
cap costs one Hessian-vector product per Lanczos step and position, reported as two gradients:
`2 curvature_iterations positions / K` gradients per chain, which do not count toward
`num_warmup`.
"""
struct PooledAdaptation{T, H, R, J, W}
    num_warmup::Int
    block::Union{Int, Nothing}
    refits::Vector{T}
    mass::H
    step_size_rule::R
    target_accept::Union{T, Nothing}
    target_energy_var::Union{T, Nothing}
    burn_in_factor::T
    burn_in_accept::Union{T, Nothing}
    trajectory_steps::Union{T, Nothing}
    record_length::Union{T, Nothing}
    record_steps::Union{Int, Nothing}
    min_refit_blocks::Int
    trajectory::J
    window::Union{Int, Nothing}
    window_iterations::Int
    refit_window::Union{Int, Nothing}
    refit_trajectory_step::T
    final::Union{Int, Nothing}
    curvature_cap::Union{Bool, Nothing}
    curvature_positions::Int
    curvature_iterations::Int
    curvature_quantile::T
    max_mode_phase::Union{T, Nothing}
    max_mode_bias::Union{T, Nothing}
    warmup_alg::W
end

function PooledAdaptation(
        num_warmup::Integer; block = nothing, refits = DEFAULT_REFITS, mass = nothing,
        step_size_rule = nothing, target_accept = nothing, target_energy_var = nothing,
        burn_in_factor = 1, burn_in_accept = nothing, trajectory_steps = 10, record_length = nothing,
        record_steps = nothing, min_refit_blocks = 10, trajectory = nothing, window = nothing,
        window_iterations = 1, refit_window = nothing, refit_trajectory_step = 1, final = nothing,
        curvature_cap = nothing, curvature_positions = 200, curvature_iterations = 12,
        curvature_quantile = 0.99, max_mode_phase = nothing, max_mode_bias = nothing,
        warmup_alg = nothing
    )
    num_warmup >= 1 || throw(ArgumentError("num_warmup must be at least 1, got $num_warmup"))
    isnothing(block) || block >= 1 ||
        throw(ArgumentError("block must be at least 1 or nothing, got $block"))
    all(f -> 0 < f < 1, refits) && issorted(refits) ||
        throw(ArgumentError("refits must be increasing fractions in (0, 1), got $refits"))
    mass = something(mass, DEFAULT_MASS)
    hasmethod(fit_inverse_mass!!, Tuple{typeof(mass), Any, Any, Any}) || throw(
        ArgumentError(
            "mass must be a rule with a method of KineticSamplers.fit_inverse_mass!!, got $mass"
        )
    )
    mass = scheduled_mass(mass, num_warmup)
    isnothing(step_size_rule) || step_size_rule isa EnergyNewton || check_step_size_rule(step_size_rule)
    isnothing(target_accept) || 0 < target_accept < 1 || throw(
        ArgumentError("target_accept must be in (0, 1) or nothing, got $target_accept")
    )
    isnothing(target_energy_var) || target_energy_var > 0 || throw(
        ArgumentError("target_energy_var must be positive or nothing, got $target_energy_var")
    )
    isnothing(trajectory_steps) || trajectory_steps > 0 || throw(
        ArgumentError("trajectory_steps must be positive or nothing, got $trajectory_steps")
    )
    isnothing(record_length) || record_length > 0 ||
        throw(ArgumentError("record_length must be positive or nothing, got $record_length"))
    isnothing(record_steps) || record_steps >= 0 ||
        throw(ArgumentError("record_steps must be nonnegative or nothing, got $record_steps"))
    isnothing(refit_window) || refit_window >= 0 ||
        throw(ArgumentError("refit_window must be nonnegative or nothing, got $refit_window"))
    min_refit_blocks isa Integer && min_refit_blocks >= 0 || throw(
        ArgumentError("min_refit_blocks must be a nonnegative integer, got $min_refit_blocks")
    )
    isnothing(trajectory) || trajectory isa FixedTrajectory ||
        hasmethod(fit_trajectory_length, Tuple{typeof(trajectory), Any, Any, Any}) || throw(
        ArgumentError(
            "trajectory must be FixedTrajectory() or a rule with a method of " *
                "KineticSamplers.fit_trajectory_length, got $trajectory"
        )
    )
    trajectory isa FixedTrajectory && !isnothing(window) && throw(
        ArgumentError("FixedTrajectory runs no window, so window must be nothing, got $window")
    )
    trajectory isa FixedTrajectory && something(refit_window, 0) > 0 && throw(
        ArgumentError("FixedTrajectory runs no refit window, so refit_window must be 0 or nothing, got $refit_window")
    )
    isnothing(window) || window >= 0 ||
        throw(ArgumentError("window must be nonnegative or nothing, got $window"))
    0 < refit_trajectory_step <= 1 || throw(
        ArgumentError("refit_trajectory_step must be in (0, 1], got $refit_trajectory_step")
    )
    burn_in_factor >= 1 ||
        throw(ArgumentError("burn_in_factor must be at least 1, got $burn_in_factor"))
    isnothing(burn_in_accept) || 0 < burn_in_accept < 1 || throw(
        ArgumentError("burn_in_accept must be in (0, 1) or nothing, got $burn_in_accept")
    )
    window_iterations >= 1 ||
        throw(ArgumentError("window_iterations must be at least 1, got $window_iterations"))
    isnothing(final) || final >= 0 ||
        throw(ArgumentError("final must be nonnegative or nothing, got $final"))
    curvature_positions >= 1 || throw(
        ArgumentError("curvature_positions must be at least 1, got $curvature_positions")
    )
    curvature_iterations >= 1 || throw(
        ArgumentError("curvature_iterations must be at least 1, got $curvature_iterations")
    )
    0 <= curvature_quantile <= 1 || throw(
        ArgumentError("curvature_quantile must be in [0, 1], got $curvature_quantile")
    )
    isnothing(max_mode_phase) || max_mode_phase > 0 || throw(
        ArgumentError("max_mode_phase must be positive or nothing, got $max_mode_phase")
    )
    isnothing(max_mode_bias) || max_mode_bias > 0 || throw(
        ArgumentError("max_mode_bias must be positive or nothing, got $max_mode_bias")
    )
    isnothing(max_mode_phase) || isnothing(max_mode_bias) || throw(
        ArgumentError("max_mode_phase and max_mode_bias both set the phase of the curvature cap; set one")
    )
    T = float(
        promote_type(
            eltype(refits), typeof(something(trajectory_steps, 1)), typeof(burn_in_factor),
            typeof(refit_trajectory_step)
        )
    )
    return PooledAdaptation{
        T, typeof(mass), typeof(step_size_rule), typeof(trajectory), typeof(warmup_alg),
    }(
        num_warmup, block, collect(T, refits), mass, step_size_rule, target_accept,
        target_energy_var, burn_in_factor,
        burn_in_accept, trajectory_steps, record_length, record_steps, min_refit_blocks,
        trajectory, window, window_iterations, refit_window, refit_trajectory_step, final,
        curvature_cap,
        curvature_positions, curvature_iterations, curvature_quantile, max_mode_phase,
        max_mode_bias, warmup_alg
    )
end

const BLOCKS_PER_WARMUP = 300

"""
    block_length(adapt::PooledAdaptation, alg)

The steps of a block: `adapt.block`, or by default `num_warmup / 300` rounded, so that
the warmup has about 300 blocks, within [`block_range`](@ref).
"""
block_length(adapt::PooledAdaptation, alg) = something(
    adapt.block, clamp(round(Int, adapt.num_warmup / BLOCKS_PER_WARMUP), block_range(alg)...)
)

"""
    block_range(alg)

The fewest and most steps of `alg` in a block of default length: `(1, 100)` by default.
"""
block_range(alg) = (1, 100)
block_range(::MCLMC) = (10, 1000)

# Warns if the refits are scheduled too close together for `min_refit_blocks`. They then run
# later than scheduled (see `refit_spaced`), and some may not run.
function warn_refit_spacing(adapt::PooledAdaptation, alg)
    isempty(adapt.refits) && return nothing
    (; num_warmup, min_refit_blocks) = adapt
    n = block_length(adapt, alg)
    closest = minimum(diff([0; adapt.refits; 1]))
    blocks = num_warmup * closest / n
    blocks >= min_refit_blocks || blocks ≈ min_refit_blocks || @warn "the warmup is short " *
        "for its refits of the inverse mass: the closest, or the last one and the end of the " *
        "adaptation, are $(round(blocks; digits = 1)) blocks of $n steps apart, fewer than " *
        "min_refit_blocks = $min_refit_blocks, so some refits run later than scheduled or not " *
        "at all, and the step size may not settle after the last one; with blocks of $n steps " *
        "this schedule needs num_warmup = $(ceil(Int, round(min_refit_blocks * n / closest; digits = 6)))"
    return nothing
end

"""
    step_size_target(alg)

The default value the step-size rule aims at for `alg`: for an adjusted sampler (see
[`metropolis_adjusted`](@ref)) an acceptance rate, 0.8 for [`WALNUTS`](@ref) and 0.9 for
[`MAMS`](@ref), and for an unadjusted one the variance of the energy error per dimension,
2.6e-4 for [`MCLMC`](@ref). The `target_accept` or `target_energy_var` of a
[`PooledAdaptation`](@ref), or the target given to a [`StepSizeTuner`](@ref), replaces it; an
algorithm without a method must be given one.
"""
step_size_target(::MCLMC) = 2.6e-4
step_size_target(::MAMS) = 0.9
step_size_target(::WALNUTS) = 0.8
function step_size_target(alg)
    name = metropolis_adjusted(alg) ? :target_accept : :target_energy_var
    throw(
        ArgumentError(
            "there is no default step-size target for $(nameof(typeof(alg))): set $name or " *
                "define KineticSamplers.step_size_target for it"
        )
    )
end

# The step-size target of `adapt` for `alg`: its `target_accept` or `target_energy_var`, or the
# default of `alg`.
function adaptation_target(adapt::PooledAdaptation, alg)
    given = metropolis_adjusted(alg) ? adapt.target_accept : adapt.target_energy_var
    return isnothing(given) ? step_size_target(alg) : given
end

# The window and the curvature cap start partway through the warmup, so check their methods
# up front.
function check_sampler_methods(adapt::PooledAdaptation, alg)
    S = typeof(alg)
    if has_window(adapt, alg)
        require_method("the window", alg, window_parameters, S, Any, Any, Any)
        rule = trajectory_rule(adapt, alg)
        if rule isa AutocorrelationTrajectory
            R = typeof(rule)
            require_method("the window", alg, window_factor, R, S)
            require_method("the window", alg, window_trajectory_length, R, S, Any, Any, Any, Any)
        end
    end
    if curvature_capped(adapt, alg) && isnothing(adapt.max_mode_phase)
        if isnothing(adapt.max_mode_bias)
            require_method("the curvature cap", alg, default_mode_phase, S)
        else
            mode_phase(adapt, alg)
        end
    end
    return nothing
end

function check_targets(adapt::PooledAdaptation, alg)
    !metropolis_adjusted(alg) && !isnothing(adapt.target_accept) && throw(
        ArgumentError(
            "target_accept sets the acceptance target of MAMS and WALNUTS; " *
                "$(nameof(typeof(alg))) aims at target_energy_var"
        )
    )
    metropolis_adjusted(alg) && !isnothing(adapt.target_energy_var) && throw(
        ArgumentError(
            "target_energy_var sets the energy error target of MCLMC; $(nameof(typeof(alg))) " *
                "aims at target_accept"
        )
    )
    !metropolis_adjusted(alg) && !isnothing(adapt.burn_in_accept) && throw(
        ArgumentError(
            "burn_in_accept sets the burn-in acceptance target of MAMS and WALNUTS; " *
                "$(nameof(typeof(alg))) uses burn_in_factor"
        )
    )
    metropolis_adjusted(alg) && adapt.burn_in_factor != 1 && throw(
        ArgumentError(
            "burn_in_factor scales the burn-in energy error target of MCLMC; " *
                "$(nameof(typeof(alg))) uses burn_in_accept"
        )
    )
    something(adapt.final, 0) > 0 && !has_window(adapt, alg) && throw(
        ArgumentError(
            "the final phase follows the windows and this warmup runs none, so final must be " *
                "0 or nothing, got $(adapt.final)"
        )
    )
    return nothing
end

# The step-size target during the burn-in: looser than `adaptation_target`.
burn_in_target(adapt::PooledAdaptation, alg) = burn_in_target(adapt, alg, adjustment(alg))
burn_in_target(adapt::PooledAdaptation, alg, ::Unadjusted) =
    adapt.burn_in_factor * adaptation_target(adapt, alg)
function burn_in_target(adapt::PooledAdaptation, alg, ::Adjusted)
    target = adaptation_target(adapt, alg)
    return min(something(adapt.burn_in_accept, target), target)
end

step_size_rule(adapt::PooledAdaptation, alg) = something(adapt.step_size_rule, default_rule(alg))
default_rule(alg) = default_rule(adjustment(alg))
default_rule(::Unadjusted) = EnergyNewton()
default_rule(::Adjusted) = DualAveraging(; gamma = 0.5, shift = 0)

"""
    EnergyNewton(; exponent=6, max_factor=2, winsor=100, divergence_shrink=1.25,
                 stuck_shrink=4)

A step-size rule for MCLMC in a [`PooledAdaptation`](@ref), from the energy errors of a block's
steps of the chains that are not stuck. With `ξ` the mean over the steps of
`min(ΔE² / d, winsor target)`, counting `winsor target` for each step that diverged,
`min(winsor target, max_error²)` for each step that was halved and did not diverge (its
`ΔE² / d` at the full step size exceeded `max_error²`; see [`MCLMC`](@ref)), and leaving out
steps that did not diverge but have a non-finite energy error, the log step size moves by
`-(log ξ - log target) / exponent`, limited to a factor of `max_factor` per block: the step that
reaches the target if `ξ` grows as `h^exponent`. A fraction `f` of divergent steps thus makes
`ξ` at least `f winsor target`, and halving does not hide from `ξ` the error of the steps it
redoes. If a step of the block diverged, the next step size is also at
most the block's divided by `divergence_shrink`, and if every step diverged, so that no chain
moved, at most the block's divided by `stuck_shrink`. The adapted step size is the geometric
mean of the step sizes since the rule last started, over the newer half of them.

The energy error variance of a second-order integrator grows as `h⁶` where the integration
error is small, so with `exponent = 6` the rule reaches the target in a few blocks from any
start, and the averaging removes the scatter of single blocks.
"""
struct EnergyNewton{T}
    exponent::T
    max_factor::T
    winsor::T
    divergence_shrink::T
    stuck_shrink::T
    function EnergyNewton{T}(
            exponent, max_factor, winsor, divergence_shrink, stuck_shrink
        ) where {T}
        exponent > 0 || throw(ArgumentError("exponent must be positive, got $exponent"))
        max_factor > 1 ||
            throw(ArgumentError("max_factor must be greater than 1, got $max_factor"))
        winsor > 0 || throw(ArgumentError("winsor must be positive, got $winsor"))
        divergence_shrink >= 1 || throw(
            ArgumentError("divergence_shrink must be at least 1, got $divergence_shrink")
        )
        stuck_shrink >= divergence_shrink || throw(
            ArgumentError(
                "stuck_shrink must be at least divergence_shrink = $divergence_shrink, " *
                    "got $stuck_shrink"
            )
        )
        return new{T}(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)
    end
end

function EnergyNewton(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)
    T = float(
        promote_type(
            typeof(exponent), typeof(max_factor), typeof(winsor), typeof(divergence_shrink),
            typeof(stuck_shrink)
        )
    )
    return EnergyNewton{T}(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)
end

EnergyNewton(;
    exponent = 6, max_factor = 2, winsor = 100, divergence_shrink = 1.25, stuck_shrink = 4,
) = EnergyNewton(exponent, max_factor, winsor, divergence_shrink, stuck_shrink)

"""
    EnergyNewtonAdapter

The state of an [`EnergyNewton`](@ref) rule: the rule and the log step sizes since it started,
the last being the current one.
"""
struct EnergyNewtonAdapter{R, T}
    rule::R
    log_step_sizes::Vector{T}
end

step_size(adapter::EnergyNewtonAdapter) = exp(last(adapter.log_step_sizes))

function adapted_step_size(adapter::EnergyNewtonAdapter)
    newer = adapter.log_step_sizes[(end ÷ 2 + 1):end]
    return exp(mean_of(newer))
end

# The step-size adapter of `rule` starting at step size `h`.
block_adapter(rule::EnergyNewton, h) = EnergyNewtonAdapter(rule, [log(float(h))])
block_adapter(rule, h) = StepSizeAdapter(h, rule)

"""
    StepSizeTuner(alg, step_size, step_size_target=step_size_target(alg); rule)

Adapts the step size of `alg` from one block of steps at a time, starting at `step_size`, by
`rule`: [`DualAveraging`](@ref) (the default for an adjusted sampler, with `gamma = 0.5` and
`shift = 0`), another Optimisers.jl rule, or [`EnergyNewton`](@ref) (the default for MCLMC).
`step_size_target` is what the rule aims at: an acceptance rate for an adjusted sampler (see
[`metropolis_adjusted`](@ref)) and the variance of the energy error per dimension for an
unadjusted one; by default [`step_size_target`](@ref)`(alg)`. The block statistic is
[`KineticSamplers.step_size_statistic`](@ref). [`KineticSamplers.tuner`](@ref) of a
[`KineticSamplers.StepSize`](@ref) rule makes one for any params field. [`tune!!`](@ref)
updates the tuner and the kernel after a block, and [`adapted_step_size`](@ref) gives the step
size to sample with; to restart the rule, build a new tuner.
"""
mutable struct StepSizeTuner{G, A, T, S}
    const alg::G
    adapter::A
    const target::T
    # The params field tuned, and the coordinates of the statistic (`nothing`: those of the
    # inverse mass).
    const field::Symbol
    const dimension::Union{Int, Nothing}
    # Integrator steps per trajectory, which sets the trajectory length (`nothing`: left alone).
    const trajectory_steps::S
    StepSizeTuner{G, A, T, S}(alg, adapter, target, field, dimension, trajectory_steps) where {G, A, T, S} =
        new{G, A, T, S}(alg, adapter, target, field, dimension, trajectory_steps)
end

StepSizeTuner(alg, step_size, step_size_target = step_size_target(alg); rule = default_rule(alg)) =
    step_size_tuner(alg, rule, step_size, step_size_target, :step_size, nothing, nothing)

function step_size_tuner(alg, rule, h, target, field, dimension, trajectory_steps)
    rule isa EnergyNewton && metropolis_adjusted(alg) &&
        throw(ArgumentError("EnergyNewton adapts the step size of MCLMC only, got $alg"))
    adapter = block_adapter(rule, h)
    return StepSizeTuner{typeof(alg), typeof(adapter), typeof(target), typeof(trajectory_steps)}(
        alg, adapter, target, field, dimension, trajectory_steps
    )
end

"""
    tune!!(kernel::KineticKernel, tuner::StepSizeTuner, stats)

Updates `tuner` with the statistics `stats` of a block of steps of `kernel`, as
[`RecordStats`](@ref) records them (one or `K` chains), and returns `kernel` with the step size of
the next block. `kernel` itself is not updated, so use what it returns.
"""
function tune!!(kernel::KineticKernel, tuner::StepSizeTuner, stats)
    d = isnothing(tuner.dimension) ? mass_dimension(kernel.params.inverse_mass) : tuner.dimension
    tuner.adapter, _ = update_block(tuner.adapter, tuner.alg, stats, d, tuner.target)
    return write_step_size(kernel, tuner, step_size(tuner.adapter))
end

"""
    adapted_step_size(tuner::StepSizeTuner)
    adapted_step_size(kernel::KineticKernel, tuner::StepSizeTuner)

The step size to sample with once the tuning ends, or `kernel` with it: for
[`DualAveraging`](@ref) its averaged iterate, for [`EnergyNewton`](@ref) the geometric mean of
the newer half of its step sizes, and the current step size for other rules.
"""
adapted_step_size(tuner::StepSizeTuner) = adapted_step_size(tuner.adapter)
adapted_step_size(kernel::KineticKernel, tuner::StepSizeTuner) =
    with_params(kernel, (; step_size = adapted_step_size(tuner)))

"""
    update_block(adapter, alg, trace, d, target)

The step-size adapter after a block's `trace` of the chains of `alg` on `d` coordinates at
`target`, and the block's statistic for the history: the gradient of the log step size for an
Optimisers.jl rule, and `log(ξ / target)` for [`EnergyNewton`](@ref).
"""
function update_block(adapter::StepSizeAdapter, alg, trace, d, target)
    error = step_size_error(alg, trace, d, target)
    return descend(adapter, error), error
end

function update_block(adapter::EnergyNewtonAdapter, alg, trace, d, target)
    rule = adapter.rule
    errors, diverged = Array(trace.energy_error), Array(trace.diverged)
    halved = halved_steps(trace) .& .!diverged
    largest = rule.winsor * target
    halved_value = any(halved) ? min(largest, oftype(largest, max_energy_error(alg))^2) : largest
    counted = [
        min.(abs2.(filter(isfinite, errors[.!(diverged .| halved)])) ./ d, largest);
        fill(largest, count(diverged));
        fill(halved_value, count(halved))
    ]
    ξ = isempty(counted) ? oftype(target, NaN) : mean_of(counted)
    current = last(adapter.log_step_sizes)
    limit = log(rule.max_factor)
    step = isnan(ξ) ? zero(current) :
        clamp((log(ξ) - log(target)) / rule.exponent, -limit, limit)
    next = current - step
    if all(diverged)
        next = min(next, current - log(rule.stuck_shrink))
    elseif any(diverged)
        next = min(next, current - log(rule.divergence_shrink))
    end
    return EnergyNewtonAdapter(rule, [adapter.log_step_sizes; next]), log(ξ / target)
end

"""
    KineticSamplers.step_size_statistic(alg, stats, d)

The statistic of a block of steps of `alg` on `d` coordinates that a step-size rule steers to its
target, from the block's `stats` as [`KineticSamplers.RecordStats`](@ref) records them: for an
adjusted algorithm (see [`KineticSamplers.metropolis_adjusted`](@ref)) the mean `accept_prob`,
and for an unadjusted one the mean of `ΔE² / d` over the steps with a finite energy error
`energy_error` (`Inf` if there are none). [`WALNUTS`](@ref) averages its `accept_stat`, with a
failed leaf counted as zero.
"""
step_size_statistic(alg, stats, d) = step_size_statistic(adjustment(alg), stats, d)
step_size_statistic(::Adjusted, stats, d) = mean_of(Array(stats.accept_prob))

function step_size_statistic(::Unadjusted, stats, d)
    errors = filter(isfinite, Array(stats.energy_error))
    return isempty(errors) ? Inf : sum(abs2, errors) / (length(errors) * d)
end

function step_size_statistic(::WALNUTS, stats, d)
    α = Array(stats.accept_stat)
    return mean_of(ifelse.(Array(stats.leaf_failed), zero(α), α))
end

# The gradient of the log step size from a block's `stats` of the chains of `alg` on `d`
# coordinates at `target`: positive when the step size should shrink. A divergence in an
# unadjusted block adds 0.5.
step_size_error(alg, stats, d, target) =
    step_size_error(adjustment(alg), step_size_statistic(alg, stats, d), stats, target)
step_size_error(::Adjusted, statistic, stats, target) = target - statistic
step_size_error(::Unadjusted, ξ, stats, target) =
    clamp(log(ξ / target), -5, 5) / 6 + (any(Array(stats.diverged)) ? 0.5 : 0.0)

"""
    energy_statistics(trace, d)

The energy statistics of the trace of one or more blocks of MCLMC or MAMS on `d` coordinates
(a vector of traces for several), pooled over the steps of all chains: `energy_var`, the mean of
`ΔE² / d` over the steps at the full step size, those that were not halved, did not diverge and
have a finite energy error; `divergent`, the fraction of steps that diverged (0 for MAMS);
`halved`, the fraction of steps that were halved and did not diverge (0 for MAMS and without
halving); and `mean_energy_error`, the mean `ΔE` over the same steps as `energy_var`. For MAMS
a step is a transition and `ΔE` that of its proposal.

At stationarity the mean energy error of MCLMC is the divergence from the target that the
velocity refresh removes per step, and it is not negative; with `max_step_halvings > 0` the
step map depends on the state and the mean energy error loses that meaning (see
[Stiff modes in MCLMC](@ref)).
"""
energy_statistics(trace, d) = pooled_energy(step_flags(trace)..., d)

function energy_statistics(traces::AbstractVector, d)
    isempty(traces) && throw(ArgumentError("there are no traces to take energy statistics of"))
    flags = map(step_flags, traces)
    return pooled_energy((reduce(vcat, getindex.(flags, i)) for i in 1:3)..., d)
end

# The energy errors of the steps of `trace`, and whether each diverged and whether each was
# halved, as vectors.
step_flags(trace) = (
    vec(Array(trace.energy_error)),
    haskey(trace, :diverged) ? vec(Array(trace.diverged)) : falses(length(trace.energy_error)),
    vec(halved_steps(trace)),
)

# Whether each step of `trace` was halved; none for a trace without halvings.
halved_steps(trace) = haskey(trace, :step_halvings) ? Array(trace.step_halvings) .> 0 :
    falses(size(trace.energy_error))

function pooled_energy(errors, diverged, halved, d)
    usable = filter(isfinite, errors[.!(diverged .| halved)])
    T = float(eltype(errors))
    energy_var = isempty(usable) ? T(NaN) : mean_of(abs2.(usable)) / d
    mean_energy_error = isempty(usable) ? T(NaN) : mean_of(usable)
    return (;
        energy_var, divergent = T(mean_of(diverged)), halved = T(mean_of(halved .& .!diverged)),
        mean_energy_error,
    )
end

"""
    check_energy(trace, d; target_energy_var=2.6e-4, factor=4, max_divergent=0.01,
                 max_halved=0.01)

The [`energy_statistics`](@ref) of `trace` (or a vector of traces), after checking them:
throws if more than a fraction `max_divergent` of the steps diverged, if more than a fraction
`max_halved` were halved, or if the energy error variance per dimension exceeds `factor` times
`target_energy_var`. Between blocks of sampling, it stops a run whose step size has become too
large for where the chains are, instead of letting it continue with biased draws;
the warmup of [`MCLMC`](@ref) warns at its end by the same limits (see
[`KineticSamplers.warmup_check`](@ref)).

Where the variance follows `h⁶`, `factor = 4` is a step size about 26% above the one that
reaches the target, beyond the scatter of a block of a few hundred steps. A diverged step keeps
its position, so at `max_divergent = 0.01` the chains stall at one step in a hundred. A halved
step had an energy error above `max_error √d` at the full step size, far above the target, so
halving that is more than occasional says the step size is too large.
"""
function check_energy(
        trace, d; target_energy_var = 2.6e-4, factor = 4, max_divergent = 0.01,
        max_halved = 0.01
    )
    statistics = energy_statistics(trace, d)
    problem = energy_problem(statistics; target_energy_var, factor, max_divergent, max_halved)
    isnothing(problem) || error(problem)
    return statistics
end

# What is wrong with the `energy_statistics` `statistics` by the limits of `check_energy`, or
# `nothing`.
function energy_problem(
        statistics; target_energy_var, factor = 4, max_divergent = 0.01, max_halved = 0.01
    )
    (; energy_var, divergent, halved) = statistics
    divergent <= max_divergent ||
        return "a fraction $divergent of the steps diverged, above max_divergent = $max_divergent"
    halved <= max_halved ||
        return "a fraction $halved of the steps were halved, above max_halved = $max_halved: " *
        "the step size is too large where the chains are"
    energy_var <= factor * target_energy_var ||
        return "the energy error variance per dimension is $energy_var, above factor × " *
        "target_energy_var = $(factor * target_energy_var): the step size is too large where " *
        "the chains are"
    return nothing
end

block_energy(alg, trace, d) = haskey(trace, :energy_error) ? energy_statistics(trace, d) :
    (; energy_var = NaN, divergent = NaN, halved = NaN, mean_energy_error = NaN)

mean_of(x) = sum(x) / length(x)

const DEFAULT_MASS = HistoryMassAdaptation(; max_rank = 100, max_wide = 80)

"""
    KineticSamplers.init_inverse_mass(rule, inverse_mass)
    KineticSamplers.init_inverse_mass(kernel::KineticKernel, tuner::InverseMassTuner, target)

The fit a [`PooledAdaptation`](@ref) with `mass = rule`, or a warmup written as a loop, starts
from, given the starting `inverse_mass` (a vector holding the diagonal, or the inverse mass the
kernel was built with), with which it shares no memory. Every later fit of `rule` must have the same
type and array sizes, so that the programs of a Reactant target compile once. A fit is the inverse
mass itself, on the host or on the chains' backend, or a value on the host that holds it with
whatever else the next fit needs (see [`KineticSamplers.fitted_mass`](@ref)). By default it is a
copy of `inverse_mass`.

With a [`KineticSamplers.InverseMassTuner`](@ref), `kernel` with the inverse mass its first fit
starts from, on the backend of `target`. A loop that starts with it keeps the types of the kernel's
parameters from fit to fit, so that with a Reactant target a block compiles once.
"""
init_inverse_mass(rule, inverse_mass) = copy(inverse_mass)

"""
    KineticSamplers.fit_inverse_mass!!(rule, target, recorded, previous)
    KineticSamplers.fit_inverse_mass!!(kernel::KineticKernel, tuner::InverseMassTuner, target)

The fit of the mass rule `rule` from `previous`, the fit before (see
[`KineticSamplers.init_inverse_mass`](@ref)); a rule with too few draws returns `previous`. It may
write into the memory of `previous`, which is not valid afterward, so use what it returns.
`target` is a [`KineticSamplers.Target`](@ref) or a log density. `recorded` holds the results of
the rule's own recorders (see [`KineticSamplers.recorders`](@ref)) under their names, as
[`KineticSamplers.run!`](@ref) or [`KineticSamplers.recorded`](@ref) of a
[`KineticSamplers.Recording`](@ref) returns them, and may hold others; in a
[`PooledAdaptation`](@ref) they are those of the adaptation blocks since the end of the burn-in or
the last fit.

A rule defines the first method. A [`HistoryMassAdaptation`](@ref) reads `draws` and `grads`,
positions and gradients of the chains (`d × n × K` on the host, oldest first). It fits at most
`max_fit_draws ÷ K` evenly spaced steps of the `n`, and returns `previous` for fewer than
`min_draws` draws (steps times chains). Its recorders already leave out the oldest steps, by its
`discard`.

With a [`KineticSamplers.InverseMassTuner`](@ref), it fits what `tuner.recording` holds by the
tuner's rule and returns `kernel` with the fitted inverse mass, on the backend of `target`. It may
write into the inverse mass of `kernel`, so use what it returns, and `copy` an inverse mass to keep
it.
"""
function fit_inverse_mass!! end

"""
    KineticSamplers.fitted_mass(fit)

The inverse mass of a fit of a mass rule (see [`KineticSamplers.fit_inverse_mass!!`](@ref)): `fit`
itself by default. A rule whose fit holds more than the inverse mass adds a method.
"""
fitted_mass(fit) = fit

"""
    KineticSamplers.recorders(rule, alg, params, Θ)
    KineticSamplers.recorders(rule, alg)

The recorders (see [`KineticSamplers.run!`](@ref)) of the mass or trajectory rule `rule` of a
[`PooledAdaptation`](@ref) whose warmup runs `alg`, as a named tuple, made whenever they start
afresh, for blocks run with the parameters `params` (on the host) from chains at the columns of
the host matrix `Θ`. By default the two-argument method, which by default gives none. In a
warmup written as a loop an [`KineticSamplers.InverseMassTuner`](@ref) holds those of a mass rule
in a [`KineticSamplers.Recording`](@ref), and a [`KineticSamplers.TrajectoryTuner`](@ref) those of a
trajectory rule. In a `PooledAdaptation`, a mass rule's
recorders record every step of the adaptation blocks after the burn-in and start afresh at the
end of the burn-in and after each fit (see [`KineticSamplers.fit_inverse_mass!!`](@ref)); a
trajectory rule's record every step of a window and start afresh at each refit window and at the
first window of the window stage (see [`KineticSamplers.fit_trajectory_length`](@ref)). Every
call for a rule must give recorders of the same types and array sizes, so that the warmup's
programs, compiled from the first, run them all. A recorder with
[`KineticSamplers.Device`](@ref)`()` storage accumulates on the chains' backend, so its buffer
must not have a steps dimension; one with [`KineticSamplers.Host`](@ref)`()` storage has its
blocks appended on the host.
"""
recorders(rule, alg, params, Θ) = recorders(rule, alg)
recorders(rule, alg) = (;)

"""
    KineticSamplers.InverseMassTuner(rule, kernel::KineticKernel)

Fits the inverse mass of `kernel` by the mass rule `rule` in a warmup written as a loop. Pass its
`recording`, a [`KineticSamplers.Recording`](@ref) of the rule's recorders, to
[`KineticSamplers.run!`](@ref); [`KineticSamplers.fit_inverse_mass!!`](@ref) fits what it holds. The
recording grows from fit to fit; to start it afresh, build a new tuner.

The first fit starts from the kernel's inverse mass, which
[`KineticSamplers.init_inverse_mass`](@ref) puts in the form of the rule's fits.
"""
mutable struct InverseMassTuner{R}
    const rule::R
    const recording::Recording
    # Not of one type: a rule may start from a host array and fit on the device.
    fit::Any
end

InverseMassTuner(rule, kernel::KineticKernel) = InverseMassTuner(
    rule, Recording(recorders(rule, kernel.alg)),
    init_inverse_mass(rule, kernel.params.inverse_mass)
)

# `kernel` with the tuner's current inverse mass on the backend of `target`.
with_fitted_mass(kernel, tuner::InverseMassTuner, target) = with_params(
    kernel, (; inverse_mass = to_backend(as_target(target).backend, fitted_mass(tuner.fit)))
)

init_inverse_mass(kernel::KineticKernel, tuner::InverseMassTuner, target) =
    with_fitted_mass(kernel, tuner, target)

function fit_inverse_mass!!(kernel::KineticKernel, tuner::InverseMassTuner, target)
    (; rule, recording, fit) = tuner
    tuner.fit = fit_inverse_mass!!(rule, target, recorded(recording), fit)
    return with_fitted_mass(kernel, tuner, target)
end

# The fit of a `HistoryMassAdaptation`: the inverse mass and the summary of its stiff
# directions, which the next fit starts from.
struct HistoryFit{L, S}
    inverse_mass::L
    stiff::S
end

fitted_mass(fit::HistoryFit) = fit.inverse_mass

function init_inverse_mass(rule::HistoryMassAdaptation, inverse_mass)
    inverse_mass = on_host(inverse_mass)
    low_rank = initial_low_rank(rule, inverse_mass, first(leaves(inverse_mass)))
    return HistoryFit(low_rank, initial_stiff_summary(rule.stiff, low_rank))
end

# Outside a warmup the rule has no length for `stiff.from` to be a fraction of, so every fit
# corrects the stiff directions.
function fit_inverse_mass!!(rule::HistoryMassAdaptation, target, recorded, previous)
    (; draws, grads) = recorded
    return history_fit(rule, target, draws, grads, rule.num_warmup, previous)
end

# The fit at `steps` steps per chain of the warmup.
function history_fit(rule, target, draws, grads, steps, previous)
    stiff = stiff_with_products(rule.stiff, isnothing(target) ? nothing : as_target(target))
    return HistoryFit(
        fit_draws(
            rule, draws, grads, previous.inverse_mass, steps, previous.stiff; stiff
        )...
    )
end

# The positions and gradients every `record_every` steps, without the oldest.
function recorders(rule::HistoryMassAdaptation, alg)
    (; discard, record_every) = rule
    storage = Host(; discard)
    return (;
        draws = RecordPositions(; thin = record_every, storage),
        grads = RecordGradients(; thin = record_every, storage),
    )
end

# The settings of the schedule's records: those of a `HistoryMassAdaptation` rule, and the
# default rule's for any other.
record_settings(rule) = DEFAULT_MASS
record_settings(rule::HistoryMassAdaptation) = rule

# Whether the fits of the rule read the schedule's records instead of its own recorders.
reads_records(rule) = false
reads_records(rule::HistoryMassAdaptation) = true

# The fit of the rule at a refit, where `mass_recorded()` gives the results of its recorders.
refit_mass(rule, target, pstate, mass_recorded) =
    fit_inverse_mass!!(rule, target, mass_recorded(), pstate.fit)
function refit_mass(rule::HistoryMassAdaptation, target, pstate, mass_recorded)
    (; draws, grads) = held_records(pstate.store)
    return history_fit(rule, target, draws, grads, pstate.steps, pstate.fit)
end

# The stiff directions whose Hessian-vector products a warmup with `rule` compiles.
rule_stiff(rule) = nothing
rule_stiff(rule::HistoryMassAdaptation) = rule.stiff

"""
    PooledMassStore{T, M}

The records of a [`PooledAdaptation`](@ref) on the host: the chains' positions and gradients
of each stored record in `K` columns of the matrices `positions` and `grads`, the slot of
each stored record (its columns are `record_columns(slot, K)`), and its number, oldest first,
the number of records so far, the stride (see [`HistoryMassAdaptation`](@ref)) and `K`. The
matrices hold the records in the element type of the store (see `store_eltype`) and are
allocated, with one slot per record the store can hold, when the first record is stored.
`T` is the element type of the positions, in which the records are read back, and `M` the
type of the matrices.
"""
mutable struct PooledMassStore{T, M}
    positions::M
    grads::M
    slots::Vector{Int}
    records::Vector{Int}
    nrecords::Int
    stride::Int
    const chains::Int
end

PooledMassStore(Θ::AbstractMatrix, ::Type{E} = eltype(Θ)) where {E} =
    PooledMassStore{eltype(Θ), Matrix{E}}(
    Matrix{E}(undef, size(Θ, 1), 0), Matrix{E}(undef, size(Θ, 1), 0), Int[], Int[], 0, 1,
    size(Θ, 2)
)

store_capacity(ha::HistoryMassAdaptation, K) = ha.capacity ÷ K
fit_records(ha::HistoryMassAdaptation, K) = ha.max_fit_draws ÷ K

# The columns of the slot `slot` of a store of `K` chains.
record_columns(slot, K) = ((slot - 1) * K + 1):(slot * K)

# The columns of the stored records `held` (indices into `store.records`), in their order.
held_columns(store::PooledMassStore, held) =
    Int[c for i in held for c in record_columns(store.slots[i], store.chains)]

"""
    observe!(store::PooledMassStore, ha::HistoryMassAdaptation, Θ, G)

Counts the chains' positions `Θ` and gradients `G` (`nothing` if only the curvature cap, which
reads positions, reads the records) as one record of `store`, stored if the
stride selects it, after dropping the records a fit can no longer use and, if the store is
full, every other one (see [`HistoryMassAdaptation`](@ref)). A stored record is copied into
a free slot of the store.
"""
function observe!(store::PooledMassStore, ha::HistoryMassAdaptation, Θ, G)
    K = size(Θ, 2)
    K == store.chains || throw(
        DimensionMismatch("a record of $K chains for a store of $(store.chains)")
    )
    (; stored, storing, nrecords, stride) =
        thin_records(ha, store.records, store.nrecords, store.stride, true, K)
    store.nrecords, store.stride = nrecords, stride
    store.slots = store.slots[stored]
    store.records = store.records[stored]
    if storing
        slots = store_capacity(ha, K)
        if size(store.positions, 2) == 0
            store.positions = similar(store.positions, (size(Θ, 1), slots * K))
            isnothing(G) || (store.grads = similar(store.grads, (size(Θ, 1), slots * K)))
        end
        slot = findfirst(∉(store.slots), 1:slots)
        isnothing(slot) && error("the store of $slots records has no free slot")
        columns = record_columns(slot, K)
        store.positions[:, columns] .= Θ
        isnothing(G) || (store.grads[:, columns] .= G)
        push!(store.slots, slot)
        push!(store.records, store.nrecords)
    end
    return store
end

"""
    fit_selection(n, m)

`m` evenly spaced positions in `1:n`, rounded half to even.
"""
function fit_selection(n, m)
    spacing = max(m - 1, 1)
    return map(1:m) do k
        below = 1 + ((k - 1) * (n - 1)) ÷ spacing
        twice_remainder = 2 * rem((k - 1) * (n - 1), spacing)
        below + ((twice_remainder > spacing) | ((twice_remainder == spacing) & isodd(below)))
    end
end

"""
    fit_draws(ha::HistoryMassAdaptation, draws, grads, previous, steps, previous_stiff;
              stiff=ha.stiff)

The [`LowRankInverseMass`](@ref) and summary of the `stiff` directions fit from the `K` chains'
positions and gradients at evenly spaced steps of `draws` and `grads` (`d × n × K`, oldest
first), at most `ha.max_fit_draws ÷ K` of them, at `steps` steps per chain, or `previous` and
`previous_stiff` for fewer than `ha.min_draws` draws. The scales and eigenvalues have the element
type of those of `previous`.
"""
function fit_draws(
        ha::HistoryMassAdaptation, draws, grads, previous, steps, previous_stiff;
        stiff = ha.stiff
    )
    ndims(draws) == 3 || throw(
        ArgumentError("draws must be d × steps × K, got an array of size $(size(draws))")
    )
    Base.require_one_based_indexing(draws, grads)
    size(draws) == size(grads) || throw(
        DimensionMismatch("draws $(size(draws)) and gradients $(size(grads)) differ")
    )
    _, held, K = size(draws)
    K <= ha.max_fit_draws || throw(
        ArgumentError(
            "the fits hold at most mass.max_fit_draws = $(ha.max_fit_draws) draws, fewer " *
                "than one per chain for $K chains"
        )
    )
    held * K >= ha.min_draws || return previous, previous_stiff
    selected = fit_selection(held, min(fit_records(ha, K), held))
    return fit_low_rank(
        ha, draws, grads, selected, length(selected), previous, steps, previous_stiff; stiff,
        value_type = eltype(previous.stds)
    )
end

# Views, `d × n × K`, of the positions and gradients of the records `store` holds, oldest first.
held_records(store::PooledMassStore) =
    (; draws = held_slots(store.positions, store), grads = held_slots(store.grads, store))

# Slot `s` holds the columns `record_columns(s, K)` of `x`: slice `s` of `x` as `d × K × slots`.
held_slots(x, store) = PermutedDimsArray(
    view(reshape(x, size(x, 1), store.chains, :), :, :, store.slots), (1, 3, 2)
)

position_eltype(::PooledMassStore{T}) where {T} = T

# `store` without its records, whose memory it gives up; the count of records and the stride
# stay.
function release_records!(store::PooledMassStore)
    store.positions = similar(store.positions, (size(store.positions, 1), 0))
    store.grads = similar(store.grads, (size(store.grads, 1), 0))
    empty!(store.slots)
    empty!(store.records)
    return store
end

"""
    Segment{E}(phase, length)

A part of the warmup's schedule: blocks of `phase` (`:adaptation`, `:refit_window`, `:window`
or `:final`) for at least `length` steps per chain, the steps per chain run so far and the
host copies, of type `E`, of the block statistics that [`KineticSamplers.warmup_check`](@ref)
reads (for the adaptation, those since the last refit, and none for an adjusted algorithm).
"""
mutable struct Segment{E}
    const phase::Symbol
    const length::Int
    steps::Int
    const energies::Vector{E}
end

Segment{E}(phase, length) where {E} = Segment{E}(phase, length, 0, E[])

finished(segment::Segment) = segment.steps >= segment.length
in_window(segment::Segment) = segment.phase === :refit_window || segment.phase === :window
# The phase reported by `getstats` and `recorded`: a refit window is a window.
reported_phase(segment::Segment) = in_window(segment) ? :window : segment.phase

# The segments of the warmup of `alg`, keeping block statistics of type `E`: the adaptation,
# then, with windows, the windows of the window stage and the final phase. Refit windows join
# the schedule after their refits.
function warmup_schedule(adapt::PooledAdaptation, alg, E)
    schedule = [Segment{E}(:adaptation, adapt.num_warmup)]
    has_window(adapt, alg) || return schedule
    for _ in 1:adapt.window_iterations
        push!(schedule, Segment{E}(:window, window_length(adapt)))
    end
    final = final_length(adapt, alg)
    final > 0 && push!(schedule, Segment{E}(:final, final))
    return schedule
end

"""
    BlockRecord{T}

What a `PooledState` keeps of an adaptation block: the step size it ran with, its statistic
for the step-size rule (see `update_block`), its [`energy_statistics`](@ref) (`NaN` for
WALNUTS), its mean log density over the steps of all chains, the steps and gradients per chain after it,
whether it was part of the burn-in, whether a record was stored and a refit followed after it,
and the number of stuck chains restarted after it.
"""
struct BlockRecord{T}
    step_size::T
    error::T
    energy_var::T
    divergent::T
    halved::T
    mean_energy_error::T
    logp::T
    steps::Int
    gradients::Int
    burn_in::Bool
    record::Bool
    refit::Bool
    restarted::Int
end

# The records of `history` as a named tuple of columns.
history_columns(history::Vector{BlockRecord{T}}) where {T} = NamedTuple{fieldnames(BlockRecord{T})}(
    map(fieldnames(BlockRecord{T})) do name
        collect(fieldtype(BlockRecord{T}, name), (getfield(record, name) for record in history))
    end
)

"""
    CurvatureCap{T}

A curvature cap of the step size (see `cap_step_size!`): the steps per chain when it was
computed, the adapted step size before it, the cap, the curvature `λ_q` it is from, the median,
0.9 and 0.99 quantiles and the maximum of the curvatures `λ_max`, the number of positions, the
gradients per chain it cost, and `λ_max` at each position.
"""
struct CurvatureCap{T}
    steps::Int
    step_size::T
    step_size_cap::T
    curvature::T
    median::T
    p90::T
    p99::T
    max::T
    positions::Int
    gradients::Int
    curvatures::Vector{T}
end

# The recordings of the user's recorders for each phase that has run.
const PhaseRecordings = NamedTuple{
    (:adaptation, :window, :final), NTuple{3, Union{Nothing, Recording}},
}

"""
    PooledState

The state of a [`PooledAdaptation`](@ref), which [`KineticSamplers.init_adaptation`](@ref)
returns as the adapter of a warmup and [`KineticSamplers.step_warmup!`](@ref) updates: the
algorithm the warmup blocks run, the step-size adapter, the fit of the mass rule (see
[`KineticSamplers.init_inverse_mass`](@ref)), the store of records, the steps over which each
chain's position has not changed (counted in whole blocks), the trajectory length (for MCLMC,
and for MAMS once it no longer follows the step size), whether the MAMS trajectory length
follows the step size, the steps per chain so far (see [`PooledAdaptation`](@ref)), the
gradients per chain so far, which no schedule uses, the record length and the time the dynamics
have advanced since the last record, the most steps between records before the first fit (0
for no limit) and the steps since the last record, the index of the next refit, the steps per
chain at the last fit (`nothing` before the first), whether the burn-in is on, the mean log densities
of its blocks, the curvature caps computed, the last of which is in force (see
`cap_step_size!`), the refit windows with the trajectory length each gave, and a
[`KineticSamplers.BlockRecord`](@ref) for each adaptation block.

It also holds the adaptation, whether the warmup ends with
[`KineticSamplers.warmup_check`](@ref), the kernel of the next block (the kernel's algorithm and
its parameters on the target's backend), the inverse mass of the fit on that backend, the log
densities and info of the steps of the last block, whether each chain ended it where it
started, host buffers for the chains' positions and gradients at the end of a block, the
`Segment`s of the schedule still to run (the warmup is done when there are none), the segment
of the last block, the blocks taken, the [`KineticSamplers.Recording`](@ref) of the trajectory
rule's recorders (`nothing` until the first block of a window makes it from the chains'
positions), the windows completed, the user's recorders (see
[`KineticSamplers.recorded`](@ref)), their recording for each phase run, and that of the mass
rule's recorders (see [`KineticSamplers.recorders`](@ref)) since the last fit. It holds no
chains.
"""
mutable struct PooledState{G, A, M, T, P, K, I, B, U, H, E, R}
    const alg::G
    step_size::A
    # Not of one type: a rule may start from a host array and fit on the device, or the reverse.
    fit::Any
    const store::M
    unmoved::Vector{Int}
    trajectory_length::T
    tied::Bool
    steps::Int
    gradients::Int
    const record_length::T
    since_record::T
    const record_steps::Int
    steps_since_record::Int
    next_refit::Int
    last_fit::Union{Int, Nothing}
    burn_in::Bool
    const burn_in_logp::Vector{T}
    const caps::Vector{CurvatureCap{T}}
    const refit_windows::Vector{Any}
    const history::Vector{BlockRecord{T}}
    const adaptation::P
    const check::Bool
    kernel::K
    mass::I
    const trace::B
    const unmoved_buffer::U
    const ends::H
    const grads::H
    const schedule::Vector{Segment{E}}
    segment::Segment{E}
    block::Int
    window_record::Union{Nothing, Recording}
    const windows::Vector{Any}
    const record::R
    recordings::PhaseRecordings
    mass_record::Recording
end

# A copy of `pstate` sharing its values but those of `replaced`.
function rebuilt(pstate::PooledState, replaced::NamedTuple)
    values = map(fieldnames(PooledState)) do name
        haskey(replaced, name) ? replaced[name] : getfield(pstate, name)
    end
    return PooledState(values...)
end

"""
    KineticSamplers.init(adapt::PooledAdaptation, alg, state; backend=nothing, kernel_alg=alg,
                         step_size=nothing, inverse_mass=nothing, trajectory_length=nothing,
                         check=true, record=(;))

The adaptation state for the chains of `state` on `backend`, starting from `step_size` (by
default `√d / 5` for MAMS, `√d / 4` for MCLMC and 1 for WALNUTS), `inverse_mass` (ones by
default, or a vector holding the diagonal, or a [`LowRankInverseMass`](@ref) of the rank of the
fits) and `trajectory_length` (`√d` by default), in the burn-in, with the kernel of its first
block for `kernel_alg`. `check` and `record` are those of
[`KineticSamplers.init_adaptation`](@ref).
"""
function init(
        adapt::PooledAdaptation, alg::AbstractKineticAlgorithm, state; backend = nothing,
        kernel_alg = alg, step_size = nothing, inverse_mass = nothing,
        trajectory_length = nothing, check = true, record = (;)
    )
    check_targets(adapt, alg)
    adaptation_target(adapt, alg)
    rule = step_size_rule(adapt, alg)
    rule isa EnergyNewton && metropolis_adjusted(alg) &&
        throw(ArgumentError("EnergyNewton adapts the step size of MCLMC only, got $alg"))
    adapt.curvature_cap === true && metropolis_adjusted(alg) &&
        throw(ArgumentError("the curvature cap limits the step size of MCLMC only, got $alg"))
    check_sampler_methods(adapt, alg)
    warn_refit_spacing(adapt, alg)
    something(adapt.refit_window, 0) > 0 && !(alg isa MCLMC) && throw(
        ArgumentError("refit_window sets the trajectory length of MCLMC during adaptation, got $alg")
    )
    check_trajectory_rule(trajectory_rule(adapt, alg), alg)
    Θ = host_matrix(state.θ)
    copyto!(Θ, state.θ)
    d, K = size(Θ)
    records = record_settings(adapt.mass)
    K <= records.max_fit_draws || throw(
        ArgumentError(
            "the fits hold at most mass.max_fit_draws = $(records.max_fit_draws) draws, " *
                "fewer than one per chain for $K chains"
        )
    )
    h = float(isnothing(step_size) ? default_step_size(alg, d) : step_size)
    T = typeof(h)
    fit = init_inverse_mass(adapt.mass, something(inverse_mass, ones(eltype(Θ), d)))
    info = info_prototype(alg, state.θ)
    n = block_length(adapt, alg)
    trace = init_buffer(BLOCK_STATS, state, info, n)
    record = settings_on(backend, record)
    # Throws here for a recorder that no phase could keep.
    recording_dimensions(record, state, info, n)
    schedule = warmup_schedule(adapt, alg, typeof(to_host(trace)))
    built = PooledState(
        alg, block_adapter(rule, h), fit,
        PooledMassStore(Θ, store_eltype(records, eltype(Θ))), zeros(Int, K),
        T(something(trajectory_length, sqrt(T(d)))),
        alg isa MAMS && !isnothing(adapt.trajectory_steps), 0, 0,
        T(something(adapt.record_length, sqrt(T(d)))), zero(T), first_record_steps(adapt, K), 0,
        firstindex(adapt.refits), nothing, true, T[], CurvatureCap{T}[], Any[], BlockRecord{T}[],
        adapt, check, nothing, to_backend(backend, fitted_mass(fit)), trace,
        init_buffer(UnmovedChains(), state, info, n), similar(Θ), similar(Θ),
        schedule, first(schedule), 0, nothing, Any[], record,
        PhaseRecordings((nothing, nothing, nothing)), Recording((;))
    )
    params = to_backend(backend, current_parameters(adapt, built))
    pstate = rebuilt(built, (; kernel = KineticKernel(kernel_alg, params)))
    pstate.mass_record = mass_recording(pstate, backend, Θ, state, n)
    return pstate
end

"""
    default_step_size(alg, d)

The step size an adaptation of `alg` in `d` dimensions starts from when none is given.
"""
default_step_size(::MAMS, d) = sqrt(d) / 5
default_step_size(::MCLMC, d) = sqrt(d) / 4
default_step_size(::WALNUTS, d) = 1.0

"""
    first_record_steps(adapt::PooledAdaptation, K)

The most steps per chain between records before the first fit of `K` chains:
`adapt.record_steps`, or by default the steps from the latest end of the burn-in to the first
refit divided by twice the records `mass.min_draws` needs (at least 1), and 0, for no limit,
without refits.
"""
function first_record_steps(adapt::PooledAdaptation, K)
    isnothing(adapt.record_steps) || return adapt.record_steps
    isempty(adapt.refits) && return 0
    span = refit_steps(adapt, firstindex(adapt.refits)) - burn_in_limit(adapt)
    return max(1, floor(Int, span / (2 * cld(record_settings(adapt.mass).min_draws, K))))
end

"""
    refit_window_length(adapt::PooledAdaptation, alg)

The steps per chain of the window after each refit: `adapt.refit_window`, by default 0 (none),
and none for an algorithm without a window.
"""
refit_window_length(adapt::PooledAdaptation, alg) =
    alg isa MCLMC && has_window(adapt, alg) ? something(adapt.refit_window, 0) : 0

"""
    trajectory_rule(adapt::PooledAdaptation, alg)

The trajectory rule of `adapt` for `alg`: `adapt.trajectory`, or by default
[`AutocorrelationTrajectory`](@ref)`()` for MAMS and MCLMC and [`FixedTrajectory`](@ref)`()`
for an algorithm without a trajectory length.
"""
trajectory_rule(adapt::PooledAdaptation, alg) =
    something(adapt.trajectory, default_pooled_trajectory(alg))
default_pooled_trajectory(alg) = FixedTrajectory()
default_pooled_trajectory(::AbstractIsokinetic) = AutocorrelationTrajectory()

check_trajectory_rule(rule::FixedTrajectory, alg) = nothing
function check_trajectory_rule(rule, alg)
    alg isa AbstractIsokinetic ||
        throw(ArgumentError("the trajectory rule $rule sets the trajectory length of MAMS and MCLMC, got $alg"))
    return nothing
end
function check_trajectory_rule(rule::AutocorrelationTrajectory, alg)
    alg isa AbstractIsokinetic || throw(
        ArgumentError("AutocorrelationTrajectory sets the trajectory length of MAMS and MCLMC, got $alg")
    )
    isnothing(rule.quantile) || alg isa MCLMC || throw(
        ArgumentError("the quantile of AutocorrelationTrajectory sets the trajectory length of MCLMC, got $alg")
    )
    return nothing
end

# The steps per chain of each window of the window stage.
window_length(adapt::PooledAdaptation) = something(adapt.window, round(Int, 0.15 * adapt.num_warmup))

"""
    current_parameters(adapt::PooledAdaptation, pstate::PooledState,
                       inverse_mass=pstate.mass)

The parameters the next block runs with: the current step size, the inverse mass (that of
`pstate`, or `inverse_mass` holding its values, such as a copy on the host) and, for
MAMS and MCLMC, the trajectory length.
"""
current_parameters(
    adapt::PooledAdaptation, pstate::PooledState, inverse_mass = pstate.mass
) = sampler_parameters(adapt, pstate, current_step_size(pstate), inverse_mass)

current_step_size(pstate::PooledState) =
    min(step_size(pstate.step_size), step_size_cap(pstate))

capped_step_size(pstate::PooledState) =
    min(adapted_step_size(pstate.step_size), step_size_cap(pstate))

"""
    sampler_parameters(adapt::PooledAdaptation, pstate::PooledState, h, inverse_mass)

The parameters of the sampler of `pstate` with step size `h`, inverse mass `inverse_mass` and,
for a sampler with a trajectory length, that of `pstate`: by default
[`KineticSamplers.kernel_params`](@ref)`(pstate.alg, h, inverse_mass)`.
"""
sampler_parameters(adapt, pstate::PooledState, h, inverse_mass) =
    kernel_params(pstate.alg, h, inverse_mass)
sampler_parameters(adapt, pstate::PooledState{<:MAMS}, h, inverse_mass) = IsokineticParams(
    h, pstate.tied ? adapt.trajectory_steps * h : pstate.trajectory_length, inverse_mass
)
sampler_parameters(adapt, pstate::PooledState{<:MCLMC}, h, inverse_mass) =
    IsokineticParams(h, pstate.trajectory_length, inverse_mass)

refit_steps(adapt::PooledAdaptation, i) = adapt.refits[i] * adapt.num_warmup

refit_due(pstate::PooledState, adapt::PooledAdaptation) =
    pstate.next_refit <= lastindex(adapt.refits) &&
    pstate.steps >= refit_steps(adapt, pstate.next_refit)

held_draws(store::PooledMassStore) = length(store.records) * store.chains

# Whether the store holds the draws a fit needs, for a rule that reads it.
enough_draws(pstate::PooledState, adapt::PooledAdaptation) =
    !fits_records(adapt) || held_draws(pstate.store) >= adapt.mass.min_draws

refit_spaced(pstate::PooledState, adapt::PooledAdaptation, alg) =
    isnothing(pstate.last_fit) ||
    pstate.steps - pstate.last_fit >= adapt.min_refit_blocks * block_length(adapt, alg)

# The steps per chain by which the burn-in ends: half way to the first refit, so the first
# fit, which uses the newer half of the records, has its records.
burn_in_limit(adapt::PooledAdaptation) =
    (isempty(adapt.refits) ? 0.05 : first(adapt.refits)) / 2 * adapt.num_warmup

const SETTLE_BLOCKS = 5

"""
    log_density_settled(means)

Whether the mean log densities `means` of consecutive blocks have stopped rising: the mean of
the last 5 is at most 2 standard errors above the mean of the 5 before.
"""
function log_density_settled(means)
    m = SETTLE_BLOCKS
    length(means) >= 2m || return false
    recent = means[(end - m + 1):end]
    previous = means[(end - 2m + 1):(end - m)]
    spread(x) = sum(abs2, x .- mean_of(x)) / (m - 1)
    return mean_of(recent) - mean_of(previous) <= 2 * sqrt((spread(recent) + spread(previous)) / m)
end

# The steps over which a chain's position stays the same before it counts as stuck.
const STUCK_STEPS = 10

"""
    unmoved_chains(from, Θ)

Whether each chain's position `Θ[:, k]` at the end of a block equals its position `from[:, k]`
at the start.
"""
function unmoved_chains(from, Θ)
    axes(from) == axes(Θ) || throw(
        DimensionMismatch(
            "the positions at the start and end of a block must match: " *
                "$(axes(from)) vs $(axes(Θ))"
        )
    )
    return dropdims(all(from .== Θ; dims = 1); dims = 1)
end

"""
    restart_sources(stuck)

The chain each chain restarts from: itself if it is not stuck, and for the stuck chains in
order the chains that are not stuck in turn; itself for every chain if all are stuck.
"""
function restart_sources(stuck)
    sources = collect(eachindex(stuck))
    moving = findall(!, stuck)
    isempty(moving) && return sources
    for (i, k) in enumerate(findall(stuck))
        sources[k] = moving[mod1(i, length(moving))]
    end
    return sources
end

# The fields of a block's `trace` besides the positions, of the chains `columns`, on the host.
trace_chains(trace, columns) = map(
    x -> selectdim(Array(x), ndims(x), columns),
    NamedTuple{filter(!=(:positions), keys(trace))}(trace)
)

"""
    observe_block!(pstate::PooledState, adapt::PooledAdaptation, unmoved, chains, trace;
                   target=nothing, mass_recorded=() -> (;))

Updates `pstate` with a block's `trace`, the `chains` it ended at and whether each of them is
`unmoved`, at the position it started the block from (see [`PooledAdaptation`](@ref)), refitting
by [`KineticSamplers.fit_inverse_mass!!`](@ref) with `target` and the results `mass_recorded()` of
the mass rule's recorders. Once the inverse mass is final, it computes the curvature cap for
the [`KineticSamplers.Target`](@ref) `target`, if given (see `cap_step_size!`). The chains'
positions and gradients are copied to the host only for a record. Returns, after a refit or when
a chain is stuck, the chain at whose position each chain must restart with a fresh velocity (see
`restart_sources`), and `nothing` otherwise.
"""
function observe_block!(
        pstate::PooledState, adapt::PooledAdaptation, unmoved, chains, trace;
        target = nothing, mass_recorded = () -> (;)
    )
    d, K = size(chains.θ)
    n = size(trace.logp, 1)
    pstate.unmoved = ifelse.(unmoved, pstate.unmoved .+ n, 0)
    stuck = pstate.unmoved .>= STUCK_STEPS
    moving = findall(!, stuck)
    restarting = any(stuck) && !isempty(moving)
    sources = restart_sources(stuck)
    alg = pstate.alg
    h = current_step_size(pstate)
    burn_in = pstate.burn_in
    goal = burn_in ? burn_in_target(adapt, alg) : adaptation_target(adapt, alg)
    step_trace = restarting ? trace_chains(trace, moving) : trace
    pstate.step_size, error = update_block(pstate.step_size, alg, step_trace, d, goal)
    pstate.step_size = capped_adapter(pstate.step_size, step_size_cap(pstate))
    energy = block_energy(alg, trace, d)
    logp = mean_of(Array(trace.logp))
    pstate.steps += n
    pstate.gradients += round(Int, sum(Array(trace.num_grads)) / K)
    pstate.since_record += block_time(adapt, alg, h, pstate.trajectory_length, n)
    pstate.steps_since_record += n
    spaced = pstate.since_record >= pstate.record_length || (
        isnothing(pstate.last_fit) && pstate.record_steps > 0 &&
            pstate.steps_since_record >= pstate.record_steps
    )
    record = !burn_in && !restarting && storing_records(pstate, adapt) && spaced
    refitting = refit_due(pstate, adapt) && refit_spaced(pstate, adapt, alg)
    if record
        copyto!(pstate.ends, chains.θ)
        grads = fits_records(adapt) ? copyto!(pstate.grads, chains.grad) : nothing
        observe!(pstate.store, record_settings(adapt.mass), pstate.ends, grads)
        pstate.since_record = zero(pstate.since_record)
        pstate.steps_since_record = 0
    end
    refit = refitting && enough_draws(pstate, adapt)
    last_refit = lastindex(adapt.refits)
    if refit
        pstate.fit = refit_mass(adapt.mass, target, pstate, mass_recorded)
        backend = isnothing(target) ? nothing : target.backend
        pstate.mass = to_backend(backend, fitted_mass(pstate.fit))
        pstate.step_size = block_adapter(step_size_rule(adapt, alg), step_size(pstate.step_size))
        pstate.last_fit = pstate.steps
        while refit_due(pstate, adapt)
            pstate.next_refit += 1
        end
    elseif refitting && pstate.steps >= refit_steps(adapt, last_refit)
        pstate.next_refit = last_refit + 1
        @warn "no refit of the inverse mass ran: when the last refit, at " *
            "$(adapt.refits[last_refit]) of the warmup, was due ($(pstate.steps) steps per " *
            "chain), the records held $(held_draws(pstate.store)) draws, fewer than " *
            "mass.min_draws = $(adapt.mass.min_draws), so the inverse mass is the initial one"
    end
    capping = !isnothing(target) && curvature_capped(adapt, alg)
    capping && refit && cap_step_size!(pstate, adapt, target)
    if burn_in && !all(stuck)
        push!(pstate.burn_in_logp, logp)
        if log_density_settled(pstate.burn_in_logp) || pstate.steps >= burn_in_limit(adapt)
            pstate.burn_in = false
            pstate.since_record = zero(pstate.since_record)
            pstate.steps_since_record = 0
            refit || (
                pstate.step_size = block_adapter(
                    step_size_rule(adapt, alg), step_size(pstate.step_size)
                )
            )
        end
    end
    push!(
        pstate.history, eltype(pstate.history)(
            h, error, energy.energy_var, energy.divergent, energy.halved,
            energy.mean_energy_error, logp, pstate.steps, pstate.gradients, burn_in, record,
            refit, restarting ? count(stuck) : 0
        )
    )
    restarting && (pstate.unmoved[stuck] .= 0)
    return refit || restarting ? sources : nothing
end

"""
    storing_records(pstate::PooledState, adapt::PooledAdaptation)

Whether the warmup reads records, for its fits or its curvature cap, and the steps per chain
are still within their span: up to the last refit, or without refits the whole adaptation.
"""
function storing_records(pstate::PooledState, adapt::PooledAdaptation)
    fits_records(adapt) || curvature_capped(adapt, pstate.alg) || return false
    isempty(adapt.refits) ||
        return pstate.steps <= refit_steps(adapt, lastindex(adapt.refits))
    return pstate.steps <= adapt.num_warmup
end

fits_records(adapt::PooledAdaptation) = !isempty(adapt.refits) && reads_records(adapt.mass)

"""
    curvature_capped(adapt::PooledAdaptation, alg)

Whether the warmup caps the step size by the curvature: `adapt.curvature_cap`, by default for
MCLMC only.
"""
curvature_capped(adapt::PooledAdaptation, alg) =
    something(adapt.curvature_cap, !metropolis_adjusted(alg))

step_size_cap(pstate::PooledState) =
    isempty(pstate.caps) ? oftype(pstate.record_length, Inf) : last(pstate.caps).step_size_cap

# The adapter with its current step size at most `cap`.
function capped_adapter(adapter::EnergyNewtonAdapter, cap)
    log_cap = log(cap)
    last(adapter.log_step_sizes) > log_cap || return adapter
    return EnergyNewtonAdapter(adapter.rule, [adapter.log_step_sizes[begin:(end - 1)]; log_cap])
end

function capped_adapter(adapter::StepSizeAdapter, cap)
    step_size(adapter) > cap || return adapter
    return StepSizeAdapter(
        fill!(similar(adapter.log_step_size), log(cap)), adapter.rule, adapter.state,
        adapter.target_accept
    )
end

"""
    record_positions(store::PooledMassStore, n)

At most `n` positions evenly spaced among the chains' positions of the records of `store`,
oldest first, as the columns of a matrix in the element type of the positions.
"""
function record_positions(store::PooledMassStore, n)
    columns = held_columns(store, eachindex(store.records))
    picked = columns[fit_selection(length(columns), min(n, length(columns)))]
    return position_eltype(store).(view(store.positions, :, picked))
end

"""
    cap_step_size!(pstate::PooledState, adapt::PooledAdaptation, target)

Computes the curvature cap of the step size, which replaces any cap before it, and caps the
step-size adapter of `pstate` by it. At `curvature_positions` positions of the records (see
`record_positions`) it finds
the largest eigenvalue `λ_max` of the Hessian of the negative log density of the
[`KineticSamplers.Target`](@ref) `target` in the coordinates whitened by the current inverse
mass, by `largest_curvatures` with `curvature_iterations` Lanczos steps on one position
per chain at a time. With `λ_q` the `curvature_quantile` quantile of `λ_max` and `x★` the
`max_mode_phase`, the cap is the step size `x★ √d / √λ_q` (see `mode_step_size`). The gradients
per chain it costs, with each Hessian-vector product counted as `HESSIAN_VECTOR_GRADIENTS`
gradients, add to the gradients of `pstate` and not to its steps.

Adds the cap to `pstate.caps` as a [`KineticSamplers.CurvatureCap`](@ref).
"""
function cap_step_size!(pstate::PooledState, adapt::PooledAdaptation, target)
    X = record_positions(pstate.store, adapt.curvature_positions)
    d = size(X, 1)
    K = length(pstate.unmoved)
    λ, products = largest_curvatures(
        target, pstate.mass, X; iterations = adapt.curvature_iterations, width = K
    )
    phase = mode_phase(adapt, pstate.alg)
    curvature = quantile_of(λ, adapt.curvature_quantile)
    gradients = cld(HESSIAN_VECTOR_GRADIENTS * products, K)
    pstate.gradients += gradients
    push!(
        pstate.caps, eltype(pstate.caps)(
            pstate.steps, adapted_step_size(pstate.step_size), mode_step_size(curvature, d, phase),
            curvature, quantile_of(λ, 0.5), quantile_of(λ, 0.9), quantile_of(λ, 0.99),
            maximum(λ), size(X, 2), gradients, λ
        )
    )
    pstate.step_size = capped_adapter(pstate.step_size, step_size_cap(pstate))
    return pstate
end

"""
    warn_restarts(history)

Warns if the `PooledState` `history` restarted a stuck chain after the burn-in.
"""
function warn_restarts(history)
    after = findall(record -> !record.burn_in && record.restarted > 0, history)
    isempty(after) && return nothing
    @warn "$(sum(record -> record.restarted, history[after])) restarts of stuck chains after the burn-in, in " *
        "blocks $after: a chain that stops moving inside the typical set points at a problem " *
        "with the target or the step size"
    return nothing
end

"""
    block_time(adapt::PooledAdaptation, alg, h, L, n)

The time the dynamics advance in `n` steps of `alg` at step size `h` and, for an algorithm with
one, trajectory length `L` when it is not tied to the step size, which spaces the records of
`adapt`; by default `Inf`, as for [`WALNUTS`](@ref), whose steps advance by varying times, so
that every block completes a record's spacing.
"""
block_time(adapt, ::MCLMC, h, L, n) = n * h
block_time(adapt, ::MAMS, h, L, n) =
    isnothing(adapt.trajectory_steps) ? n * L : n * adapt.trajectory_steps * h
block_time(adapt, alg, h, L, n) = oftype(h, Inf)

# The columns of the inverse mass whose eigenvalue is not 1, whose projections (see
# `window_projections`) the window keeps.
projected_columns(inverse_mass::LowRankInverseMass) = findall(!isone, Array(inverse_mass.vals))
projected_columns(inverse_mass::AbstractVector) = Int[]

"""
    multichain_times(x)

For each row of the `rows × n × K` array `x`, the integrated autocorrelation time of its `K`
chains together, by the multi-chain estimate of Stan (Vehtari et al. 2021, without rank
normalization or splitting), or `NaN` if the row does not vary. With `γ_t` the mean over chains
of the autocovariance at lag `t` of each chain about its own mean (divided by `n`), `W` the mean
of the chains' variances, `n γ_0 / (n - 1)`, and `B / n` the variance of the chain means, the
autocorrelation at lag `t ≥ 1` is `ρ_t = 1 - (W - γ_t) / var⁺` with
`var⁺ = (n - 1) W / n + B / n`, and `ρ_0 = 1`; the time follows by
`initial_monotone_time`. A component that changes little over the window differs
between the chains, so the between-chain variance keeps it in `var⁺` and in `ρ_t`, where
centering each chain on its own mean would remove it.
"""
function multichain_times(x)
    n, K = size(x, 2), size(x, 3)
    n >= 2 || throw(ArgumentError("the autocorrelation times need at least 2 steps, got $n"))
    return map(axes(x, 1)) do j
        chains = [view(x, j, :, k) for k in axes(x, 3)]
        means = map(mean_of, chains)
        centered = map((c, m) -> c .- m, chains, means)
        γ(t) = sum(c -> lagged_dot(c, t), centered) / (K * n)
        γ0 = γ(0)
        within = γ0 * n / (n - 1)
        between = K > 1 ? sum(abs2, means .- mean_of(means)) / (K - 1) : zero(γ0)
        var_plus = γ0 + between
        var_plus > 0 || return oftype(var_plus, NaN)
        ρ(t) = t == 0 ? one(var_plus) : 1 - (within - γ(t)) / var_plus
        initial_monotone_time(ρ, n)
    end
end

# The sum of the products of the vector `c` with itself shifted by `t`.
lagged_dot(c, t) =
    dot(view(c, firstindex(c):(lastindex(c) - t)), view(c, (firstindex(c) + t):lastindex(c)))

"""
    window_times(positions, projected, logp)

The integrated autocorrelation times over a window, of all chains together (see
`multichain_times`), of the recorded coordinates `positions` and projections
`projected` (rows × steps × chains), and of the log density `logp` (steps × chains), as
`(; coordinates, projections, logp)`.
"""
function window_times(positions, projected, logp)
    return (;
        coordinates = multichain_times(positions), projections = multichain_times(projected),
        logp = logp_time(logp),
    )
end

# The `multichain_times` of the log density `logp` (steps × chains).
logp_time(logp) = only(multichain_times(reshape(permutedims(logp), 1, size(logp, 1), size(logp, 2))))

# An autocorrelation time above this fraction of a window's steps per chain is not resolved.
const WINDOW_RESOLVED = 0.1
const WINDOW_LIMITED_SHARE = 0.5

"""
    warn_window_limited(rule, alg, times, steps)

For an [`AutocorrelationTrajectory`](@ref) `rule` and MCLMC, warns if the window of `steps` steps per chain is too short for the autocorrelation
times of the `window_times` `times` that set the trajectory length (see `trajectory_times`).
With a quantile (see `mclmc_quantile`), it warns if the time of the row that sets the
trajectory length (see `quantile_row`) exceeds `WINDOW_RESOLVED` times `steps` or is not resolved by
its batch means (see `batch_times`). With the mean, it warns if the times above
`WINDOW_RESOLVED` times `steps` make up more than `WINDOW_LIMITED_SHARE` of their sum. A window
that short underestimates those times, so the trajectory length they give is a lower bound
that grows with the window length.
"""
warn_window_limited(rule, alg, times, steps) = nothing
function warn_window_limited(rule::AutocorrelationTrajectory, ::MCLMC, times, steps)
    rows = trajectory_times(rule, times; warn = false)
    limit = WINDOW_RESOLVED * steps
    p = mclmc_quantile(rule)
    isnothing(p) || return warn_quantile_limited(rows, p, limit, steps)
    τ = rows.τ
    share = sum(t -> ifelse(t > limit, t, zero(t)), τ) / sum(τ)
    share > WINDOW_LIMITED_SHARE || return nothing
    @warn "the trajectory length depends on the window length: the $(count(>(limit), τ)) of " *
        "the $(length(τ)) autocorrelation times behind it that exceed $(round(Int, limit)) " *
        "of the window's $steps steps per chain make up $(round(Int, 100 * share))% of " *
        "their sum; a window this short underestimates them, so the trajectory length is a " *
        "lower bound and a longer window gives a longer one"
    return nothing
end

function warn_quantile_limited(rows, p, limit, steps)
    j = quantile_row(rows.τ, p)
    τ, resolved = rows.τ[j], rows.resolved[j]
    τ > limit || !resolved || return nothing
    reasons = filter(
        !isempty, [
            τ > limit ? "exceeds $(round(Int, limit)) of the window's $steps steps per chain" : "",
            resolved ? "" : "is not resolved by the batch means of the window's $steps steps per chain",
        ]
    )
    @warn "the trajectory length depends on the window length: the autocorrelation time that " *
        "sets the trajectory length, $(round(Int, τ)) steps, $(join(reasons, " and ")); a " *
        "window this short underestimates it, so the trajectory length is a lower bound and " *
        "a longer window gives a longer one"
    return nothing
end

"""
    window_parameters(alg, h, L, inverse_mass)

The parameters of the runs of a window: step size `h`, trajectory length `L` and inverse mass
`inverse_mass`.
"""
window_parameters(::AbstractIsokinetic, h, L, inverse_mass) = IsokineticParams(h, L, inverse_mass)

"""
    window_factor(rule::AutocorrelationTrajectory, alg)

The factor that [`window_trajectory_length`](@ref) applies to the autocorrelation times of a
window: `rule.factor`, or a default for `alg`: for MCLMC 1 with a quantile and 0.4 with the
mean, as in BlackJAX.
"""
window_factor(rule::AutocorrelationTrajectory, ::MCLMC) =
    something(rule.factor, isnothing(mclmc_quantile(rule)) ? 0.4 : 1.0)
window_factor(rule::AutocorrelationTrajectory, alg::MAMS) =
    something(rule.factor, mams_trajectory_factor(alg))

"""
    window_coordinates(rule::AutocorrelationTrajectory, alg)

The coordinates a window of `alg` records: `rule.coordinates`, or by default `:all` for MCLMC,
whose trajectory length follows the slowest row, and 1000 for MAMS, whose harmonic mean the
fast rows dominate.
"""
window_coordinates(rule::AutocorrelationTrajectory, alg) =
    something(rule.coordinates, alg isa MCLMC ? :all : 1000)

# The quantile of the times that sets the MCLMC trajectory length, or `nothing` for their mean:
# `rule.quantile`, by default 1, the slowest row.
function mclmc_quantile(rule::AutocorrelationTrajectory)
    p = something(rule.quantile, 1)
    return p === :mean ? nothing : p
end

"""
    window_trajectory_length(rule::AutocorrelationTrajectory, alg, times, h, L)

The trajectory length from the `window_times` `times` of a window at step size `h` and
trajectory length `L`, from the times `τ` of the rows `trajectory_times` selects: for MCLMC,
`factor h` times their arithmetic mean in steps (as in BlackJAX), or their `rule.quantile`
quantile if it is set; for MAMS, `factor L` times their harmonic mean in transitions (as in
Robnik, Cohn-Gordon and Seljak 2025), with the factor of [`window_factor`](@ref).
"""
function window_trajectory_length(rule::AutocorrelationTrajectory, alg, times, h, L)
    return window_trajectory_length(
        rule, alg, trajectory_times(rule, times), h, L, window_factor(rule, alg)
    )
end

"""
    trajectory_times(rule::AutocorrelationTrajectory, times; warn = true)

The rows of the `window_times` `times` with finite autocorrelation times that set the
trajectory length, as `(; τ, resolved)`: their times and whether they are resolved, from
`times.resolved` if `times` has it (see `streamed_window_times`), and otherwise all resolved.
The rows are the recorded coordinates and projections together, or with
`rule.rows = :projections` the projections alone (the directions of the inverse
mass whose eigenvalue is not 1, among which are the slowest directions the fits found). If no
projection has a finite time, as when the fits kept no direction, the recorded coordinates and
projections together are used instead, with a warning if `warn`.
"""
function trajectory_times(rule::AutocorrelationTrajectory, times; warn = true)
    if rule.rows === :projections
        rows = finite_rows(times, (:projections,))
        isempty(rows.τ) || return rows
        warn && @warn "no projection varies over the window (the inverse mass has no direction " *
            "whose eigenvalue is not 1); the trajectory length follows the recorded coordinates " *
            "and projections together"
    end
    rows = finite_rows(times, (:coordinates, :projections))
    isempty(rows.τ) && throw(ArgumentError("no recorded coordinate varies over the window"))
    return rows
end

function finite_rows(times, names)
    τ = reduce(vcat, (vec(getfield(times, k)) for k in names))
    resolved = haskey(times, :resolved) ?
        reduce(vcat, (vec(getfield(times.resolved, k)) for k in names)) : trues(length(τ))
    keep = isfinite.(τ)
    return (; τ = τ[keep], resolved = resolved[keep])
end

# The row at the `p` quantile of the times `τ` (see `quantile_of`), the nearest above it
# where the quantile falls between two rows.
quantile_row(τ, p) = sortperm(τ)[ceil(Int, (length(τ) - 1) * p + 1)]

"""
    window_trajectory_length(rule::AutocorrelationTrajectory, alg, rows, h, L, factor)

The trajectory length from the `trajectory_times` `rows` of a window at step size `h` and
trajectory length `L`, scaled by `factor` (see [`window_factor`](@ref)).
"""
window_trajectory_length(rule, ::MCLMC, rows::NamedTuple, h, L, factor) = factor * h * (
    isnothing(mclmc_quantile(rule)) ? mean_of(rows.τ) : quantile_of(rows.τ, mclmc_quantile(rule))
)
window_trajectory_length(rule, ::MAMS, rows::NamedTuple, h, L, factor) =
    factor * L * length(rows.τ) / sum(inv, rows.τ)

"""
    final_length(adapt::PooledAdaptation, alg)

The steps per chain of the final phase: `adapt.final`, or by default 10% of `num_warmup`
for MAMS, whose acceptance depends on the trajectory length, and none for MCLMC.
"""
final_length(adapt::PooledAdaptation, alg) =
    something(adapt.final, default_final_length(adapt, alg))
"""
    default_final_length(adapt::PooledAdaptation, alg)

The steps per chain of the final phase when `adapt.final` is not given: 0 by default.
"""
default_final_length(adapt, ::MAMS) = round(Int, 0.1 * adapt.num_warmup)
default_final_length(adapt, alg) = 0

"""
    has_window(adapt::PooledAdaptation, alg)

Whether the warmup of `alg` runs windows that set the trajectory length: by default not, and for
MAMS and MCLMC when the trajectory rule is not [`FixedTrajectory`](@ref) and `window` is not 0.
"""
has_window(adapt::PooledAdaptation, alg) = false
has_window(adapt::PooledAdaptation, alg::AbstractIsokinetic) =
    !(trajectory_rule(adapt, alg) isa FixedTrajectory) && window_length(adapt) > 0

# A host matrix of the size and element type of the device or host matrix `x`.
host_matrix(x) = Array{eltype(x)}(undef, size(x))

"""
    KineticSamplers.saved_generator(rng)

A host copy of `rng` that serializes, `copy(rng)` by default and a [`SavedDeviceRNG`](@ref)
for a `Reactant.ReactantRNG`. See [`KineticSamplers.restore_generator!`](@ref) and
[`KineticSamplers.restored_generator`](@ref).
"""
saved_generator(rng) = copy(rng)

"""
    KineticSamplers.restore_generator!(rng, saved)

Sets `rng` to the generator `saved` from [`KineticSamplers.saved_generator`](@ref) and returns it.
"""
restore_generator!(rng, saved) = copy!(rng, saved)

"""
    KineticSamplers.restored_generator(saved)

A new generator from `saved` (see [`KineticSamplers.saved_generator`](@ref)).
"""
restored_generator(saved) = copy(saved)

"""
    SavedDeviceRNG(seed, algorithm)

The state of a generator on a device, held on the host: its seed and the name of its
algorithm. The Reactant extension saves a `Reactant.ReactantRNG` as one.
"""
struct SavedDeviceRNG
    seed::Vector{UInt64}
    algorithm::String
end

"""
    KineticSamplers.fit_trajectory_length(rule, alg, recorded, params)

The trajectory length the trajectory rule `rule` of a [`PooledAdaptation`](@ref) fits from a
window of `alg` run with the parameters `params` (on the host; `params.step_size`,
`params.trajectory_length` and `params.inverse_mass`), as a named tuple with the field
`trajectory_length`, a finite positive number, and any others the rule reports, which
[`KineticSamplers.warmup_history`](@ref) keeps with the window as `reported`. `recorded` holds the
results of the rule's own recorders (see [`KineticSamplers.recorders`](@ref)) under their names, as
[`KineticSamplers.run!`](@ref) returns them, and may hold others; in the warmup they are made when
the window started and record its blocks (and in the window stage, those of the windows before it).

A rule defines this method.
"""
function fit_trajectory_length end

# The rows of `AutocorrelationTrajectory`'s windows (see `WindowCoordinates`, `MonitoredMoments`).
function recorders(rule::AutocorrelationTrajectory, alg, params, Θ)
    inverse_mass = params.inverse_mass
    stats = RecordStats(; storage = Host())
    m = window_coordinates(rule, alg)
    if m === :all
        Y = monitored_coordinates(inverse_mass, Θ)
        center = convert(Vector{eltype(Θ)}, vec(sum(Y; dims = 2)) ./ size(Y, 2))
        return (; rows = MonitoredMoments(center, inverse_mass, Batched()), stats)
    end
    d = size(Θ, 1)
    coordinates = unique(round.(Int, range(1, d; length = min(m, d))))
    return (; rows = WindowCoordinates(coordinates, inverse_mass, Host()), stats)
end

function fit_trajectory_length(rule::AutocorrelationTrajectory, alg, recorded, params)
    (; rows, stats) = recorded
    times = recorded_window_times(rows, stats.logp, params.inverse_mass)
    L = window_trajectory_length(rule, alg, times, params.step_size, params.trajectory_length)
    return (; times..., trajectory_length = L)
end

recorded_window_times(rows::NamedTuple, logp, inverse_mass) = window_times(
    rows.coordinates, rows.projections[projected_columns(inverse_mass), :, :], logp
)
recorded_window_times(rows::BatchMeans, logp, inverse_mass) = streamed_window_times(
    rows, length(only(mass_axes(inverse_mass))), projected_columns(inverse_mass), logp
)

# The fit of `rule` from a window, checked.
function window_fit(rule, alg, recorded, params)
    fit = fit_trajectory_length(rule, alg, recorded, params)
    fit isa NamedTuple && haskey(fit, :trajectory_length) || throw(
        ArgumentError(
            "fit_trajectory_length of $rule must return a named tuple with a field " *
                "trajectory_length, got $fit"
        )
    )
    L = fit.trajectory_length
    L isa Real && isfinite(L) && L > 0 || throw(
        ArgumentError("fit_trajectory_length of $rule returned the trajectory length $L")
    )
    return fit
end

"""
    KineticSamplers.TrajectoryTuner(rule, kernel::KineticKernel, state)

Fits the trajectory length of `kernel` by the trajectory rule `rule` in a warmup written as a loop.
Its `recording`, a [`KineticSamplers.Recording`](@ref) of the rule's recorders (see
[`KineticSamplers.recorders`](@ref)) made for the parameters of `kernel` and the chains of `state`
at their current positions, is passed to [`KineticSamplers.run!`](@ref) for blocks run with
`kernel`; [`KineticSamplers.fit_trajectory_length!!`](@ref) fits what it holds. The recording grows
from fit to fit; to start it afresh, as after a change of the inverse mass, build a new tuner.
`reported` holds, for each fit, the fields the rule reported besides the trajectory length.
"""
struct TrajectoryTuner{R}
    rule::R
    recording::Recording
    reported::Vector{NamedTuple}
end

function TrajectoryTuner(rule, kernel::KineticKernel, state)
    hasproperty(kernel.params, :trajectory_length) || throw(
        ArgumentError("the parameters of $(nameof(typeof(kernel.alg))) have no trajectory length")
    )
    made = recorders(rule, kernel.alg, to_host(kernel.params), Array(getparams(state)))
    return TrajectoryTuner(rule, Recording(made), NamedTuple[])
end

"""
    KineticSamplers.fit_trajectory_length!!(kernel::KineticKernel, tuner::TrajectoryTuner)

`kernel` with the trajectory length that the rule of `tuner` fits (see
[`KineticSamplers.fit_trajectory_length`](@ref)) from what `tuner.recording` holds, with the
parameters of `kernel`, which must be those the recorded blocks ran with. Appends the fields the
rule reported besides the trajectory length to `tuner.reported`.
"""
function fit_trajectory_length!!(kernel::KineticKernel, tuner::TrajectoryTuner)
    (; rule, recording) = tuner
    fit = window_fit(rule, kernel.alg, recorded(recording), to_host(kernel.params))
    push!(tuner.reported, Base.structdiff(fit, NamedTuple{(:trajectory_length,)}))
    return with_params(kernel, (; fit.trajectory_length))
end
