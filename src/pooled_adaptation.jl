const DEFAULT_REFITS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

"""
    PooledAdaptation(num_warmup; block=nothing, refits=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                     0.6, 0.7), mass=nothing, step_size_rule=nothing, target_accept=nothing,
                     desired_energy_var=nothing, burn_in_factor=1, burn_in_accept=nothing, trajectory_steps=10,
                     record_length=nothing, record_steps=nothing, min_refit_blocks=10,
                     window=nothing, window_coordinates=nothing, window_iterations=1,
                     refit_window=nothing, trajectory_factor=nothing,
                     trajectory_rows=:all, trajectory_quantile=nothing,
                     refit_trajectory_step=1, final=nothing,
                     curvature_cap=nothing, curvature_positions=200, curvature_iterations=12,
                     curvature_quantile=0.99, max_mode_phase=nothing, max_mode_bias=nothing)

Adaptation of one set of parameters shared by `K` [`Chains`](@ref) over `num_warmup` steps
per chain, run by [`KineticSamplers.warmup`](@ref) on the host between compiled runs of `block`
steps of all chains. Every length and fraction of the schedule (`num_warmup`, `refits`,
`window`, `final`, `mass.num_warmup` and so `mass.stiff.from`) counts steps, calls of
[`KineticSamplers.kernel_step`](@ref) (for MAMS, transitions of `trajectory_steps` integrator steps),
whatever the number of gradients each one takes. By default `block` gives about 300 blocks per
warmup, and consecutive refits must be at least `min_refit_blocks` blocks apart. After each
block, the adaptation:

- finds the stuck chains: a chain is stuck once its position, compared at the start and end
  of each block, has stayed the same over consecutive blocks of at least 10 steps in all, one
  block for MCLMC by default. Every MCLMC step of a stuck chain diverged, every MAMS transition
  was rejected, or every WALNUTS draw returned its start;
- updates the step size from the block's steps of the chains that are not stuck (of all
  chains if every chain is stuck) by `step_size_rule`: by default
  [`EnergyNewton`](@ref) for MCLMC, aiming at an energy error variance per dimension of
  `desired_energy_var` (`2.6e-4` by default), and for MAMS and WALNUTS
  [`DualAveraging`](@ref) with `gamma = 0.5`, starting at the current step size, with gradient
  `target_accept - mean(α)` (the acceptance probability with `target_accept = 0.9` for MAMS,
  the acceptance statistic with `target_accept = 0.8` for WALNUTS, 0 for a draw whose orbit
  ended at a failed macro step). An Optimisers.jl rule for
  MCLMC takes the gradient `clamp(log(mean(ΔE²) / (d desired_energy_var)), -5, 5) / 6`, plus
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
  `⌈record_length / (trajectory_steps h)⌉` transitions for MAMS, and every draw for WALNUTS.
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
`burn_in_factor` times `desired_energy_var` for MCLMC, and at `burn_in_accept` (if given and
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

The records are kept as [`HistoryMassAdaptation`](@ref) `mass` (by default with
`max_rank = 100` and `max_wide = 80`) keeps its draws, with each record counted as one draw
for the window and the stride and as `K` draws for `min_draws`, `max_fit_draws` and `capacity`,
so a record's draws are kept or dropped together. A fit uses evenly spaced records, at most
`max_fit_draws ÷ K`, by the estimate of `mass` (its `stiff` directions included, which
without `hvp` take the Hessian-vector product of the target; see
[`KineticSamplers.warmup`](@ref)), and its inverse mass has the same number of columns at every
fit. The schedule settings of `mass` are not used; its schedule is set for `num_warmup`, which
`mass.stiff.from` refers to. The Hessian-vector products of the stiff directions do not count
toward `num_warmup`.

The trajectory length is `trajectory_steps` times the step size for MAMS during adaptation. For
MCLMC it starts at `√d`. With `refit_window` positive (by default 0, no refit windows), after
each refit a refit window of `refit_window` steps per chain runs at the current step size and
trajectory length, and the adaptation continues at the trajectory
length the window gives, so that it explores at a trajectory length near the one it samples
with: with `refit_trajectory_step = s` the trajectory length moves a fraction `s` of the way to
the window's, on a log scale (`L^(1 - s) L_window^s`), which damps the scatter of windows
shorter than the slowest autocorrelation times. The refit windows do not count toward
`num_warmup`. For MAMS and MCLMC, `window_iterations` windows of `window` steps per chain each
(by default 15% of `num_warmup`) then run at the adapted step size `h`, the first at the
trajectory length the adaptation ended with and each later one at the trajectory length the one
before gave. After the first, each window's autocorrelation times come from the rows recorded
over it and all the windows before it. Every window, refit windows included, is a phase
`:window` for `between_blocks` (see [`KineticSamplers.warmup`](@ref)). A window records at every
step the log density and, with `window_coordinates = m`, `m` evenly spaced coordinates and the
coordinates of the scaled position along the directions of the inverse mass whose eigenvalue is
not 1, which evenly spaced coordinates can miss when they are few among many. With
`window_coordinates = :all`, a window instead keeps the batch means of every scaled coordinate
and projection over blocks (see `batch_times`). By default `window_coordinates` is `:all` for
MCLMC and 1000 for MAMS. From the integrated autocorrelation times `τ` of the coordinates and
projections together (of the projections alone with `trajectory_rows = :projections`, or with a
warning both if no projection varies), each estimated from all chains together, the MCLMC
trajectory length is `trajectory_factor h` times the `trajectory_quantile` quantile of `τ` in
steps, by default 1 and 1: the time of the slowest row, however few the slow rows are. With
`trajectory_quantile = :mean` it is `trajectory_factor h` times their arithmetic mean, with
factor 0.4 by default, as in BlackJAX. For MAMS it is `trajectory_factor` times the window's
trajectory length times the harmonic mean of `τ` in transitions (factor 0.3, and 0.23 with
[`LangevinRefresh`](@ref), as in Robnik, Cohn-Gordon and Seljak 2025). For MCLMC the warmup
warns when the time of the row that sets the trajectory length is above a tenth of the window's
steps or not resolved, or with the mean when the times above a tenth of the window's steps make
up more than half of the summed times, since the window length then sets the trajectory length
(see `warn_window_limited`); the
times of such a window are then lower bounds, and so is the trajectory length. A final phase of
`final` steps per chain (by default 10% of `num_warmup` for MAMS and none for MCLMC) then adapts
the step size again at that trajectory length. The windows and the final phase come after the
`num_warmup` steps.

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
struct PooledAdaptation{T, H, R}
    num_warmup::Int
    block::Union{Int, Nothing}
    refits::Vector{T}
    mass::H
    step_size_rule::R
    target_accept::Union{T, Nothing}
    desired_energy_var::Union{T, Nothing}
    burn_in_factor::T
    burn_in_accept::Union{T, Nothing}
    trajectory_steps::T
    record_length::Union{T, Nothing}
    record_steps::Union{Int, Nothing}
    min_refit_blocks::Int
    window::Int
    window_coordinates::Union{Int, Symbol, Nothing}
    window_iterations::Int
    refit_window::Union{Int, Nothing}
    trajectory_factor::Union{T, Nothing}
    trajectory_rows::Symbol
    trajectory_quantile::Union{T, Symbol, Nothing}
    refit_trajectory_step::T
    final::Union{Int, Nothing}
    curvature_cap::Union{Bool, Nothing}
    curvature_positions::Int
    curvature_iterations::Int
    curvature_quantile::T
    max_mode_phase::Union{T, Nothing}
    max_mode_bias::Union{T, Nothing}
end

function PooledAdaptation(
        num_warmup::Integer; block = nothing, refits = DEFAULT_REFITS, mass = nothing,
        step_size_rule = nothing, target_accept = nothing, desired_energy_var = nothing,
        burn_in_factor = 1, burn_in_accept = nothing, trajectory_steps = 10, record_length = nothing,
        record_steps = nothing, min_refit_blocks = 10, window = nothing, window_coordinates = nothing,
        window_iterations = 1, refit_window = nothing, trajectory_factor = nothing,
        trajectory_rows = :all, trajectory_quantile = nothing, refit_trajectory_step = 1,
        final = nothing,
        curvature_cap = nothing, curvature_positions = 200, curvature_iterations = 12,
        curvature_quantile = 0.99, max_mode_phase = nothing, max_mode_bias = nothing
    )
    num_warmup >= 1 || throw(ArgumentError("num_warmup must be at least 1, got $num_warmup"))
    isnothing(block) || block >= 1 ||
        throw(ArgumentError("block must be at least 1 or nothing, got $block"))
    all(f -> 0 < f < 1, refits) && issorted(refits) ||
        throw(ArgumentError("refits must be increasing fractions in (0, 1), got $refits"))
    mass = something(mass, HistoryMassAdaptation(; max_rank = 100, max_wide = 80))
    mass isa HistoryMassAdaptation ||
        throw(ArgumentError("mass must be a HistoryMassAdaptation, got $mass"))
    mass = scheduled_mass(mass, num_warmup)
    isnothing(step_size_rule) || step_size_rule isa EnergyNewton || check_step_size_rule(step_size_rule)
    isnothing(target_accept) || 0 < target_accept < 1 || throw(
        ArgumentError("target_accept must be in (0, 1) or nothing, got $target_accept")
    )
    isnothing(desired_energy_var) || desired_energy_var > 0 || throw(
        ArgumentError("desired_energy_var must be positive or nothing, got $desired_energy_var")
    )
    trajectory_steps > 0 ||
        throw(ArgumentError("trajectory_steps must be positive, got $trajectory_steps"))
    isnothing(record_length) || record_length > 0 ||
        throw(ArgumentError("record_length must be positive or nothing, got $record_length"))
    isnothing(record_steps) || record_steps >= 0 ||
        throw(ArgumentError("record_steps must be nonnegative or nothing, got $record_steps"))
    isnothing(refit_window) || refit_window >= 0 ||
        throw(ArgumentError("refit_window must be nonnegative or nothing, got $refit_window"))
    min_refit_blocks isa Integer && min_refit_blocks >= 0 || throw(
        ArgumentError("min_refit_blocks must be a nonnegative integer, got $min_refit_blocks")
    )
    window = something(window, round(Int, 0.15 * num_warmup))
    window >= 0 || throw(ArgumentError("window must be nonnegative, got $window"))
    isnothing(window_coordinates) || window_coordinates === :all ||
        window_coordinates isa Integer && window_coordinates >= 1 || throw(
        ArgumentError(
            "window_coordinates must be a positive integer, :all or nothing, got " *
                repr(window_coordinates)
        )
    )
    trajectory_rows in (:all, :projections) || throw(
        ArgumentError("trajectory_rows must be :all or :projections, got $(repr(trajectory_rows))")
    )
    isnothing(trajectory_quantile) || trajectory_quantile === :mean ||
        trajectory_quantile isa Real && 0 <= trajectory_quantile <= 1 || throw(
        ArgumentError(
            "trajectory_quantile must be in [0, 1], :mean or nothing, got $(repr(trajectory_quantile))"
        )
    )
    0 < refit_trajectory_step <= 1 || throw(
        ArgumentError("refit_trajectory_step must be in (0, 1], got $refit_trajectory_step")
    )
    isnothing(trajectory_factor) || trajectory_factor > 0 || throw(
        ArgumentError("trajectory_factor must be positive or nothing, got $trajectory_factor")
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
            eltype(refits), typeof(trajectory_steps), typeof(burn_in_factor),
            typeof(refit_trajectory_step)
        )
    )
    return PooledAdaptation{T, typeof(mass), typeof(step_size_rule)}(
        num_warmup, block, collect(T, refits), mass, step_size_rule, target_accept,
        desired_energy_var, burn_in_factor,
        burn_in_accept, trajectory_steps, record_length, record_steps, min_refit_blocks, window,
        window_coordinates, window_iterations, refit_window, trajectory_factor, trajectory_rows,
        trajectory_quantile isa Real ? T(trajectory_quantile) : trajectory_quantile,
        refit_trajectory_step, final, curvature_cap,
        curvature_positions, curvature_iterations, curvature_quantile, max_mode_phase,
        max_mode_bias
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

function check_refit_spacing(adapt::PooledAdaptation, alg)
    isempty(adapt.refits) && return nothing
    blocks = adapt.num_warmup * minimum(diff([0; adapt.refits])) / block_length(adapt, alg)
    minimum_blocks = adapt.min_refit_blocks
    blocks >= minimum_blocks || blocks ≈ minimum_blocks || throw(
        ArgumentError(
            "the closest refits are about $(round(blocks; digits = 1)) blocks of " *
                "$(block_length(adapt, alg)) apart, fewer than min_refit_blocks = " *
                "$minimum_blocks, so the step " *
                "size cannot settle between them; use a shorter block or refits further apart"
        )
    )
    return nothing
end

"""
    block_target(adapt::PooledAdaptation, alg)

The target of the step-size rule of `adapt` for `alg`: an acceptance rate for an adjusted
sampler (see [`metropolis_adjusted`](@ref)), the variance of the energy error per dimension for
an unadjusted one.
"""
block_target(adapt::PooledAdaptation, ::MCLMC) = something(adapt.desired_energy_var, 2.6e-4)
block_target(adapt::PooledAdaptation, ::MAMS) = something(adapt.target_accept, 0.9)
block_target(adapt::PooledAdaptation, ::WALNUTS) = something(adapt.target_accept, 0.8)

# The window and the curvature cap start partway through the warmup, so check their methods
# up front.
function check_sampler_methods(adapt::PooledAdaptation, alg)
    A, S = typeof(adapt), typeof(alg)
    if has_window(adapt, alg)
        require_method("the window", alg, window_parameters, S, Any, Any, Any)
        require_method("the window", alg, window_factor, A, S)
        require_method("the window", alg, window_trajectory_length, A, S, Any, Any, Any, Any)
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
                "$(nameof(typeof(alg))) aims at desired_energy_var"
        )
    )
    !metropolis_adjusted(alg) && !isnothing(adapt.burn_in_accept) && throw(
        ArgumentError(
            "burn_in_accept sets the burn-in acceptance target of MAMS and WALNUTS; " *
                "$(nameof(typeof(alg))) uses burn_in_factor"
        )
    )
    metropolis_adjusted(alg) && !isnothing(adapt.desired_energy_var) && throw(
        ArgumentError(
            "desired_energy_var sets the energy error target of MCLMC; $(nameof(typeof(alg))) " *
                "aims at target_accept"
        )
    )
    return nothing
end

# The target of the step-size rule during the burn-in: looser than `block_target`.
burn_in_target(adapt::PooledAdaptation, alg) = burn_in_target(adapt, alg, adjustment(alg))
burn_in_target(adapt::PooledAdaptation, alg, ::Unadjusted) =
    adapt.burn_in_factor * block_target(adapt, alg)
burn_in_target(adapt::PooledAdaptation, alg, ::Adjusted) =
    min(something(adapt.burn_in_accept, block_target(adapt, alg)), block_target(adapt, alg))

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
    update_block(adapter, adapt::PooledAdaptation, alg, trace, d,
                 target=block_target(adapt, alg))

The step-size adapter after a block's `trace` of the chains on `d` coordinates at `target`, and
the block's statistic for the history: the gradient of the log step size for an Optimisers.jl
rule, and `log(ξ / target)` for [`EnergyNewton`](@ref).
"""
function update_block(
        adapter::StepSizeAdapter, adapt::PooledAdaptation, alg, trace, d,
        target = block_target(adapt, alg)
    )
    error = block_error(adapt, alg, trace, d, target)
    return descend(adapter, error), error
end

function update_block(
        adapter::EnergyNewtonAdapter, adapt::PooledAdaptation, alg, trace, d,
        target = block_target(adapt, alg)
    )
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
    block_error(adapt::PooledAdaptation, alg, trace, d, target=block_target(adapt, alg))

The gradient of the log step size from a block's `trace` of the chains on `d` coordinates at
`target` (see [`PooledAdaptation`](@ref)): positive when the step size should shrink.
"""
block_error(adapt::PooledAdaptation, alg, trace, d, target = block_target(adapt, alg)) =
    block_error(adjustment(alg), trace, d, target)

function block_error(::Unadjusted, trace, d, target)
    errors = filter(isfinite, Array(trace.energy_error))
    ξ = isempty(errors) ? Inf : sum(abs2, errors) / (length(errors) * d)
    penalty = any(Array(trace.diverged)) ? 0.5 : 0.0
    return clamp(log(ξ / target), -5, 5) / 6 + penalty
end

block_error(::Adjusted, trace, d, target) = target - mean_of(Array(trace.accept_prob))

function block_error(
        adapt::PooledAdaptation, alg::WALNUTS, trace, d, target = block_target(adapt, alg)
    )
    α = Array(trace.accept_stat)
    return target - mean_of(ifelse.(Array(trace.leaf_failed), zero(α), α))
end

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
    check_energy(trace, d; desired_energy_var=2.6e-4, factor=4, max_divergent=0.01,
                 max_halved=0.01)

The [`energy_statistics`](@ref) of `trace` (or a vector of traces), after checking them:
throws if more than a fraction `max_divergent` of the steps diverged, if more than a fraction
`max_halved` were halved, or if the energy error variance per dimension exceeds `factor` times
`desired_energy_var`. Between blocks of sampling, it stops a run whose step size has become too
large for where the chains are, instead of letting it continue with biased draws;
[`KineticSamplers.warmup`](@ref) applies it at the end of an MCLMC warmup.

Where the variance follows `h⁶`, `factor = 4` is a step size about 26% above the one that
reaches the target, beyond the scatter of a block of a few hundred steps. A diverged step keeps
its position, so at `max_divergent = 0.01` the chains stall at one step in a hundred. A halved
step had an energy error above `max_error √d` at the full step size, far above the target, so
halving that is more than occasional says the step size is too large.
"""
function check_energy(
        trace, d; desired_energy_var = 2.6e-4, factor = 4, max_divergent = 0.01,
        max_halved = 0.01
    )
    statistics = energy_statistics(trace, d)
    (; energy_var, divergent, halved) = statistics
    divergent <= max_divergent || error(
        "a fraction $divergent of the steps diverged, above max_divergent = $max_divergent"
    )
    halved <= max_halved || error(
        "a fraction $halved of the steps were halved, above max_halved = $max_halved: the " *
            "step size is too large where the chains are"
    )
    energy_var <= factor * desired_energy_var || error(
        "the energy error variance per dimension is $energy_var, above factor × " *
            "desired_energy_var = $(factor * desired_energy_var): the step size is too large " *
            "where the chains are"
    )
    return statistics
end

block_energy(alg, trace, d) = haskey(trace, :energy_error) ? energy_statistics(trace, d) :
    (; energy_var = NaN, divergent = NaN, halved = NaN, mean_energy_error = NaN)

mean_of(x) = sum(x) / length(x)

function median_of(x)
    isempty(x) && throw(ArgumentError("the median of no values is undefined"))
    s = sort(vec(x))
    n = length(s)
    return isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

"""
    PooledMassStore{T, M}

The records of a [`PooledAdaptation`](@ref) on the host: the chains' positions and gradients
of each stored record in `K` columns of the matrices `positions` and `grads`, the slot of
each stored record (its columns are `record_columns(slot, K)`), and its number, oldest first,
the number of records so far, the stride (see [`HistoryMassAdaptation`](@ref)) and `K`. The
matrices hold the records in the element type of the store (see `store_eltype`) and are
allocated, with one slot per record the store can hold, when the first record is stored.
`T` is the element type of the positions, in which the records are read back, and `M` the
type of the matrices. The columns of the slots that hold no record are zero.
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
    reduce(vcat, (record_columns(store.slots[i], store.chains) for i in held); init = Int[])

"""
    held_positions(store::PooledMassStore, i)
    held_grads(store::PooledMassStore, i)

Views of the positions and gradients (`d × K`) of the `i`-th stored record of `store`.
"""
held_positions(store::PooledMassStore, i) = view(store.positions, :, held_columns(store, (i,)))
held_grads(store::PooledMassStore, i) = view(store.grads, :, held_columns(store, (i,)))

"""
    observe!(store::PooledMassStore, ha::HistoryMassAdaptation, Θ, G)

Counts the chains' positions `Θ` and gradients `G` as one record of `store`, stored if the
stride selects it, after dropping the records a fit can no longer use and, if the store is
full, every other one (see [`HistoryMassAdaptation`](@ref)). A stored record is copied into
a free slot of the store.
"""
function observe!(store::PooledMassStore, ha::HistoryMassAdaptation, Θ, G)
    K = size(Θ, 2)
    K == store.chains || throw(
        DimensionMismatch("a record of $K chains for a store of $(store.chains)")
    )
    store.nrecords += 1
    storing = rem(store.nrecords, store.stride) == 0
    held = length(store.records)
    before_window = count(<(window_start(ha, store.nrecords)), store.records)
    drop = max(min(before_window, held + storing - cld(ha.min_draws, K)), 0)
    keep = (1:held) .> drop
    if count(keep) + storing > store_capacity(ha, K)
        kept = findall(keep)
        newer = length(kept) .- (1:length(kept)) .+ storing
        keep[kept[isodd.(newer)]] .= false
        store.stride *= 2
    end
    for slot in store.slots[.!keep]
        columns = record_columns(slot, K)
        store.positions[:, columns] .= 0
        store.grads[:, columns] .= 0
    end
    store.slots = store.slots[keep]
    store.records = store.records[keep]
    if storing
        slots = store_capacity(ha, K)
        if size(store.positions, 2) == 0
            # Zeroed, as are the slots of dropped records: the fits select columns by
            # products with 0/1 weights (see `stiff_draws`), so every slot must hold finite
            # values.
            store.positions = fill!(similar(store.positions, (size(Θ, 1), slots * K)), 0)
            store.grads = fill!(similar(store.grads, (size(Θ, 1), slots * K)), 0)
        end
        slot = findfirst(∉(store.slots), 1:slots)
        isnothing(slot) && error("the store of $slots records has no free slot")
        columns = record_columns(slot, K)
        store.positions[:, columns] .= Θ
        store.grads[:, columns] .= G
        push!(store.slots, slot)
        push!(store.records, store.nrecords)
    end
    return store
end

"""
    fit_selection(n, m)

`m` evenly spaced positions in `1:n`, rounded half to even, as Comrade's `FisherLowRank` thins
its draws.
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
    fit_pooled(store::PooledMassStore, ha::HistoryMassAdaptation, previous, steps,
               previous_stiff; stiff=ha.stiff)

The [`LowRankInverseMass`](@ref) and summary of the `stiff` directions fit from the evenly
spaced records of `store` (see [`PooledAdaptation`](@ref)) at `steps` steps per
chain, or `nothing` while it holds fewer than `ha.min_draws` draws.
"""
function fit_pooled(
        store::PooledMassStore, ha::HistoryMassAdaptation, previous, steps,
        previous_stiff; stiff = ha.stiff
    )
    held = length(store.records)
    held == 0 && return nothing
    held * store.chains >= ha.min_draws || return nothing
    columns, n = fit_columns(store, ha)
    return fit_low_rank(
        ha, store.positions, store.grads, columns, n, previous, steps, previous_stiff; stiff,
        value_type = position_eltype(store)
    )
end

position_eltype(::PooledMassStore{T}) where {T} = T

# The columns of `store` a fit uses, `estimate_columns(ha)` of them, and the number `n` of
# selected records' columns among them, which come first; the rest repeat the first selected
# column and have weight 0 in the fit.
function fit_columns(store::PooledMassStore, ha::HistoryMassAdaptation)
    held = length(store.records)
    selected = fit_selection(held, min(fit_records(ha, store.chains), held))
    columns = held_columns(store, selected)
    n = length(columns)
    return [columns; fill(first(columns), estimate_columns(ha) - n)], n
end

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
    PooledState

The host state of a [`PooledAdaptation`](@ref): the sampler, the step-size adapter, the inverse
mass and its stiff summary, the store of records, the steps over which each chain's position has
not changed (counted in whole blocks), the trajectory length (for MCLMC, and for MAMS once it no
longer follows the step size), whether the MAMS trajectory length follows the step size, the
steps per chain so far (see [`PooledAdaptation`](@ref)), the gradients per chain so far, which
no schedule uses, the record length and the time the dynamics have advanced since the last
record, the most steps between records before the first fit (0 for no limit) and the steps since
the last record, the index of the next refit, the steps per chain at the last fit (`nothing`
before the first), whether the burn-in is on, the mean log densities of its blocks, the
curvature cap in force (see `cap_step_size!`; `nothing` until one is computed), the steps per
chain and step-size cap of every cap computed, the refit windows (see `run_window!`) with the
trajectory length each gave, and the history of the blocks: the step size each ran with, its
statistic for the step-size rule (see `update_block`), its [`energy_statistics`](@ref) (`NaN`
for WALNUTS), its mean log density over the steps of all chains, the steps and gradients per
chain after it, whether it was part of the burn-in, whether a record was stored and a refit
followed after it, and the number of stuck chains restarted after it.
"""
mutable struct PooledState{G, A, L, S, M, T}
    alg::G
    step_size::A
    inverse_mass::L
    stiff::S
    store::M
    unmoved::Vector{Int}
    trajectory_length::T
    tied::Bool
    steps::Int
    gradients::Int
    record_length::T
    since_record::T
    record_steps::Int
    steps_since_record::Int
    next_refit::Int
    last_fit::Union{Int, Nothing}
    burn_in::Bool
    burn_in_logp::Vector{T}
    curvature::Union{NamedTuple, Nothing}
    caps::Vector{Tuple{Int, T}}
    refit_windows::Vector{Any}
    history::NamedTuple{
        (
            :step_size, :error, :energy_var, :divergent, :halved, :mean_energy_error, :logp,
            :steps, :gradients, :burn_in, :record, :refit, :restarted,
        ),
        Tuple{
            Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T},
            Vector{Int}, Vector{Int}, Vector{Bool}, Vector{Bool}, Vector{Bool}, Vector{Int},
        },
    }
end

"""
    KineticSamplers.init(adapt::PooledAdaptation, alg, Θ; step_size=nothing, inverse_mass=nothing)

The adaptation state for chains at the columns of `Θ` (on the host), starting from
`step_size` (by default `√d / 5` for MAMS, `√d / 4` for MCLMC and 1 for WALNUTS) and
`inverse_mass` (ones by default, or a vector holding the diagonal, or a
[`LowRankInverseMass`](@ref) of the rank of the fits), in the burn-in.
"""
function init(
        adapt::PooledAdaptation, alg::AbstractKineticSampler, Θ::AbstractMatrix;
        step_size = nothing, inverse_mass = nothing
    )
    check_targets(adapt, alg)
    d, K = size(Θ)
    K <= adapt.mass.max_fit_draws || throw(
        ArgumentError(
            "the fits hold at most mass.max_fit_draws = $(adapt.mass.max_fit_draws) draws, " *
                "fewer than one per chain for $K chains"
        )
    )
    rule = step_size_rule(adapt, alg)
    rule isa EnergyNewton && metropolis_adjusted(alg) &&
        throw(ArgumentError("EnergyNewton adapts the step size of MCLMC only, got $alg"))
    adapt.curvature_cap === true && metropolis_adjusted(alg) &&
        throw(ArgumentError("the curvature cap limits the step size of MCLMC only, got $alg"))
    check_sampler_methods(adapt, alg)
    check_refit_spacing(adapt, alg)
    something(adapt.refit_window, 0) > 0 && !(alg isa MCLMC) && throw(
        ArgumentError("refit_window sets the trajectory length of MCLMC during adaptation, got $alg")
    )
    !isnothing(adapt.trajectory_quantile) && !(alg isa MCLMC) && throw(
        ArgumentError("trajectory_quantile sets the trajectory length of MCLMC, got $alg")
    )
    h = float(isnothing(step_size) ? default_step_size(alg, d) : step_size)
    θ = Θ[:, begin]
    low_rank = initial_low_rank(adapt.mass, something(inverse_mass, ones(eltype(θ), d)), θ)
    T = typeof(h)
    return PooledState(
        alg, block_adapter(rule, h), low_rank,
        initial_stiff_summary(adapt.mass.stiff, low_rank),
        PooledMassStore(Θ, store_eltype(adapt.mass, eltype(Θ))), zeros(Int, K),
        sqrt(T(d)), true, 0, 0, T(something(adapt.record_length, sqrt(T(d)))), zero(T),
        first_record_steps(adapt, K), 0, firstindex(adapt.refits), nothing, true, T[], nothing,
        Tuple{Int, T}[], Any[],
        (;
            step_size = T[], error = T[], energy_var = T[], divergent = T[], halved = T[],
            mean_energy_error = T[], logp = T[], steps = Int[], gradients = Int[],
            burn_in = Bool[], record = Bool[], refit = Bool[], restarted = Int[],
        )
    )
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
    return max(1, floor(Int, span / (2 * cld(adapt.mass.min_draws, K))))
end

"""
    refit_window_length(adapt::PooledAdaptation, alg)

The steps per chain of the window after each refit: `adapt.refit_window`, by default 0 (none),
and none for an algorithm without a window.
"""
refit_window_length(adapt::PooledAdaptation, alg) =
    alg isa MCLMC && has_window(adapt, alg) ? something(adapt.refit_window, 0) : 0

"""
    current_parameters(adapt::PooledAdaptation, pstate::PooledState,
                       inverse_mass=pstate.inverse_mass)

The parameters the next block runs with: the current step size, the inverse mass (the inverse
mass of `pstate`, or `inverse_mass` holding its values, such as a copy on the device) and, for
MAMS and MCLMC, the trajectory length.
"""
current_parameters(
    adapt::PooledAdaptation, pstate::PooledState, inverse_mass = pstate.inverse_mass
) = sampler_parameters(adapt, pstate, current_step_size(pstate), inverse_mass)

current_step_size(pstate::PooledState) =
    min(step_size(pstate.step_size), step_size_cap(pstate))

"""
    KineticSamplers.parameters(adapt::PooledAdaptation, pstate)

The parameters reached: the adapted step size (the averaged iterate for
[`DualAveraging`](@ref)) at most the
curvature cap, the inverse mass and, for MAMS and MCLMC, the current trajectory length.
"""
parameters(adapt::PooledAdaptation, pstate::PooledState) =
    sampler_parameters(adapt, pstate, capped_step_size(pstate), pstate.inverse_mass)

capped_step_size(pstate::PooledState) =
    min(adapted_step_size(pstate.step_size), step_size_cap(pstate))

"""
    sampler_parameters(adapt::PooledAdaptation, pstate::PooledState, h, inverse_mass)

The parameters of the sampler of `pstate` with step size `h`, inverse mass `inverse_mass` and,
for a sampler with a trajectory length, that of `pstate`. A sampler's method dispatches on
`PooledState{<:Sampler}`.
"""
sampler_parameters(adapt, pstate::PooledState{<:WALNUTS}, h, inverse_mass) =
    WalnutsParameters(h, inverse_mass)
sampler_parameters(adapt, pstate::PooledState{<:MAMS}, h, inverse_mass) = IsokineticParameters(
    h, pstate.tied ? adapt.trajectory_steps * h : pstate.trajectory_length, inverse_mass
)
sampler_parameters(adapt, pstate::PooledState{<:MCLMC}, h, inverse_mass) =
    IsokineticParameters(h, pstate.trajectory_length, inverse_mass)

refit_steps(adapt::PooledAdaptation, i) = adapt.refits[i] * adapt.num_warmup

refit_due(pstate::PooledState, adapt::PooledAdaptation) =
    pstate.next_refit <= lastindex(adapt.refits) &&
    pstate.steps >= refit_steps(adapt, pstate.next_refit)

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
    return map(k -> view(Θ, :, k) == view(from, :, k), axes(Θ, 2))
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
    observe_block!(pstate::PooledState, adapt::PooledAdaptation, from, chains::Chains, trace;
                   stiff=adapt.mass.stiff, target=nothing, positions=Array(chains.state.θ),
                   grads=nothing)

Updates `pstate` with a block's `trace` and the `chains` it ended at, from the chains'
positions `from` (on the host) at its start (see [`PooledAdaptation`](@ref)), refitting with
the `stiff` directions. Once the inverse mass is final, it computes the curvature cap for the
[`KineticSamplers.Target`](@ref) `target`, if given (see `cap_step_size!`). `positions` holds
the chains' positions on the host, and the gradients of a stored record are copied into the
host matrix `grads` if given, and into a new one otherwise. Returns the positions (on the
host) at which the chains must restart with fresh velocities, after a refit or when a chain is
stuck, and `nothing` otherwise.
"""
function observe_block!(
        pstate::PooledState, adapt::PooledAdaptation, from, chains::Chains, trace;
        stiff = adapt.mass.stiff, target = nothing, positions = Array(chains.state.θ),
        grads = nothing
    )
    Θ = positions
    d, K = size(Θ)
    n = size(trace.logp, 1)
    pstate.unmoved = ifelse.(unmoved_chains(from, Θ), pstate.unmoved .+ n, 0)
    stuck = pstate.unmoved .>= STUCK_STEPS
    moving = findall(!, stuck)
    restarting = any(stuck) && !isempty(moving)
    sources = restart_sources(stuck)
    alg = pstate.alg
    h = current_step_size(pstate)
    burn_in = pstate.burn_in
    goal = burn_in ? burn_in_target(adapt, alg) : block_target(adapt, alg)
    step_trace = restarting ? trace_chains(trace, moving) : trace
    pstate.step_size, error = update_block(pstate.step_size, adapt, alg, step_trace, d, goal)
    pstate.step_size = capped_adapter(pstate.step_size, step_size_cap(pstate))
    energy = block_energy(alg, trace, d)
    logp = mean_of(Array(trace.logp))
    pstate.steps += n
    pstate.gradients += round(Int, sum(Array(trace.num_grads)) / K)
    pstate.since_record += block_time(adapt, alg, h, n)
    pstate.steps_since_record += n
    spaced = pstate.since_record >= pstate.record_length || (
        isnothing(pstate.last_fit) && pstate.record_steps > 0 &&
            pstate.steps_since_record >= pstate.record_steps
    )
    record = !burn_in && !restarting && storing_records(pstate, adapt) && spaced
    if record
        G = isnothing(grads) ? Array(chains.state.grad) : copyto!(grads, chains.state.grad)
        observe!(pstate.store, adapt.mass, Θ, G)
        pstate.since_record = zero(pstate.since_record)
        pstate.steps_since_record = 0
    end
    refit = false
    if refit_due(pstate, adapt) && refit_spaced(pstate, adapt, alg)
        fit = fit_pooled(
            pstate.store, adapt.mass, pstate.inverse_mass, pstate.steps, pstate.stiff; stiff
        )
        last_refit = lastindex(adapt.refits)
        if !isnothing(fit)
            pstate.inverse_mass, pstate.stiff = fit
            pstate.step_size = block_adapter(
                step_size_rule(adapt, alg), step_size(pstate.step_size)
            )
            pstate.last_fit = pstate.steps
            while refit_due(pstate, adapt)
                pstate.next_refit += 1
            end
            refit = true
        elseif pstate.steps >= refit_steps(adapt, last_refit)
            pstate.next_refit = last_refit + 1
            held_draws = length(pstate.store.records) * K
            @warn "no refit of the inverse mass ran: when the last refit, at " *
                "$(adapt.refits[last_refit]) of the warmup, was due ($(pstate.steps) " *
                "steps per chain), the records held $held_draws draws, fewer than " *
                "mass.min_draws = $(adapt.mass.min_draws), so the inverse mass is the " *
                "initial one"
        end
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
    push!(pstate.history.step_size, h)
    push!(pstate.history.error, error)
    push!(pstate.history.energy_var, energy.energy_var)
    push!(pstate.history.divergent, energy.divergent)
    push!(pstate.history.halved, energy.halved)
    push!(pstate.history.mean_energy_error, energy.mean_energy_error)
    push!(pstate.history.logp, logp)
    push!(pstate.history.steps, pstate.steps)
    push!(pstate.history.gradients, pstate.gradients)
    push!(pstate.history.burn_in, burn_in)
    push!(pstate.history.record, record)
    push!(pstate.history.refit, refit)
    push!(pstate.history.restarted, restarting ? count(stuck) : 0)
    restarting && (pstate.unmoved[stuck] .= 0)
    return refit || restarting ? Θ[:, sources] : nothing
end

"""
    storing_records(pstate::PooledState, adapt::PooledAdaptation)

Whether the steps per chain are still within the span of the records: up to the last
refit, or without refits, over the whole adaptation if it computes the curvature cap and never
otherwise.
"""
function storing_records(pstate::PooledState, adapt::PooledAdaptation)
    isempty(adapt.refits) ||
        return pstate.steps <= refit_steps(adapt, lastindex(adapt.refits))
    return curvature_capped(adapt, pstate.alg) && pstate.steps <= adapt.num_warmup
end

"""
    curvature_capped(adapt::PooledAdaptation, alg)

Whether the warmup caps the step size by the curvature: `adapt.curvature_cap`, by default for
MCLMC only.
"""
curvature_capped(adapt::PooledAdaptation, alg) =
    something(adapt.curvature_cap, !metropolis_adjusted(alg))

step_size_cap(pstate::PooledState) = isnothing(pstate.curvature) ?
    oftype(pstate.record_length, Inf) : pstate.curvature.step_size_cap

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

Sets `pstate.curvature` to `(; steps, step_size, step_size_cap, curvature, median, p90, p99,
max, positions, gradients, curvatures)`: the steps per chain so far, the adapted step size
before the cap, the cap, `λ_q`, the median, 0.9 and 0.99 quantiles and the maximum of `λ_max`,
the number of positions, the gradients per chain, and `λ_max` at each position.
"""
function cap_step_size!(pstate::PooledState, adapt::PooledAdaptation, target)
    X = record_positions(pstate.store, adapt.curvature_positions)
    d = size(X, 1)
    K = length(pstate.unmoved)
    λ, products = largest_curvatures(
        target, pstate.inverse_mass, X; iterations = adapt.curvature_iterations, width = K
    )
    phase = mode_phase(adapt, pstate.alg)
    curvature = quantile_of(λ, adapt.curvature_quantile)
    T = typeof(pstate.record_length)
    gradients = cld(HESSIAN_VECTOR_GRADIENTS * products, K)
    pstate.gradients += gradients
    pstate.curvature = (;
        pstate.steps, step_size = T(adapted_step_size(pstate.step_size)),
        step_size_cap = T(mode_step_size(curvature, d, phase)), curvature,
        median = quantile_of(λ, 0.5), p90 = quantile_of(λ, 0.9), p99 = quantile_of(λ, 0.99),
        max = maximum(λ), positions = size(X, 2), gradients, curvatures = λ,
    )
    pstate.step_size = capped_adapter(pstate.step_size, step_size_cap(pstate))
    push!(pstate.caps, (pstate.steps, pstate.curvature.step_size_cap))
    return pstate
end

"""
    warn_restarts(history)

Warns if the `PooledState` `history` restarted a stuck chain after the burn-in.
"""
function warn_restarts(history)
    after = findall(i -> !history.burn_in[i] && history.restarted[i] > 0, eachindex(history.restarted))
    isempty(after) && return nothing
    @warn "$(sum(history.restarted[after])) restarts of stuck chains after the burn-in, in " *
        "blocks $after: a chain that stops moving inside the typical set points at a problem " *
        "with the target or the step size"
    return nothing
end

"""
    block_time(adapt::PooledAdaptation, alg, h, n)

The time the dynamics advance in `n` steps of `alg` at step size `h`, which spaces the records
of `adapt`; `Inf` for [`WALNUTS`](@ref), whose steps advance by varying times, so that every
block completes a record's spacing.
"""
block_time(adapt, ::MCLMC, h, n) = n * h
block_time(adapt, ::MAMS, h, n) = n * adapt.trajectory_steps * h
block_time(adapt, ::WALNUTS, h, n) = oftype(h, Inf)

# The columns of the inverse mass whose eigenvalue is not 1, whose projections (see
# `window_projections`) the window keeps.
projected_columns(inverse_mass::LowRankInverseMass) = findall(!isone, Array(inverse_mass.vals))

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
    warn_window_limited(adapt, alg, times, steps)

For MCLMC, warns if the window of `steps` steps per chain is too short for the autocorrelation
times of the `window_times` `times` that set the trajectory length (see `trajectory_times`).
With a quantile (see `mclmc_quantile`), it warns if the time of the row that sets the
trajectory length (see `quantile_row`) exceeds `WINDOW_RESOLVED` times `steps` or is not resolved by
its batch means (see `batch_times`). With the mean, it warns if the times above
`WINDOW_RESOLVED` times `steps` make up more than `WINDOW_LIMITED_SHARE` of their sum. A window
that short underestimates those times, so the trajectory length they give is a lower bound
that grows with the window length.
"""
warn_window_limited(adapt, alg, times, steps) = nothing
function warn_window_limited(adapt, ::MCLMC, times, steps)
    rows = trajectory_times(adapt, times; warn = false)
    limit = WINDOW_RESOLVED * steps
    p = mclmc_quantile(adapt)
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
window_parameters(::AbstractIsokinetic, h, L, inverse_mass) = IsokineticParameters(h, L, inverse_mass)

"""
    window_factor(adapt::PooledAdaptation, alg)

The factor that [`window_trajectory_length`](@ref) applies to the autocorrelation times of a
window: `adapt.trajectory_factor`, or a default for `alg`: for MCLMC 1 with a quantile and 0.4
with the mean, as in BlackJAX.
"""
window_factor(adapt::PooledAdaptation, ::MCLMC) =
    something(adapt.trajectory_factor, isnothing(mclmc_quantile(adapt)) ? 0.4 : 1.0)
window_factor(adapt::PooledAdaptation, alg::MAMS) =
    something(adapt.trajectory_factor, mams_trajectory_factor(alg))

"""
    window_coordinates(adapt::PooledAdaptation, alg)

The coordinates a window of `alg` records: `adapt.window_coordinates`, or by default `:all` for
MCLMC, whose trajectory length follows the slowest row, and 1000 for MAMS, whose harmonic mean
the fast rows dominate.
"""
window_coordinates(adapt::PooledAdaptation, alg) =
    something(adapt.window_coordinates, alg isa MCLMC ? :all : 1000)

# The quantile of the times that sets the MCLMC trajectory length, or `nothing` for their mean:
# `adapt.trajectory_quantile`, by default 1, the slowest row.
function mclmc_quantile(adapt::PooledAdaptation)
    p = something(adapt.trajectory_quantile, 1)
    return p === :mean ? nothing : p
end

"""
    window_trajectory_length(adapt::PooledAdaptation, alg, times, h, L)

The trajectory length from the `window_times` `times` of a window at step size `h` and
trajectory length `L`, from the times `τ` of the rows `trajectory_times` selects: for MCLMC,
`trajectory_factor h` times their arithmetic mean in steps (as in BlackJAX), or their
`adapt.trajectory_quantile` quantile if it is set; for MAMS, `trajectory_factor L` times their
harmonic mean in transitions (as in Robnik, Cohn-Gordon and Seljak 2025).
"""
function window_trajectory_length(adapt::PooledAdaptation, alg, times, h, L)
    return window_trajectory_length(
        adapt, alg, trajectory_times(adapt, times), h, L, window_factor(adapt, alg)
    )
end

"""
    trajectory_times(adapt::PooledAdaptation, times; warn = true)

The rows of the `window_times` `times` with finite autocorrelation times that set the
trajectory length, as `(; τ, resolved)`: their times and whether they are resolved, from
`times.resolved` if `times` has it (see `streamed_window_times`), and otherwise all resolved.
The rows are the recorded coordinates and projections together, or with
`adapt.trajectory_rows = :projections` the projections alone (the directions of the inverse
mass whose eigenvalue is not 1, among which are the slowest directions the fits found). If no
projection has a finite time, as when the fits kept no direction, the recorded coordinates and
projections together are used instead, with a warning if `warn`.
"""
function trajectory_times(adapt::PooledAdaptation, times; warn = true)
    if adapt.trajectory_rows === :projections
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
    window_trajectory_length(adapt::PooledAdaptation, alg, rows, h, L, factor)

The trajectory length from the `trajectory_times` `rows` of a window at step size `h` and
trajectory length `L`, scaled by `factor` (see [`window_factor`](@ref)).
"""
window_trajectory_length(adapt, ::MCLMC, rows::NamedTuple, h, L, factor) = factor * h * (
    isnothing(mclmc_quantile(adapt)) ? mean_of(rows.τ) : quantile_of(rows.τ, mclmc_quantile(adapt))
)
window_trajectory_length(adapt, ::MAMS, rows::NamedTuple, h, L, factor) =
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

Whether the warmup of `alg` sets the trajectory length from an autocorrelation window.
"""
has_window(adapt::PooledAdaptation, ::WALNUTS) = false
has_window(adapt::PooledAdaptation, ::AbstractIsokinetic) = adapt.window > 0

"""
    KineticSamplers.warmup(rngs, target, adapt::PooledAdaptation, alg, Θ; step_size=nothing,
                   inverse_mass=nothing, between_blocks=nothing, check=true,
                   checkpoint=nothing, resume=nothing)

All phases of `adapt` for chains started at the columns of `Θ` (on the host), chain `k`
drawing from `rngs[k]`, for the [`KineticSamplers.Target`](@ref) `target`, or a log density `ℓ`
run as `KineticSamplers.Target(ℓ)` on the host. The chains start and restart with
[`KineticSamplers.init_chains`](@ref), and each block of `n` steps is a run of the
[`Chains`](@ref) that records no positions in the adaptation and final blocks, and only the
window's coordinates and projections in the window blocks, or with `window_coordinates = :all`
their sums and square sums over the block (see [`RecordMoments`](@ref)). With
Reactant the warmup compiles the chain constructor and each kind of block once and reuses them
for every block, moves the inverse mass to the device once per fit, and runs each block in the
memory of the chains and the trace of the block before it. After each block,
`between_blocks(chains, (; phase, block, steps))`, if given, returns the chains to
continue with; `phase` is `:adaptation`, `:window` or `:final`, and `steps` counts the
steps per chain of the phase so far. It may change `chains` in place and return them. With
Reactant the next block writes into the memory of the chains it returns, so a hook that keeps
them must keep a copy.

[`StiffDirections`](@ref) of `adapt.mass` without `hvp`, and the curvature cap (see
[`PooledAdaptation`](@ref)), take Hessian-vector products from `target`: on the host from
[`KineticSamplers.logdensity_and_hessian_vector_product`](@ref), one column at a time, and with
Reactant from one compiled program per shape, on the log density's own products if it has them
(see [`KineticSamplers.has_hessian_vector_product`](@ref)) and otherwise on forward-mode
differentiation of its gradient with Enzyme. An `hvp` passed to the stiff directions is used
instead.

With `check`, the MCLMC warmup ends with [`check_energy`](@ref) at the adaptation's target on
the blocks of its last phase: the final phase, or the last window, which run at the adapted
step size, or without a window the adaptation blocks after the last refit. It throws if they
fail it.

After each block and `between_blocks`, `checkpoint(snapshot, (; phase, block, steps))`, if
given, is called with the same `phase`, `block` and `steps`. Calling `snapshot()` returns the
[`WarmupCheckpoint`](@ref) of the warmup at that point, all on the host; the warmup does not
build one unless `checkpoint` calls it. The checkpoint shares the warmup's host memory (its
records among them), so `checkpoint` must serialize it, or copy it, before it returns.
`checkpoint`'s return value is ignored.

With `resume`, a `WarmupCheckpoint` of a warmup with equal `adapt` and `alg` (compared field
by field), the dimension and number of chains of `Θ`, and the same kind of backend, the warmup
continues from it, in this process or another, as the warmup that made it continued after
`checkpoint` returned: it gives the same chains, parameters and history, and leaves `rngs` in
the same state. `Θ`, `step_size` and `inverse_mass` are then not used beyond these checks:
the checkpoint holds the state they started. `rngs` must be generators of the same types as
those the checkpoint was made with; the warmup sets them to its saved states. The warmup
does not change the checkpoint, so one checkpoint resumes any number of times. A mismatch
throws.

Returns `(chains, params, history)`: the chains reached, the parameters to sample with, and the
block history of the adaptation, with its curvature cap as `curvature` (`nothing` without
one; see `cap_step_size!`) and, after a window, the trajectory length and the windows, each with
the autocorrelation times of the coordinates, projections and log density recorded over it and
the windows before it (with `window_coordinates = :all`, also the standard errors and the
resolution of those of the coordinates and projections as `errors` and `resolved`), the steps
per chain they span, and the trajectory length it gave.
"""
function warmup(
        rngs, ℓ, adapt::PooledAdaptation, alg::AbstractKineticSampler, Θ::AbstractMatrix;
        step_size = nothing, inverse_mass = nothing, between_blocks = nothing, check = true,
        checkpoint = nothing, resume = nothing
    )
    target = as_target(ℓ)
    stiff = stiff_with_products(adapt.mass.stiff, target)
    d, K = size(Θ)
    n = block_length(adapt, alg)
    progress, chain_rngs, chains =
        warmup_start(rngs, target, adapt, alg, Θ, step_size, inverse_mass, resume)
    pstate = progress.pstate
    hook(chains, phase, steps) = isnothing(between_blocks) ? chains :
        between_blocks(chains, (; phase, progress.block, steps))
    function save(chains, phase, steps)
        isnothing(checkpoint) && return nothing
        position = (; phase, progress.block, steps)
        snapshot() = WarmupCheckpoint(
            adapt, alg, target, progress, chains, rngs, chain_rngs, position
        )
        checkpoint(snapshot, position)
        return nothing
    end
    mass = to_backend(target.backend, pstate.inverse_mass)
    trace = nothing
    window_trace = nothing
    # Host copies of the chains' positions at the start and end of a block, and of the
    # gradients of a record, reused for every block.
    from = host_matrix(chains.state.θ)
    ends = host_matrix(chains.state.θ)
    grads = host_matrix(chains.state.grad)
    refit_window = refit_window_length(adapt, alg)
    while progress.phase === :adaptation &&
            (!isnothing(progress.window) || pstate.steps < adapt.num_warmup)
        if isnothing(progress.window)
            progress.block += 1
            copyto!(from, chains.state.θ)
            params = current_parameters(adapt, pstate, mass)
            chains, trace = run_block(chain_rngs, target, alg, params, chains, trace, n, NoPositions())
            restart = observe_block!(
                pstate, adapt, from, chains, trace; stiff, target,
                positions = copyto!(ends, chains.state.θ), grads
            )
            isnothing(restart) || (chains = init_chains(chain_rngs, target, alg, restart))
            refit = last(pstate.history.refit)
            if refit
                mass = to_backend(target.backend, pstate.inverse_mass)
                empty!(progress.energies)
            else
                metropolis_adjusted(alg) || push!(progress.energies, host_energy(trace))
            end
            chains = hook(chains, :adaptation, pstate.steps)
            if refit && refit_window > 0
                progress.rows = window_rows(adapt, alg, target, pstate.inverse_mass, chains, n)
                progress.window = WindowRun(
                    current_step_size(pstate), pstate.trajectory_length, refit_window
                )
            end
            save(chains, :adaptation, pstate.steps)
        else
            (; h, L) = progress.window
            rows = progress.rows
            chains, window_trace = run_window!(
                progress, chain_rngs, target, alg, window_parameters(alg, h, L, mass), chains,
                reusable_trace(window_trace, rows, mass), n, hook, save
            )
            times = window_times(rows)
            estimate = window_trajectory_length(adapt, alg, times, h, L)
            s = adapt.refit_trajectory_step
            pstate.trajectory_length = L^(1 - s) * estimate^s
            push!(
                pstate.refit_windows,
                (; steps = pstate.steps, times..., estimate, trajectory_length = pstate.trajectory_length)
            )
            progress.window = nothing
            progress.rows = nothing
        end
    end
    goal = block_target(adapt, alg)
    if progress.phase === :adaptation
        if curvature_capped(adapt, alg) && isnothing(pstate.last_fit)
            if !isempty(pstate.store.records)
                cap_step_size!(pstate, adapt, target)
            elseif isnothing(pstate.curvature)
                @warn "the step size has no curvature cap: the adaptation stored no records"
            end
        end
        # Nothing reads the records after the adaptation.
        release_records!(pstate.store)
        if !has_window(adapt, alg)
            warn_restarts(pstate.history)
            !metropolis_adjusted(alg) && check &&
                check_energy(progress.energies, d; desired_energy_var = goal)
            return chains, parameters(adapt, pstate), warmup_history(pstate)
        end
        progress.phase = :window
        # The rows observed over all windows: each window's times come from all of them.
        progress.rows = window_rows(adapt, alg, target, pstate.inverse_mass, chains, n)
    end
    h = capped_step_size(pstate)
    windows = progress.windows
    if progress.phase === :window
        while length(windows) < adapt.window_iterations
            if isnothing(progress.window)
                L = isempty(windows) ? pstate.trajectory_length : last(windows).trajectory_length
                progress.window = WindowRun(h, L, adapt.window)
            end
            L = progress.window.L
            rows = progress.rows
            chains, window_trace = run_window!(
                progress, chain_rngs, target, alg, window_parameters(alg, h, L, mass), chains,
                reusable_trace(window_trace, rows, mass), n, hook, save
            )
            times = window_times(rows)
            push!(
                windows, (;
                    times..., steps = window_steps(rows),
                    trajectory_length = window_trajectory_length(adapt, alg, times, h, L),
                )
            )
            progress.energies = progress.window.energies
            progress.window = nothing
        end
        progress.rows = nothing
        warn_window_limited(adapt, alg, last(windows), last(windows).steps)
        pstate.trajectory_length = last(windows).trajectory_length
        pstate.tied = false
        progress.phase = :final
        if final_length(adapt, alg) > 0
            pstate.step_size = block_adapter(step_size_rule(adapt, alg), h)
            progress.energies = []
        end
    end
    while progress.steps < final_length(adapt, alg)
        progress.block += 1
        params = current_parameters(adapt, pstate, mass)
        chains, trace = run_block(chain_rngs, target, alg, params, chains, trace, n, NoPositions())
        pstate.step_size, _ = update_block(pstate.step_size, adapt, alg, trace, d)
        pstate.step_size = capped_adapter(pstate.step_size, step_size_cap(pstate))
        push!(progress.energies, host_energy(trace))
        progress.steps += n
        chains = hook(chains, :final, progress.steps)
        save(chains, :final, progress.steps)
    end
    warn_restarts(pstate.history)
    !metropolis_adjusted(alg) && check &&
        check_energy(progress.energies, d; desired_energy_var = goal)
    history = merge(
        warmup_history(pstate),
        (; pstate.trajectory_length, windows = Tuple(windows))
    )
    return chains, parameters(adapt, pstate), history
end

# The progress, the generators the chains draw from and the chains a warmup starts with: new
# ones, or those of the checkpoint `resume`.
function warmup_start(rngs, target, adapt, alg, Θ, step_size, inverse_mass, ::Nothing)
    chain_rngs = backend_rngs(target.backend, rngs)
    progress = WarmupProgress(init(adapt, alg, Θ; step_size, inverse_mass))
    return progress, chain_rngs, init_chains(chain_rngs, target, alg, Θ)
end

# The checks of a resumed warmup come before it sets `rngs` to their saved states, so a
# warmup that throws on resuming leaves them as they were.
function warmup_start(rngs, target, adapt, alg, Θ, step_size, inverse_mass, resume)
    check_resume(resume, target, adapt, alg, Θ, rngs)
    progress = resumed_progress(target.backend, deepcopy(resume.progress))
    chains = to_backend(target.backend, deepcopy(resume.chains))
    return progress, resumed_rngs!(rngs, resume), chains
end

# The block history of `pstate` with its curvature caps and refit windows.
warmup_history(pstate::PooledState) = merge(
    pstate.history,
    (; pstate.curvature, caps = copy(pstate.caps), refit_windows = Tuple(pstate.refit_windows))
)

# A host matrix of the size and element type of the device or host matrix `x`.
host_matrix(x) = Array{eltype(x)}(undef, size(x))

"""
    WindowRun(h, L, length)

A window in progress, run at step size `h` and trajectory length `L` for at least `length`
steps per chain: the steps per chain so far and the energy errors of its blocks.
"""
mutable struct WindowRun{T}
    const h::T
    const L::T
    const length::Int
    steps::Int
    energies::Vector{Any}
end

WindowRun(h, L, len) = WindowRun(promote(h, L)..., len, 0, [])

"""
    WarmupProgress(pstate)

The host state of a [`KineticSamplers.warmup`](@ref) with a [`PooledAdaptation`](@ref) besides
the chains and generators: the `PooledState` `pstate`; the phase, `:adaptation`,
`:window` (the windows after the adaptation) or `:final`; the blocks run so far; the energy
errors of the blocks of the phase (in the adaptation, those since the last refit; after the
windows, those of the last window until the final phase starts); the rows of the window in
progress, or of all windows so far in the window phase (see `window_rows`), and `nothing`
otherwise; the window in progress as a `WindowRun`, a refit window during the
adaptation, or `nothing`; the windows completed after the adaptation; and the steps per chain
of the final phase so far.
"""
mutable struct WarmupProgress{P}
    const pstate::P
    phase::Symbol
    block::Int
    energies::Vector{Any}
    rows::Any
    window::Union{WindowRun, Nothing}
    windows::Vector{Any}
    steps::Int
end

WarmupProgress(pstate) = WarmupProgress(pstate, :adaptation, 0, [], nothing, nothing, [], 0)

"""
    WarmupCheckpoint

The state of a [`KineticSamplers.warmup`](@ref) with a [`PooledAdaptation`](@ref) at the end of
a block, all on the host, from which `warmup(...; resume = checkpoint)` continues it (see
[`KineticSamplers.warmup`](@ref)). Its fields are

- `adapt`, `alg`, `backend` (the type of the target's backend) and `size`, `(d, K)`, which a
  resumed warmup must match;
- `position`, `(; phase, block, steps)` as passed to `between_blocks` after that block;
- `progress`, the adaptation state with its history and, until the adaptation ends, its
  records, the phase and its block counts, the window rows and windows, and the energy
  errors of the phase (see `WarmupProgress`);
- `chains`, the [`Chains`](@ref) after `between_blocks`, with host arrays;
- `rngs`, copies of the generators passed to the warmup, and `backend_rngs`, host copies of
  the generators the chains draw from on the backend (see
  [`KineticSamplers.backend_rngs`](@ref)), or `nothing` where those are the generators
  passed.

All fields hold host values, which serialize with Julia's `Serialization`; the generators of
a warmup with Reactant are saved as `SavedDeviceRNG`s.
"""
struct WarmupCheckpoint{A, G, P, C, R, B}
    adapt::A
    alg::G
    backend::Type
    size::Tuple{Int, Int}
    position::NamedTuple{(:phase, :block, :steps), Tuple{Symbol, Int, Int}}
    progress::P
    chains::C
    rngs::R
    backend_rngs::B
end

function WarmupCheckpoint(adapt, alg, target::Target, progress, chains, rngs, chain_rngs, position)
    shared = all(map(===, chain_rngs, rngs))
    return WarmupCheckpoint(
        adapt, alg, typeof(target.backend), size(chains.state.θ), position,
        host_progress(progress), to_host(chains), map(saved_generator, rngs),
        shared ? nothing : map(saved_generator, chain_rngs)
    )
end

# `progress` with the recorder of its window rows on the host.
host_progress(progress::WarmupProgress) = WarmupProgress(
    progress.pstate, progress.phase, progress.block, progress.energies,
    rows_on(to_host, progress.rows), progress.window, progress.windows, progress.steps
)

# `progress` with the recorder of its window rows on `backend`.
resumed_progress(backend, progress::WarmupProgress) = WarmupProgress(
    progress.pstate, progress.phase, progress.block, progress.energies,
    rows_on(x -> to_backend(backend, x), progress.rows), progress.window, progress.windows,
    progress.steps
)

"""
    saved_generator(rng)

A copy of the generator `rng` that serializes on the host: `copy(rng)` by default.
[`KineticSamplers.warmup`](@ref) checks that a generator can take it with
`check_generator(rng, saved)`, which throws unless both have the same type by default,
restores a generator from it with `restore_generator!(rng, saved)`, by default
`copy!(rng, saved)`, and makes a new backend generator from it with `restored_generator(saved)`.
"""
saved_generator(rng) = copy(rng)

function check_generator(rng, saved)
    typeof(rng) == typeof(saved) || throw(
        ArgumentError(
            "a generator of type $(typeof(rng)) cannot take the saved state of a $(typeof(saved))"
        )
    )
    return nothing
end

restore_generator!(rng, saved) = copy!(rng, saved)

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

# The generators the chains draw from on resuming `checkpoint`, after setting `rngs` to the
# states saved in it, which `check_resume` has checked they can take.
function resumed_rngs!(rngs, checkpoint::WarmupCheckpoint)
    backend_rngs = isnothing(checkpoint.backend_rngs) ? rngs :
        map(restored_generator, checkpoint.backend_rngs)
    foreach(restore_generator!, rngs, checkpoint.rngs)
    return backend_rngs
end

"""
    check_resume(checkpoint, ℓ, adapt, alg, Θ, rngs)

Throws unless [`KineticSamplers.warmup`](@ref)`(rngs, ℓ, adapt, alg, Θ; resume = checkpoint)`
can resume from `checkpoint` (see [`WarmupCheckpoint`](@ref)): its `adapt` and `alg`, the size
of `Θ`, the kind of backend of `ℓ`, and the number and types of the generators `rngs` must
match those the checkpoint was made with. The warmup runs these checks before it changes
anything; a caller with state of its own to restore can run them first.
"""
check_resume(resume, ℓ, adapt, alg, Θ, rngs) = throw(
    ArgumentError("resume must be a KineticSamplers.WarmupCheckpoint, got a $(typeof(resume))")
)

function check_resume(checkpoint::WarmupCheckpoint, ℓ, adapt, alg, Θ, rngs)
    target = as_target(ℓ)
    size(Θ) == checkpoint.size || throw(
        DimensionMismatch(
            "the checkpoint is of $(checkpoint.size[2]) chains in $(checkpoint.size[1]) " *
                "dimensions, but Θ is $(size(Θ, 2)) chains in $(size(Θ, 1))"
        )
    )
    typeof(target.backend) == checkpoint.backend || throw(
        ArgumentError(
            "the checkpoint was made on the backend $(checkpoint.backend), not on the " *
                "target's $(typeof(target.backend))"
        )
    )
    same_settings(alg, checkpoint.alg) || throw(
        ArgumentError("the checkpoint was made with the sampler $(checkpoint.alg), not $alg")
    )
    same_settings(adapt, checkpoint.adapt) || throw(
        ArgumentError(
            "the checkpoint was made with other adaptation settings: " *
                "$(differing_fields(adapt, checkpoint.adapt)) differ"
        )
    )
    length(rngs) == length(checkpoint.rngs) || throw(
        DimensionMismatch(
            "the checkpoint holds $(length(checkpoint.rngs)) generators, not $(length(rngs))"
        )
    )
    foreach(check_generator, rngs, checkpoint.rngs)
    return nothing
end

"""
    same_settings(a, b)

Whether `a` and `b` have the same type and equal values, comparing structs field by field and
numbers, arrays, strings, symbols and types by `isequal`.
"""
function same_settings(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number, AbstractArray, AbstractString, Symbol, Type, Nothing} &&
        return isequal(a, b)
    fieldcount(typeof(a)) == 0 && return a === b
    return all(i -> same_settings(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

# The names of the fields in which `a` and `b`, of the same type, differ.
function differing_fields(a, b)
    typeof(a) === typeof(b) || return "the types $(typeof(a)) and $(typeof(b))"
    differing(name) = !same_settings(getfield(a, name), getfield(b, name))
    return join(filter(differing, fieldnames(typeof(a))), ", ")
end

"""
    run_window!(progress, rngs, target, alg, params, chains, trace, n, hook, save)

Runs the window in progress of the `WarmupProgress` `progress` with the parameters
`params`, in blocks of `n` steps of `chains` until it has run its length in steps per chain,
adding each block to the rows of `progress` (see `window_rows`) and its energy errors to the
window. Each block reuses the memory of the window trace `trace` (`nothing` for none), and
after it `hook(chains, :window, steps)` returns the chains to continue with and
`save(chains, :window, steps)` offers a checkpoint, with `steps` the steps per chain of the
window so far. Returns the chains and the last window trace.
"""
function run_window!(progress, rngs, target, alg, params, chains, trace, n, hook, save)
    window = progress.window
    rows = progress.rows
    while window.steps < window.length
        progress.block += 1
        chains, trace = run_block(rngs, target, alg, params, chains, trace, n, rows.recorder)
        observe_window!(rows, trace)
        push!(window.energies, host_energy(trace))
        window.steps += n
        chains = hook(chains, :window, window.steps)
        save(chains, :window, window.steps)
    end
    return chains, trace
end

"""
    window_rows(adapt::PooledAdaptation, alg, target, inverse_mass, chains, n)

The rows a window observes in blocks of `n` steps of `chains` with the inverse mass
`inverse_mass`, from which `window_times` gives their autocorrelation times. With
`window_coordinates(adapt, alg) = m`, a `TracedRows` of the full traces of `m` evenly spaced
coordinates and of the projections (see [`RecordWindow`](@ref)); with `:all`, the `BatchMeans`
of every scaled coordinate and projection (see `monitored_coordinates`), recorded about their
mean over the chains at the start (see [`RecordMoments`](@ref)). Both keep the full trace of
the log density.
"""
function window_rows(adapt::PooledAdaptation, alg, target, inverse_mass, chains, n)
    columns = projected_columns(inverse_mass)
    Θ = Array(chains.state.θ)
    d = size(Θ, 1)
    m = window_coordinates(adapt, alg)
    if m === :all
        Y = monitored_coordinates(inverse_mass, Θ)
        center = convert(Vector{eltype(Θ)}, vec(sum(Y; dims = 2)) ./ size(Y, 2))
        recorder = RecordMoments(to_backend(target.backend, center))
        return BatchRows(recorder, BatchMeans(n), d, columns, Matrix{eltype(Θ)}[])
    end
    coordinates = unique(round.(Int, range(1, d; length = min(m, d))))
    recorder = RecordWindow(to_backend(target.backend, coordinates))
    return TracedRows(recorder, columns, Array{eltype(Θ), 3}[], Array{eltype(Θ), 3}[], Matrix{eltype(Θ)}[])
end

"""
    TracedRows(recorder, columns, positions, projected, logps)

The rows of a window kept as full traces, one array per block: the coordinates and
projections of the [`RecordWindow`](@ref) `recorder`, of which those along the inverse-mass
columns `columns` are kept, and the log density.
"""
struct TracedRows{R, C, A, M}
    recorder::R
    columns::C
    positions::Vector{A}
    projected::Vector{A}
    logps::Vector{M}
end

"""
    BatchRows(recorder, batches, d, columns, logps)

The rows of a window kept as the `BatchMeans` `batches` of the `d` scaled coordinates
and the projections that the [`RecordMoments`](@ref) `recorder` records, of which those along
the inverse-mass columns `columns` are kept, and the full trace of the log density.
"""
struct BatchRows{R, C, M}
    recorder::R
    batches::BatchMeans
    d::Int
    columns::C
    logps::Vector{M}
end

# The window rows `rows` with their recorder moved by `move` (see `host_progress`).
rows_on(move, ::Nothing) = nothing
rows_on(move, rows::TracedRows) =
    TracedRows(move(rows.recorder), rows.columns, rows.positions, rows.projected, rows.logps)
rows_on(move, rows::BatchRows) =
    BatchRows(move(rows.recorder), rows.batches, rows.d, rows.columns, rows.logps)

function observe_window!(rows::TracedRows, trace)
    push!(rows.positions, Array(trace.coordinates))
    push!(rows.projected, Array(trace.projections)[rows.columns, :, :])
    push!(rows.logps, Array(trace.logp))
    return rows
end

function observe_window!(rows::BatchRows, trace)
    add_block!(rows.batches, Array{Float64}(trace.moment_sums), Array{Float64}(trace.square_sums))
    push!(rows.logps, Array(trace.logp))
    return rows
end

window_times(rows::TracedRows) = window_times(
    cat(rows.positions...; dims = 2), cat(rows.projected...; dims = 2), reduce(vcat, rows.logps)
)
window_times(rows::BatchRows) =
    streamed_window_times(rows.batches, rows.d, rows.columns, reduce(vcat, rows.logps))

# The steps per chain the window rows `rows` have observed.
window_steps(rows) = sum(l -> size(l, 1), rows.logps; init = 0)

# The window trace `trace` to reuse for the window rows `rows` with the inverse mass `mass`: a
# trace holds one projection per column of the inverse mass it was recorded with, so one
# recorded with a different number of columns, or by another recorder, is not reused.
reusable_trace(trace, rows, mass) =
    !isnothing(trace) && recorded_columns(trace, rows) == size(mass.vecs, 2) ? trace : nothing
recorded_columns(trace, ::TracedRows) =
    haskey(trace, :projections) ? size(trace.projections, 1) : -1
recorded_columns(trace, rows::BatchRows) =
    haskey(trace, :moment_sums) ? size(trace.moment_sums, 1) - rows.d : -1

host_energy(trace) = (;
    energy_error = Array(trace.energy_error),
    diverged = haskey(trace, :diverged) ? Array(trace.diverged) : falses(size(trace.energy_error)),
    step_halvings = haskey(trace, :step_halvings) ? Array(trace.step_halvings) :
        zeros(Int, size(trace.energy_error)),
)
