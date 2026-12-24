"""
    KineticSamplers.TrajectoryRule

The supertype of the built-in rules that fit the trajectory length,
[`AutocorrelationTrajectory`](@ref) and [`KineticSamplers.VarianceTrajectory`](@ref). A rule
defines [`KineticSamplers.recorders`](@ref) and
[`KineticSamplers.fit_trajectory_length`](@ref); [`KineticSamplers.tuner`](@ref) makes a
[`KineticSamplers.TrajectoryTuner`](@ref) of it. A trajectory rule need not subtype it.
"""
abstract type TrajectoryRule end

"""
    AutocorrelationTrajectory(; factor=nothing, quantile=nothing, rows=:all, coordinates=nothing, step=1)

The trajectory rule that sets the trajectory length from the integrated autocorrelation times
`τ` of draws over a window run at a fixed step size `h` and trajectory length `L`: the blocks a
segment records for its fit of `trajectory_length` (see [`KineticSamplers.Segment`](@ref)).

Each window records at every step the log density and, with
`coordinates = m`, `m` evenly spaced coordinates and the coordinates of the scaled position
along the directions of the inverse mass whose eigenvalue is not 1, which evenly spaced
coordinates can miss when they are few among many. With `coordinates = :all`, a window instead
keeps the batch means of every scaled coordinate and projection over blocks (see
`batch_times`). By default `coordinates` is `:all` for MCLMC and 1000 for MAMS. From the times
`τ` of the coordinates and projections together (of the projections alone with
`rows = :projections`, or with a warning both if no projection varies), each estimated from all
chains together, the MCLMC trajectory length is `factor h` times the `quantile` quantile of `τ`
in steps, by default 1 and 1: the time of the slowest row, however few the slow rows are. With
`quantile = :mean` it is `factor h` times their arithmetic mean, with factor 0.4 by default.
For MAMS it is `factor L` times the harmonic mean of `τ` in transitions, with factor 0.3, and
0.23 with [`LangevinRefresh`](@ref), as in Robnik, Cohn-Gordon and Seljak (2025);
`factor = nothing` takes these values.

Under [`KineticSamplers.tuner`](@ref), each fit moves the trajectory length a fraction `step` of
the way from the kernel's `L` to the fitted `L′`, on a log scale (`L^(1 - step) L′^step`), which
damps the scatter of windows shorter than the slowest autocorrelation times.
"""
struct AutocorrelationTrajectory{F, Q, S} <: TrajectoryRule
    factor::F
    quantile::Q
    rows::Symbol
    coordinates::Union{Int, Symbol, Nothing}
    step::S
    function AutocorrelationTrajectory{F, Q, S}(factor, quantile, rows, coordinates, step) where {F, Q, S}
        isnothing(factor) || factor > 0 ||
            throw(ArgumentError("factor must be positive or nothing, got $factor"))
        isnothing(quantile) || quantile === :mean || quantile isa Real && 0 <= quantile <= 1 ||
            throw(
            ArgumentError("quantile must be in [0, 1], :mean or nothing, got $(repr(quantile))")
        )
        rows in (:all, :projections) ||
            throw(ArgumentError("rows must be :all or :projections, got $(repr(rows))"))
        isnothing(coordinates) || coordinates === :all ||
            coordinates isa Integer && coordinates >= 1 || throw(
            ArgumentError(
                "coordinates must be a positive integer, :all or nothing, got $(repr(coordinates))"
            )
        )
        0 < step <= 1 || throw(ArgumentError("step must be in (0, 1], got $step"))
        return new{F, Q, S}(factor, quantile, rows, coordinates, step)
    end
end

function AutocorrelationTrajectory(;
        factor = nothing, quantile = nothing, rows = :all, coordinates = nothing, step = 1
    )
    quantile = quantile isa Real ? float(quantile) : quantile
    return AutocorrelationTrajectory{typeof(factor), typeof(quantile), typeof(step)}(
        factor, quantile, rows, coordinates, step
    )
end

# The constant of Robnik, Cohn-Gordon and Seljak (2025) for the trajectory length from the
# autocorrelation time, for MAMS with and without Langevin noise.
mams_trajectory_factor(alg::MAMS) = mams_trajectory_factor(alg.refresh)
mams_trajectory_factor(::FullRefresh) = 0.3
mams_trajectory_factor(::LangevinRefresh) = 0.23

"""
    initial_monotone_time(ρ, n)

The integrated autocorrelation time `2 Σ_k P_k - 1` from the autocorrelations `ρ(t)` at lags
`t = 0, …, n - 1`, by Geyer's initial monotone sequence: the pair sums
`P_k = ρ(2k) + ρ(2k + 1)`, each lowered to at most the one before, up to the first that is not
positive.
"""
function initial_monotone_time(ρ, n)
    total = zero(float(ρ(0)))
    previous = oftype(total, Inf)
    k = 0
    while 2k + 1 < n
        pair = min(ρ(2k) + ρ(2k + 1), previous)
        pair > 0 || break
        total += pair
        previous = pair
        k += 1
    end
    return 2 * total - 1
end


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
    KineticSamplers.fit_trajectory_length(rule, alg, recorded, params)

The trajectory length the trajectory rule `rule` fits from a window of `alg` run with the parameters `params` (on the host; `params.step_size`,
`params.trajectory_length` and `params.inverse_mass`), as a named tuple with the field
`trajectory_length`, a finite positive number, and any others the rule reports, which
[`KineticSamplers.warmup_history`](@ref) keeps under `fits`. `recorded` holds the
results of the rule's own recorders (see [`KineticSamplers.recorders`](@ref)) under their names, as
[`KineticSamplers.run!`](@ref) returns them, and may hold others; in a warmup they record the blocks of the segment since it started.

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
    times = recorded_window_times(rows, stats.logp)
    L = window_trajectory_length(rule, alg, times, params.step_size, params.trajectory_length)
    return (; times..., trajectory_length = L)
end

recorded_window_times(rows, logp) = haskey(rows, :batches) ?
    streamed_window_times(
        rows.batches, length(only(mass_axes(rows.inverse_mass))), projected_columns(rows.inverse_mass), logp
    ) :
    window_times(rows.coordinates, rows.projections[projected_columns(rows.inverse_mass), :, :], logp)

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
    KineticSamplers.VarianceTrajectory(; factor = 1)

The trajectory rule that sets the trajectory length to `factor` times the square root of the
summed variances of the draws in the kernel's preconditioned coordinates, as in BlackJAX's
MCLMC and MAMS warmups. It records moments on the device and divides by the diagonal of the
kernel's inverse mass at the fit, so it needs a diagonal inverse mass; fitted after the inverse
mass, the trajectory length is about `factor √d`.
"""
struct VarianceTrajectory{F} <: TrajectoryRule
    factor::F
    function VarianceTrajectory{F}(factor) where {F}
        factor > 0 || throw(ArgumentError("factor must be positive, got $factor"))
        return new{F}(factor)
    end
end

VarianceTrajectory(; factor = 1) = VarianceTrajectory{typeof(factor)}(factor)

recorders(::VarianceTrajectory, alg, params, Θ) =
    (; moments = RecordMoments(; center = vec(sum(Θ; dims = 2)) ./ size(Θ, 2)))

function fit_trajectory_length(rule::VarianceTrajectory, alg, recorded, params)
    variance, _ = pooled_variance(recorded.moments)
    return (; trajectory_length = rule.factor * sqrt(sum(variance ./ params.inverse_mass)))
end

"""
    KineticSamplers.TrajectoryTuner

The tuner that [`KineticSamplers.tuner`](@ref) makes for a trajectory rule under
`trajectory_length`. Its [`KineticSamplers.recording`](@ref) holds the rule's recorders (see
[`KineticSamplers.recorders`](@ref)), made for the kernel's params and the chains' positions;
[`KineticSamplers.fit!!`](@ref) sets the trajectory length by
[`KineticSamplers.fit_trajectory_length`](@ref) from what it holds, and
[`KineticSamplers.restart!!`](@ref) with `changed = ()` makes it afresh. The recording grows
from fit to fit until then. `reported` holds, for each fit, the fields the rule reported
besides the trajectory length, and the rule's `estimate` of it.
"""
mutable struct TrajectoryTuner{R, F}
    const rule::R
    recording::Recording
    const reported::Vector{NamedTuple}
end

function trajectory_recording(rule, kernel, state)
    made = recorders(rule, kernel.alg, to_host(kernel.params), to_host(getparams(state)))
    return Recording(made)
end

function trajectory_tuner(rule, kernel::KineticKernel, state)
    (; alg, params) = kernel
    hasproperty(params, :trajectory_length) || throw(
        ArgumentError("the parameters of $(nameof(typeof(alg))) have no trajectory length")
    )
    hasmethod(fit_trajectory_length, Tuple{typeof(rule), Any, Any, Any}) || throw(
        ArgumentError(
            "$(nameof(typeof(rule))) under trajectory_length needs a method of " *
                "KineticSamplers.fit_trajectory_length"
        )
    )
    check_trajectory_tuner(rule, kernel, size(getparams(state), 2))
    L = host_leaf(params.trajectory_length)
    L isa AbstractFloat ||
        throw(ArgumentError("$(nameof(typeof(rule))) tunes a floating-point trajectory_length, got $L"))
    made = TrajectoryTuner{typeof(rule), typeof(L)}(
        rule, trajectory_recording(rule, kernel, state), NamedTuple[]
    )
    return with_params(kernel, (; trajectory_length = L)), made
end

check_trajectory_tuner(rule, kernel, K) = nothing

function check_trajectory_tuner(rule::AutocorrelationTrajectory, kernel, K)
    (; alg) = kernel
    R, S = typeof(rule), typeof(alg)
    require_method("AutocorrelationTrajectory", alg, window_factor, R, S)
    require_method("AutocorrelationTrajectory", alg, window_trajectory_length, R, S, Any, Any, Any, Any)
    isnothing(rule.quantile) || alg isa MCLMC || throw(
        ArgumentError("the quantile of AutocorrelationTrajectory sets the trajectory length of MCLMC, got $(nameof(S))")
    )
    K > 1 || something(rule.quantile, :mean) === :mean && rule.rows === :all && isnothing(rule.coordinates) || throw(
        ArgumentError("a numeric quantile, rows and coordinates of AutocorrelationTrajectory need several chains, got 1")
    )
    return nothing
end

function check_trajectory_tuner(rule::VarianceTrajectory, kernel, K)
    (; inverse_mass) = kernel.params
    inverse_mass isa AbstractVector || throw(
        ArgumentError(
            "VarianceTrajectory needs a diagonal inverse mass, but the kernel's is a " *
                "$(nameof(typeof(inverse_mass)))"
        )
    )
    return nothing
end

recording(tuner::TrajectoryTuner) = tuner.recording

online(::TrajectoryTuner) = false

# The trajectory length moves a fraction `trajectory_step(rule)` of the way to the fitted one,
# on a log scale.
trajectory_step(rule) = 1
trajectory_step(rule::AutocorrelationTrajectory) = rule.step

function fit!!(kernel, tuner::TrajectoryTuner{R, F}, target) where {R, F}
    (; rule) = tuner
    params = to_host(kernel.params)
    fit = window_fit(rule, kernel.alg, recorded(tuner.recording), params)
    estimate = fit.trajectory_length
    s = trajectory_step(rule)
    times = Base.structdiff(fit, NamedTuple{(:trajectory_length,)})
    push!(tuner.reported, merge(times, (; estimate)))
    warn_window_limited(rule, kernel.alg, times, tuner.recording.steps)
    L = convert(F, params.trajectory_length^(1 - s) * estimate^s)
    return with_params(kernel, (; trajectory_length = L))
end

function restart!!(kernel, tuner::TrajectoryTuner, state, target, changed; steps = nothing, block = nothing)
    isempty(changed) && (tuner.recording = trajectory_recording(tuner.rule, kernel, state))
    return kernel
end

# The tuner of a rule on the mass or trajectory hooks, chosen by the field it tunes.
function tuner(rule, field::Symbol, kernel, state, target; steps = nothing)
    field === :inverse_mass && return mass_tuner(rule, kernel, state, target, steps)
    field === :trajectory_length && return trajectory_tuner(rule, kernel, state)
    throw(
        ArgumentError(
            "$(nameof(typeof(rule))) has no tuner for the params field $field: define a method " *
                "of KineticSamplers.tuner"
        )
    )
end

report(kernel, tuner::TrajectoryTuner, stats) = (; value = kernel.params.trajectory_length)

fits(tuner::TrajectoryTuner) = tuner.reported

to_host(tuner::TrajectoryTuner) =
    deepcopy(typeof(tuner)(tuner.rule, on_backend(to_host, tuner.recording), tuner.reported))
function to_backend(target::Target, tuner::TrajectoryTuner)
    host = to_host(tuner)
    return typeof(tuner)(host.rule, on_backend(x -> to_backend(target.backend, x), host.recording), host.reported)
end
