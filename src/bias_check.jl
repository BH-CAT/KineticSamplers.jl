"""
    BiasCheck(; steps=2000, batch=250, ess=100, max_mean_bias=1/√ess,
              max_variance_bias=√(2/ess), focus=Int[], focus_ess=ess,
              focus_mean_bias=1/√focus_ess, focus_variance_bias=√(2/focus_ess),
              max_steps=steps)

The settings of [`KineticSamplers.measure_bias`](@ref) and
[`KineticSamplers.tune_step_size`](@ref): coupled runs of `steps` steps in blocks of `batch`
steps, and the largest accepted bias of a monitored coordinate's mean, in its standard
deviations, and of its variance, relative to it. The default tolerances are the Monte Carlo
errors of a mean and of a variance (of a Gaussian) from `ess` independent draws, so a bias
within them is no larger than the noise of an estimate from that effective sample size.

The coordinates `focus`, indices into one chain's position (for a position made of several
arrays, in the order of its arrays), and the directions of a low-rank inverse mass form a second
group, with the tolerances `focus_mean_bias` and `focus_variance_bias`, by default the Monte
Carlo errors at `focus_ess`. A tighter tolerance there suits the few quantities, such as hyperparameters and the
slowest directions, whose bias matters at the effective sample size of the whole run, while the
many other coordinates keep the looser one. `tune_step_size` doubles the length of a round's
coupled runs, up to `max_steps`, while the round can neither accept nor reject its step size.
"""
struct BiasCheck{T, F}
    steps::Int
    batch::Int
    max_mean_bias::T
    max_variance_bias::T
    focus::F
    focus_mean_bias::T
    focus_variance_bias::T
    max_steps::Int
    function BiasCheck{T, F}(
            steps, batch, max_mean_bias, max_variance_bias, focus, focus_mean_bias,
            focus_variance_bias, max_steps
        ) where {T, F}
        batch >= 1 || throw(ArgumentError("batch must be at least 1, got $batch"))
        steps >= 2batch && steps % batch == 0 || throw(
            ArgumentError(
                "steps must be a multiple of batch of at least 2 batches, got $steps and $batch"
            )
        )
        max_steps >= steps && max_steps % batch == 0 || throw(
            ArgumentError(
                "max_steps must be a multiple of batch of at least steps, got $max_steps, " *
                    "with steps $steps and batch $batch"
            )
        )
        for (name, value) in (
                ("max_mean_bias", max_mean_bias), ("max_variance_bias", max_variance_bias),
                ("focus_mean_bias", focus_mean_bias), ("focus_variance_bias", focus_variance_bias),
            )
            value > 0 || throw(ArgumentError("$name must be positive, got $value"))
        end
        all(>=(1), focus) || throw(ArgumentError("focus must hold coordinate indices, got $focus"))
        return new{T, F}(
            steps, batch, max_mean_bias, max_variance_bias, focus, focus_mean_bias,
            focus_variance_bias, max_steps
        )
    end
end

function BiasCheck(;
        steps = 2000, batch = 250, ess = 100, max_mean_bias = 1 / sqrt(ess),
        max_variance_bias = sqrt(2 / ess), focus = Int[], focus_ess = ess,
        focus_mean_bias = 1 / sqrt(focus_ess), focus_variance_bias = sqrt(2 / focus_ess),
        max_steps = steps
    )
    ess > 0 || throw(ArgumentError("ess must be positive, got $ess"))
    focus_ess > 0 || throw(ArgumentError("focus_ess must be positive, got $focus_ess"))
    T = float(
        promote_type(
            typeof(max_mean_bias), typeof(max_variance_bias), typeof(focus_mean_bias),
            typeof(focus_variance_bias)
        )
    )
    focus = collect(Int, focus)
    return BiasCheck{T, typeof(focus)}(
        steps, batch, max_mean_bias, max_variance_bias, focus, focus_mean_bias,
        focus_variance_bias, max_steps
    )
end

"""
    KineticSamplers.tune_step_size(rngs, target, kernel::KineticKernel, state, check::BiasCheck;
                                   max_rounds=6, max_total_steps=nothing,
                                   report=Returns(nothing))
        -> (kernel′, rounds)

Reduces the step size of `kernel` until the bias of its [`MCLMC`](@ref) algorithm, run on the
`K` chains of `state`, is within the tolerances of `check`, and returns the kernel with that
step size (one substep; trajectory length and inverse mass unchanged), on the backend of
`target`.

Each round runs [`KineticSamplers.measure_bias`](@ref) at the current step size `h`:

- rejected: the next round runs at `h / min(√excess, 4)`, since the bias scales as `h²`;
- undecided: the next round runs at `h` with coupled runs twice as long, up to
  `check.max_steps`, where an undecided round accepts `h` with a warning;
- accepted: the tuning stops.

The tuning also stops, with a warning, after `max_rounds` rounds or when the next round would
take the total coupled steps per chain past `max_total_steps`; it then returns the step size
the last round led to, whose bias is unmeasured. The first round always runs. A coupled step costs
about three sampling steps.

`report` is called with each round as it ends; `rounds` holds them, each with its `step_size`
and `steps`. The chains of `state` continue from the last round, written in place.
"""
function tune_step_size(
        rngs, ℓ, kernel::KineticKernel{<:MCLMC}, state, check::BiasCheck;
        max_rounds = 6, max_total_steps = nothing, report = Returns(nothing)
    )
    target = as_target(ℓ)
    alg = kernel.alg
    chains = state
    max_rounds >= 1 || throw(ArgumentError("max_rounds must be at least 1, got $max_rounds"))
    isnothing(max_total_steps) || max_total_steps > 0 || throw(
        ArgumentError("max_total_steps must be positive or nothing, got $max_total_steps")
    )
    params = placed_params(target, kernel.params, chains)
    tuned(chains, params) = KineticKernel(alg, to_backend(target.backend, params))
    rounds = NamedTuple[]
    steps = check.steps
    spent = 0
    for _ in 1:max_rounds
        if !isempty(rounds) && !isnothing(max_total_steps) && spent + steps > max_total_steps
            @warn "the bias check stops at its budget of $max_total_steps coupled steps per " *
                "chain after $(length(rounds)) rounds, the last at step size " *
                "$(round(last(rounds).step_size; sigdigits = 4)); using step size " *
                "$(round(params.step_size; sigdigits = 4)), whose bias is not measured"
            return tuned(chains, params), rounds
        end
        chains, estimate = coupled_bias(rngs, target, alg, params, chains, check; steps)
        spent += steps
        next = next_round(estimate, steps, check)
        result = (; step_size = params.step_size, steps, estimate..., next.accepted)
        push!(rounds, result)
        report(result)
        if next.accepted
            estimate.accepted || @warn "the bias check accepts step size " *
                "$(round(params.step_size; sigdigits = 4)) at its longest coupled runs of " *
                "$steps steps with $(estimate.unresolved_means) means and " *
                "$(estimate.unresolved_variances) variances unresolved"
            return tuned(chains, params), rounds
        end
        steps = next.steps
        params = IsokineticParams(
            params.step_size / next.divisor, params.trajectory_length, params.inverse_mass
        )
    end
    @warn "the bias check accepts no step size in max_rounds = $max_rounds rounds, the last " *
        "at step size $(round(last(rounds).step_size; sigdigits = 4)); using step size " *
        "$(round(params.step_size; sigdigits = 4)), whose bias is not measured"
    return tuned(chains, params), rounds
end

# What follows a round of `tune_step_size` that measured `estimate` with coupled runs of `steps`
# steps: whether it accepts its step size, and the run length and the divisor of the step size
# of the next round. An undecided round doubles its run length, up to `check.max_steps`, where
# it accepts.
function next_round(estimate, steps, check::BiasCheck)
    longest = steps >= check.max_steps
    accepted = estimate.accepted || (longest && !estimate.rejected)
    accepted && return (; accepted, steps, divisor = 1.0)
    estimate.rejected || return (; accepted, steps = min(2steps, check.max_steps), divisor = 1.0)
    return (; accepted, steps, divisor = min(sqrt(estimate.excess), 4.0))
end

"""
    KineticSamplers.measure_bias(rngs, target, kernel::KineticKernel, state, check::BiasCheck;
                                 substeps=1, steps=check.steps) -> estimate

Estimates the bias of the [`MCLMC`](@ref) `kernel`, with `substeps` substeps of its parameters, run
on the `K` chains of `state`, in the means and variances of the monitored coordinates (see
[`KineticSamplers.RecordMoments`](@ref)).

It runs the chains `steps` steps twice from the same positions and generators, with `substeps`
and with `2substeps` substeps. Since the bias scales as `h²`, the bias of the first run is 4/3
of the difference between the two. Standard errors come from the spread of that difference
over chains and blocks of `check.batch` steps.

Each estimate is compared with its tolerance (see [`BiasCheck`](@ref)), allowing a margin of
`z = √(2 log(n / 0.01))` standard errors for a group of `n` estimates, so that noise alone
exceeds the margin with probability below 1%. This assumes near-normal standard errors, which
needs enough chains and blocks (the default `BiasCheck` has 8 blocks per chain). An estimate is

- unresolved if its margin is larger than its tolerance;
- a clear excess if it is above its tolerance by more than its margin.

The check rejects the step size if any estimate is a clear excess, accepts it if every
estimate is resolved and within its tolerance, and otherwise does neither.

`estimate` holds:

- `substeps`;
- `accepted`, `rejected`;
- `ratio`: the largest `|estimate| / tolerance`;
- `excess`: the largest `(|estimate| - margin) / tolerance`;
- `worst_mean`, `worst_variance`: the coordinate (`monitored`, an index as in `focus`, or past
  the dimension that of a direction), estimate, standard error and tolerance of
  the mean and variance estimates nearest their tolerances;
- `unresolved_means`, `unresolved_variances`: the counts of unresolved estimates.

The chains of `state` continue from the run with `2substeps`, written in place. `rngs`
advance.
"""
function measure_bias(
        rngs, ℓ, kernel::KineticKernel{<:MCLMC}, state, check::BiasCheck;
        substeps = 1, steps = check.steps
    )
    target = as_target(ℓ)
    params = placed_params(target, kernel.params, state)
    _, estimate = coupled_bias(rngs, target, kernel.alg, params, state, check; substeps, steps)
    return estimate
end

function coupled_bias(
        rngs, target, alg::MCLMC, params, chains, check::BiasCheck; substeps = 1,
        steps = check.steps
    )
    steps >= 2check.batch && steps % check.batch == 0 || throw(
        ArgumentError(
            "steps must be a multiple of the batch $(check.batch) of at least 2 batches, got $steps"
        )
    )
    rngs = backend_rngs(target.backend, rngs)
    chains, moments = coupled_moments(rngs, target, alg, params, chains, substeps, check, steps)
    return chains, (; substeps, bias_estimates(moments, check, state_dimension(chains))...)
end

# `params` with one substep, its other numbers on the host, and its inverse mass on the backend of
# `target`, laid out as `chains`.
placed_params(target, params::IsokineticParams, chains) = IsokineticParams(
    host_leaf(params.step_size), host_leaf(params.trajectory_length),
    arrays_on(target.backend, params.inverse_mass, one_position(chains))
)

# The moments that `bias_estimates` takes, of `steps` steps of `chains` with `n` substeps and of the
# same steps with `2n` substeps, from copies of the same generators, and the chains after the second.
function coupled_moments(rngs, target, alg, params, chains, n, check, steps)
    coarse_rngs = map(copy, rngs)
    coarse = copy(chains)
    coarse_kernel, fine_kernel =
        map(m -> KineticKernel(alg, to_backend(target.backend, IsokineticParams(params; substeps = m))), (n, 2n))
    inverse_mass = with_own_vals(params.inverse_mass)
    center = one_position(monitored_like(inverse_mass, chains.θ, chains.logp), chains.logp)
    run_fit!(monitored_mean!, target, center, inverse_mass, chains.θ)
    record = (; moments = MonitoredMoments(center, inverse_mass, Host()))
    coarse_trace = init_buffers(record, coarse, alg, check.batch)
    fine_trace = init_buffers(record, chains, alg, check.batch)
    sums = zeroed(target, coupled_sums(center))
    blocks = steps ÷ check.batch
    for _ in 1:blocks
        run_block!(coarse_rngs, coarse, target, coarse_kernel, record, coarse_trace, 0, check.batch)
        run_block!(rngs, chains, target, fine_kernel, record, fine_trace, 0, check.batch)
        run_fit!(add_coupled!, target, sums, coarse_trace.moments, fine_trace.moments, check.batch)
    end
    units = blocks * state_chains(chains)
    moments = map(x -> host_rows(x) ./ units, sums)
    foreach(release!, (coarse, center, coarse_trace, fine_trace, sums))
    return chains, (; moments..., units)
end

# Reactant cannot compile an array on one device given twice beside split arrays, as the `vals` of
# the kernel and of the recorder would be.
with_own_vals(inverse_mass::AbstractVector) = inverse_mass
with_own_vals(m::LowRankInverseMass) = LowRankInverseMass(m.stds, m.vecs, copy(m.vals))

function monitored_mean!(center, inverse_mass, Θ)
    convert_position!(center, chain_mean(monitored_coordinates(inverse_mass, Θ)))
    return nothing
end

# Uninitialized sums over the chains and blocks (the units), each like the monitored coordinates
# `center` of one chain. For a unit's means `y₁`, `y₂` of a coordinate and of its square in the fine
# run, and their differences `δ₁`, `δ₂` of the coarse run from the fine: the sums of `y₁`, `y₂`,
# `δ₁`, `δ₂`, `δ₁²`, `δ₂²` and `δ₁δ₂`.
function coupled_sums(center)
    uninitialized() = position_like(center, Float64)
    return (;
        y1 = uninitialized(), y2 = uninitialized(), δ1 = uninitialized(), δ2 = uninitialized(),
        δ11 = uninitialized(), δ22 = uninitialized(), δ12 = uninitialized(),
    )
end

# Adds to `sums` a block of `batch` steps of each chain, from the block's `MonitoredMoments` of the
# coarse and fine runs.
function add_coupled!(sums, coarse, fine, batch)
    T = eltype(first(leaves(sums)))
    unit_means(x) = map_arrays(a -> as_eltype(T, a) ./ batch, x)
    products(x, y) = map_arrays((a, b) -> a .* b, x, y)
    y1, y2 = unit_means(fine.sums), unit_means(fine.square_sums)
    δ1 = map_arrays((a, b) -> a .- b, unit_means(coarse.sums), y1)
    δ2 = map_arrays((a, b) -> a .- b, unit_means(coarse.square_sums), y2)
    units = (; y1, y2, δ1, δ2, δ11 = products(δ1, δ1), δ22 = products(δ2, δ2), δ12 = products(δ1, δ2))
    foreach((s, x) -> add_leaves!(s, chain_sum(x)), sums, units)
    return nothing
end

# The entries of `x`, array after array, in one host vector.
host_rows(x) = reduce(vcat, map(vec, leaves(float_copy(x))))

# The bias estimates of the coarse run from the means over the `units` chains and blocks of the
# quantities of `coupled_sums`. The rows are the `d` coordinates followed by the directions of a
# low-rank inverse mass; the directions and `check.focus` form the focus group.
const BIAS_MARGIN_LEVEL = 0.01

function bias_estimates(moments, check, d)
    (; y1, y2, δ1, δ2, δ11, δ22, δ12, units) = moments
    all(x -> all(isfinite, x), (y1, y2, δ1, δ2, δ11, δ22, δ12)) ||
        error("the coupled runs of the bias check reached non-finite positions")
    standard_error(mean, square) = sqrt.(max.(square .- mean .^ 2, 0) ./ (units - 1))
    v = y2 .- y1 .^ 2
    # The difference of the second moments about the fine run's mean `y1`.
    second_difference = δ2 .- 2 .* y1 .* δ1
    second_square = δ22 .- 4 .* y1 .* δ12 .+ 4 .* y1 .^ 2 .* δ11
    # Directions of a low-rank inverse mass beyond its rank are zero and do not move.
    live = v .> 0
    scale(x, by) = ifelse.(live, (4 / 3) .* x ./ by, zero(eltype(x)))
    rows = length(v)
    all(<=(d), check.focus) || throw(
        ArgumentError("the bias check's focus holds coordinates beyond the dimension $d")
    )
    focus = falses(rows)
    focus[check.focus] .= true
    focus[(d + 1):rows] .= true
    groups = (focus .& live, .!focus .& live)
    z = map(g -> sqrt(2 * log(max(count(g), 1) / BIAS_MARGIN_LEVEL)), groups)
    margin_z = ifelse.(focus, first(z), last(z))
    judge(bias, se, tolerance) = (
        ratio = abs.(bias) ./ tolerance,
        excess = (abs.(bias) .- margin_z .* se) ./ tolerance,
        unresolved = live .& (margin_z .* se .> tolerance),
    )
    mean_bias = scale(δ1, sqrt.(v))
    mean_se = scale(standard_error(δ1, δ11), sqrt.(v))
    variance_bias = scale(second_difference, v)
    variance_se = scale(standard_error(second_difference, second_square), v)
    mean_tolerance = ifelse.(focus, check.focus_mean_bias, check.max_mean_bias)
    variance_tolerance = ifelse.(focus, check.focus_variance_bias, check.max_variance_bias)
    m = judge(mean_bias, mean_se, mean_tolerance)
    w = judge(variance_bias, variance_se, variance_tolerance)
    jm, jv = argmax(m.ratio), argmax(w.ratio)
    ratio = max(m.ratio[jm], w.ratio[jv])
    excess = max(maximum(m.excess), maximum(w.excess))
    unresolved_means, unresolved_variances = count(m.unresolved), count(w.unresolved)
    rejected = excess > 1
    return (;
        ratio, excess, rejected,
        accepted = !rejected && ratio <= 1 && unresolved_means + unresolved_variances == 0,
        unresolved_means, unresolved_variances,
        worst_mean = (;
            monitored = jm, bias = mean_bias[jm], se = mean_se[jm], tolerance = mean_tolerance[jm],
        ),
        worst_variance = (;
            monitored = jv, bias = variance_bias[jv], se = variance_se[jv],
            tolerance = variance_tolerance[jv],
        ),
    )
end
