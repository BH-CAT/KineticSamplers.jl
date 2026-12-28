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
    params = with_substeps(to_host(kernel.params), 1)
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
    _, estimate = coupled_bias(rngs, ℓ, kernel.alg, to_host(kernel.params), state, check; substeps, steps)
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
    target = as_target(target)
    rngs = backend_rngs(target.backend, rngs)
    chains, moments = coupled_moments(rngs, target, alg, params, chains, substeps, check, steps)
    return chains, (; substeps, bias_estimates(moments..., check, state_dimension(chains))...)
end

with_substeps(params::IsokineticParams, n) =
    IsokineticParams(params.step_size, params.trajectory_length, params.inverse_mass, n)

# The monitored moments of each chain and block (`J × K × blocks`) of `steps` steps of
# `chains` with `n` substeps and of the same steps with `2n` substeps, from copies of the same
# generators, and the chains after the second.
function coupled_moments(rngs, target, alg, params, chains, n, check, steps)
    coarse_rngs = map(copy, rngs)
    coarse = copy(chains)
    (; backend) = target
    coarse_kernel, fine_kernel =
        map(m -> KineticKernel(alg, to_backend(backend, with_substeps(params, m))), (n, 2n))
    record = settings_on(backend, (; moments = MonitoredMoments(nothing, params.inverse_mass, Host())), chains)
    coarse_trace = init_buffers(record, coarse, alg, check.batch)
    fine_trace = init_buffers(record, chains, alg, check.batch)
    blocks = steps ÷ check.batch
    sums = map(_ -> Matrix{Float64}[], 1:4)
    for _ in 1:blocks
        run_block!(coarse_rngs, coarse, target, coarse_kernel, record, coarse_trace, 0, check.batch)
        run_block!(rngs, chains, target, fine_kernel, record, fine_trace, 0, check.batch)
        for (s, x) in zip(
                sums, (
                    coarse_trace.moments.sums, coarse_trace.moments.square_sums,
                    fine_trace.moments.sums, fine_trace.moments.square_sums,
                )
            )
            push!(s, chain_rows(x) ./ check.batch)
        end
    end
    return chains, map(stack, sums)
end

# The entries of the stacked values `x` as rows × chains on the host, array after array.
chain_rows(x) = reduce(vcat, map(a -> reshape(a, :, size(a, ndims(a))), leaves(float_copy(x))))

# The bias estimates of the coarse run from the moments of the coarse and fine runs, with the
# chains and blocks as units. The rows are the `d` coordinates followed by the directions of a
# low-rank inverse mass; the directions and `check.focus` form the focus group.
const BIAS_MARGIN_LEVEL = 0.01

function bias_estimates(coarse1, coarse2, fine1, fine2, check, d)
    units = size(fine1, 2) * size(fine1, 3)
    unit_rows(x) = reshape(x, size(x, 1), units)
    a1, a2, b1, b2 = map(unit_rows, (coarse1, coarse2, fine1, fine2))
    all(x -> all(isfinite, x), (a1, a2, b1, b2)) ||
        error("the coupled runs of the bias check reached non-finite positions")
    row_mean(x) = vec(sum(x; dims = 2)) ./ size(x, 2)
    row_se(x) = sqrt.(vec(sum(abs2, x .- row_mean(x); dims = 2)) ./ (size(x, 2) - 1) ./ size(x, 2))
    μ = row_mean(b1)
    v = row_mean(b2) .- μ .^ 2
    mean_difference = a1 .- b1
    second_difference = (a2 .- 2 .* μ .* a1) .- (b2 .- 2 .* μ .* b1)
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
    mean_bias = scale(row_mean(mean_difference), sqrt.(v))
    mean_se = scale(row_se(mean_difference), sqrt.(v))
    variance_bias = scale(row_mean(second_difference), v)
    variance_se = scale(row_se(second_difference), v)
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
