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

The coordinates `focus` and the directions of a low-rank inverse mass form a second group, with
the tolerances `focus_mean_bias` and `focus_variance_bias`, by default the Monte Carlo errors at
`focus_ess`. A tighter tolerance there suits the few quantities, such as hyperparameters and the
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
    KineticSamplers.tune_step_size(rngs, target, alg::MCLMC, params, chains, check::BiasCheck;
                                   max_rounds=6, max_total_steps=nothing,
                                   report=Returns(nothing))
        -> (params, chains, rounds)

`params` with one substep and its step size reduced until the bias of MCLMC in the monitored
coordinates of `chains` (see [`KineticSamplers.RecordMoments`](@ref)) is within the tolerances
of `check`. Each round is a [`KineticSamplers.measure_bias`](@ref) at the current step size `h`
and run length. A round that rejects `h`, with `r` the smallest ratio its clear excess allows
(see `measure_bias`), leads to a round at `h / min(√r, 4)`: the bias of a second-order
integrator scales with the square of its step, which reaches the tolerance at `h / √r`, and that
scaling holds only for small steps, so a round at most quarters the step size. A round that can
neither accept nor reject `h` leads to a round at `h` with coupled runs twice as long, up to
`check.max_steps`; at that length an undecided round accepts `h` with a warning, since no
estimate exceeds its tolerance clearly. Its point estimates do not cut the step size: an
unresolved estimate is mostly the noise of coupled runs that drift apart along slow directions,
and that noise grows as the step size shrinks. The trajectory length and the
inverse mass of `params` are kept. `report` is called with each round as it ends; `rounds`
holds them, each with its `step_size` and `steps`. The chains continue from the last round. If
`max_rounds` rounds end without accepting a step size, or the next round would take the coupled
runs past `max_total_steps` steps per chain in all (each coupled step runs three integrator
steps, one with one substep and two with two, so it costs three times the gradients of a
sampling step), the tuning warns and returns the step size the last round led
to, whose bias it has not measured. The first round always runs.
"""
function tune_step_size(
        rngs, target, alg::MCLMC, params, chains::Chains, check::BiasCheck; max_rounds = 6,
        max_total_steps = nothing, report = Returns(nothing)
    )
    max_rounds >= 1 || throw(ArgumentError("max_rounds must be at least 1, got $max_rounds"))
    isnothing(max_total_steps) || max_total_steps > 0 || throw(
        ArgumentError("max_total_steps must be positive or nothing, got $max_total_steps")
    )
    params = with_substeps(params, 1)
    rounds = NamedTuple[]
    steps = check.steps
    spent = 0
    for _ in 1:max_rounds
        if !isempty(rounds) && !isnothing(max_total_steps) && spent + steps > max_total_steps
            @warn "the bias check stops at its budget of $max_total_steps coupled steps per " *
                "chain after $(length(rounds)) rounds, the last at step size " *
                "$(round(last(rounds).step_size; sigdigits = 4)); using step size " *
                "$(round(params.step_size; sigdigits = 4)), whose bias is not measured"
            return params, chains, rounds
        end
        chains, estimate = measure_bias(rngs, target, alg, params, chains, check; steps)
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
            return params, chains, rounds
        end
        steps = next.steps
        params = IsokineticParameters(
            params.step_size / next.divisor, params.trajectory_length, params.inverse_mass
        )
    end
    @warn "the bias check accepts no step size in max_rounds = $max_rounds rounds, the last " *
        "at step size $(round(last(rounds).step_size; sigdigits = 4)); using step size " *
        "$(round(params.step_size; sigdigits = 4)), whose bias is not measured"
    return params, chains, rounds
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
    KineticSamplers.measure_bias(rngs, target, alg::MCLMC, params, chains, check::BiasCheck;
                                 substeps=1, steps=check.steps) -> (chains, estimate)

The estimated bias of MCLMC in the monitored coordinates of `chains` (see
[`KineticSamplers.RecordMoments`](@ref)) with `substeps` substeps of `params`. It runs the
chains `steps` steps twice from the same states and generators, with `substeps` and with
`2substeps` substeps, and estimates the bias as 4/3 of the difference of the two runs' means and
second moments, since the bias of a second-order integrator scales with the square of its step.
The standard error of an estimate is the spread of the difference over chains and blocks of
`check.batch` steps.

Each estimate is judged against the tolerance of its group (see [`BiasCheck`](@ref)) with a
margin of `z` standard errors, `z = √(2 log(n / 0.01))` for a group of `n` estimates, which the
largest of `n` standard normal draws exceeds with probability below 1%, so that noise alone
rarely puts an estimate beyond its margin. The standard errors are near normal only with enough
chains and blocks; the default `BiasCheck` has 8 blocks per chain. An estimate whose margin exceeds its tolerance is unresolved; one that
exceeds its tolerance by more than its margin is a clear excess. The check rejects the step size
if any estimate is a clear excess, and accepts it if every estimate is resolved and within its
tolerance; otherwise it does neither.

`estimate` holds `substeps`; the largest ratio of an estimate to its tolerance (`ratio`); the
largest ratio by which an estimate less its margin exceeds its tolerance (`excess`); whether the
check accepts (`accepted`) or rejects (`rejected`); the estimates of the means and of the
variances nearest their tolerances (`worst_mean`, `worst_variance`: the monitored coordinate,
the estimate, its standard error and its tolerance); and the counts of unresolved estimates
(`unresolved_means`, `unresolved_variances`). The chains continue from the run with
`2substeps`, which advances `rngs` and, as `run_block` does, runs in the memory of `chains`.
"""
function measure_bias(
        rngs, target, alg::MCLMC, params, chains::Chains, check::BiasCheck; substeps = 1,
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
    d = size(chains.state.θ, 1)
    return chains, (; substeps, bias_estimates(moments..., check, d)...)
end

with_substeps(params::IsokineticParameters, n) =
    IsokineticParameters(params.step_size, params.trajectory_length, params.inverse_mass, n)

# The monitored moments of each chain and block (`J × K × blocks`) of `steps` steps of
# `chains` with `n` substeps and of the same steps with `2n` substeps, from copies of the same
# generators, and the chains after the second.
function coupled_moments(rngs, target, alg, params, chains, n, check, steps)
    coarse_rngs = map(copy, rngs)
    coarse = copy(chains)
    coarse_params, fine_params = with_substeps(params, n), with_substeps(params, 2n)
    recorder = RecordMoments()
    coarse_trace = fine_trace = nothing
    blocks = steps ÷ check.batch
    sums = map(_ -> Array{Float64, 3}[], 1:4)
    for _ in 1:blocks
        coarse, coarse_trace = run_block(
            coarse_rngs, target, alg, coarse_params, coarse, coarse_trace, check.batch, recorder
        )
        chains, fine_trace = run_block(
            rngs, target, alg, fine_params, chains, fine_trace, check.batch, recorder
        )
        for (s, x) in zip(
                sums, (
                    coarse_trace.moment_sums, coarse_trace.square_sums,
                    fine_trace.moment_sums, fine_trace.square_sums,
                )
            )
            push!(s, reshape(Array{Float64}(x) ./ check.batch, size(x)..., 1))
        end
    end
    return chains, map(s -> reduce((a, b) -> cat(a, b; dims = 3), s), sums)
end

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
