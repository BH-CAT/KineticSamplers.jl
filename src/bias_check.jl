"""
    BiasCheck(; steps=2000, batch=250, ess=100, max_mean_bias=1/√ess,
              max_variance_bias=√(2/ess))

The settings of [`KineticSamplers.measure_bias`](@ref) and
[`KineticSamplers.tune_step_size`](@ref): coupled runs of `steps` steps in blocks of `batch`
steps, and the largest accepted bias of a monitored coordinate's mean, in its standard
deviations, and of its variance, relative to it. The default tolerances are the Monte Carlo
errors of a mean and of a variance (of a Gaussian) from `ess` independent draws, so a bias
within them is no larger than the noise of an estimate from that effective sample size.
"""
struct BiasCheck{T}
    steps::Int
    batch::Int
    max_mean_bias::T
    max_variance_bias::T
    function BiasCheck{T}(steps, batch, max_mean_bias, max_variance_bias) where {T}
        batch >= 1 || throw(ArgumentError("batch must be at least 1, got $batch"))
        steps >= 2batch && steps % batch == 0 || throw(
            ArgumentError(
                "steps must be a multiple of batch of at least 2 batches, got $steps and $batch"
            )
        )
        max_mean_bias > 0 ||
            throw(ArgumentError("max_mean_bias must be positive, got $max_mean_bias"))
        max_variance_bias > 0 ||
            throw(ArgumentError("max_variance_bias must be positive, got $max_variance_bias"))
        return new{T}(steps, batch, max_mean_bias, max_variance_bias)
    end
end

function BiasCheck(;
        steps = 2000, batch = 250, ess = 100, max_mean_bias = 1 / sqrt(ess),
        max_variance_bias = sqrt(2 / ess)
    )
    ess > 0 || throw(ArgumentError("ess must be positive, got $ess"))
    T = float(promote_type(typeof(max_mean_bias), typeof(max_variance_bias)))
    return BiasCheck{T}(steps, batch, max_mean_bias, max_variance_bias)
end

"""
    KineticSamplers.tune_step_size(rngs, target, alg::MCLMC, params, chains, check::BiasCheck;
                                   max_rounds=6, report=Returns(nothing))
        -> (params, chains, rounds)

`params` with one substep and its step size reduced until the bias of MCLMC in the monitored
coordinates of `chains` (see [`KineticSamplers.RecordMoments`](@ref)) is within the tolerances
of `check`. Each round is a [`KineticSamplers.measure_bias`](@ref) at the current step size `h`
and ends the tuning if every estimate is within its tolerance. Otherwise, with `r` the largest
ratio of an estimate to its tolerance, the next round runs at `h / min(√r, 2)`: the bias of a
second-order integrator scales with the square of its step, which reaches the tolerance at
`h / √r`, and that scaling holds only for small steps, so a round at most halves the step size.
The trajectory length and the inverse mass of `params` are kept. `report` is called with each
round as it ends; `rounds` holds them, each with its `step_size`. The chains continue from the
last round. If `max_rounds` rounds all exceed the tolerances, the tuning warns and returns the
step size the last round led to, whose bias it has not measured.
"""
function tune_step_size(
        rngs, target, alg::MCLMC, params, chains::Chains, check::BiasCheck; max_rounds = 6,
        report = Returns(nothing)
    )
    max_rounds >= 1 || throw(ArgumentError("max_rounds must be at least 1, got $max_rounds"))
    params = with_substeps(params, 1)
    rounds = NamedTuple[]
    for _ in 1:max_rounds
        chains, estimate = measure_bias(rngs, target, alg, params, chains, check)
        result = (; step_size = params.step_size, estimate...)
        push!(rounds, result)
        report(result)
        result.accepted && return params, chains, rounds
        params = IsokineticParameters(
            params.step_size / min(sqrt(result.ratio), 2), params.trajectory_length,
            params.inverse_mass
        )
    end
    @warn "the bias exceeds the tolerances of the bias check in all max_rounds = $max_rounds " *
        "rounds, the last at step size $(round(last(rounds).step_size; sigdigits = 4)); using " *
        "step size $(round(params.step_size; sigdigits = 4)), whose bias is not measured"
    return params, chains, rounds
end

"""
    KineticSamplers.measure_bias(rngs, target, alg::MCLMC, params, chains, check::BiasCheck;
                                 substeps=1) -> (chains, estimate)

The estimated bias of MCLMC in the monitored coordinates of `chains` (see
[`KineticSamplers.RecordMoments`](@ref)) with `substeps` substeps of `params`. It runs the
chains `check.steps` steps twice from the same states and generators, with `substeps` and with
`2substeps` substeps, and estimates the bias as 4/3 of the difference of the two runs' means and
second moments, since the bias of a second-order integrator scales with the square of its step.
The standard error of an estimate is the spread of the difference over chains and blocks of
`check.batch` steps. A coordinate whose twice standard error exceeds its tolerance is counted
as unresolved, since the check cannot tell its bias from noise.

`estimate` holds `substeps`; the largest ratio of an estimate to its tolerance (`ratio`) and
whether it is at most 1 (`accepted`); the estimates of the means and of the variances nearest
their tolerances (`worst_mean`, `worst_variance`: the monitored coordinate, the estimate and its
standard error); and the counts of unresolved coordinates (`unresolved_means`,
`unresolved_variances`). The chains continue from the run with `2substeps`, which advances
`rngs` and, as `run_block` does, runs in the memory of `chains`.
"""
function measure_bias(
        rngs, target, alg::MCLMC, params, chains::Chains, check::BiasCheck; substeps = 1
    )
    target = as_target(target)
    rngs = backend_rngs(target.backend, rngs)
    chains, moments = coupled_moments(rngs, target, alg, params, chains, substeps, check)
    return chains, (; substeps, bias_estimates(moments..., check)...)
end

with_substeps(params::IsokineticParameters, n) =
    IsokineticParameters(params.step_size, params.trajectory_length, params.inverse_mass, n)

# The monitored moments of each chain and block (`J × K × blocks`) of `check.steps` steps of
# `chains` with `n` substeps and of the same steps with `2n` substeps, from copies of the same
# generators, and the chains after the second.
function coupled_moments(rngs, target, alg, params, chains, n, check)
    coarse_rngs = map(copy, rngs)
    coarse = copy(chains)
    coarse_params, fine_params = with_substeps(params, n), with_substeps(params, 2n)
    recorder = RecordMoments()
    coarse_trace = fine_trace = nothing
    blocks = check.steps ÷ check.batch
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
# chains and blocks as units.
function bias_estimates(coarse1, coarse2, fine1, fine2, check)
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
    mean_bias = scale(row_mean(mean_difference), sqrt.(v))
    mean_se = scale(row_se(mean_difference), sqrt.(v))
    variance_bias = scale(row_mean(second_difference), v)
    variance_se = scale(row_se(second_difference), v)
    mean_ratio = abs.(mean_bias) ./ check.max_mean_bias
    variance_ratio = abs.(variance_bias) ./ check.max_variance_bias
    jm, jv = argmax(mean_ratio), argmax(variance_ratio)
    ratio = max(mean_ratio[jm], variance_ratio[jv])
    return (;
        ratio, accepted = ratio <= 1,
        unresolved_means = count(>(check.max_mean_bias), 2 .* mean_se),
        unresolved_variances = count(>(check.max_variance_bias), 2 .* variance_se),
        worst_mean = (; monitored = jm, bias = mean_bias[jm], se = mean_se[jm]),
        worst_variance = (; monitored = jv, bias = variance_bias[jv], se = variance_se[jv]),
    )
end
