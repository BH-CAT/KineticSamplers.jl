# Compares posteriordb reference draws with WALNUTS (with and without a relaxed opening phase of
# adaptation) and with AdvancedHMC's NUTS under Stan's windowed adaptation.
#
#     julia -t 8 --project=benchmark/posteriordb benchmark/posteriordb/run.jl [posterior ...]
#
# The posteriordb database is a Julia artifact that Pkg downloads on first use (about 64 MB).
# WALNUTS_PDB_SAMPLERS (comma-separated names from SAMPLERS) selects the samplers to run.
# Compiled Stan models go to $WALNUTS_PDB_CACHE (default ~/.cache/walnuts-posteriordb);
# results go to benchmark/posteriordb/results/.

using AbstractMCMC: AbstractMCMC
using AdvancedHMC: AdvancedHMC, DiagEuclideanMetric, GeneralisedNoUTurn, HMCKernel,
    HMCSampler, Hamiltonian, Leapfrog, MassMatrixAdaptor, MultinomialTS,
    StanHMCAdaptor, StepSizeAdaptor, Trajectory, find_good_stepsize
using BridgeStan: BridgeStan
using LogDensityProblems: LogDensityProblems
using MCMCDiagnosticTools: ess, mcse, rhat
using PosteriorDB: PosteriorDB
using Printf: @printf, @sprintf
using Random: Xoshiro
using StanLogDensityProblems: StanProblem
using Statistics: mean, std, var
using KineticSamplers: KineticSamplers

const DEFAULT_POSTERIORS = [
    "kidiq-kidscore_momiq",
    "dogs-dogs",
    "garch-garch11",
    "low_dim_gauss_mix-low_dim_gauss_mix",
    "sblrc-blr",
    "arK-arK",
    "mesquite-logmesquite",
    "eight_schools-eight_schools_noncentered",
    "nes2000-nes",
    "gp_pois_regr-gp_pois_regr",
    "diamonds-diamonds",
    "mcycle_gp-accel_gp",
]

const N_CHAINS = 4
const N_WARMUP = 1000
const N_DRAWS = 1000
const Z_FLAG = 4
const N_OPENING = 75
const ISOKINETIC_GRADS = 50_000
const SEED_OFFSET = parse(Int, get(ENV, "WALNUTS_PDB_SEED_OFFSET", "0"))
"""
A sampler that runs all chains together, as `f(problem, inits)`.
"""
struct Pooled{F}
    f::F
end

const SAMPLERS = (
    "walnuts" => (args...) -> run_walnuts(args...),
    "walnuts_relaxed" => (args...) -> run_walnuts(args...; opening = N_OPENING),
    "walnuts_relaxed90" =>
        (args...) -> run_walnuts(args...; opening = N_OPENING, target_accept = 0.9),
    "walnuts_relaxed95" =>
        (args...) -> run_walnuts(args...; opening = N_OPENING, target_accept = 0.95),
    "walnuts_da_gen" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        uturn = KineticSamplers.GeneralizedUTurn()
    ),
    "walnuts_da_gen_lowrank" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        uturn = KineticSamplers.GeneralizedUTurn(), low_rank = true
    ),
    "walnuts_da_gen_h8" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        uturn = KineticSamplers.GeneralizedUTurn(), max_step_halvings = 8
    ),
    "walnuts_da_gen_h10" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        uturn = KineticSamplers.GeneralizedUTurn(), max_step_halvings = 10
    ),
    "walnuts_da_gen_lowrank_h10" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        uturn = KineticSamplers.GeneralizedUTurn(), low_rank = true, max_step_halvings = 10
    ),
    "walnuts_defaults" => (args...) -> run_walnuts(args...; defaults = true),
    "walnuts_iso" => (args...) -> run_walnuts(args...; defaults = true, dynamics = KineticSamplers.IsokineticDynamics()),
    "walnuts_iso90" => (args...) -> run_walnuts(
        args...; defaults = true, dynamics = KineticSamplers.IsokineticDynamics(), target_accept = 0.9
    ),
    "walnuts_iso_h1" => (args...) -> run_walnuts(
        args...; defaults = true, dynamics = KineticSamplers.IsokineticDynamics(), max_step_halvings = 1
    ),
    "mams_autocorr" => (args...) -> run_isokinetic(args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.McLachlan())),
    "mams_autocorr_lowrank" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.McLachlan()), low_rank = true
    ),
    "mams_fixed" => (args...) -> run_isokinetic(args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.McLachlan()), trajectory = KineticSamplers.FixedTrajectory()),
    "mams_fixed_lowrank" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.McLachlan()), trajectory = KineticSamplers.FixedTrajectory(), low_rank = true
    ),
    "mclmc_autocorr" => (args...) -> run_isokinetic(args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.McLachlan())),
    "mclmc_autocorr_lowrank" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.McLachlan()), low_rank = true
    ),
    "mclmc_fixed" => (args...) -> run_isokinetic(args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.McLachlan()), trajectory = KineticSamplers.FixedTrajectory()),
    "mams_fixed_lowrank_leapfrog" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.Leapfrog()), trajectory = KineticSamplers.FixedTrajectory(),
        low_rank = true
    ),
    "mclmc_autocorr_lowrank_leapfrog" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.Leapfrog()), low_rank = true
    ),
    "mams_autocorr_lowrank_noopening" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.McLachlan()), low_rank = true, opening = 0
    ),
    "mclmc_autocorr_lowrank_noopening" => (args...) -> run_isokinetic(
        args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.McLachlan()), low_rank = true, opening = 0
    ),
    "walnuts_defaults_m1" => (args...) -> run_walnuts(
        args...; defaults = true, adapt_min_micro_steps = false
    ),
    "walnuts_da_mean" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        step_size_update = :transition, uturn = KineticSamplers.GeneralizedUTurn(), low_rank = true
    ),
    "walnuts_da_macro" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, step_size_rule = KineticSamplers.DualAveraging(),
        step_size_update = :macro_step, uturn = KineticSamplers.GeneralizedUTurn(), low_rank = true
    ),
    "walnuts_adam_macro" => (args...) -> run_walnuts(
        args...; opening = N_OPENING, uturn = KineticSamplers.GeneralizedUTurn(), low_rank = true
    ),
    "pooled_mclmc" => Pooled(
        (args...) -> run_pooled(
            args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.McLachlan()),
            num_warmup = 5000
        )
    ),
    "pooled_mclmc_halve1" => Pooled(
        (problem, inits) -> run_pooled(
            problem, inits; alg = total_error_mclmc(problem, KineticSamplers.McLachlan()),
            num_warmup = 5000
        )
    ),
    "pooled_mclmc_baoab" => Pooled(
        (problem, inits) -> run_pooled(
            problem, inits; alg = total_error_mclmc(problem, KineticSamplers.BAOAB()),
            num_warmup = 5000
        )
    ),
    "pooled_mclmc_baoab_nocap" => Pooled(
        (problem, inits) -> run_pooled(
            problem, inits; alg = total_error_mclmc(problem, KineticSamplers.BAOAB()),
            num_warmup = 5000, curvature_cap = false
        )
    ),
    "pooled_mclmc_nocap" => Pooled(
        (args...) -> run_pooled(
            args...; alg = KineticSamplers.MCLMC(; integrator = KineticSamplers.McLachlan()),
            num_warmup = 5000, curvature_cap = false
        )
    ),
    "pooled_mams" => Pooled(
        (args...) -> run_pooled(
            args...; alg = KineticSamplers.MAMS(; integrator = KineticSamplers.McLachlan()),
            num_warmup = 1000
        )
    ),
    "pooled_walnuts" => Pooled(
        (args...) -> run_pooled(args...; alg = KineticSamplers.WALNUTS(), num_warmup = N_WARMUP)
    ),
    "nuts" => (args...) -> run_nuts(args...),
)
const SELECTED_SAMPLERS = let selected = get(ENV, "WALNUTS_PDB_SAMPLERS", "")
    isempty(selected) ? SAMPLERS : Tuple(s => Dict(SAMPLERS)[s] for s in split(selected, ','))
end
const RESULTS_DIR = get(ENV, "WALNUTS_PDB_RESULTS", joinpath(@__DIR__, "results"))
const MODEL_CACHE = get(
    ENV, "WALNUTS_PDB_CACHE",
    joinpath(homedir(), ".cache", "walnuts-posteriordb")
)

"""
A log density that counts gradient evaluations and turns Stan errors into a log density of
`-Inf`, as Stan's samplers do.
"""
mutable struct CountedProblem{P}
    const problem::P
    num_grads::Int
    num_errors::Int
    first_error::String
end

CountedProblem(problem) = CountedProblem(problem, 0, 0, "")

LogDensityProblems.capabilities(::Type{<:CountedProblem}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(ℓ::CountedProblem) = LogDensityProblems.dimension(ℓ.problem)

function LogDensityProblems.logdensity(ℓ::CountedProblem, θ)
    return first(LogDensityProblems.logdensity_and_gradient(ℓ, θ))
end

function LogDensityProblems.logdensity_and_gradient(ℓ::CountedProblem, θ)
    ℓ.num_grads += 1
    try
        return LogDensityProblems.logdensity_and_gradient(ℓ.problem, θ)
    catch err
        err isa ErrorException || rethrow()
        ℓ.num_errors += 1
        isempty(ℓ.first_error) && (ℓ.first_error = err.msg)
        return -Inf, fill(NaN, length(θ))
    end
end

"""
A uniform(-2, 2) draw on the unconstrained scale with finite log density and gradient,
retried up to 100 times as in Stan.
"""
function initial_point(rng, problem)
    ℓ = CountedProblem(problem)
    d = LogDensityProblems.dimension(ℓ)
    for _ in 1:100
        θ = 4 .* rand(rng, d) .- 2
        logp, grad = LogDensityProblems.logdensity_and_gradient(ℓ, θ)
        isfinite(logp) && all(isfinite, grad) && return θ
    end
    error("no initial point with finite log density in 100 uniform(-2, 2) draws")
end

"""
MAMS or MCLMC tuned by `KineticSamplers.warmup` (1000 MAMS transitions or 5000 MCLMC steps), then
enough draws for about `ISOKINETIC_GRADS` sampling gradients per chain (1000 to 50,000 draws).
"""
function run_isokinetic(
        problem, θ0, chain; alg, trajectory = KineticSamplers.AutocorrelationTrajectory(),
        low_rank = false, opening = 75
    )
    rng = Xoshiro(SEED_OFFSET + chain)
    num_warmup = alg isa KineticSamplers.MAMS ? 1000 : 5000
    mass = low_rank ? KineticSamplers.LowRankMassAdaptation() : KineticSamplers.DiagonalMassAdaptation()
    adapt = KineticSamplers.IsokineticAdaptation(num_warmup; opening, trajectory, mass)
    ℓ = CountedProblem(problem)
    warmup_time = @elapsed begin
        state, params, traces = KineticSamplers.warmup(rng, ℓ, adapt, alg, copy(θ0))
    end
    warmup_calls = ℓ.num_grads
    warmup_grads = sum(sum(t.num_grads) for t in traces)
    grads_per_draw = KineticSamplers.gradients_per_step(alg) *
        (alg isa KineticSamplers.MAMS ? max(params.trajectory_length / params.step_size, 1) : 1)
    n = clamp(round(Int, ISOKINETIC_GRADS / grads_per_draw), 1000, 50_000)
    @info "chain $chain: step size $(params.step_size), trajectory length $(params.trajectory_length), $n draws"
    sampling_time = @elapsed begin
        trace = sample_chain(rng, ℓ, alg, params, state, n)
    end
    failed(t) = haskey(t, :leaf_failed) ? count(t.leaf_failed) :
        alg isa KineticSamplers.MAMS ? count(!, t.accepted) : count(t.diverged)
    return (;
        positions = trace.positions, warmup_time, sampling_time, warmup_grads,
        sampling_grads = sum(trace.num_grads), warmup_calls,
        sampling_calls = ℓ.num_grads - warmup_calls, ℓ.num_errors, ℓ.first_error,
        params.step_size, min_micro_steps = 1, mean_depth = 0.0,
        divergences = failed(trace), warmup_divergences = sum(failed(t) for t in traces),
        mean_accept = alg isa KineticSamplers.MAMS ? mean(trace.accept_prob) :
            var(trace.energy_error) / length(θ0),
    )
end

"""
WALNUTS with `KineticSamplers.init`'s defaults (unit inverse mass, step size 1) and `N_WARMUP`
adaptation iterations, the first `opening` of them relaxed; `step_size_rule` is an
Optimisers.jl rule, and `low_rank` adapts a low-rank inverse mass. With `defaults`, the
package's `WALNUTS()` and `WalnutsAdaptation(N_WARMUP)` instead.
"""
function run_walnuts(
        problem, θ0, chain; opening = 0, target_accept = 0.8,
        step_size_rule = KineticSamplers.walnutpie_step_size_rule(),
        step_size_update = KineticSamplers.default_step_size_update(step_size_rule),
        low_rank = false, uturn = KineticSamplers.EndpointUTurn(), max_step_halvings = 5,
        defaults = false, adapt_min_micro_steps = true,
        dynamics = KineticSamplers.EuclideanDynamics()
    )
    rng = Xoshiro(SEED_OFFSET + chain)
    alg = defaults ? KineticSamplers.WALNUTS(; dynamics, max_step_halvings) :
        KineticSamplers.WALNUTS(; uturn, max_step_halvings, dynamics)
    adapt = defaults ?
        KineticSamplers.WalnutsAdaptation(N_WARMUP; adapt_min_micro_steps, target_accept) :
        KineticSamplers.WalnutsAdaptation(
            N_WARMUP; target_accept, step_size_rule, step_size_update, opening,
            mass = low_rank ? KineticSamplers.LowRankMassAdaptation() :
            KineticSamplers.DiagonalMassAdaptation()
        )
    ℓ = CountedProblem(problem)
    warmup_time = @elapsed begin
        h0 = dynamics isa KineticSamplers.IsokineticDynamics ? sqrt(length(θ0)) : 1.0
        astate, wtrace = KineticSamplers.run(
            rng, ℓ, adapt, alg,
            KineticSamplers.init(rng, ℓ, adapt, alg, copy(θ0); step_size = h0), N_WARMUP
        )
    end
    @info "chain $chain step size: warmup max $(maximum(wtrace.step_size)), final $(KineticSamplers.parameters(adapt, astate).step_size)"
    warmup_grads = sum(wtrace.num_grads)
    warmup_leaf_failures = sum(wtrace.leaf_failed)
    warmup_calls = ℓ.num_grads
    params = KineticSamplers.parameters(adapt, astate)
    sampling_time = @elapsed begin
        trace = sample_chain(rng, ℓ, alg, params, astate.state, N_DRAWS)
    end
    return (;
        positions = trace.positions, warmup_time, sampling_time, warmup_grads,
        sampling_grads = sum(trace.num_grads), warmup_calls,
        sampling_calls = ℓ.num_grads - warmup_calls, ℓ.num_errors, ℓ.first_error,
        params.step_size, params.min_micro_steps, mean_depth = mean(trace.depth),
        leaf_failures = sum(trace.leaf_failed), warmup_leaf_failures,
        mean_accept = mean(trace.accept_stat),
    )
end

function run_nuts(problem, θ0, chain)
    rng = Xoshiro(SEED_OFFSET + chain)
    ℓ = CountedProblem(problem)
    model = AbstractMCMC.LogDensityModel(ℓ)
    d = LogDensityProblems.dimension(ℓ)
    positions = similar(θ0, d, N_DRAWS)
    stats = Vector{NamedTuple}(undef, N_WARMUP + N_DRAWS)
    warmup_time = @elapsed begin
        metric = DiagEuclideanMetric(d)
        ϵ = find_good_stepsize(rng, Hamiltonian(metric, ℓ), θ0)
        integrator = Leapfrog(ϵ)
        kernel = HMCKernel(Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn(; max_depth = 10)))
        adaptor = StanHMCAdaptor(MassMatrixAdaptor(metric), StepSizeAdaptor(0.8, integrator))
        sampler = HMCSampler(kernel, metric, adaptor)
        t, state = AbstractMCMC.step(
            rng, model, sampler; initial_params = copy(θ0),
            n_adapts = N_WARMUP
        )
        stats[1] = t.stat
        for i in 2:N_WARMUP
            t, state = AbstractMCMC.step(rng, model, sampler, state; n_adapts = N_WARMUP)
            stats[i] = t.stat
        end
    end
    warmup_calls = ℓ.num_grads
    sampling_time = @elapsed for i in 1:N_DRAWS
        t, state = AbstractMCMC.step(rng, model, sampler, state; n_adapts = N_WARMUP)
        stats[N_WARMUP + i] = t.stat
        positions[:, i] = t.z.θ
    end
    all(s.is_adapt for s in stats[1:N_WARMUP]) && !any(s.is_adapt for s in stats[(N_WARMUP + 1):end]) ||
        error("NUTS adaptation did not stop after exactly $N_WARMUP iterations")
    warmup, sampling = stats[1:N_WARMUP], stats[(N_WARMUP + 1):end]
    return (;
        positions, warmup_time, sampling_time,
        warmup_grads = sum(s.n_steps for s in warmup),
        sampling_grads = sum(s.n_steps for s in sampling),
        warmup_calls, sampling_calls = ℓ.num_grads - warmup_calls,
        ℓ.num_errors, ℓ.first_error, step_size = only(unique(s.step_size for s in sampling)),
        mean_depth = mean(s.tree_depth for s in sampling),
        divergences = count(s.numerical_error for s in sampling),
        warmup_divergences = count(s.numerical_error for s in warmup),
        mean_accept = mean(s.acceptance_rate for s in sampling),
    )
end

# MCLMC with `integrator` that halves a step whose energy error exceeds 1 in total, not per √d.
total_error_mclmc(problem, integrator) = KineticSamplers.MCLMC(;
    integrator, max_error = min(1 / sqrt(LogDensityProblems.dimension(problem)), 0.25)
)

"""
MAMS, MCLMC or WALNUTS with one set of parameters for all `N_CHAINS` chains, tuned by
`KineticSamplers.warmup` with `PooledAdaptation(num_warmup)` steps per chain, then `N_DRAWS`
WALNUTS draws or about `ISOKINETIC_GRADS` sampling gradients per chain (1000 to 50,000 draws)
for MAMS and MCLMC. The chains step in turn on one thread, so each chain is given a share of
the total time.
"""
function run_pooled(problem, inits; alg, num_warmup, curvature_cap = nothing)
    rngs = [Xoshiro(SEED_OFFSET + chain) for chain in 1:N_CHAINS]
    adapt = KineticSamplers.PooledAdaptation(num_warmup; curvature_cap)
    ℓ = CountedProblem(problem)
    warmup_time = @elapsed begin
        chains, params, history = KineticSamplers.warmup(rngs, ℓ, adapt, alg, reduce(hcat, inits))
    end
    warmup_calls = ℓ.num_grads
    walnuts = alg isa KineticSamplers.WALNUTS
    n = if walnuts
        N_DRAWS
    else
        grads_per_draw = KineticSamplers.gradients_per_step(alg) *
            (alg isa KineticSamplers.MAMS ? max(params.trajectory_length / params.step_size, 1) : 1)
        clamp(round(Int, ISOKINETIC_GRADS / grads_per_draw), 1000, 50_000)
    end
    @info "pooled $(nameof(typeof(alg))): step size $(params.step_size), $(count(history.refit)) refits, $n draws"
    sampling_time = @elapsed begin
        recorded = KineticSamplers.run!(rngs, ℓ, KineticSamplers.KineticKernel(alg, params), chains, n)
        trace = (; recorded.positions, recorded.stats...)
    end
    sampling_calls = ℓ.num_grads - warmup_calls
    haskey(trace, :step_halvings) && @info @sprintf(
        "sampling: %.3g of the steps halved, %d divergent", mean(trace.step_halvings .> 0),
        count(trace.diverged)
    )
    failed = walnuts ? trace.leaf_failed :
        alg isa KineticSamplers.MAMS ? .!trace.accepted : trace.diverged
    return map(1:N_CHAINS) do k
        (;
            positions = trace.positions[:, :, k], warmup_time = warmup_time / N_CHAINS,
            sampling_time = sampling_time / N_CHAINS, warmup_grads = warmup_calls / N_CHAINS,
            sampling_grads = sum(trace.num_grads[:, k]), warmup_calls = warmup_calls / N_CHAINS,
            sampling_calls = sampling_calls / N_CHAINS, num_errors = ℓ.num_errors / N_CHAINS,
            ℓ.first_error, params.step_size, min_micro_steps = 1,
            mean_depth = walnuts ? mean(trace.depth[:, k]) : 0.0,
            divergences = count(failed[:, k]), warmup_divergences = missing,
            mean_accept = walnuts ? mean(trace.accept_stat[:, k]) :
                alg isa KineticSamplers.MAMS ? mean(trace.accept_prob[:, k]) :
                var(trace.energy_error[:, k]) / size(trace.positions, 1),
        )
    end
end

run_chains(sampler::Pooled, problem, inits) = sampler.f(problem, inits)

function run_chains(f, problem, inits)
    tasks = [Threads.@spawn f(problem, inits[chain], chain) for chain in 1:N_CHAINS]
    return fetch.(tasks)
end

"""
The posteriordb name of a BridgeStan parameter name: `theta.1.2` is `theta[1,2]`.
"""
function posteriordb_name(name)
    occursin(':', name) && error("tuple parameter $name is not supported")
    base, indices... = split(name, '.')
    return isempty(indices) ? String(base) : "$base[$(join(indices, ','))]"
end

"""
The smallest set of Stan outputs (parameters, then transformed parameters, then generated
quantities) that contains every name in `ref_names`.
"""
function constrain_options(model, ref_names)
    for (include_tp, include_gq) in ((false, false), (true, false), (true, true))
        names = posteriordb_name.(BridgeStan.param_names(model; include_tp, include_gq))
        allunique(names) || error("BridgeStan parameter names are not unique: $names")
        if ref_names ⊆ names
            return (; include_tp, include_gq, columns = indexin(ref_names, names))
        end
    end
    names = posteriordb_name.(BridgeStan.param_names(model; include_tp = true, include_gq = true))
    error("reference parameters missing from the Stan model: $(setdiff(ref_names, names))")
end

"""
Constrained draws as a `(draws, chains, parameters)` array whose parameters are the reference
parameters, in order.
"""
function constrained_draws(model, chains, ref_names)
    (; include_tp, include_gq, columns) = constrain_options(model, ref_names)
    n = used_draws(chains)
    draws = Array{Float64}(undef, n, N_CHAINS, length(ref_names))
    for (c, chain) in pairs(chains), i in 1:n
        rng = include_gq ? BridgeStan.StanRNG(model, 1000 * c + i) : nothing
        values = BridgeStan.param_constrain(
            model, chain.positions[:, i]; include_tp, include_gq,
            rng
        )
        draws[i, c, :] = values[columns]
    end
    return draws
end

function reference_draws(post)
    ref = PosteriorDB.load(PosteriorDB.reference_posterior(post))
    names = collect(String, keys(first(ref)))
    all(collect(keys(r)) == names for r in ref) ||
        error("reference chains do not share parameter names")
    n = length(first(values(first(ref))))
    draws = Array{Float64}(undef, n, length(ref), length(names))
    for (c, chain) in pairs(ref), (k, name) in pairs(names)
        length(chain[name]) == n || error("reference chains have different lengths")
        draws[:, c, k] = chain[name]
    end
    return names, draws
end

is_walnuts(sampler) = startswith(sampler, "walnuts")

pooled(f, draws) = [f(vec(view(draws, :, :, k))) for k in axes(draws, 3)]

"""
z-scores of each parameter's mean and standard deviation against the reference, using the
Monte Carlo standard errors of both.
"""
function compare(draws, ref)
    z_mean = (pooled(mean, draws) .- pooled(mean, ref)) ./
        sqrt.(mcse(draws; kind = mean) .^ 2 .+ mcse(ref; kind = mean) .^ 2)
    z_sd = (pooled(std, draws) .- pooled(std, ref)) ./
        sqrt.(mcse(draws; kind = std) .^ 2 .+ mcse(ref; kind = std) .^ 2)
    all(isfinite, z_mean) && all(isfinite, z_sd) ||
        error("non-finite z-scores; check for constant parameters or non-finite draws")
    return (;
        z_mean, z_sd, rhat = rhat(draws), ess_bulk = ess(draws; kind = :bulk),
        ess_tail = ess(draws; kind = :tail),
    )
end

first_nonempty(strings) = something(Iterators.filter(!isempty, strings)..., "")

join_values(xs) = join((x isa AbstractFloat ? @sprintf("%.4g", x) : string(x) for x in xs), ';')

# Chains can differ in length; every chain contributes as many draws as the shortest.
used_draws(chains) = minimum(size(c.positions, 2) for c in chains)

function summarize(name, sampler, dim, names, chains, metrics)
    n = used_draws(chains)
    sampling_grads = sum(c.sampling_grads * n / size(c.positions, 2) for c in chains)
    flagged = [
        @sprintf("%s(z_mean=%.2f,z_sd=%.2f)", names[k], metrics.z_mean[k], metrics.z_sd[k])
            for k in eachindex(names)
            if abs(metrics.z_mean[k]) > Z_FLAG || abs(metrics.z_sd[k]) > Z_FLAG
    ]
    min_bulk = minimum(metrics.ess_bulk)
    row = (;
        posterior = name, sampler, status = "ok", dim, num_params = length(names),
        max_abs_z_mean = maximum(abs, metrics.z_mean), max_abs_z_sd = maximum(abs, metrics.z_sd),
        num_flagged = length(flagged), max_rhat = maximum(metrics.rhat), min_ess_bulk = min_bulk,
        min_ess_tail = minimum(metrics.ess_tail),
        grads_per_draw = sampling_grads / (n * length(chains)),
        ess_per_1000_grads = 1000 * min_bulk / sampling_grads, sampling_grads,
        warmup_grads = sum(c.warmup_grads for c in chains),
        sampling_calls = sum(c.sampling_calls for c in chains),
        warmup_calls = sum(c.warmup_calls for c in chains),
        warmup_time = sum(c.warmup_time for c in chains),
        sampling_time = sum(c.sampling_time for c in chains),
        step_size = join_values(c.step_size for c in chains),
        min_micro_steps = is_walnuts(sampler) ? join_values(c.min_micro_steps for c in chains) : "",
        mean_depth = mean(c.mean_depth for c in chains),
        mean_accept = mean(c.mean_accept for c in chains),
        failures = is_walnuts(sampler) ? sum(c.leaf_failures for c in chains) :
            sum(c.divergences for c in chains),
        warmup_failures = is_walnuts(sampler) ? sum(c.warmup_leaf_failures for c in chains) :
            sum(c.warmup_divergences for c in chains),
        logdensity_errors = sum(c.num_errors for c in chains),
        first_logdensity_error = first_nonempty(c.first_error for c in chains),
        flagged = join(flagged, ' '), error = "",
    )
    return row
end

failed_row(name, sampler, err) = (;
    posterior = name, sampler, status = "error",
    error = sprint(showerror, err),
)

csv_field(x::AbstractString) = '"' * replace(x, '"' => "\"\"", '\n' => ' ') * '"'
csv_field(x::AbstractFloat) = @sprintf("%.6g", x)
csv_field(x) = string(x)

function write_csv(path, rows, columns)
    return open(path, "w") do io
        println(io, join(columns, ','))
        for row in rows
            println(io, join((csv_field(get(row, c, "")) for c in columns), ','))
        end
    end
end

function write_param_csv(path, names, results)
    columns = [:sampler, :param, :z_mean, :z_sd, :rhat, :ess_bulk, :ess_tail]
    rows = [
        (;
            sampler, param = names[k], z_mean = m.z_mean[k], z_sd = m.z_sd[k], rhat = m.rhat[k],
            ess_bulk = m.ess_bulk[k], ess_tail = m.ess_tail[k],
        )
            for (sampler, m) in results for k in eachindex(names)
    ]
    return write_csv(path, rows, columns)
end

function write_draws_csv(path, names, draws)
    return open(path, "w") do io
        println(io, join(["chain"; "draw"; csv_field.(names)], ','))
        for c in axes(draws, 2), i in axes(draws, 1)
            println(io, join([string(c); string(i); csv_field.(draws[i, c, :])], ','))
        end
    end
end

function load_problem(pdb, name)
    post = PosteriorDB.posterior(pdb, name)
    dir = mkpath(joinpath(MODEL_CACHE, PosteriorDB.name(PosteriorDB.model(post))))
    problem = StanProblem(post, dir; make_args = ["STAN_THREADS=true"], warn = false)
    return post, problem
end

function run_posterior(pdb, name)
    post, problem = load_problem(pdb, name)
    ref_names, ref = reference_draws(post)
    dim = LogDensityProblems.dimension(problem)
    inits = [initial_point(Xoshiro(10_000 + SEED_OFFSET + chain), problem) for chain in 1:N_CHAINS]
    outdir = mkpath(joinpath(RESULTS_DIR, name))
    write(joinpath(outdir, "data.json"), PosteriorDB.load(PosteriorDB.dataset(post), String))
    rows, metrics = NamedTuple[], Pair{String, Any}[]
    for (sampler, f) in SELECTED_SAMPLERS
        try
            @info "Running $sampler on $name (dimension $dim)"
            chains = run_chains(f, problem, inits)
            draws = constrained_draws(problem.model, chains, ref_names)
            m = compare(draws, ref)
            write_draws_csv(joinpath(outdir, "draws_$sampler.csv"), ref_names, draws)
            push!(metrics, sampler => m)
            push!(rows, summarize(name, sampler, dim, ref_names, chains, m))
        catch err
            err isa InterruptException && rethrow()
            @error "$sampler failed on $name" exception = (err, catch_backtrace())
            push!(rows, failed_row(name, sampler, err))
        end
    end
    isempty(metrics) || write_param_csv(joinpath(outdir, "params.csv"), ref_names, metrics)
    return rows
end

"""
    sample_chain(rng, ℓ, alg, params, state, n)

The positions and stats of `n` transitions of `alg` with `params` from the warmed-up `state`
of one chain, whose log density is a number, in one named tuple.
"""
function sample_chain(rng, ℓ, alg, params, state, n)
    leaves = map(x -> x isa Number ? fill(x) : copy(x), KineticSamplers.leaves(state))
    chain = KineticSamplers.rebuild_from(state, leaves)
    recorded = KineticSamplers.run!(rng, ℓ, KineticSamplers.KineticKernel(alg, params), chain, n)
    return (; recorded.positions, recorded.stats...)
end

"""
Short runs of both samplers on the first posterior, so that the timed runs exclude Julia's
compilation.
"""
function precompile_samplers(pdb, name)
    _, problem = load_problem(pdb, name)
    θ0 = initial_point(Xoshiro(0), problem)
    alg, adapt = KineticSamplers.WALNUTS(), KineticSamplers.WalnutsAdaptation(4; opening = 2)
    ℓ = CountedProblem(problem)
    astate, _ = KineticSamplers.run(
        Xoshiro(0), ℓ, adapt, alg, KineticSamplers.init(Xoshiro(0), ℓ, adapt, alg, θ0), 4
    )
    sample_chain(Xoshiro(0), ℓ, alg, KineticSamplers.parameters(adapt, astate), astate.state, 2)
    metric = DiagEuclideanMetric(length(θ0))
    integrator = Leapfrog(find_good_stepsize(Xoshiro(0), Hamiltonian(metric, ℓ), θ0))
    kernel = HMCKernel(Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn(; max_depth = 10)))
    sampler = HMCSampler(
        kernel, metric,
        StanHMCAdaptor(MassMatrixAdaptor(metric), StepSizeAdaptor(0.8, integrator))
    )
    model = AbstractMCMC.LogDensityModel(ℓ)
    _, state = AbstractMCMC.step(Xoshiro(0), model, sampler; initial_params = θ0, n_adapts = 2)
    AbstractMCMC.step(Xoshiro(0), model, sampler, state; n_adapts = 2)
    return nothing
end

const SUMMARY_COLUMNS = [
    :posterior, :sampler, :status, :dim, :num_params, :max_abs_z_mean,
    :max_abs_z_sd, :num_flagged, :max_rhat, :min_ess_bulk, :min_ess_tail,
    :grads_per_draw, :ess_per_1000_grads, :sampling_grads, :warmup_grads,
    :sampling_calls, :warmup_calls, :warmup_time, :sampling_time,
    :step_size, :min_micro_steps, :mean_depth, :mean_accept, :failures,
    :warmup_failures, :logdensity_errors, :first_logdensity_error,
    :flagged, :error,
]

function print_summary(io, rows)
    @printf(
        io, "%-40s %-14s %6s %6s %6s %7s %7s %7s %8s %8s %8s %9s\n", "posterior", "sampler",
        "|z|mn", "|z|sd", "Rhat", "ESSbulk", "ESStail", "grad/dr", "ESS/1kgr", "failures",
        "sample s", "flagged"
    )
    for r in rows
        if r.status != "ok"
            @printf(
                io, "%-40s %-14s ERROR: %s\n", r.posterior, r.sampler,
                first(split(r.error, '\n'))
            )
            continue
        end
        @printf(
            io, "%-40s %-14s %6.2f %6.2f %6.3f %7.0f %7.0f %7.1f %8.2f %8d %8.1f %9d\n",
            r.posterior, r.sampler, r.max_abs_z_mean, r.max_abs_z_sd, r.max_rhat,
            r.min_ess_bulk, r.min_ess_tail, r.grads_per_draw, r.ess_per_1000_grads,
            r.failures, r.sampling_time, r.num_flagged
        )
    end
    return
end

function main(names)
    Threads.nthreads() >= N_CHAINS ||
        @warn "Running $N_CHAINS chains on $(Threads.nthreads()) threads"
    pdb = PosteriorDB.database()
    precompile_samplers(pdb, first(names))
    mkpath(RESULTS_DIR)
    rows = NamedTuple[]
    for name in names
        try
            append!(rows, run_posterior(pdb, name))
        catch err
            err isa InterruptException && rethrow()
            @error "failed to set up $name" exception = (err, catch_backtrace())
            append!(rows, [failed_row(name, sampler, err) for sampler in first.(SELECTED_SAMPLERS)])
        end
        write_csv(joinpath(RESULTS_DIR, "summary.csv"), rows, SUMMARY_COLUMNS)
        open(io -> print_summary(io, rows), joinpath(RESULTS_DIR, "summary.txt"), "w")
    end
    print_summary(stdout, rows)
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(isempty(ARGS) ? DEFAULT_POSTERIORS : ARGS)
end
