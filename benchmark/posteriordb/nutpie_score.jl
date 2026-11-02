# Scores the nutpie draws written by nutpie_run.py against the posteriordb reference.
#
#     julia --project=benchmark/posteriordb benchmark/posteriordb/nutpie_score.jl [posterior ...]
#
# Results go to benchmark/posteriordb/results/nutpie_summary.{csv,txt}.

include(joinpath(@__DIR__, "run.jl"))
using NPZ: npzread

const NUTPIE_SAMPLERS = ("nutpie_nuts", "nutpie_nuts_lowrank", "nutpie_walnuts", "nutpie_walnuts_lowrank")

function score_nutpie(pdb, name, sampler)
    post, problem = load_problem(pdb, name)
    ref_names, ref = reference_draws(post)
    result = npzread(joinpath(RESULTS_DIR, name, "nutpie", "$sampler.npz"))
    draws = result["draws"]
    size(draws)[1:2] == (N_CHAINS, N_DRAWS) ||
        error("$sampler on $name: expected $N_CHAINS × $N_DRAWS draws, got $(size(draws))")
    chains = [(; positions = permutedims(draws[c, :, :])) for c in 1:N_CHAINS]
    metrics = compare(constrained_draws(problem.model, chains, ref_names), ref)
    sampling_grads = sum(result["sampling_grads"])
    min_bulk = minimum(metrics.ess_bulk)
    flagged = [
        ref_names[k] for k in eachindex(ref_names)
            if abs(metrics.z_mean[k]) > Z_FLAG || abs(metrics.z_sd[k]) > Z_FLAG
    ]
    return (;
        posterior = name, sampler, max_abs_z_mean = maximum(abs, metrics.z_mean),
        max_abs_z_sd = maximum(abs, metrics.z_sd), max_rhat = maximum(metrics.rhat),
        min_ess_bulk = min_bulk, min_ess_tail = minimum(metrics.ess_tail),
        grads_per_draw = sampling_grads / (N_CHAINS * N_DRAWS),
        ess_per_1000_grads = 1000 * min_bulk / sampling_grads, sampling_grads,
        warmup_grads = sum(result["warmup_grads"]),
        failures = count(result["divergences"]) + count(result["irreversible"]),
        warmup_divergences = count(result["warmup_divergences"]),
        step_size = join_values(result["step_size"]), mean_depth = mean(result["depth"]),
        num_flagged = length(flagged), flagged = join(flagged, ' '), time = result["time"],
    )
end

const NUTPIE_COLUMNS = [
    :posterior, :sampler, :max_abs_z_mean, :max_abs_z_sd, :max_rhat, :min_ess_bulk,
    :min_ess_tail, :grads_per_draw, :ess_per_1000_grads, :sampling_grads, :warmup_grads,
    :failures, :warmup_divergences, :step_size, :mean_depth, :num_flagged, :flagged, :time,
]

function print_nutpie(io, rows)
    @printf(
        io, "%-40s %-24s %6s %6s %6s %7s %7s %7s %8s %8s %7s\n", "posterior", "sampler",
        "|z|mn", "|z|sd", "Rhat", "ESSbulk", "ESStail", "grad/dr", "ESS/1kgr", "failures",
        "flagged"
    )
    for r in rows
        @printf(
            io, "%-40s %-24s %6.2f %6.2f %6.3f %7.0f %7.0f %7.1f %8.2f %8d %7d\n",
            r.posterior, r.sampler, r.max_abs_z_mean, r.max_abs_z_sd, r.max_rhat,
            r.min_ess_bulk, r.min_ess_tail, r.grads_per_draw, r.ess_per_1000_grads,
            r.failures, r.num_flagged
        )
    end
    return
end

function main_nutpie(names)
    pdb = PosteriorDB.database()
    rows = [
        score_nutpie(pdb, name, sampler) for name in names for sampler in NUTPIE_SAMPLERS
            if isfile(joinpath(RESULTS_DIR, name, "nutpie", "$sampler.npz"))
    ]
    write_csv(joinpath(RESULTS_DIR, "nutpie_summary.csv"), rows, NUTPIE_COLUMNS)
    open(io -> print_nutpie(io, rows), joinpath(RESULTS_DIR, "nutpie_summary.txt"), "w")
    print_nutpie(stdout, rows)
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_nutpie(isempty(ARGS) ? DEFAULT_POSTERIORS : ARGS)
end
