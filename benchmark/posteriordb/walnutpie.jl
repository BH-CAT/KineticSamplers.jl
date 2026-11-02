# Runs walnutpie's `stan_cli` example (adaptive WALNUTS in C++) on the posteriors of run.jl,
# with the same chains, warmup and draws, and scores its draws against the reference.
#
#     WALNUTPIE_STAN_CLI=/path/to/stan_cli julia --project=benchmark/posteriordb \
#         benchmark/posteriordb/walnutpie.jl [posterior ...]
#
# Results go to benchmark/posteriordb/results/walnutpie_summary.{csv,txt}.

include(joinpath(@__DIR__, "run.jl"))

const STAN_CLI = get(ENV, "WALNUTPIE_STAN_CLI") do
    error("set WALNUTPIE_STAN_CLI to the path of walnutpie's examples/stan_cli")
end
const MAX_DOUBLINGS = 10

function model_library(dir)
    libraries = filter(endswith("_model.so"), readdir(dir; join = true))
    length(libraries) == 1 || error("expected one compiled model in $dir, found $libraries")
    return only(libraries)
end

"""
Gradient calls that `stan_cli` reports for warmup and for sampling, in that order.
"""
function gradient_calls(output)
    calls = [parse(Int, m.captures[1]) for m in eachmatch(r"logp_grad calls: (\d+)", output)]
    length(calls) == 2 || error("expected two gradient-call counts in stan_cli output:\n$output")
    return calls
end

function read_draws(path, ref_names)
    lines = readlines(path)
    names = posteriordb_name.(split(first(lines), ','))
    columns = indexin(ref_names, names)
    any(isnothing, columns) &&
        error("reference parameters missing from stan_cli output: $(ref_names[isnothing.(columns)])")
    rows = [parse.(Float64, split(line, ',')) for line in lines[2:end]]
    length(rows) == N_DRAWS || error("stan_cli wrote $(length(rows)) draws, expected $N_DRAWS")
    return [row[c] for row in rows, c in columns]
end

function run_walnutpie(pdb, name)
    post, _ = load_problem(pdb, name)
    library = model_library(joinpath(MODEL_CACHE, PosteriorDB.name(PosteriorDB.model(post))))
    ref_names, ref = reference_draws(post)
    dir = mkpath(joinpath(RESULTS_DIR, name, "walnutpie"))
    data = joinpath(dir, "data.json")
    write(data, PosteriorDB.load(PosteriorDB.dataset(post), String))
    chains = Vector{Any}(undef, N_CHAINS)
    @sync for c in 1:N_CHAINS
        Threads.@spawn begin
            out = joinpath(dir, "chain$c.csv")
            rm(out; force = true)
            cmd = `$STAN_CLI --seed $c --warmup $N_WARMUP --samples $N_DRAWS
                   --max-trajectory-doublings $MAX_DOUBLINGS --output $out $library $data`
            time = @elapsed output = read(cmd, String)
            warmup_calls, sampling_calls = gradient_calls(output)
            chains[c] = (; draws = read_draws(out, ref_names), warmup_calls, sampling_calls, time)
        end
    end
    draws = Array{Float64}(undef, N_DRAWS, N_CHAINS, length(ref_names))
    for (c, chain) in pairs(chains)
        draws[:, c, :] = chain.draws
    end
    metrics = compare(draws, ref)
    sampling_calls = sum(c.sampling_calls for c in chains)
    min_bulk = minimum(metrics.ess_bulk)
    flagged = [
        ref_names[k] for k in eachindex(ref_names)
            if abs(metrics.z_mean[k]) > Z_FLAG || abs(metrics.z_sd[k]) > Z_FLAG
    ]
    return (;
        posterior = name, sampler = "walnutpie", max_abs_z_mean = maximum(abs, metrics.z_mean),
        max_abs_z_sd = maximum(abs, metrics.z_sd), max_rhat = maximum(metrics.rhat),
        min_ess_bulk = min_bulk, min_ess_tail = minimum(metrics.ess_tail),
        grads_per_draw = sampling_calls / (N_CHAINS * N_DRAWS),
        ess_per_1000_grads = 1000 * min_bulk / sampling_calls, sampling_calls,
        warmup_calls = sum(c.warmup_calls for c in chains), num_flagged = length(flagged),
        flagged = join(flagged, ' '), time = sum(c.time for c in chains),
    )
end

const WALNUTPIE_COLUMNS = [
    :posterior, :sampler, :max_abs_z_mean, :max_abs_z_sd, :max_rhat,
    :min_ess_bulk, :min_ess_tail, :grads_per_draw, :ess_per_1000_grads,
    :sampling_calls, :warmup_calls, :num_flagged, :flagged, :time,
]

function print_walnutpie(io, rows)
    @printf(
        io, "%-40s %6s %6s %6s %7s %7s %7s %8s %7s\n", "posterior", "|z|mn", "|z|sd",
        "Rhat", "ESSbulk", "ESStail", "grad/dr", "ESS/1kgr", "flagged"
    )
    for r in rows
        @printf(
            io, "%-40s %6.2f %6.2f %6.3f %7.0f %7.0f %7.1f %8.2f %7d\n", r.posterior,
            r.max_abs_z_mean, r.max_abs_z_sd, r.max_rhat, r.min_ess_bulk, r.min_ess_tail,
            r.grads_per_draw, r.ess_per_1000_grads, r.num_flagged
        )
    end
    return
end

function main_walnutpie(names)
    pdb = PosteriorDB.database()
    rows = [run_walnutpie(pdb, name) for name in names]
    write_csv(joinpath(RESULTS_DIR, "walnutpie_summary.csv"), rows, WALNUTPIE_COLUMNS)
    open(io -> print_walnutpie(io, rows), joinpath(RESULTS_DIR, "walnutpie_summary.txt"), "w")
    print_walnutpie(stdout, rows)
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_walnutpie(isempty(ARGS) ? DEFAULT_POSTERIORS : ARGS)
end
