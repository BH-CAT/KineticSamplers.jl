using KineticSamplers
using KineticSamplers: ScriptedDraws, StepSizeAdapter, WALNUTS, WalnutsParams, WalnutsState,
    LowRankInverseMass, GeneralizedUTurn, EndpointUTurn, DeterministicSelection,
    RandomizedSelection, EuclideanDynamics, IsokineticDynamics
using LinearAlgebra: Diagonal, I, Symmetric, diag, dot, eigen, eigvals, normalize, qr, svd
using MCMCDiagnosticTools: mcse
using Statistics: mean, std, var
using Test
using Random: Xoshiro, randn, rand, randperm
using Serialization: deserialize, serialize

include("targets.jl")

include("reference_walnuts.jl")

# The kernel parameters the warmups of the tests of `alg` in `d` dimensions start from: unit
# inverse mass and, for MAMS and MCLMC, trajectory length `√d`.
start_params(alg::WALNUTS, d) = WalnutsParams(1.0, ones(d))
start_params(alg::KineticSamplers.MAMS, d) = KineticSamplers.IsokineticParams(sqrt(d) / 5, sqrt(d), ones(d))
start_params(alg, d) = KineticSamplers.IsokineticParams(sqrt(d) / 4, sqrt(d), ones(d))

"""
    pooled_warmup(rngs, ℓ, adapt, alg, Θ; each_block = nothing, check = true)

Runs the warmup of `adapt` for `alg` from `Θ` and the parameters of `start_params` by
`step_warmup!` and returns `(state, params, history)`, `params` on the host. Calls
`each_block(KineticSamplers.getstats(adapter))` after each block.
"""
function pooled_warmup(rngs, ℓ, adapt, alg, Θ; each_block = nothing, check = true)
    kernel = KineticSamplers.KineticKernel(alg, start_params(alg, size(Θ, 1)))
    state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
    adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; check)
    while !KineticSamplers.warmup_done(adapter)
        kernel = KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
        isnothing(each_block) || each_block(KineticSamplers.getstats(adapter))
    end
    return state, KineticSamplers.to_host(kernel.params), KineticSamplers.warmup_history(adapter)
end

"""
    run_chains(rngs, ℓ, alg, params, chains, n; record = (; positions, stats), block = n)

`KineticSamplers.run!` of a copy of `chains`, returning `(chains′, trace)` with the fields of
the recorded results merged into one named tuple.
"""
function run_chains(
        rngs, ℓ, alg, params, chains, n;
        record = (; positions = KineticSamplers.RecordPositions(), stats = KineticSamplers.RecordStats()),
        block = n
    )
    chains = copy(chains)
    recorded = KineticSamplers.run!(rngs, ℓ, KineticSamplers.KineticKernel(alg, params), chains, n; record, block)
    return chains, merged(recorded)
end

# One chain as `KineticSamplers.init` of a kernel returns it, from a state whose log density
# may be a number.
one_chain(state) = KineticSamplers.rebuild_from(
    state, map(l -> l isa Number ? fill(l) : copy(l), KineticSamplers.leaves(state))
)

# The fields of the results of `KineticSamplers.run!`, merged into one named tuple.
merged(recorded) = merge(
    map((name, x) -> x isa NamedTuple ? x : NamedTuple{(name,)}((x,)), keys(recorded), values(recorded))...
)

# Whether two chain states and two adapters hold equal values.
same_state(a, b) = map(Array, KineticSamplers.leaves(a)) == map(Array, KineticSamplers.leaves(b))
same_adapter(a, b) =
    KineticSamplers.leaves(KineticSamplers.to_host(a.kernel.params)) ==
    KineticSamplers.leaves(KineticSamplers.to_host(b.kernel.params)) &&
    KineticSamplers.getstats(a) === KineticSamplers.getstats(b) &&
    isequal(KineticSamplers.warmup_history(a), KineticSamplers.warmup_history(b))

@testset "KineticSamplers.jl" begin
    include("test_draws.jl")
    include("test_step_size.jl")
    include("test_reference.jl")
    include("test_kernel.jl")
    include("test_isokinetic.jl")
    include("test_chains.jl")
    include("test_recorders.jl")
    include("test_interface.jl")
    include("test_involution.jl")
    include("test_warmup_loops.jl")
    include("test_tuners.jl")
    include("test_mass_rules.jl")
    include("test_schedule.jl")
    include("test_warmup.jl")
    include("test_bias_check.jl")
    include("compare_walnutpie.jl")
    include("test_positions.jl")
    include("test_reactant.jl")
end
