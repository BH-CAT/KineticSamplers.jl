using KineticSamplers
using KineticSamplers: ScriptedDraws, StepSizeAdapter, WALNUTS, WalnutsParams, WalnutsState,
    WalnutsAdaptation, LowRankInverseMass, GeneralizedUTurn, EndpointUTurn, DeterministicSelection,
    RandomizedSelection, EuclideanDynamics, IsokineticDynamics
using LinearAlgebra: Diagonal, I, Symmetric, diag, dot, eigen, eigvals, normalize, qr, svd
using MCMCDiagnosticTools: mcse
using Statistics: mean, std, var
using Test
using Random: Xoshiro, randn, rand, randperm
using Serialization: deserialize, serialize

include("targets.jl")

scheduled_low_rank(num_warmup; kwargs...) = KineticSamplers.scheduled_mass(
    KineticSamplers.LowRankMassAdaptation(; kwargs...), num_warmup
)
scheduled_history(num_warmup; kwargs...) = KineticSamplers.scheduled_mass(
    KineticSamplers.HistoryMassAdaptation(; kwargs...), num_warmup
)
include("reference_walnuts.jl")

# The kernel parameters a warmup of `alg` in `d` dimensions starts from: the default step size, unit
# inverse mass and, for MAMS and MCLMC, trajectory length `√d`.
start_params(alg::WALNUTS, d) = WalnutsParams(KineticSamplers.default_step_size(alg, d), ones(d))
start_params(alg, d) = KineticSamplers.IsokineticParams(
    KineticSamplers.default_step_size(alg, d), sqrt(d), ones(d)
)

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
    include("test_interface.jl")
    include("test_involution.jl")
    include("test_adaptation.jl")
    include("test_pooled_adaptation.jl")
    include("test_bias_check.jl")
    include("compare_walnutpie.jl")
    include("test_reactant.jl")
end
