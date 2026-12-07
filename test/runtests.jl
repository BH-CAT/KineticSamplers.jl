using KineticSamplers
using KineticSamplers: ScriptedDraws, StepSizeAdapter, WALNUTS, WalnutsParameters, WalnutsState,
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

"""
    pooled_warmup(rngs, ℓ, adapt, alg, Θ; each_block = nothing, kwargs...)

Runs the warmup of `adapt` with `alg` from `Θ` by `step_warmup` and returns
`(chains, params, history)`, `params` on the host. Calls `each_block((; phase, block, steps))`
after each block.
"""
function pooled_warmup(rngs, ℓ, adapt, alg, Θ; each_block = nothing, kwargs...)
    sampler = KineticSamplers.KineticSampler(alg; adaptation = adapt, kwargs...)
    state = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
    while !KineticSamplers.warmup_done(sampler, state)
        _, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
        isnothing(each_block) || each_block((; state.phase, state.block, state.steps))
    end
    return state.chains, KineticSamplers.to_host(KineticSamplers.parameters(state)),
        KineticSamplers.warmup_history(state)
end

# Whether two states have equal chains, parameters, positions and histories.
same_state(a, b) =
    map(Array, KineticSamplers.leaves(a.chains)) == map(Array, KineticSamplers.leaves(b.chains)) &&
    KineticSamplers.leaves(KineticSamplers.to_host(a.params)) ==
    KineticSamplers.leaves(KineticSamplers.to_host(b.params)) &&
    (a.phase, a.block, a.steps) == (b.phase, b.block, b.steps) &&
    (isnothing(a.warmup) || isequal(KineticSamplers.warmup_history(a), KineticSamplers.warmup_history(b)))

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
