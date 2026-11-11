using KineticSamplers
using KineticSamplers: ScriptedDraws, StepSizeAdapter, WALNUTS, WalnutsParameters, WalnutsState,
    WalnutsAdaptation, LowRankInverseMass, GeneralizedUTurn, EndpointUTurn, DeterministicSelection,
    RandomizedSelection, EuclideanDynamics, IsokineticDynamics
using LinearAlgebra: Diagonal, I, Symmetric, diag, dot, eigen, eigvals, normalize, qr, svd
using MCMCDiagnosticTools: mcse
using Statistics: mean, std, var
using Test
using Random: Xoshiro, randn, rand, randperm

include("targets.jl")

scheduled_low_rank(num_warmup; kwargs...) = KineticSamplers.scheduled_mass(
    KineticSamplers.LowRankMassAdaptation(; kwargs...), num_warmup
)
scheduled_history(num_warmup; kwargs...) = KineticSamplers.scheduled_mass(
    KineticSamplers.HistoryMassAdaptation(; kwargs...), num_warmup
)
include("reference_walnuts.jl")

@testset "KineticSamplers.jl" begin
    include("test_draws.jl")
    include("test_step_size.jl")
    include("test_reference.jl")
    include("test_kernel.jl")
    include("test_isokinetic.jl")
    include("test_chains.jl")
    include("test_involution.jl")
    include("test_adaptation.jl")
    include("test_pooled_adaptation.jl")
    include("test_bias_check.jl")
    include("compare_walnutpie.jl")
    include("test_reactant.jl")
end
