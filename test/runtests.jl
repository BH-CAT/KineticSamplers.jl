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

struct WarmupStopped <: Exception end

"""
    stopped_checkpoint(block, args...; kwargs...)

The checkpoint of the warmup `KineticSamplers.warmup(args...; kwargs...)` at the end of block
`block`, after which the warmup stops, read back from its serialization as another process
would read it.
"""
function stopped_checkpoint(block, args...; kwargs...)
    io = IOBuffer()
    function stop(snapshot, position)
        position.block == block || return nothing
        serialize(io, snapshot())
        throw(WarmupStopped())
    end
    @test_throws WarmupStopped KineticSamplers.warmup(args...; checkpoint = stop, kwargs...)
    return deserialize(seekstart(io))
end

# Whether two results of `KineticSamplers.warmup` are the same.
same_warmup((chains, params, history), (other_chains, other_params, other_history)) =
    map(Array, KineticSamplers.leaves(chains)) == map(Array, KineticSamplers.leaves(other_chains)) &&
    KineticSamplers.leaves(params) == KineticSamplers.leaves(other_params) &&
    isequal(history, other_history)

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
