using Walnuts
using Walnuts: ScriptedDraws, AdamStepSize, WALNUTS, WalnutsParameters, WalnutsState
using Test
using Random: Xoshiro, randn, rand

include("targets.jl")
include("reference_walnuts.jl")

@testset "Walnuts.jl" begin
    include("test_draws.jl")
    include("test_adam.jl")
    include("test_reference.jl")
    include("test_kernel.jl")
end
