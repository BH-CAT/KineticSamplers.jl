using Walnuts
using Walnuts: ScriptedDraws, AdamStepSize
using Test
using Random: Xoshiro, randn, rand

@testset "Walnuts.jl" begin
    include("test_draws.jl")
    include("test_adam.jl")
end
