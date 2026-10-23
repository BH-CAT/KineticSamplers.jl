@testset "ScriptedDraws" begin
    normals = [1.0 4.0; 2.0 5.0; 3.0 6.0]
    draws = ScriptedDraws(normals, [true, false], [0.25, 0.5])
    θ = zeros(3)
    @test Walnuts.draw_momentum(draws, θ) == [1.0, 2.0, 3.0]
    @test Walnuts.draw_momentum(draws, θ) == [4.0, 5.0, 6.0]
    @test_throws "all 2 momentum draws are used" Walnuts.draw_momentum(draws, θ)
    @test Walnuts.draw_direction(draws) === true
    @test Walnuts.draw_direction(draws) === false
    @test_throws "all 2 direction draws are used" Walnuts.draw_direction(draws)
    @test Walnuts.draw_uniform(draws, Float32) === 0.25f0
    @test Walnuts.draw_uniform(draws, Float64) === 0.5
    @test_throws "all 2 uniform draws are used" Walnuts.draw_uniform(draws, Float64)

    @test draws.used == [2, 2, 2]
    @test Walnuts.check_draws(draws) === draws
    overdrawn = ScriptedDraws(normals, [true], [0.5], [2, 3, 0])
    @test_throws "3 direction draws requested but only 1 available" Walnuts.check_draws(overdrawn)

    short = ScriptedDraws(normals, Bool[], Float64[])
    @test_throws DimensionMismatch Walnuts.draw_momentum(short, zeros(2))
end
