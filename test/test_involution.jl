"""
    rebuild_from_each_point(target, θ0, ρ0, h, cfg, seed)

Builds an orbit of the reference transition from `(θ0, ρ0)` with unit inverse mass, then
rebuilds it from each of its points, with the doubling directions that grow the same tree from
that point (and, after a discarded extension, the same last direction) and, for randomized
step selection, the micro-step counts the original chose (including in a discarded extension). Returns the original and the
rebuilt orbits; for a valid sampler every rebuild reproduces the orbit, its depth and its
relative weights.
"""
function rebuild_from_each_point(target, θ0, ρ0, h, cfg, seed)
    d = length(θ0)
    inv_mass = ones(d)
    no_adapt = _ -> nothing
    uniforms(s) = rand(Xoshiro(s), 4 * 2^cfg.max_depth + cfg.max_depth)
    logp0, grad0 = target(θ0)
    directions = rand(Xoshiro(seed), Bool, cfg.max_depth + 1)
    counts = Dict{Int, Int}()
    original = RW.transition(
        ScriptedDraws(reshape(ρ0, d, 1), directions, uniforms(seed + 1)), target, inv_mass,
        h, cfg, θ0, grad0, logp0, no_adapt; count_log = counts
    )
    first_time = first(original.points).t
    rebuilt = map(original.points) do point
        position = point.t - first_time
        directions = [iseven(position >> k) for k in 0:(original.depth - 1)]
        length(original.directions) > original.depth && push!(directions, last(original.directions))
        append!(directions, rand(Xoshiro(seed + 2), Bool, cfg.max_depth + 1))
        choose_count(interval, smallest, max_count) = counts[interval + point.t]
        logp, grad = target(point.θ)
        orbit = RW.transition(
            ScriptedDraws(reshape(point.ρ, d, 1), directions, uniforms(seed + 3)), target,
            inv_mass, h, cfg, point.θ, grad, logp, no_adapt; choose_count
        )
        (; start = point, orbit)
    end
    return original, rebuilt
end

@testset "orbits are rebuilt from each of their points" begin
    configs = [
        ("deterministic", config()),
        ("deterministic, generalized U-turn", config(; uturn = :generalized)),
        ("deterministic, max_error = 0.05", config(; max_error = 0.05)),
        ("deterministic, min_depth = 2", config(; min_depth = 2)),
        ("deterministic, generalized U-turn, min_depth = 3", config(; uturn = :generalized, min_depth = 3)),
        ("randomized", config(; step_selection = :randomized)),
        ("randomized, max_error = 0.05", config(; step_selection = :randomized, max_error = 0.05)),
        (
            "randomized, generalized U-turn, min_depth = 2",
            config(; step_selection = :randomized, uturn = :generalized, min_depth = 2),
        ),
    ]
    targets = [
        ("Gaussian", DiagonalGaussian(collect(range(1.0, 5.0; length = 4))), 0.9),
        ("funnel", Funnel(5), 0.5),
    ]
    @testset "$tname, $cname" for (tname, target, h) in targets, (cname, cfg) in configs
        num_points = 0
        for seed in 1:12
            rng = Xoshiro(100 + seed)
            d = target isa Funnel ? 5 : 4
            θ0 = target isa Funnel ? vcat(2 * randn(rng), randn(rng, d - 1)) : 3 .* randn(rng, d)
            original, rebuilt = rebuild_from_each_point(target, θ0, randn(rng, d), h, cfg, seed)
            times = [p.t for p in original.points]
            for (; start, orbit) in rebuilt
                num_points += 1
                @test orbit.depth == original.depth
                @test [p.t + start.t for p in orbit.points] == times
                length(orbit.points) == length(times) || continue
                @test all(
                    isapprox(p.θ, q.θ; rtol = 1.0e-8, atol = 1.0e-8)
                        for (p, q) in zip(orbit.points, original.points)
                )
                origin = findfirst(p -> p.t == 0, orbit.points)
                @test [p.logw - orbit.points[origin].logw for p in orbit.points] ≈
                    [p.logw - start.logw for p in original.points] rtol = 1.0e-7 atol = 1.0e-7
            end
        end
        @test num_points > 50
    end
end
