@testset "chains" begin
    d, K, n = 4, 3, 25
    A = randn(Xoshiro(2), d, d)
    ℓ = CorrelatedGaussian(zeros(d), A * A' / d + 0.1I)
    Θ = randn(Xoshiro(1), d, K)
    samplers = [
        ("WALNUTS", WALNUTS(), WalnutsParameters(0.5, ones(d))),
        ("MAMS", MAMS(; thin = 2, shared_steps = false), IsokineticParameters(0.4, 1.5, ones(d))),
        ("MCLMC", MCLMC(), IsokineticParameters(0.4, 1.5, ones(d))),
    ]

    @testset "chains run as separate chains: $name" for (name, alg, params) in samplers
        chains = Walnuts.init_chains(alg, ℓ, Θ; rngs = [Xoshiro(k) for k in 1:K])
        @test size(chains.state.θ) == (d, K) && size(chains.state.logp) == (K,)
        for k in 1:K
            @test Walnuts.chain(chains, k).θ == Θ[:, k]
        end
        new_chains, trace = Walnuts.run([Xoshiro(10 + k) for k in 1:K], alg, ℓ, params, chains, n)
        @test size(trace.positions) == (d, n, K) && size(trace.logp) == (n, K)
        for k in 1:K
            state, expected = Walnuts.run(Xoshiro(10 + k), alg, ℓ, params, Walnuts.chain(chains, k), n)
            @test trace.positions[:, :, k] == expected.positions
            @test trace.logp[:, k] == expected.logp
            for name in keys(expected)
                @test selectdim(getfield(trace, name), ndims(getfield(trace, name)), k) ==
                    getfield(expected, name)
            end
            @test Walnuts.chain(new_chains, k).θ == state.θ
        end
        @test_throws DimensionMismatch Walnuts.run(
            [Xoshiro(1)], alg, ℓ, params, chains, n
        )
    end

    @testset "MAMS chains share their numbers of steps" begin
        alg = MAMS(; thin = 2)
        params = IsokineticParameters(0.4, 1.5, ones(d))
        chains = Walnuts.init_chains(alg, ℓ, Θ; rngs = [Xoshiro(k) for k in 1:K])
        new_chains, trace = Walnuts.run([Xoshiro(10 + k) for k in 1:K], alg, ℓ, params, chains, n)
        @test all(allequal, eachrow(trace.num_steps))
        @test !allequal(trace.num_steps[:, 1])
        rngs = [Xoshiro(10 + k) for k in 1:K]
        states = [Walnuts.chain(chains, k) for k in 1:K]
        for i in 1:n
            uniforms = Walnuts.shared_uniforms(rngs[1], Float64, alg.thin)
            for k in 1:K
                states[k], info = Walnuts.step(
                    Walnuts.SharedSteps(rngs[k], uniforms), alg, ℓ, params, states[k]
                )
                @test trace.positions[:, i, k] == states[k].θ
                @test trace.num_steps[i, k] == info.num_steps
            end
        end
        @test all(Walnuts.chain(new_chains, k).θ == states[k].θ for k in 1:K)
    end

    @testset "draws per step bound a step's draws: $name" for (name, alg) in [
            ("MCLMC", MCLMC()), ("MAMS, thin = 3", MAMS(; thin = 3)),
            ("WALNUTS, max_depth = 4", WALNUTS(; max_depth = 4)),
            (
                "WALNUTS, randomized, max_depth = 4",
                WALNUTS(; max_depth = 4, step_selection = :randomized),
            ),
        ]
        bounds = Walnuts.draws_per_step(alg)
        # A small step size builds full trees.
        params = alg isa WALNUTS ? WalnutsParameters(0.01, ones(d)) :
            IsokineticParameters(0.4, 1.5, ones(d))
        state = alg isa WALNUTS ? Walnuts.init(alg, ℓ, Θ[:, 1]) :
            Walnuts.init(alg, ℓ, Θ[:, 1]; rng = Xoshiro(2))
        for i in 1:20
            draws = ScriptedDraws(
                randn(Xoshiro(i), d, 10), rand(Xoshiro(i), Bool, 100), rand(Xoshiro(i), 1000)
            )
            state, _ = Walnuts.step(draws, alg, ℓ, params, state)
            @test all(draws.used .<= collect(bounds))
        end
    end
end
