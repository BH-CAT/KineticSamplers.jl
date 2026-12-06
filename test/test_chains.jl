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
        chains = KineticSamplers.init_chains([Xoshiro(k) for k in 1:K], ℓ, alg, Θ)
        @test size(chains.state.θ) == (d, K) && size(chains.state.logp) == (K,)
        for k in 1:K
            @test KineticSamplers.chain(chains, k).θ == Θ[:, k]
        end
        new_chains, trace =
            KineticSamplers.run([Xoshiro(10 + k) for k in 1:K], ℓ, alg, params, chains, n)
        @test size(trace.positions) == (d, n, K) && size(trace.logp) == (n, K)
        for k in 1:K
            state, expected =
                KineticSamplers.run(
                Xoshiro(10 + k), ℓ, alg, params,
                KineticSamplers.chain(chains, k), n
            )
            @test trace.positions[:, :, k] == expected.positions
            @test trace.logp[:, k] == expected.logp
            for name in keys(expected)
                @test selectdim(getfield(trace, name), ndims(getfield(trace, name)), k) ==
                    getfield(expected, name)
            end
            @test KineticSamplers.chain(new_chains, k).θ == state.θ
        end
        @test_throws DimensionMismatch KineticSamplers.run(
            [Xoshiro(1)], ℓ, alg, params, chains, n
        )
        @test_throws "1 generators for 3 chains" KineticSamplers.init_chains(
            [Xoshiro(1)], ℓ, alg, Θ
        )
        @test_throws "Chains need a vector of generators" KineticSamplers.kernel_step(
            Xoshiro(1), ℓ, alg, params, chains
        )
        @test_throws "Chains need a vector of generators" KineticSamplers.run(
            Xoshiro(1), ℓ, alg, params, chains, n
        )
    end

    @testset "repositioned chains keep the rest of their state: $name" for (name, alg, params) in samplers
        chains = KineticSamplers.init_chains([Xoshiro(k) for k in 1:K], ℓ, alg, Θ)
        chains, _ = KineticSamplers.run([Xoshiro(10 + k) for k in 1:K], ℓ, alg, params, chains, n)
        Θ′ = randn(Xoshiro(3), d, K)
        moved = KineticSamplers.reposition_chains(ℓ, alg, chains, Θ′)
        target_moved = KineticSamplers.reposition_chains(KineticSamplers.Target(ℓ), alg, chains, Θ′)
        @test moved.state.θ == target_moved.state.θ == Θ′
        for k in 1:K
            state = KineticSamplers.chain(moved, k)
            logp, grad = KineticSamplers.logdensity_and_gradient(ℓ, Θ′[:, k])
            @test state.logp == logp && state.grad == grad
        end
        if alg isa KineticSamplers.AbstractIsokinetic
            @test moved.state.u == chains.state.u
            moved.state.u[1] = 2
            @test chains.state.u[1] != 2
        end
        @test_throws "2 positions for 3 chains" KineticSamplers.reposition_chains(
            ℓ, alg, chains, Θ′[:, 1:2]
        )
    end

    @testset "the sampler follows the log density" begin
        alg, params = WALNUTS(), WalnutsParameters(0.5, ones(d))
        state = KineticSamplers.init(Xoshiro(1), ℓ, alg, Θ[:, 1])
        @test_throws MethodError KineticSamplers.init(alg, ℓ, Θ[:, 1])
        @test_throws MethodError KineticSamplers.kernel_step(Xoshiro(1), alg, ℓ, params, state)
        @test_throws MethodError KineticSamplers.run(Xoshiro(1), alg, ℓ, params, state, n)
        @test_throws MethodError KineticSamplers.init_chains(alg, ℓ, Θ; rngs = Xoshiro.(1:K))
    end

    @testset "MAMS chains share their numbers of steps" begin
        alg = MAMS(; thin = 2)
        params = IsokineticParameters(0.4, 1.5, ones(d))
        chains = KineticSamplers.init_chains([Xoshiro(k) for k in 1:K], ℓ, alg, Θ)
        new_chains, trace =
            KineticSamplers.run([Xoshiro(10 + k) for k in 1:K], ℓ, alg, params, chains, n)
        @test all(allequal, eachrow(trace.num_steps))
        @test !allequal(trace.num_steps[:, 1])
        rngs = [Xoshiro(10 + k) for k in 1:K]
        states = [KineticSamplers.chain(chains, k) for k in 1:K]
        for i in 1:n
            uniforms = KineticSamplers.shared_uniforms(rngs[1], Float64, alg.thin)
            for k in 1:K
                states[k], info = KineticSamplers.kernel_step(
                    KineticSamplers.SharedSteps(rngs[k], uniforms), ℓ, alg, params, states[k]
                )
                @test trace.positions[:, i, k] == states[k].θ
                @test trace.num_steps[i, k] == info.num_steps
            end
        end
        @test all(KineticSamplers.chain(new_chains, k).θ == states[k].θ for k in 1:K)
    end

    # Each case also asserts, from the steps' infos, that it reached the situation it tests.
    walnuts_params(h) = WalnutsParameters(h, ones(d))
    isokinetic_params(h, L) = IsokineticParameters(h, L, ones(d))
    @testset "draws per step bound a step's draws: $name" for (name, alg, params, reached) in [
            ("MCLMC", MCLMC(), isokinetic_params(0.4, 1.5), infos -> true),
            (
                "MCLMC, diverging", MCLMC(; max_step_halvings = 0), isokinetic_params(5.0, 5.0),
                infos -> any(info -> info.diverged, infos),
            ),
            (
                "MCLMC, halving", MCLMC(; max_error = 1.0e-4, max_step_halvings = 3),
                isokinetic_params(1.0, 3.0), infos -> any(info -> info.step_halvings > 0, infos),
            ),
            ("MAMS, thin = 3", MAMS(; thin = 3), isokinetic_params(0.4, 1.5), infos -> true),
            (
                "MAMS, thin = 3, rejecting", MAMS(; thin = 3), isokinetic_params(3.0, 6.0),
                infos -> any(info -> !info.accepted, infos),
            ),
            # A small step size builds full trees.
            (
                "WALNUTS, max_depth = 4", WALNUTS(; max_depth = 4), walnuts_params(0.01),
                infos -> any(info -> info.depth == 4, infos),
            ),
            (
                "WALNUTS, randomized, max_depth = 4",
                WALNUTS(; max_depth = 4, step_selection = RandomizedSelection()), walnuts_params(0.01),
                infos -> any(info -> info.depth == 4, infos),
            ),
            (
                "WALNUTS, halving, max_depth = 4", WALNUTS(; max_depth = 4, max_error = 1.0e-6),
                walnuts_params(0.5), infos -> any(info -> info.num_grads > info.num_macro_steps, infos),
            ),
        ]
        bounds = KineticSamplers.draws_per_step(alg)
        state = KineticSamplers.init(Xoshiro(2), ℓ, alg, Θ[:, 1])
        infos = map(1:20) do i
            draws = ScriptedDraws(
                randn(Xoshiro(i), d, 10), rand(Xoshiro(i), Bool, 100), rand(Xoshiro(i), 1000)
            )
            state, info = KineticSamplers.kernel_step(draws, ℓ, alg, params, state)
            @test all(draws.used .<= collect(bounds))
            info
        end
        @test reached(infos)
    end

    @testset "chain_state takes the sampler state out of what holds it" begin
        state = KineticSamplers.init(Xoshiro(2), ℓ, MCLMC(), Θ[:, 1])
        @test KineticSamplers.chain_state(state) === state
        @test KineticSamplers.chain_state(KineticSamplers.Carried(state, ())) === state
        other = (; θ = Θ[:, 1], logp = 0.0)
        @test KineticSamplers.chain_state(other) === other
    end

    @testset "stepping style" begin
        @test KineticSamplers.stepping_style(WALNUTS()) === KineticSamplers.OnePieceStep()
        @test KineticSamplers.stepping_style(MAMS()) === KineticSamplers.LoopedStep()
        @test KineticSamplers.stepping_style(MCLMC()) === KineticSamplers.LoopedStep()
    end
end
