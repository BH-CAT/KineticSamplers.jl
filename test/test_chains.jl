# A random-walk Metropolis algorithm that defines only `step_single!`.
struct RandomWalk <: KineticSamplers.AbstractKineticAlgorithm end

struct RandomWalkState{V, T} <: KineticSamplers.AbstractKineticState
    θ::V
    logp::T
    grad::V
end

Base.copy(s::RandomWalkState) = RandomWalkState(copy(s.θ), copy(s.logp), copy(s.grad))

KineticSamplers.init(rng, ℓ, ::RandomWalk, θ) =
    RandomWalkState(θ, LogDensityProblems.logdensity_and_gradient(ℓ, θ)...)

function KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticSamplers.KineticKernel{RandomWalk})
    proposal = state.θ .+ kernel.params .* randn(rng, length(state.θ))
    logp, grad = LogDensityProblems.logdensity_and_gradient(ℓ, proposal)
    accepted = log(rand(rng)) < logp - state.logp[]
    if accepted
        copyto!(state.θ, proposal)
        state.logp[] = logp
        copyto!(state.grad, grad)
    end
    return (; accepted)
end

@testset "chains" begin
    KineticKernel = KineticSamplers.KineticKernel
    d, K, n = 4, 3, 25
    A = randn(Xoshiro(2), d, d)
    ℓ = CorrelatedGaussian(zeros(d), A * A' / d + 0.1I)
    Θ = randn(Xoshiro(1), d, K)
    samplers = [
        ("WALNUTS", WALNUTS(), WalnutsParams(0.5, ones(d))),
        ("MAMS", MAMS(; thin = 2), IsokineticParams(0.4, 1.5, ones(d))),
        ("Langevin MAMS", MAMS(; thin = 2, refresh = LangevinRefresh()), IsokineticParams(0.4, 1.5, ones(d))),
        ("MCLMC", MCLMC(), IsokineticParams(0.4, 1.5, ones(d))),
    ]

    # MAMS chains share their numbers of steps, which separate chains do not.
    @testset "chains run as separate chains: $name" for (name, alg, params) in filter(s -> first(s) != "MAMS", samplers)
        chains = KineticSamplers.init_state([Xoshiro(k) for k in 1:K], ℓ, alg, Θ)
        @test size(chains.θ) == (d, K) && size(chains.logp) == (K,)
        for k in 1:K
            @test KineticSamplers.unstack_chain(chains, k).θ == Θ[:, k]
        end
        kernel = KineticKernel(alg, params)
        new_chains = copy(chains)
        trace = KineticSamplers.run!([Xoshiro(10 + k) for k in 1:K], ℓ, kernel, new_chains, n)
        @test size(trace.positions) == (d, n, K) && size(trace.stats.logp) == (n, K)
        for k in 1:K
            state = KineticSamplers.init(Xoshiro(k), ℓ, kernel, Θ[:, k])
            expected = KineticSamplers.run!(Xoshiro(10 + k), ℓ, kernel, state, n)
            @test size(expected.positions) == (d, n) && size(expected.stats.logp) == (n,)
            @test trace.positions[:, :, k] == expected.positions
            for name in keys(expected.stats)
                x = getfield(trace.stats, name)
                @test selectdim(x, ndims(x), k) == getfield(expected.stats, name)
            end
            @test KineticSamplers.unstack_chain(new_chains, k).θ == state.θ
        end
        @test_throws DimensionMismatch KineticSamplers.run!([Xoshiro(1)], ℓ, kernel, copy(chains), n)
        @test_throws "1 generators for 3 chains" KineticSamplers.init_state(
            [Xoshiro(1)], ℓ, alg, Θ
        )
        @test_throws "need a vector of generators, one per chain" KineticSamplers.step!(
            Xoshiro(1), chains, ℓ, kernel
        )
        @test_throws "need a vector of generators, one per chain" KineticSamplers.run!(
            Xoshiro(1), ℓ, kernel, copy(chains), n
        )
    end

    @testset "run! is a loop of step!: $name" for (name, alg, params) in samplers
        rngs() = [Xoshiro(10 + k) for k in 1:K]
        kernel = KineticKernel(alg, params)
        stepped = KineticSamplers.init_state(rngs(), ℓ, alg, Θ)
        r = rngs()
        positions, infos = [], []
        for _ in 1:n
            push!(infos, KineticSamplers.step!(r, stepped, ℓ, kernel))
            push!(positions, copy(stepped.θ))
        end
        for target in (ℓ, KineticSamplers.Target(ℓ)), block in (n, 5)
            chains = KineticSamplers.init_state(rngs(), target, alg, Θ)
            θ = chains.θ
            recorded = KineticSamplers.run!(rngs(), target, kernel, chains, n; block)
            @test chains.θ === θ && chains.θ == stepped.θ
            @test recorded.positions == stack(positions; dims = 2)
            for name in keys(first(infos))
                @test recorded.stats[name] == stack(getfield.(infos, name); dims = ndims(recorded.stats[name]) - 1)
            end
        end
    end

    @testset "a step on the host infers its types: $name" for (name, alg, params) in samplers
        kernel = KineticKernel(alg, params)
        chains = KineticSamplers.init([Xoshiro(k) for k in 1:K], ℓ, kernel, Θ)
        chain = KineticSamplers.init(Xoshiro(1), ℓ, kernel, Θ[:, 1])
        @inferred KineticSamplers.scalar_leaves(chain)
        @inferred KineticSamplers.stack_chains([KineticSamplers.unstack_chain(chains, k) for k in 1:K])
        @inferred KineticSamplers.step!([Xoshiro(k) for k in 1:K], chains, ℓ, kernel)
        @inferred KineticSamplers.step!(Xoshiro(1), chain, ℓ, kernel)
        @inferred KineticSamplers.run!(Xoshiro(1), ℓ, kernel, chain, 4)
    end

    @testset "the sampler follows the log density" begin
        alg, params = WALNUTS(), WalnutsParams(0.5, ones(d))
        state = KineticSamplers.init(Xoshiro(1), ℓ, alg, Θ[:, 1])
        @test_throws MethodError KineticSamplers.init(alg, ℓ, Θ[:, 1])
        @test_throws MethodError KineticSamplers.kernel_step(Xoshiro(1), alg, ℓ, params, state)
        @test_throws MethodError KineticSamplers.run!(Xoshiro(1), alg, ℓ, KineticKernel(alg, params), state, n)
        @test_throws MethodError KineticSamplers.init_state(alg, ℓ, Θ; rngs = Xoshiro.(1:K))
    end

    @testset "MAMS chains share their numbers of steps" begin
        alg = MAMS(; thin = 2)
        params = IsokineticParams(0.4, 1.5, ones(d))
        chains = KineticSamplers.init_state([Xoshiro(k) for k in 1:K], ℓ, alg, Θ)
        new_chains, trace = run_chains([Xoshiro(10 + k) for k in 1:K], ℓ, alg, params, chains, n)
        @test all(allequal, eachrow(trace.num_steps))
        @test !allequal(trace.num_steps[:, 1])
        rngs = [Xoshiro(10 + k) for k in 1:K]
        states = [KineticSamplers.unstack_chain(chains, k) for k in 1:K]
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
        @test all(KineticSamplers.unstack_chain(new_chains, k).θ == states[k].θ for k in 1:K)
    end

    # Each case also asserts, from the steps' infos, that it reached the situation it tests.
    walnuts_params(h) = WalnutsParams(h, ones(d))
    isokinetic_params(h, L) = IsokineticParams(h, L, ones(d))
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

    @testset "step! steps in place: $name" for (name, alg, params) in samplers
        kernel = KineticKernel(alg, params)
        state = KineticSamplers.init(Xoshiro(1), ℓ, kernel, Θ[:, 1])
        @test state.logp isa AbstractArray{Float64, 0}
        expected = KineticSamplers.init(Xoshiro(1), ℓ, alg, Θ[:, 1])
        @test state.θ == expected.θ && state.logp[] == expected.logp
        θ = state.θ
        for i in 1:3
            expected, expected_info = KineticSamplers.kernel_step(Xoshiro(i), ℓ, alg, params, expected)
            @test KineticSamplers.step!(Xoshiro(i), state, ℓ, kernel) == expected_info
        end
        @test state.θ === θ
        @test state.θ == expected.θ && state.logp[] == expected.logp && state.grad == expected.grad
        start = Θ[:, 1]
        KineticSamplers.step!(Xoshiro(1), KineticSamplers.init(Xoshiro(1), ℓ, kernel, start), ℓ, kernel)
        @test start == Θ[:, 1]

        chains = KineticSamplers.init([Xoshiro(k) for k in 1:K], ℓ, kernel, Θ)
        @test chains.θ == Θ && size(chains.logp) == (K,)
        θ = chains.θ
        info = KineticSamplers.step!([Xoshiro(10 + k) for k in 1:K], chains, ℓ, kernel)
        @test chains.θ === θ
        sources = KineticSamplers.step_sources([Xoshiro(10 + k) for k in 1:K], alg, Float64)
        for k in 1:K
            single = KineticSamplers.init(Xoshiro(k), ℓ, kernel, Θ[:, k])
            single_info = KineticSamplers.step!(sources[k], single, ℓ, kernel)
            @test chains.θ[:, k] == single.θ && chains.logp[k] == single.logp[]
            @test map(x -> x[k], info) == single_info
        end
        @test_throws "2 generators for 3 chains" KineticSamplers.step!(
            [Xoshiro(1), Xoshiro(2)], chains, ℓ, kernel
        )
        @test_throws "need a vector of generators, one per chain" KineticSamplers.step!(
            Xoshiro(1), chains, ℓ, kernel
        )
        @test KineticSamplers.step!(Xoshiro(1), state, KineticSamplers.Target(ℓ), kernel) isa NamedTuple
    end

    @testset "an algorithm that defines step_single! steps K chains" begin
        kernel = KineticKernel(RandomWalk(), 0.5)
        chains = KineticSamplers.init([Xoshiro(k) for k in 1:K], ℓ, kernel, Θ)
        singles = [KineticSamplers.init(Xoshiro(k), ℓ, kernel, Θ[:, k]) for k in 1:K]
        accepted = falses(K)
        for i in 1:5
            info = KineticSamplers.step!([Xoshiro(10i + k) for k in 1:K], chains, ℓ, kernel)
            for k in 1:K
                single_info = KineticSamplers.step!(Xoshiro(10i + k), singles[k], ℓ, kernel)
                @test info.accepted[k] == single_info.accepted
                accepted[k] |= single_info.accepted
            end
        end
        @test any(accepted)
        @test chains.θ == reduce(hcat, (s.θ for s in singles))
        @test chains.logp == [s.logp[] for s in singles]
        @test isempty(Test.detect_ambiguities(KineticSamplers))
    end

    @testset "setparams!! moves the chains and keeps their velocities" begin
        kernel = KineticKernel(MCLMC(), IsokineticParams(0.4, 1.5, ones(d)))
        for (rngs, start) in ((Xoshiro(1), Θ[:, 1]), ([Xoshiro(k) for k in 1:K], Θ))
            state = KineticSamplers.init(rngs, ℓ, kernel, start)
            u = copy(state.u)
            moved = start .+ 1
            @test KineticSamplers.setparams!!(ℓ, state, moved) === state
            @test KineticSamplers.getparams(state) == moved && state.u == u
            expected = KineticSamplers.init(rngs, ℓ, kernel, moved)
            @test state.logp == expected.logp && state.grad == expected.grad
            shifted = CorrelatedGaussian(ones(d), A * A' / d + 0.1I)
            KineticSamplers.setparams!!(shifted, state, KineticSamplers.getparams(state))
            @test KineticSamplers.getparams(state) == moved
            expected = KineticSamplers.init(rngs, shifted, kernel, moved)
            @test state.logp == expected.logp && state.grad == expected.grad
            @test_throws DimensionMismatch KineticSamplers.setparams!!(ℓ, state, zeros(d + 1))
        end
    end

    @testset "stepping style" begin
        @test KineticSamplers.stepping_style(WALNUTS()) === KineticSamplers.WholeStep()
        @test KineticSamplers.stepping_style(MAMS()) === KineticSamplers.SplitStep()
        @test KineticSamplers.stepping_style(MCLMC()) === KineticSamplers.SplitStep()
    end
end
