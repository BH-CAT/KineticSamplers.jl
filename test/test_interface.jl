using KineticSamplers: KineticSampler, MAMS, MCLMC, IsokineticParameters

@testset "stepping interface" begin
    d, K, n = 4, 3, 10
    A = randn(Xoshiro(2), d, d)
    ℓ = CorrelatedGaussian(zeros(d), A * A' / d + 0.1I)
    Θ = randn(Xoshiro(1), d, K)
    samplers = [
        ("WALNUTS", WALNUTS(), WalnutsParameters(0.5, ones(d)), :acceptance),
        ("MAMS", MAMS(; thin = 2, shared_steps = false), IsokineticParameters(0.4, 1.5, ones(d)), :acceptance),
        ("MCLMC", MCLMC(), IsokineticParameters(0.4, 1.5, ones(d)), :energy_variance),
    ]
    stat_names(statistic) = (:phase, :block, :steps, :step_size, :trajectory_length, statistic, :logp)

    @testset "a block is a run of the chains: $name" for (name, alg, params, statistic) in samplers
        sampler = KineticSampler(alg; adaptation = params, n)
        state = KineticSamplers.initialize(Xoshiro.(1:K), ℓ, sampler, Θ)
        @test KineticSamplers.getparams(state) == Θ
        @test KineticSamplers.warmup_done(sampler, state)
        stats = KineticSamplers.getstats(state)
        @test keys(stats) == stat_names(statistic)
        @test (stats.phase, stats.block, stats.steps) == (:sampling, 0, 0)
        @test isnan(getfield(stats, statistic))
        @test stats.logp == state.chains.state.logp

        chains = KineticSamplers.init_chains(Xoshiro.(1:K), ℓ, alg, Θ)
        @test chains.state.θ == state.chains.state.θ && chains.state.logp == stats.logp
        expected_chains, expected = KineticSamplers.run(Xoshiro.(10 .+ (1:K)), ℓ, alg, params, chains, n)
        expected_chains, expected_second =
            KineticSamplers.run(Xoshiro.(20 .+ (1:K)), ℓ, alg, params, expected_chains, n)

        State = typeof(state)
        positions, state = KineticSamplers.step(Xoshiro.(10 .+ (1:K)), ℓ, sampler, state)
        @test positions == expected.positions
        @test size(KineticSamplers.getparams(state)) == (d, K)
        @test typeof(state) == State
        io = IOBuffer()
        serialize(io, KineticSamplers.to_host(state))
        restored = KineticSamplers.to_backend(ℓ, sampler, deserialize(seekstart(io)))
        @test typeof(restored) == State
        @test same_state(restored, state)
        positions, _ = KineticSamplers.step(Xoshiro.(20 .+ (1:K)), ℓ, sampler, restored)
        @test positions == expected_second.positions
        positions, state = KineticSamplers.step_warmup(Xoshiro.(20 .+ (1:K)), ℓ, sampler, state)
        @test positions == expected_second.positions
        @test typeof(state) == State
        @test KineticSamplers.getparams(state) == expected_chains.state.θ

        stats = KineticSamplers.getstats(state)
        @test keys(stats) == stat_names(statistic)
        @test (stats.phase, stats.block, stats.steps) == (:sampling, 2, 2n)
        @test stats.step_size == params.step_size
        @test stats.trajectory_length == (alg isa WALNUTS ? nothing : params.trajectory_length)
        @test stats.logp == expected_chains.state.logp
        expected_statistic = if statistic === :energy_variance
            mean(abs2, expected_second.energy_error) / d
        else
            mean(alg isa WALNUTS ? expected_second.accept_stat : expected_second.accept_prob)
        end
        @test getfield(stats, statistic) ≈ expected_statistic
        @test KineticSamplers.parameters(state) === params
        other = KineticSampler(MCLMC(); adaptation = IsokineticParameters(0.4, 1.5, ones(d)), n)
        alg isa MCLMC || @test_throws "is not MCLMC" KineticSamplers.step(
            Xoshiro.(1:K), ℓ, other, state
        )
    end

    @testset "blocks without positions" begin
        sampler = KineticSampler(MCLMC(); adaptation = IsokineticParameters(0.4, 1.5, ones(d)), n, recorder = KineticSamplers.NoPositions())
        state = KineticSamplers.initialize(Xoshiro.(1:K), ℓ, sampler, Θ)
        State = typeof(state)
        transition, state = KineticSamplers.step(Xoshiro.(1:K), ℓ, sampler, state)
        @test isnothing(transition)
        @test typeof(state) == State
        @test KineticSamplers.getstats(state).steps == n
    end

    @testset "step! writes the block of step into the state: $name" for (name, alg, params, _) in samplers
        sampler = KineticSampler(alg; adaptation = params, n)
        state = KineticSamplers.initialize(Xoshiro.(1:K), ℓ, sampler, Θ)
        expected, next = KineticSamplers.step(Xoshiro.(10 .+ (1:K)), ℓ, sampler, state)
        θ, trace = KineticSamplers.getparams(state), state.trace
        positions = KineticSamplers.step!(Xoshiro.(10 .+ (1:K)), state, ℓ, sampler)
        @test positions === trace.positions && KineticSamplers.getparams(state) === θ
        @test positions == expected
        @test KineticSamplers.getparams(state) == KineticSamplers.getparams(next)
        @test state.chains.state.logp == next.chains.state.logp
        @test (KineticSamplers.getstats(state).block, KineticSamplers.getstats(state).steps) == (0, 0)
    end

    @testset "overridden parameters run the next blocks" begin
        alg, params = MCLMC(), IsokineticParameters(0.4, 1.5, ones(d))
        sampler = KineticSampler(alg; adaptation = params, n)
        state = KineticSamplers.initialize(Xoshiro.(1:K), ℓ, sampler, Θ)
        overridden = IsokineticParameters(0.2, 0.9, ones(d))
        state = KineticSamplers.setparameters!!(ℓ, state, overridden)
        @test KineticSamplers.parameters(state) === overridden
        positions, state = KineticSamplers.step(Xoshiro.(1:K), ℓ, sampler, state)
        chains = KineticSamplers.init_chains(Xoshiro.(1:K), ℓ, alg, Θ)
        _, expected = KineticSamplers.run(Xoshiro.(1:K), ℓ, alg, overridden, chains, n)
        @test positions == expected.positions
        @test KineticSamplers.getstats(state).step_size == 0.2
        @test_throws "the parameters must keep the type" KineticSamplers.setparameters!!(
            ℓ, state, IsokineticParameters(0.2f0, 0.9, ones(d))
        )
    end

    @testset "positions set in the chains' memory: $name" for (name, alg, params, _) in samplers
        sampler = KineticSampler(alg; adaptation = params, n)
        state = KineticSamplers.initialize(Xoshiro.(1:K), ℓ, sampler, Θ)
        _, state = KineticSamplers.step(Xoshiro.(10 .+ (1:K)), ℓ, sampler, state)
        chain_leaves = KineticSamplers.leaves(state.chains)
        velocities = alg isa WALNUTS ? nothing : copy(state.chains.state.u)
        Θ′ = randn(Xoshiro(3), d, K)
        state = KineticSamplers.setparams!!(ℓ, state, Θ′)
        @test all(map(===, KineticSamplers.leaves(state.chains), chain_leaves))
        @test KineticSamplers.getparams(state) == Θ′
        alg isa WALNUTS || @test state.chains.state.u == velocities
        for k in 1:K
            logp, grad = KineticSamplers.logdensity_and_gradient(ℓ, Θ′[:, k])
            @test KineticSamplers.getstats(state).logp[k] == logp
            @test state.chains.state.grad[:, k] == grad
        end
        _, expected = KineticSamplers.run(Xoshiro.(20 .+ (1:K)), ℓ, alg, params, copy(state.chains), n)
        positions, _ = KineticSamplers.step(Xoshiro.(20 .+ (1:K)), ℓ, sampler, state)
        @test positions == expected.positions
        @test KineticSamplers.setparams!!(ℓ, state, KineticSamplers.getparams(state)) === state
        @test_throws "positions of size (4, 2) for chains of size (4, 3)" KineticSamplers.setparams!!(
            ℓ, state, Θ′[:, 1:2]
        )
    end

    @testset "the adaptation must suit the sampler" begin
        @test_throws "the block length n must be at least 1, got 0" KineticSampler(
            WALNUTS(); adaptation = WalnutsParameters(0.5, ones(d)), n = 0
        )
        @test_throws "1 generators for 3 chains" KineticSamplers.initialize(
            [Xoshiro(1)], ℓ, KineticSampler(WALNUTS(); adaptation = WalnutsParameters(0.5, ones(d)), n), Θ
        )
    end

    @testset "the warmup of a PooledAdaptation, a block per step: $name" for (name, alg, _, statistic) in samplers
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        chains, params, history = pooled_warmup(Xoshiro.(1:K), ℓ, adapt, alg, Θ)
        @test count(history.refit) > 0
        sampler = KineticSampler(alg; adaptation = adapt)
        @test sampler.n == 10
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
        @test !KineticSamplers.warmup_done(sampler, state)
        stats = KineticSamplers.getstats(state)
        @test (stats.phase, stats.block, stats.steps) == (:adaptation, 0, 0)
        @test isnan(getfield(stats, statistic))
        State = typeof(state)
        blocks = 0
        while !KineticSamplers.warmup_done(sampler, state)
            transition, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
            blocks += 1
            @test isnothing(transition)
            @test typeof(state) == State
        end
        @test blocks == 300
        @test KineticSamplers.getparams(state) == chains.state.θ
        @test KineticSamplers.leaves(KineticSamplers.parameters(state)) == KineticSamplers.leaves(params)
        stepped_history = KineticSamplers.warmup_history(state)
        @test isequal(stepped_history[keys(history)], history)
        @test stepped_history.windows == ()
        stats = KineticSamplers.getstats(state)
        @test (stats.phase, stats.block, stats.steps) == (:adaptation, 300, 3000)
        @test stats.step_size == params.step_size
        @test !isnan(getfield(stats, statistic))
        @test_throws "the warmup is done" KineticSamplers.step_warmup(
            rngs, ℓ, sampler, state
        )

        _, expected = KineticSamplers.run(Xoshiro.(10 .+ (1:K)), ℓ, alg, params, chains, 10)
        positions, state = KineticSamplers.step(Xoshiro.(10 .+ (1:K)), ℓ, sampler, state)
        @test positions == expected.positions
        @test typeof(state) == State
        stats = KineticSamplers.getstats(state)
        @test (stats.phase, stats.block, stats.steps) == (:sampling, 1, 10)
        @test KineticSamplers.warmup_done(sampler, state)
    end

    @testset "a sampling step ends the warmup early" begin
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        sampler = KineticSampler(MCLMC(); adaptation = adapt)
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
        _, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
        params = KineticSamplers.parameters(state)
        _, expected = KineticSamplers.run(Xoshiro.(10 .+ (1:K)), ℓ, MCLMC(), params, copy(state.chains), 10)
        positions, state = KineticSamplers.step(Xoshiro.(10 .+ (1:K)), ℓ, sampler, state)
        @test positions == expected.positions
        @test KineticSamplers.warmup_done(sampler, state)
        @test (KineticSamplers.getstats(state).phase, KineticSamplers.getstats(state).block) == (:sampling, 1)
        @test_throws "the warmup is done" KineticSamplers.step_warmup(
            rngs, ℓ, sampler, state
        )
    end

    @testset "step! samples during the warmup without ending it" begin
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        sampler = KineticSampler(MCLMC(); adaptation = adapt)
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
        _, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
        params = KineticSamplers.parameters(state)
        _, expected = KineticSamplers.run(Xoshiro.(10 .+ (1:K)), ℓ, MCLMC(), params, copy(state.chains), 10)
        positions = KineticSamplers.step!(Xoshiro.(10 .+ (1:K)), state, ℓ, sampler)
        @test positions == expected.positions
        @test !KineticSamplers.warmup_done(sampler, state)
        @test (KineticSamplers.getstats(state).phase, KineticSamplers.getstats(state).block) == (:adaptation, 1)
        _, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
        @test KineticSamplers.getstats(state).block == 2
    end

    @testset "a PooledAdaptation sets the block length" begin
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        @test KineticSampler(MCLMC(); adaptation = adapt, n = 10).n == 10
        @test_throws "n = 20 differs from the PooledAdaptation's block length 10" KineticSampler(
            MCLMC(); adaptation = adapt, n = 20
        )
        @test_throws "with fixed parameters, warmup_alg must be alg" KineticSampler(
            MCLMC(); adaptation = IsokineticParameters(0.4, 1.5, ones(d)), n,
            warmup_alg = MCLMC(; max_step_halvings = 0)
        )
    end

    windowed = [
        ("MAMS", MAMS(; thin = 2, shared_steps = false), KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, window_iterations = 2)),
        ("MCLMC, refit windows", MCLMC(), KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, window_iterations = 2, refit_window = 100)),
        ("MCLMC, all coordinates", MCLMC(), KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, window_coordinates = :all)),
    ]
    @testset "the windows of a PooledAdaptation, a block per step: $name" for (name, alg, adapt) in windowed
        chains, params, history = pooled_warmup(Xoshiro.(1:K), ℓ, adapt, alg, Θ)
        phases = Symbol[]
        steps = Int[]
        pooled_warmup(
            Xoshiro.(1:K), ℓ, adapt, alg, Θ;
            each_block = info -> (push!(phases, info.phase); push!(steps, info.steps))
        )
        sampler = KineticSampler(alg; adaptation = adapt)
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
        State = typeof(state)
        stepped_phases = Symbol[]
        stepped_steps = Int[]
        while !KineticSamplers.warmup_done(sampler, state)
            _, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
            @test typeof(state) == State
            stats = KineticSamplers.getstats(state)
            @test !isnan(alg isa MAMS ? stats.acceptance : stats.energy_variance)
            push!(stepped_phases, stats.phase)
            push!(stepped_steps, stats.steps)
        end
        @test stepped_phases == phases
        @test stepped_steps == steps
        @test :window in phases
        @test KineticSamplers.getparams(state) == chains.state.θ
        @test KineticSamplers.leaves(KineticSamplers.parameters(state)) == KineticSamplers.leaves(params)
        @test isequal(KineticSamplers.warmup_history(state), history)
        @test KineticSamplers.getstats(state).block == length(phases)
    end

    @testset "warm up without step halvings, sample with them and overridden parameters" begin
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, refit_window = 100)
        warmup_alg, alg = MCLMC(; max_step_halvings = 0), MCLMC()
        chains, params, history = pooled_warmup(Xoshiro.(1:K), ℓ, adapt, warmup_alg, Θ; check = false)
        sampler = KineticSampler(alg; adaptation = adapt, warmup_alg, check = false)
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
        State = typeof(state)
        while !KineticSamplers.warmup_done(sampler, state)
            _, state = KineticSamplers.step_warmup(rngs, ℓ, sampler, state)
        end
        @test state.alg == warmup_alg
        @test KineticSamplers.getparams(state) == chains.state.θ
        @test KineticSamplers.leaves(KineticSamplers.parameters(state)) == KineticSamplers.leaves(params)
        @test isequal(KineticSamplers.warmup_history(state), history)

        tuned = KineticSamplers.parameters(state)
        h, L = 0.9 * tuned.step_size, 1.2 * tuned.trajectory_length
        overridden = IsokineticParameters(h, L, tuned.inverse_mass)
        state = KineticSamplers.setparameters!!(ℓ, state, overridden)
        _, expected = KineticSamplers.run(Xoshiro.(10 .+ (1:K)), ℓ, alg, overridden, chains, sampler.n)
        positions, state = KineticSamplers.step(Xoshiro.(10 .+ (1:K)), ℓ, sampler, state)
        @test positions == expected.positions
        @test typeof(state) == State
        @test state.alg == alg
        stats = KineticSamplers.getstats(state)
        @test (stats.phase, stats.block, stats.step_size, stats.trajectory_length) == (:sampling, 1, h, L)
        @test isequal(KineticSamplers.warmup_history(state), history)

        other = KineticSampler(alg; adaptation = adapt, warmup_alg = MCLMC(; max_step_halvings = 1))
        fresh = KineticSamplers.initialize(rngs, ℓ, sampler, Θ)
        @test_throws "is not MCLMC" KineticSamplers.step_warmup(rngs, ℓ, other, fresh)
        @test_throws "is not MCLMC" KineticSamplers.step(rngs, ℓ, other, fresh)
    end
end
