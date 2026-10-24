@testset "adaptation" begin
    alg = WALNUTS()
    adapt = WalnutsAdaptation()

    @testset "WalnutsAdaptation" begin
        @test (adapt.mass_init_count, adapt.max_macro_steps_target) == (4.0, 15.0)
        @test (adapt.target_accept, adapt.learning_rate, adapt.beta) == (0.8, 0.05, (0.8, 0.9))
        @test adapt.adapt_mass && adapt.adapt_min_micro_steps && adapt.min_micro_steps == 1
        @test WalnutsAdaptation(;
            target_accept = 0.9f0, learning_rate = 0.05f0, beta = (0.8f0, 0.9f0),
            epsilon = 1.0f-4, learning_rate_decay = 0.5f0, mass_init_count = 4.0f0,
            max_macro_steps_target = 15.0f0
        ) isa WalnutsAdaptation{Float32}
        @test_throws "target_accept must be in (0, 1)" WalnutsAdaptation(; target_accept = 1.0)
        @test_throws "mass_init_count must be finite and positive" WalnutsAdaptation(;
            mass_init_count = 0
        )
        @test_throws "max_macro_steps_target must be finite and positive" WalnutsAdaptation(;
            max_macro_steps_target = Inf
        )
        @test_throws "min_micro_steps must be at least 1" WalnutsAdaptation(; min_micro_steps = 0)
        @test isnothing(adapt.divergence_threshold)
        @test WalnutsAdaptation(; divergence_threshold = 1000).divergence_threshold === 1000.0
        @test_throws "divergence_threshold must be positive or nothing" WalnutsAdaptation(;
            divergence_threshold = 0.0
        )
    end

    @testset "a relaxed opening phase moves a chain started far away" begin
        target = DiagonalGaussian(fill(1.0e-3, 4))
        θ0 = fill(2.0, 4)
        strict, _ = Walnuts.run(
            Xoshiro(5), adapt, alg, target, Walnuts.init(adapt, target, θ0),
            75
        )
        @test strict.state.θ == θ0
        opening = WalnutsAdaptation(; divergence_threshold = 1000.0)
        relaxed, trace = Walnuts.run(
            Xoshiro(5), opening, alg, target,
            Walnuts.init(opening, target, θ0), 75
        )
        @test maximum(abs, relaxed.state.θ) < 0.01
        @test !any(trace.leaf_failed[(end - 9):end])

        restarted = Walnuts.restart(adapt, relaxed)
        @test restarted.state === relaxed.state
        @test restarted.iteration == 0 && restarted.step_size.t == 0
        params = Walnuts.parameters(adapt, restarted)
        @test params.step_size ≈ Walnuts.parameters(opening, relaxed).step_size
        @test params.inverse_mass ≈ Walnuts.parameters(opening, relaxed).inverse_mass
    end

    @testset "Walnuts.run equals repeated Walnuts.step" begin
        target = DiagonalGaussian([1.0, 2.0, 3.0])
        astate = Walnuts.init(adapt, target, zeros(3); step_size = 0.5)
        stepped = astate
        rng = Xoshiro(1)
        step_sizes = map(1:100) do _
            stepped, info = Walnuts.step(rng, adapt, alg, target, stepped)
            info.step_size
        end
        ran, trace = Walnuts.run(Xoshiro(1), adapt, alg, target, astate, 100)
        @test trace.step_size == step_sizes
        @test trace.positions[:, end] == stepped.state.θ
        for name in fieldnames(WalnutsParameters)
            @test getfield(Walnuts.parameters(adapt, ran), name) ==
                getfield(Walnuts.parameters(adapt, stepped), name)
        end
        @test ran.iteration == stepped.iteration == 100
        @test Walnuts.parameters(adapt, astate).inverse_mass == fill(1.0, 3)
    end

    @testset "adapts to a Gaussian and then samples it" begin
        scales = [0.1, 1.0, 10.0]
        target = DiagonalGaussian(scales)
        astate, _ = Walnuts.run(
            Xoshiro(2), adapt, alg, target,
            Walnuts.init(adapt, target, ones(3)), 500
        )
        params = Walnuts.parameters(adapt, astate)
        @test params.inverse_mass ≈ scales .^ 2 rtol = 0.05
        @test 0.5 < params.step_size < 2
        _, trace = Walnuts.run(Xoshiro(3), alg, target, params, astate.state, 4000)
        for j in axes(trace.positions, 1)
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - scales[j]^2) / mcse(abs2.(x))) < 5
        end
        @test 0.6 < mean(trace.accept_stat) < 1
    end

    @testset "adapt_mass = false keeps the initial mass" begin
        fixed = WalnutsAdaptation(; adapt_mass = false)
        target = DiagonalGaussian([1.0, 2.0, 3.0])
        inverse_mass = [0.5, 0.25, 0.125]
        astate, _ = Walnuts.run(
            Xoshiro(4), fixed, alg, target,
            Walnuts.init(
                fixed, target, zeros(3); step_size = 0.5,
                inverse_mass
            ), 50
        )
        @test Walnuts.parameters(fixed, astate).inverse_mass == inverse_mass
    end

    @testset "min_micro_steps follows the mean trajectory size" begin
        target = DiagonalGaussian(ones(2))
        astate = Walnuts.init(adapt, target, zeros(2); step_size = 0.5)
        with_sizes(total, count) =
            Walnuts.WalnutsAdaptationState(
            astate.state, astate.step_size, astate.mass, total, count, 0
        )
        @test Walnuts.min_micro_steps(adapt, with_sizes(2.0, 1.0)) == 1
        @test Walnuts.min_micro_steps(adapt, with_sizes(22.4, 1.0)) == 1
        @test Walnuts.min_micro_steps(adapt, with_sizes(22.5, 1.0)) == 2
        @test Walnuts.min_micro_steps(adapt, with_sizes(100.0, 2.0)) == 3
        @test Walnuts.min_micro_steps(
            WalnutsAdaptation(; min_micro_steps = 4),
            with_sizes(2.0, 1.0)
        ) == 4
        no_adapt = WalnutsAdaptation(; adapt_min_micro_steps = false)
        @test Walnuts.min_micro_steps(no_adapt, with_sizes(100.0, 1.0)) == 1
    end

    @testset "dual averaging" begin
        da = Walnuts.DualAveragingStepSize(0.5; target_accept = 0.8)
        hbar, x, xbar, μ = 0.0, log(0.5), log(0.5), log(5.0)
        for (t, α) in enumerate([0.1, 0.9, 0.7, 1.0, 0.0, 0.85])
            da = Walnuts.update(da, α)
            hbar = (1 - 1 / (t + 10)) * hbar + (0.8 - α) / (t + 10)
            x = μ - sqrt(t) / 0.05 * hbar
            xbar = t^-0.75 * x + (1 - t^-0.75) * xbar
        end
        @test Walnuts.step_size(da) ≈ exp(x)
        @test Walnuts.adapted_step_size(da) ≈ exp(xbar)

        @test_throws "step_size_adaptation must be :adam or :dual_averaging" WalnutsAdaptation(;
            step_size_adaptation = :nesterov
        )
        scales = [0.1, 1.0, 10.0]
        target = DiagonalGaussian(scales)
        dual = WalnutsAdaptation(; step_size_adaptation = :dual_averaging)
        astate, _ = Walnuts.run(
            Xoshiro(2), dual, alg, target, Walnuts.init(dual, target, ones(3)), 500
        )
        params = Walnuts.parameters(dual, astate)
        @test params.step_size == Walnuts.adapted_step_size(astate.step_size)
        @test params.inverse_mass ≈ scales .^ 2 rtol = 0.05
        _, trace = Walnuts.run(Xoshiro(3), alg, target, params, astate.state, 4000)
        for j in axes(trace.positions, 1)
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - scales[j]^2) / mcse(abs2.(x))) < 5
        end
        restarted = Walnuts.restart(adapt, astate)
        @test restarted.step_size isa AdamStepSize
        @test Walnuts.step_size(restarted.step_size) ≈ Walnuts.step_size(astate.step_size)
    end

    @testset "Walnuts.converged" begin
        target = DiagonalGaussian(ones(2))
        at_step(h; inverse_mass = ones(2)) =
            Walnuts.init(adapt, target, zeros(2); step_size = h, inverse_mass)
        @test Walnuts.converged(adapt, [at_step(0.5), at_step(0.52), at_step(0.49)])
        @test !Walnuts.converged(adapt, [at_step(0.5), at_step(0.8)])
        @test !Walnuts.converged(adapt, [at_step(0.5), at_step(0.5; inverse_mass = [0.1, 1.0])])
    end
end
