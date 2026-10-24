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

    @testset "low-rank mass adaptation" begin
        @testset "LowRankMassAdaptation" begin
            la = Walnuts.LowRankMassAdaptation(1000)
            @test (la.early_end, la.final_start) == (300, 850)
            @test_throws "num_warmup must be at least 1" Walnuts.LowRankMassAdaptation(0)
            @test_throws "eigval_cutoff must be greater than 1" Walnuts.LowRankMassAdaptation(
                100; eigval_cutoff = 1.0
            )
            @test_throws "low_rank needs adapt_mass = true" WalnutsAdaptation(;
                low_rank = la, adapt_mass = false
            )
        end

        @testset "windows follow nutpie's schedule: $n" for n in (50, 400, 1000, 3000)
            la = Walnuts.LowRankMassAdaptation(n)
            expected = nutpie_window_counts(n)
            count, split, window = 0, 0, la.first_window
            counts = map(0:(n - 1)) do draw
                (; count, split, window) = Walnuts.window_update(la, draw, count, split, window)
                count
            end
            @test counts == expected
            @test la.capacity >= maximum(expected)
        end

        @testset "caps bound the windows and the rank" begin
            la = Walnuts.LowRankMassAdaptation(3000; max_window = 150, max_rank = 20)
            @test la.capacity <= 2 * 150 + 1
            count, split, window = 0, 0, la.first_window
            for draw in 0:2999
                (; count, split, window) = Walnuts.window_update(la, draw, count, split, window)
                @test count <= la.capacity && window <= 150
            end
            @test Walnuts.low_rank_dimension(la, 1000) == 20
            ms = Walnuts.fresh_mass(la, zeros(1000), ones(1000))
            @test size(ms.inverse_mass.vecs) == (1000, 20)
            @test size(ms.draws) == (1000, la.capacity)
            @test Walnuts.LowRankMassAdaptation(3000).capacity == 1270
            @test_throws "max_rank must be at least 1 or nothing" Walnuts.LowRankMassAdaptation(
                100; max_rank = 0
            )
        end

        estimate_cases = [
            ("full space", 5, 12, (;)),
            ("full space, fewer draws than dimensions", 8, 3, (;)),
            ("full space, max_rank = 2", 8, 12, (; max_rank = 2)),
            ("span of the draws", 60, 12, (; max_window = 8)),
            ("span of the draws, max_rank = 3", 60, 12, (; max_window = 8, max_rank = 3)),
        ]
        @testset "estimate matches nutpie's: $name" for (name, d, n, caps) in estimate_cases
            la = Walnuts.LowRankMassAdaptation(100; caps...)
            @test Walnuts.full_space(la, d) == (d <= 2 * la.capacity)
            rng = Xoshiro(d + n)
            mixing = randn(rng, d, d)
            draws = mixing * randn(rng, d, n) .+ randn(rng, d)
            grads = -(inv(mixing * mixing') * draws) .+ 0.1 .* randn(rng, d, n)
            capacity = la.capacity
            start = capacity - 2
            columns = [mod(start + j, capacity) + 1 for j in 0:(n - 1)]
            draw_buffer, grad_buffer = randn(rng, d, capacity), randn(rng, d, capacity)
            draw_buffer[:, columns], grad_buffer[:, columns] = draws, grads
            previous = Walnuts.initial_low_rank(la, ones(d), zeros(d))
            estimate = Walnuts.estimate_low_rank(
                la, draw_buffer, grad_buffer, collect(1:capacity), start, n, previous
            )
            @test size(estimate.vecs, 2) == Walnuts.low_rank_dimension(la, d)
            max_rank = something(get(caps, :max_rank, nothing), d)
            # γ = 1e-5 makes the covariances ill-conditioned, so the two routes to their
            # square roots differ in the sixth digit.
            @test dense_inverse_mass(estimate) ≈
                nutpie_low_rank(draws, grads, la.gamma, 2.0; max_rank) rtol = 1.0e-4
        end

        @testset "a coordinate that does not vary keeps the previous estimate" begin
            d, n = 4, 6
            la = Walnuts.LowRankMassAdaptation(100)
            draws, grads = zeros(d, la.capacity), zeros(d, la.capacity)
            draws[:, 1:n] = randn(Xoshiro(1), d, n)
            grads[:, 1:n] = randn(Xoshiro(2), d, n)
            draws[2, 1:n] .= 0.5
            grads[2, 1:n] .= -0.25
            previous = Walnuts.initial_low_rank(la, fill(2.0, d), zeros(d))
            estimate = Walnuts.estimate_low_rank(
                la, draws, grads, collect(1:la.capacity), 0, n, previous
            )
            @test dense_inverse_mass(estimate) == dense_inverse_mass(previous)
        end

        @testset "estimates come at switches and every update_every draws" begin
            d, n = 3, 200
            rng = Xoshiro(9)
            draws, grads = randn(rng, d, n), randn(rng, d, n)
            for update_every in (1, 7, nothing)
                la = Walnuts.LowRankMassAdaptation(n; update_every)
                ms = Walnuts.fresh_mass(la, zeros(d), ones(d))
                count, split, window, last = 0, 0, la.first_window, 0
                for draw in 0:(n - 1)
                    (; adapting, switching, count, split, window) =
                        Walnuts.window_update(la, draw, count, split, window)
                    ms = Walnuts.observe_mass(la, ms, draw, draws[:, draw + 1], grads[:, draw + 1])
                    due = switching || draw - last >= something(update_every, typemax(Int))
                    expected = adapting && count >= 3 && due
                    @test (ms.last_update == draw) == (expected || (draw == 0 && last == 0))
                    last = expected ? draw : last
                end
            end
        end

        @testset "kept draws are the windows' draws" begin
            d, n = 4, 120
            la = Walnuts.LowRankMassAdaptation(n)
            rng = Xoshiro(7)
            draws, grads = randn(rng, d, n), randn(rng, d, n)
            ms = Walnuts.fresh_mass(la, zeros(d), ones(d))
            expected = nutpie_window_counts(n)
            for draw in 0:(n - 1)
                ms = Walnuts.observe_mass(la, ms, draw, draws[:, draw + 1], grads[:, draw + 1])
                @test ms.count == expected[draw + 1]
            end
            final = la.final_start
            kept = (final - ms.count + 1):final
            @test dense_inverse_mass(ms.inverse_mass) ≈
                nutpie_low_rank(draws[:, kept], grads[:, kept], la.gamma, 2.0) rtol = 1.0e-4
        end

        @testset "adapts to a correlated Gaussian and then samples it" begin
            d = 6
            rng = Xoshiro(12)
            basis = Matrix(qr(randn(rng, d, d)).Q)
            cov = basis * Diagonal([100.0, 25.0, 1.0, 1.0, 0.04, 0.01]) * basis'
            target = CorrelatedGaussian(fill(2.0, d), cov)
            n = 1000
            low_rank = WalnutsAdaptation(;
                step_size_adaptation = :dual_averaging, low_rank = Walnuts.LowRankMassAdaptation(n)
            )
            astate, _ = Walnuts.run(
                Xoshiro(13), low_rank, alg, target,
                Walnuts.init(low_rank, target, zeros(d)), n
            )
            params = Walnuts.parameters(low_rank, astate)
            @test params.inverse_mass isa LowRankInverseMass
            precision_in_metric = dense_inverse_mass(params.inverse_mass) * inv(cov)
            @test all(x -> 0.5 < x < 2, real.(eigvals(precision_in_metric)))
            _, trace = Walnuts.run(Xoshiro(14), alg, target, params, astate.state, 4000)
            draws = permutedims(trace.positions)
            for k in 1:d
                x = draws[:, k]
                @test abs(mean(x) - 2.0) < 5 * mcse(x)
                @test abs(std(x) - sqrt(cov[k, k])) < 5 * mcse(x; kind = std)
            end
        end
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
