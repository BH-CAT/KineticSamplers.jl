@testset "adaptation" begin
    alg = WALNUTS()
    # walnutpie's adaptation, without an opening, for the tests of the mechanics.
    simple(num_warmup = 1000; kwargs...) = WalnutsAdaptation(
        num_warmup;
        opening = 0, step_size_rule = KineticSamplers.walnutpie_step_size_rule(),
        mass = KineticSamplers.DiagonalMassAdaptation(), kwargs...
    )
    adapt = simple()

    @testset "WalnutsAdaptation" begin
        defaults = WalnutsAdaptation(1000)
        @test defaults.opening == 75 && defaults.num_warmup == 1000
        @test_throws "num_warmup must be at least 1 and cover the opening (75 iterations), got 50" WalnutsAdaptation(
            50;
            mass = KineticSamplers.DiagonalMassAdaptation()
        )
        @test defaults.step_size_rule == KineticSamplers.DualAveraging()
        @test defaults.step_size_update === :transition
        @test defaults.mass == scheduled_low_rank(925)
        @test WalnutsAdaptation(500).mass ==
            scheduled_low_rank(425)
        @test defaults.max_macro_steps_target == 15.0
        @test defaults.target_accept == 0.8
        @test defaults.adapt_min_micro_steps && defaults.min_micro_steps == 1
        @test adapt.step_size_update === :macro_step
        @test WalnutsAdaptation(
            1000;
            target_accept = 0.9f0, max_macro_steps_target = 15.0f0,
            opening_logp_drop = 1000.0f0
        ) isa WalnutsAdaptation{Float32}
        @test_throws "step_size_rule must be an Optimisers.jl rule" WalnutsAdaptation(
            1000;
            step_size_rule = :adam
        )
        @test_throws "step_size_update must be :macro_step or :transition" WalnutsAdaptation(
            1000;
            step_size_update = :draw
        )
        @test_throws "target_accept must be in (0, 1)" WalnutsAdaptation(1000; target_accept = 1.0)
        @test_throws MethodError WalnutsAdaptation(0.8)
        @test_throws MethodError KineticSamplers.DiagonalMassAdaptation(4.0)
        @test_throws "init_count must be finite and positive" KineticSamplers.DiagonalMassAdaptation(;
            init_count = 0
        )
        @test_throws "mass must be a DiagonalMassAdaptation, a LowRankMassAdaptation, a HistoryMassAdaptation or an inverse mass" WalnutsAdaptation(
            1000;
            mass = :diagonal
        )
        @test_throws "max_macro_steps_target must be finite and positive" WalnutsAdaptation(
            1000;
            max_macro_steps_target = Inf
        )
        @test_throws "min_micro_steps must be at least 1" WalnutsAdaptation(1000; min_micro_steps = 0)
        @test adapt.opening == 0 && adapt.opening_logp_drop == 1000.0
        @test WalnutsAdaptation(1000; opening_logp_drop = 100).opening_logp_drop === 100.0
        @test_throws "opening_logp_drop must be finite and positive" WalnutsAdaptation(
            1000;
            opening_logp_drop = 0.0
        )
        @test_throws "opening must be nonnegative" WalnutsAdaptation(1000; opening = -1)
        rule = KineticSamplers.DualAveraging()
        @test_throws MethodError WalnutsAdaptation(1000; step_size = rule)
        @test_throws MethodError WalnutsAdaptation(1000; divergence_threshold = 100.0)
        @test_throws MethodError KineticSamplers.IsokineticAdaptation(1000; step_size = rule)
        @test_throws MethodError WalnutsAdaptation(; num_warmup = 1000)
        @test_throws MethodError KineticSamplers.IsokineticAdaptation(; num_warmup = 1000)
        @test_throws MethodError KineticSamplers.PooledAdaptation(1000; step_size = rule)
        for mass in (
                [1.0, 0.0], [1.0, NaN],
                KineticSamplers.LowRankInverseMass([1.0, 1.0], [1.0 0.0]', [-1.0]),
            )
            @test_throws "a fixed inverse mass must be finite and positive" WalnutsAdaptation(
                1000;
                mass
            )
        end
    end

    @testset "KineticSamplers.warmup runs init and all num_warmup iterations" begin
        target = DiagonalGaussian([0.5, 1.0, 2.0])
        θ0 = fill(3.0, 3)
        with_opening = simple(120; opening = 20)
        state, params, trace = KineticSamplers.warmup(
            Xoshiro(7), target, with_opening, alg, θ0; step_size = 0.3
        )
        rng = Xoshiro(7)
        astate = KineticSamplers.init(rng, target, with_opening, alg, θ0; step_size = 0.3)
        expected, expected_trace = KineticSamplers.run(rng, target, with_opening, alg, astate, 120)
        @test state.θ == expected.state.θ
        expected_params = KineticSamplers.parameters(with_opening, expected)
        for name in fieldnames(WalnutsParams)
            @test getfield(params, name) == getfield(expected_params, name)
        end
        @test trace.positions == expected_trace.positions
        @test size(trace.positions, 2) == 120
    end

    @testset "an opening phase moves a chain started far away" begin
        target = DiagonalGaussian(fill(1.0e-3, 4))
        θ0 = fill(2.0, 4)
        strict, _ = KineticSamplers.run(
            Xoshiro(5), target, adapt, alg, KineticSamplers.init(Xoshiro(0), target, adapt, alg, θ0), 75
        )
        @test strict.state.θ == θ0

        # Adam's small steps shrink the step size too slowly to leave the start.
        with_opening = simple(; opening = 75, step_size_rule = KineticSamplers.DualAveraging())
        ostate = KineticSamplers.init(Xoshiro(0), target, with_opening, alg, θ0)
        @test ostate isa KineticSamplers.OpeningState && ostate.remaining == 75
        astate, trace = KineticSamplers.run(Xoshiro(5), target, with_opening, alg, ostate, 100)
        @test astate isa KineticSamplers.WalnutsAdaptationState
        @test astate.iteration == 25
        @test maximum(abs, trace.positions[:, 75]) < 0.01
        @test trace.logp ≈ map(eachcol(trace.positions)) do θ
            LogDensityProblems.logdensity(target, θ)
        end
        @test !any(trace.leaf_failed[66:75])
        # A run shorter than the opening stays in it, as the same steps do.
        short, short_trace = KineticSamplers.run(Xoshiro(5), target, with_opening, alg, ostate, 74)
        @test short isa KineticSamplers.OpeningState && short.remaining == 1
        @test short_trace.positions == trace.positions[:, 1:74]
        stepped, rng = ostate, Xoshiro(5)
        for _ in 1:74
            stepped, _ = KineticSamplers.kernel_step(rng, target, with_opening, alg, stepped)
        end
        @test short.astate.state.θ == stepped.astate.state.θ
        partway = ostate
        rng = Xoshiro(5)
        for _ in 1:70
            partway, _ = KineticSamplers.kernel_step(rng, target, with_opening, alg, partway)
        end
        @test partway.remaining == 5
        finished, _ = KineticSamplers.run(rng, target, with_opening, alg, partway, 5)
        @test finished isa KineticSamplers.WalnutsAdaptationState && finished.iteration == 0
        @test KineticSamplers.restart(adapt, ostate).state === ostate.astate.state

        stepped = ostate
        rng = Xoshiro(5)
        for _ in 1:100
            stepped, _ = KineticSamplers.kernel_step(rng, target, with_opening, alg, stepped)
        end
        @test stepped.state.θ == astate.state.θ
        for name in fieldnames(WalnutsParams)
            @test getfield(KineticSamplers.parameters(with_opening, stepped), name) ==
                getfield(KineticSamplers.parameters(with_opening, astate), name)
        end

        restarted = KineticSamplers.restart(adapt, astate)
        @test restarted.state === astate.state
        @test restarted.iteration == 0 && last(restarted.step_size.state) == 0
        params = KineticSamplers.parameters(adapt, restarted)
        @test params.step_size ≈ KineticSamplers.step_size(astate)
        @test params.inverse_mass ≈ KineticSamplers.parameters(with_opening, astate).inverse_mass
    end

    @testset "KineticSamplers.run equals repeated KineticSamplers.kernel_step" begin
        target = DiagonalGaussian([1.0, 2.0, 3.0])
        astate = KineticSamplers.init(Xoshiro(0), target, adapt, alg, zeros(3); step_size = 0.5)
        stepped = astate
        rng = Xoshiro(1)
        step_sizes = map(1:100) do _
            stepped, info = KineticSamplers.kernel_step(rng, target, adapt, alg, stepped)
            info.step_size
        end
        ran, trace = KineticSamplers.run(Xoshiro(1), target, adapt, alg, astate, 100)
        @test trace.step_size == step_sizes
        @test trace.positions[:, end] == stepped.state.θ
        for name in fieldnames(WalnutsParams)
            @test getfield(KineticSamplers.parameters(adapt, ran), name) ==
                getfield(KineticSamplers.parameters(adapt, stepped), name)
        end
        @test ran.iteration == stepped.iteration == 100
        @test KineticSamplers.parameters(adapt, astate).inverse_mass == fill(1.0, 3)
    end

    @testset "adapts to a Gaussian and then samples it" begin
        scales = [0.1, 1.0, 10.0]
        target = DiagonalGaussian(scales)
        astate, _ = KineticSamplers.run(
            Xoshiro(2), target, adapt, alg,
            KineticSamplers.init(Xoshiro(0), target, adapt, alg, ones(3)), 500
        )
        params = KineticSamplers.parameters(adapt, astate)
        @test params.inverse_mass ≈ scales .^ 2 rtol = 0.05
        @test 0.5 < params.step_size < 2
        _, trace = KineticSamplers.run(Xoshiro(3), target, alg, params, astate.state, 4000)
        for j in axes(trace.positions, 1)
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - scales[j]^2) / mcse(abs2.(x))) < 5
        end
        @test 0.6 < mean(trace.accept_stat) < 1
    end

    @testset "an inverse mass as mass stays fixed" begin
        target = DiagonalGaussian([1.0, 2.0, 3.0])
        inverse_mass = [0.5, 0.25, 0.125]
        fixed = simple(; mass = inverse_mass)
        astate, _ = KineticSamplers.run(
            Xoshiro(4), target, fixed, alg,
            KineticSamplers.init(Xoshiro(0), target, fixed, alg, zeros(3); step_size = 0.5), 50
        )
        @test KineticSamplers.parameters(fixed, astate).inverse_mass == inverse_mass
        @test KineticSamplers.parameters(
            fixed,
            KineticSamplers.restart(fixed, astate)
        ).inverse_mass == inverse_mass
        @test_throws DimensionMismatch KineticSamplers.init(Xoshiro(0), target, fixed, alg, zeros(2))
        @test_throws "adapt.mass is a fixed inverse mass, so init takes no inverse_mass" KineticSamplers.init(
            Xoshiro(0), target, fixed, alg, zeros(3); inverse_mass = ones(3)
        )
        low_rank = KineticSamplers.LowRankInverseMass([1.0, 2.0, 3.0], [1.0 0.0 0.0]', [2.0])
        @test KineticSamplers.parameters(
            adapt, KineticSamplers.init(Xoshiro(0), target, adapt, alg, zeros(3); inverse_mass = low_rank)
        ).inverse_mass ≈ [2.0, 4.0, 9.0]
    end

    @testset "min_micro_steps follows the mean trajectory size" begin
        target = DiagonalGaussian(ones(2))
        astate = KineticSamplers.init(Xoshiro(0), target, adapt, alg, zeros(2); step_size = 0.5)
        with_sizes(total, count) =
            KineticSamplers.WalnutsAdaptationState(
            astate.state, astate.step_size, astate.mass, total, count, 0
        )
        @test KineticSamplers.min_micro_steps(adapt, with_sizes(2.0, 1.0)) == 1
        @test KineticSamplers.min_micro_steps(adapt, with_sizes(22.4, 1.0)) == 1
        @test KineticSamplers.min_micro_steps(adapt, with_sizes(22.5, 1.0)) == 2
        @test KineticSamplers.min_micro_steps(adapt, with_sizes(100.0, 2.0)) == 3
        @test KineticSamplers.min_micro_steps(
            simple(; min_micro_steps = 4),
            with_sizes(2.0, 1.0)
        ) == 4
        capped = simple(; max_min_micro_steps = 3)
        @test KineticSamplers.min_micro_steps(capped, with_sizes(100.0, 2.0)) == 3
        @test KineticSamplers.min_micro_steps(capped, with_sizes(1000.0, 1.0)) == 3
        @test KineticSamplers.min_micro_steps(capped, with_sizes(22.5, 1.0)) == 2
        @test simple().max_min_micro_steps == typemax(Int)
        @test_throws "max_min_micro_steps must be at least min_micro_steps = 2" simple(;
            min_micro_steps = 2, max_min_micro_steps = 1
        )
        no_adapt = simple(; adapt_min_micro_steps = false)
        @test KineticSamplers.min_micro_steps(no_adapt, with_sizes(100.0, 1.0)) == 1
    end

    @testset "dual averaging" begin
        scales = [0.1, 1.0, 10.0]
        target = DiagonalGaussian(scales)
        dual = simple(; step_size_rule = KineticSamplers.DualAveraging())
        @test dual.step_size_update === :transition
        astate, _ = KineticSamplers.run(
            Xoshiro(2), target, dual, alg, KineticSamplers.init(Xoshiro(0), target, dual, alg, ones(3)), 500
        )
        params = KineticSamplers.parameters(dual, astate)
        @test params.step_size == KineticSamplers.adapted_step_size(astate.step_size)
        @test params.inverse_mass ≈ scales .^ 2 rtol = 0.05
        _, trace = KineticSamplers.run(Xoshiro(3), target, alg, params, astate.state, 4000)
        for j in axes(trace.positions, 1)
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - scales[j]^2) / mcse(abs2.(x))) < 5
        end
        restarted = KineticSamplers.restart(adapt, astate)
        @test restarted.step_size.rule == KineticSamplers.walnutpie_step_size_rule()
        @test KineticSamplers.step_size(restarted.step_size) ==
            KineticSamplers.step_size(astate.step_size)
    end

    @testset "low-rank mass adaptation" begin
        @testset "LowRankMassAdaptation" begin
            la = scheduled_low_rank(1000)
            @test (la.early_end, la.final_start) == (300, 850)
            @test_throws "the adaptation leaves 0 warmup iterations for its LowRankMassAdaptation, which needs at least 1" scheduled_low_rank(0)
            @test_throws "the adaptation leaves 0 warmup iterations for its LowRankMassAdaptation" WalnutsAdaptation(75)
            @test_throws "this LowRankMassAdaptation has no schedule" KineticSamplers.fresh_mass(
                KineticSamplers.LowRankMassAdaptation(), zeros(2), ones(2)
            )
            @test_throws MethodError KineticSamplers.LowRankMassAdaptation(1000)
            @test_throws "eigval_cutoff must be greater than 1" KineticSamplers.LowRankMassAdaptation(;
                eigval_cutoff = 1.0
            )
        end

        @testset "windows follow nutpie's schedule: $n" for n in (50, 400, 1000, 3000)
            la = scheduled_low_rank(n)
            expected = nutpie_window_counts(n)
            count, split, window = 0, 0, la.first_window
            counts = map(0:(n - 1)) do draw
                (; count, split, window) =
                    KineticSamplers.window_update(la, draw, count, split, window)
                count
            end
            @test counts == expected
            @test la.capacity >= maximum(expected)
        end

        @testset "caps bound the windows and the rank" begin
            la = scheduled_low_rank(3000; max_window = 150, max_rank = 20)
            @test la.capacity <= 2 * 150 + 1
            count, split, window = 0, 0, la.first_window
            for draw in 0:2999
                (; count, split, window) =
                    KineticSamplers.window_update(la, draw, count, split, window)
                @test count <= la.capacity && window <= 150
            end
            @test KineticSamplers.low_rank_dimension(la, 1000) == 20
            ms = KineticSamplers.fresh_mass(la, zeros(1000), ones(1000))
            @test size(ms.inverse_mass.vecs) == (1000, 20)
            @test size(ms.draws) == (1000, la.capacity)
            @test scheduled_low_rank(3000).capacity == 1270
            @test_throws "max_rank must be at least 1 or nothing" KineticSamplers.LowRankMassAdaptation(;
                max_rank = 0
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
            la = scheduled_low_rank(100; caps...)
            @test KineticSamplers.full_space(la, d) == (d <= 2 * la.capacity)
            rng = Xoshiro(d + n)
            mixing = randn(rng, d, d)
            draws = mixing * randn(rng, d, n) .+ randn(rng, d)
            grads = -(inv(mixing * mixing') * draws) .+ 0.1 .* randn(rng, d, n)
            capacity = la.capacity
            start = capacity - 2
            columns = [mod(start + j, capacity) + 1 for j in 0:(n - 1)]
            draw_buffer, grad_buffer = randn(rng, d, capacity), randn(rng, d, capacity)
            draw_buffer[:, columns], grad_buffer[:, columns] = draws, grads
            previous = KineticSamplers.initial_low_rank(la, ones(d), zeros(d))
            estimate, _ = KineticSamplers.estimate_low_rank(
                la, draw_buffer, grad_buffer, collect(1:capacity), start, n, previous
            )
            @test size(estimate.vecs, 2) == KineticSamplers.low_rank_dimension(la, d)
            max_rank = something(get(caps, :max_rank, nothing), d)
            # γ = 1e-5 makes the covariances ill-conditioned, and the reference forms their
            # square roots from eigenvalues, which agrees to about the sixth digit.
            @test dense_inverse_mass(estimate) ≈
                nutpie_low_rank(draws, grads, la.gamma, 2.0; max_rank) rtol = 1.0e-4
            kept = estimate.vecs[:, estimate.vals .!= 1]
            @test kept' * kept ≈ I atol = 1.0e-12
        end

        @testset "estimate matches nutpie's over several row blocks" begin
            # Three blocks of KineticSamplers.FIT_BLOCK_ROWS rows, the last overlapping the second.
            # The reference's square roots lose the small eigenvalues of the covariances at
            # γ = 1e-5 in this dimension, so γ = 1, with directions strong enough to exceed the
            # cutoff.
            d, n = 2 * KineticSamplers.FIT_BLOCK_ROWS + 100, 12
            la =
                scheduled_low_rank(
                100; max_window = 8, max_rank = 6,
                gamma = 1.0
            )
            @test !KineticSamplers.full_space(la, d)
            rng = Xoshiro(16)
            scale = exp.(0.5 .* randn(rng, d))
            U = Matrix(qr(randn(rng, d, 2)).Q)
            λ = [1.0e6, 1.0e-6]
            z = randn(rng, d, n)
            draws = scale .* (z .+ U * ((sqrt.(λ) .- 1) .* (U' * z))) .+ 1
            grads = -(z .+ U * ((1 ./ sqrt.(λ) .- 1) .* (U' * z))) ./ scale
            draw_buffer, grad_buffer = zeros(d, la.capacity), zeros(d, la.capacity)
            draw_buffer[:, 1:n], grad_buffer[:, 1:n] = draws, grads
            previous = KineticSamplers.initial_low_rank(la, ones(d), zeros(d))
            estimate, _ = KineticSamplers.estimate_low_rank(
                la, draw_buffer, grad_buffer, collect(1:la.capacity), 0, n, previous
            )
            stds, vecs, vals = nutpie_low_rank_factors(draws, grads, la.gamma, 2.0; max_rank = 6)
            @test length(vals) == 6
            @test sort(estimate.vals) ≈ sort(vals) rtol = 1.0e-8
            apply(stds, vecs, vals, x) = stds .* (x .+ vecs * ((vals .- 1) .* (vecs' * x)))
            probes = randn(rng, d, 4)
            @test apply(estimate.stds, estimate.vecs, estimate.vals, probes) ≈
                apply(stds, vecs, vals, probes) rtol = 1.0e-8
            @test estimate.vecs' * estimate.vecs ≈ I atol = 1.0e-12
        end

        @testset "span_basis stays orthonormal for nearly parallel columns" begin
            base = normalize(randn(Xoshiro(14), 2000))
            data = reduce(hcat, (normalize(base .+ 1.0e-8 .* randn(Xoshiro(i), 2000)) for i in 1:8))
            W = KineticSamplers.span_basis(data, Float64)
            @test size(W) == size(data)
            @test W' * W ≈ I atol = 1.0e-12
            @test data ≈ W * (W' * data) atol = 1.0e-12
            wide = KineticSamplers.span_basis(randn(Xoshiro(15), 3, 5), Float64)
            @test size(wide) == (3, 5)
            @test wide' * wide ≈ Diagonal([1, 1, 1, 0, 0]) atol = 1.0e-12
        end

        @testset "outside_span" begin
            d = 500
            vecs = Matrix(qr(randn(Xoshiro(1), d, 4)).Q)
            vecs[:, 4] .= 0
            directions = hcat(
                normalize(vecs[:, 1:3] * randn(Xoshiro(2), 3)), normalize(randn(Xoshiro(3), d)),
                normalize(vecs[:, 1] .+ 1.0e-3 .* randn(Xoshiro(4), d))
            )
            B = KineticSamplers.outside_span(vecs, directions, Float64)
            @test size(B) == size(directions)
            @test B' * B ≈ Diagonal([1, 1, 0]) atol = 1.0e-12
            @test vecs' * B ≈ zeros(4, 3) atol = 1.0e-12
            outside = directions .- vecs * (vecs' * directions)
            @test outside ≈ B * (B' * outside) atol = 1.0e-12
        end

        @testset "spd_mean is accurate for ill-conditioned matrices" begin
            Q = Matrix(qr(randn(Xoshiro(3), 8, 8)).Q)
            b = Symmetric(Q * Diagonal(10.0 .^ range(0, 12; length = 8)) * Q')
            @test KineticSamplers.spd_mean(b, b) ≈ I atol = 1.0e-8
            @test KineticSamplers.spd_mean(4 .* b, b) ≈ 2I atol = 1.0e-8
            B = randn(Xoshiro(4), 8, 8)
            a = Symmetric(B * B' + I)
            x = KineticSamplers.spd_mean(a, b)
            @test x ≈ x'
            # The product amplifies roundoff in x by b's condition number.
            @test x * b * x ≈ a rtol = 1.0e-5
        end

        @testset "few draws in many dimensions add no spurious directions" begin
            # An exact Gaussian with exact gradients; its low-rank directions (variance 10)
            # are below what 60 draws can resolve in 10⁴ dimensions.
            d, n = 10_000, 60
            rng = Xoshiro(5)
            s = exp.(range(log(0.01), 0; length = d))[randperm(rng, d)]
            U = Matrix(qr(randn(rng, d, 5)).Q)
            z = randn(rng, d, n)
            draws = s .* (z .+ U * ((sqrt(10.0) - 1) .* (U' * z)))
            y = draws ./ s
            grads = -(y .+ U * ((1 / 10 - 1) .* (U' * y))) ./ s
            la = scheduled_low_rank(200; max_window = 50)
            draw_buffer, grad_buffer = zeros(d, la.capacity), zeros(d, la.capacity)
            draw_buffer[:, 1:n], grad_buffer[:, 1:n] = draws, grads
            previous = KineticSamplers.initial_low_rank(la, ones(d), zeros(d))
            estimate, _ = KineticSamplers.estimate_low_rank(
                la, draw_buffer, grad_buffer, collect(1:la.capacity), 0, n, previous
            )
            @test estimate.vals == ones(length(estimate.vals))
        end

        @testset "Float32 draws give the Float64 estimate" begin
            d, n = 2000, 60
            rng = Xoshiro(6)
            U = Matrix(qr(randn(rng, d, 3)).Q)
            z = randn(rng, d, n)
            draws = z .+ U * (9 .* (U' * z))
            grads = -(draws .+ U * ((1 / 100 - 1) .* (U' * draws)))
            la = scheduled_low_rank(200; max_window = 60)
            estimate(T) = first(
                KineticSamplers.estimate_low_rank(
                    la, T.(hcat(draws, zeros(d, la.capacity - n))),
                    T.(hcat(grads, zeros(d, la.capacity - n))), collect(1:la.capacity), 0, n,
                    KineticSamplers.initial_low_rank(la, ones(T, d), zeros(T, d))
                )
            )
            single, double = estimate(Float32), estimate(Float64)
            @test eltype(single.vecs) === Float32
            @test count(!=(1), double.vals) >= 3
            @test single.vals ≈ double.vals rtol = 1.0e-3
            @test single.stds ≈ double.stds rtol = 1.0e-3
        end

        @testset "StiffDirections" begin
            hvp(x, v) = v
            stiff = KineticSamplers.StiffDirections(hvp)
            @test (stiff.draws, stiff.directions, stiff.block, stiff.iterations) == (2, 8, 16, 3)
            @test_throws "block must be greater than directions = 8, got 8" KineticSamplers.StiffDirections(
                hvp; block = 8
            )
            @test_throws "iterations must be at least 1" KineticSamplers.StiffDirections(
                hvp;
                iterations = 0
            )
            @test_throws "from must be in [0, 1)" KineticSamplers.StiffDirections(hvp; from = 1)
            @test_throws "stiff must be nothing or a StiffDirections" KineticSamplers.LowRankMassAdaptation(;
                stiff = hvp
            )
            la = scheduled_low_rank(100; max_rank = 5, stiff)
            @test KineticSamplers.low_rank_dimension(la, 1000) == 5 + 8
            @test isnothing(KineticSamplers.StiffDirections().hvp)
            for mass in (scheduled_low_rank, scheduled_history)
                @test_throws "the KineticSamplers.Target of a pooled warmup only" KineticSamplers.fresh_mass(
                    mass(100; stiff = KineticSamplers.StiffDirections()), zeros(3), ones(3)
                )
            end
        end

        @testset "stiff_correction finds the largest curvatures and continues its block" begin
            d = 50
            Q = Matrix(qr(randn(Xoshiro(7), d, d)).Q)
            λ = vcat([100.0, 30.0, 10.0], range(1.0, 2.0; length = d - 3))
            A = Q * Diagonal(λ) * Q'
            inv_mass = LowRankInverseMass(ones(d), zeros(d, 2), ones(2))
            grads = randn(Xoshiro(8), d, 6)
            correct(stiff, draws, basis) =
                KineticSamplers.stiff_correction(stiff, inv_mass, draws, grads, basis, Float64)[3]
            stiff = KineticSamplers.StiffDirections(
                (x, V) -> A * V; draws = 1, directions = 3, block = 6, iterations = 20
            )
            summary = correct(stiff, zeros(d, 1), zeros(d, 6))
            @test summary.curvatures ≈ [100.0, 30.0, 10.0] rtol = 1.0e-8
            @test abs.(summary.basis[:, 1:3]' * Q[:, 1:3]) ≈ I(3) atol = 1.0e-6
            @test 1.5 < summary.bulk <= 2.0 + 1.0e-12
            @test summary.active == 3 && summary.cap == summary.bulk
            # One iteration from the previous block keeps its directions.
            once = KineticSamplers.StiffDirections(
                (x, V) -> A * V; draws = 1, directions = 3, block = 6, iterations = 1
            )
            @test correct(once, zeros(d, 1), summary.basis).curvatures ≈ [100.0, 30.0, 10.0] rtol = 1.0e-8
            # The curvature along each direction is the power mean over the draws.
            scaled = KineticSamplers.StiffDirections(
                (x, V) -> x[1] .* (A * V); draws = 2, directions = 3, block = 6, iterations = 20,
                power = 8
            )
            draws = vcat([1.0 2.0], zeros(d - 1, 2))
            @test correct(scaled, draws, zeros(d, 6)).curvatures ≈
                ((1 + 2^8) / 2)^(1 / 8) .* [100.0, 30.0, 10.0] rtol = 1.0e-8
        end

        @testset "whiten_on_top scales the whitened coordinates" begin
            d = 7
            rng = Xoshiro(8)
            inv_mass = LowRankInverseMass(
                exp.(randn(rng, d)), Matrix(qr(randn(rng, d, 2)).Q), [4.0, 0.5]
            )
            directions = Matrix(qr(randn(rng, d, 2)).Q)
            shrink = [0.1, 1.0]
            vecs, vals = KineticSamplers.whiten_on_top(inv_mass, directions, shrink)
            D = Diagonal(inv_mass.stds)
            A = I + inv_mass.vecs * Diagonal(sqrt.(inv_mass.vals) .- 1) * inv_mass.vecs'
            B = I + directions * Diagonal(shrink .- 1) * directions'
            @test dense_inverse_mass(LowRankInverseMass(inv_mass.stds, vecs, vals)) ≈
                D * A * B * A * D
        end

        @testset "stiff directions the draws cannot resolve are found from the Hessian" begin
            # Precision I + 9 U Uᵀ: 5 directions of curvature 10, below what 60 draws resolve in
            # 5000 dimensions.
            d, n = 5000, 60
            rng = Xoshiro(9)
            U = Matrix(qr(randn(rng, d, 5)).Q)
            precision(v) = v .+ U * (9 .* (U' * v))
            z = randn(rng, d, n)
            draws = z .+ U * ((1 / sqrt(10) - 1) .* (U' * z))
            grads = -precision(draws)
            λmax(e) = begin
                C(x) = e.stds .* (x .+ e.vecs * ((sqrt.(e.vals) .- 1) .* (e.vecs' * x)))
                x = normalize(randn(Xoshiro(10), d))
                λ = 0.0
                for _ in 1:200
                    y = C(precision(C(x)))
                    λ, x = dot(x, y), normalize(y)
                end
                λ
            end
            estimate(stiff, draw) = begin
                la = scheduled_low_rank(200; max_window = n, stiff)
                draw_buffer, grad_buffer = zeros(d, la.capacity), zeros(d, la.capacity)
                draw_buffer[:, 1:n], grad_buffer[:, 1:n] = draws, grads
                KineticSamplers.estimate_low_rank(
                    la, draw_buffer, grad_buffer, collect(1:la.capacity), 0, n,
                    KineticSamplers.initial_low_rank(la, ones(d), zeros(d)), draw
                )
            end
            # A first fit starts from the gradients alone, whose stiff part is small against
            # 5000 dimensions of bulk, so it takes more than the default iterations.
            stiff =
                KineticSamplers.StiffDirections((x, v) -> precision(v); iterations = 10, from = 0.5)
            without, no_summary = estimate(nothing, 150)
            @test λmax(without) > 9
            @test no_summary == (;)
            early, early_summary = estimate(stiff, 50)
            @test λmax(early) > 9
            @test all(isnan, early_summary.curvatures) && isnan(early_summary.cap)
            @test early_summary.active == 0
            with_stiff, summary = estimate(stiff, 150)
            @test λmax(with_stiff) < 1.2
            @test count(<(0.2), with_stiff.vals) == 5
            @test length(summary.curvatures) == stiff.directions
            @test summary.active == count(>(summary.cap), summary.curvatures)
            @test summary.cap == stiff.level * summary.bulk
            @test 0.9 < summary.bulk < 1.1
            @test count(ψ -> 9 < ψ < 11, summary.curvatures) == 5
        end

        @testset "stiff directions raise the adapted step size" begin
            # 5 directions of curvature 10 in 3000 dimensions, which windows of 20 draws miss.
            target = StiffGaussian(Matrix(qr(randn(Xoshiro(11), 3000, 5)).Q), 10.0)
            stiff = KineticSamplers.StiffDirections((x, v) -> precision(target, v))
            adapted = map((nothing, stiff)) do stiff
                n = 200
                mass = KineticSamplers.LowRankMassAdaptation(; update_every = 10, max_window = 20, stiff)
                adapt = WalnutsAdaptation(n; opening = 0, mass)
                astate, _ = KineticSamplers.run(
                    Xoshiro(12), target, adapt, WALNUTS(),
                    KineticSamplers.init(Xoshiro(0), target, adapt, WALNUTS(), randn(Xoshiro(13), 3000); step_size = 0.1),
                    n
                )
                KineticSamplers.parameters(adapt, astate)
            end
            @test count(<(0.5), adapted[2].inverse_mass.vals) == 5
            @test count(<(0.5), adapted[1].inverse_mass.vals) < 5
            @test adapted[2].step_size > 1.15 * adapted[1].step_size
        end

        @testset "a coordinate that does not vary keeps the previous estimate" begin
            d, n = 4, 6
            la = scheduled_low_rank(100)
            draws, grads = zeros(d, la.capacity), zeros(d, la.capacity)
            draws[:, 1:n] = randn(Xoshiro(1), d, n)
            grads[:, 1:n] = randn(Xoshiro(2), d, n)
            draws[2, 1:n] .= 0.5
            grads[2, 1:n] .= -0.25
            previous = KineticSamplers.initial_low_rank(la, fill(2.0, d), zeros(d))
            estimate, _ = KineticSamplers.estimate_low_rank(
                la, draws, grads, collect(1:la.capacity), 0, n, previous
            )
            @test dense_inverse_mass(estimate) == dense_inverse_mass(previous)
        end

        @testset "estimates come at switches and every update_every draws" begin
            d, n = 3, 600
            rng = Xoshiro(9)
            draws, grads = randn(rng, d, n), randn(rng, d, n)
            for update_every in (1, 7, nothing), record_every in (1, 3)
                la = scheduled_low_rank(n; update_every, record_every)
                ms = KineticSamplers.fresh_mass(la, zeros(d), ones(d))
                count, split, window, last = 0, 0, la.first_window, 0
                for draw in 0:(n - 1)
                    (; adapting, switching, count, split, window) =
                        KineticSamplers.window_update(la, draw, count, split, window)
                    ms = KineticSamplers.observe_mass(
                        la, ms, draw, draws[:, draw + 1], grads[:, draw + 1], true
                    )
                    recorded = (draw - last) ÷ record_every
                    due = switching || rem(draw, record_every) == 0 &&
                        recorded >= something(update_every, typemax(Int))
                    expected = adapting && count >= 3 && due
                    @test (ms.last_update == draw) == (expected || (draw == 0 && last == 0))
                    last = expected ? draw : last
                end
            end
        end

        @testset "kept draws are the windows' draws, skip_unmoved = $skip" for skip in
            (true, false)
            d, n = 4, 120
            la = scheduled_low_rank(n; skip_unmoved = skip)
            rng = Xoshiro(7)
            draws, grads = randn(rng, d, n), randn(rng, d, n)
            moved = rand(rng, n) .< 0.7
            ms = KineticSamplers.fresh_mass(la, zeros(d), ones(d))
            joined = skip ? moved : trues(n)
            expected = nutpie_window_counts(n; good = joined)
            for draw in 0:(n - 1)
                ms = KineticSamplers.observe_mass(
                    la, ms, draw, draws[:, draw + 1], grads[:, draw + 1], moved[draw + 1]
                )
                @test ms.count == expected[draw + 1]
            end
            candidates = findall(joined[1:la.final_start])
            held = candidates[(end - ms.count + 1):end]
            @test dense_inverse_mass(ms.inverse_mass) ≈
                nutpie_low_rank(draws[:, held], grads[:, held], la.gamma, 2.0) rtol = 1.0e-4
        end

        @testset "record_every keeps every k-th draw" begin
            d, n, k = 2, 600, 3
            every = scheduled_low_rank(n; record_every = k, skip_unmoved = false)
            @test_throws "record_every must be at least 1" KineticSamplers.LowRankMassAdaptation(;
                record_every = 0
            )
            @test every.capacity < scheduled_low_rank(n).capacity
            ms = KineticSamplers.fresh_mass(every, zeros(d), ones(d))
            for draw in 0:(n - 1)
                # The first coordinate records the draw number.
                ms = KineticSamplers.observe_mass(
                    every, ms, draw, [Float64(draw), randn(Xoshiro(draw), 1)[1]], randn(d), true
                )
            end
            columns = [rem(ms.start + j, every.capacity) + 1 for j in 0:(ms.count - 1)]
            held = Int.(ms.draws[1, columns])
            @test all(==(0), rem.(held, k))
            @test diff(held) == fill(k, ms.count - 1)
            @test last(held) < every.final_start
        end

        @testset "adapts to a correlated Gaussian and then samples it" begin
            d = 6
            rng = Xoshiro(12)
            basis = Matrix(qr(randn(rng, d, d)).Q)
            cov = basis * Diagonal([100.0, 25.0, 1.0, 1.0, 0.04, 0.01]) * basis'
            target = CorrelatedGaussian(fill(2.0, d), cov)
            n = 1000
            low_rank = simple(;
                step_size_rule = KineticSamplers.DualAveraging(),
                mass = KineticSamplers.LowRankMassAdaptation()
            )
            astate, _ = KineticSamplers.run(
                Xoshiro(13), target, low_rank, alg,
                KineticSamplers.init(Xoshiro(0), target, low_rank, alg, zeros(d)), n
            )
            params = KineticSamplers.parameters(low_rank, astate)
            @test params.inverse_mass isa LowRankInverseMass
            precision_in_metric = dense_inverse_mass(params.inverse_mass) * inv(cov)
            @test all(x -> 0.5 < x < 2, real.(eigvals(precision_in_metric)))
            _, trace = KineticSamplers.run(Xoshiro(14), target, alg, params, astate.state, 4000)
            draws = permutedims(trace.positions)
            for k in 1:d
                x = draws[:, k]
                @test abs(mean(x) - 2.0) < 5 * mcse(x)
                @test abs(std(x) - sqrt(cov[k, k])) < 5 * mcse(x; kind = std)
            end
        end

        @testset "dual averaging restarts once the estimate stops changing" begin
            target = DiagonalGaussian([0.5, 1.0, 2.0])
            la = KineticSamplers.LowRankMassAdaptation()
            restarting = simple(
                100;
                step_size_rule = KineticSamplers.DualAveraging(), mass = la, restart_step_size = true
            )
            keeping = simple(100; step_size_rule = KineticSamplers.DualAveraging(), mass = la)
            freeze = restarting.mass.final_start
            @test !keeping.restart_step_size
            run_for(adapt, n) = first(
                KineticSamplers.run(
                    Xoshiro(15), target, adapt, alg,
                    KineticSamplers.init(Xoshiro(0), target, adapt, alg, ones(3)), n
                )
            )
            restarted, kept = run_for(restarting, freeze), run_for(keeping, freeze)
            @test restarted.step_size.state.t == 0 && kept.step_size.state.t == freeze
            @test KineticSamplers.step_size(restarted.step_size) ==
                KineticSamplers.step_size(kept.step_size)
            @test KineticSamplers.parameters(restarting, restarted).step_size ≈
                KineticSamplers.step_size(restarted.step_size)
            @test run_for(restarting, freeze + 5).step_size.state.t == 5
        end
    end

    @testset "HistoryMassAdaptation" begin
        @testset "construction and schedule" begin
            ha = scheduled_history(3000)
            @test ha.capacity == 512
            @test ha.early_end == 900 && ha.last_fit == 2550
            fits = sort!(unique(vcat(collect(100:10:900), collect(900:80:2550))))
            @test findall(done -> KineticSamplers.fit_due(ha, done), 1:3000) == fits
            @test KineticSamplers.mass_freeze_iteration(ha) == 2499
            # The late fits start at round(early_fraction num_warmup) even before first_fit.
            @test KineticSamplers.mass_freeze_iteration(scheduled_history(50)) == 14
            @test isnothing(KineticSamplers.mass_freeze_iteration(scheduled_history(1)))
            @test KineticSamplers.low_rank_dimension(ha, 10_000) == 384
            @test KineticSamplers.low_rank_dimension(
                scheduled_history(
                    3000; max_rank = 100,
                    stiff = KineticSamplers.StiffDirections((x, v) -> v)
                ), 10_000
            ) == 108
            @test_throws "discard must be in [0, 1)" KineticSamplers.HistoryMassAdaptation(;
                discard = 1
            )
            @test_throws "min_draws must be at least 4" KineticSamplers.HistoryMassAdaptation(;
                min_draws = 3
            )
            @test_throws "max_fit_draws must be at least min_draws" KineticSamplers.HistoryMassAdaptation(;
                max_fit_draws = 10
            )
            @test_throws "capacity must be at least max_fit_draws" KineticSamplers.HistoryMassAdaptation(;
                capacity = 100
            )
            @test_throws "max_wide must be nonnegative or nothing" KineticSamplers.HistoryMassAdaptation(;
                max_wide = -1
            )
            @test_throws "late_every must be at least 1" KineticSamplers.HistoryMassAdaptation(;
                late_every = 0
            )
            @test_throws "mass must be a DiagonalMassAdaptation" WalnutsAdaptation(
                1000;
                mass = :history
            )
            @test WalnutsAdaptation(1000; mass = KineticSamplers.HistoryMassAdaptation()).mass ==
                scheduled_history(925)
            @test_throws "this HistoryMassAdaptation has no schedule" KineticSamplers.fresh_mass(
                KineticSamplers.HistoryMassAdaptation(), zeros(2), ones(2)
            )
            @test_throws MethodError KineticSamplers.HistoryMassAdaptation(1000)
            @test_throws "vecs_eltype must be nothing or a floating-point type" KineticSamplers.HistoryMassAdaptation(;
                vecs_eltype = Int
            )
            narrow = scheduled_history(100; max_rank = 2, vecs_eltype = Float32)
            given =
                KineticSamplers.LowRankInverseMass(ones(3), [1.0 0.0 0.0; 0.0 1.0 0.0]', [2.0, 0.5])
            started = KineticSamplers.initial_low_rank(narrow, given, zeros(3))
            @test eltype(started.vecs) == Float32 && started.vecs == given.vecs
            @test eltype(KineticSamplers.initial_low_rank(narrow, ones(3), zeros(3)).vecs) ==
                Float32
        end

        @testset "the store follows its thinning rule, skip_unmoved = $skip" for skip in (true, false)
            d, n = 2, 1500
            settings = (; discard = 0.5, min_draws = 12, capacity = 40)
            ha = scheduled_history(
                n; settings..., max_fit_draws = 20, record_every = 3, skip_unmoved = skip
            )
            moved = rand(Xoshiro(3), n) .< 0.7
            recorded = [(moved[done] || !skip) && rem(done, 3) == 0 && done <= ha.last_fit for done in 1:n]
            expected = thinned_store(n, recorded; settings...)
            record_done = findall(recorded)
            ms = KineticSamplers.fresh_mass(ha, zeros(d), ones(d))
            agree = map(1:n) do done
                # The first coordinate records the iteration.
                θ = [Float64(done), randn(Xoshiro(done))]
                ms =
                    KineticSamplers.observe_mass(
                    ha, ms, done - 1, θ, randn(Xoshiro(n + done), d),
                    moved[done]
                )
                stored = ms.records .> 0
                order = sortperm(ms.records[stored])
                records, stride = expected[done]
                ms.records[stored][order] == records && ms.stride == stride &&
                    ms.draws[1, stored][order] == record_done[records]
            end
            @test all(agree)
            @test last(expected)[2] > 1
        end

        @testset "the host store reproduces the history adaptation: opening = $opening" for
            opening in (0, 3)
            d, n = 3, 60
            target = DiagonalGaussian([0.5, 1.0, 2.0])
            history = KineticSamplers.HistoryMassAdaptation(;
                record_every = 1, skip_unmoved = false, min_draws = 4,
                max_fit_draws = 6, capacity = 8, first_fit = 5, early_every = 3, late_every = 4,
                vecs_eltype = Float32
            )
            on_device = simple(n; opening, mass = history, restart_step_size = true)
            hosted = simple(
                n; opening, mass = KineticSamplers.HostMassAdaptation(history),
                restart_step_size = true
            )
            expected, expected_trace = KineticSamplers.run(
                Xoshiro(3), target, on_device, alg,
                KineticSamplers.init(Xoshiro(0), target, on_device, alg, ones(d)), n
            )
            astate = KineticSamplers.init(Xoshiro(0), target, hosted, alg, ones(d))
            store = KineticSamplers.HostMassStore(hosted, astate)
            fits = findall(done -> KineticSamplers.fit_due(hosted.mass.history, done), 1:(n - opening))
            ends = unique([0; opening; opening .+ fits; n])
            rng = Xoshiro(3)
            positions = zeros(d, 0)
            for (start, stop) in zip(ends[1:(end - 1)], ends[2:end])
                astate, trace = KineticSamplers.run(rng, target, hosted, alg, astate, stop - start)
                @test trace.grads[:, end] == astate.state.grad
                astate = KineticSamplers.refit!(store, hosted, astate, trace)
                positions = hcat(positions, trace.positions)
            end
            @test positions == expected_trace.positions
            @test store.mass.records == expected.mass.records
            @test store.mass.draws == expected.mass.draws
            @test store.mass.stiff == expected.mass.stiff
            inverse_mass = KineticSamplers.parameters(hosted, astate).inverse_mass
            @test inverse_mass.vecs == expected.mass.inverse_mass.vecs
            @test eltype(inverse_mass.vecs) == Float32
            @test astate.step_size.state == expected.step_size.state
            @test store.next == n - opening
        end

        @testset "the host store checks each run" begin
            d = 3
            target = DiagonalGaussian([0.5, 1.0, 2.0])
            history = KineticSamplers.HistoryMassAdaptation(; first_fit = 5, early_every = 3)
            hosted = simple(40; mass = KineticSamplers.HostMassAdaptation(history))
            astate = KineticSamplers.init(Xoshiro(0), target, hosted, alg, ones(d))
            store = KineticSamplers.HostMassStore(hosted, astate)
            astate, trace = KineticSamplers.run(Xoshiro(1), target, hosted, alg, astate, 7)
            @test_throws "a fit is due after warmup iteration 5, inside the run" KineticSamplers.refit!(
                store, hosted, astate, trace
            )
            @test store.next == 0
            @test_throws "warmup iteration 1 does not continue the store, which expects iteration 0" KineticSamplers.refit!(
                store, hosted, astate, map(x -> x isa AbstractVector ? x[2:3] : x[:, 2:3], trace)
            )
            @test_throws "adapt.mass must be a HostMassAdaptation" KineticSamplers.HostMassStore(
                simple(; mass = history), astate
            )
            @test_throws "warmup cannot fit a HostMassAdaptation" KineticSamplers.warmup(
                Xoshiro(2), target, hosted, alg, ones(d)
            )
            @test_throws "mass must be a DiagonalMassAdaptation" KineticSamplers.IsokineticAdaptation(
                1000;
                mass = KineticSamplers.HostMassAdaptation(history)
            )
        end

        @testset "each fit uses the stored draws thinned evenly" begin
            d, n = 3, 400
            ha = scheduled_history(
                n; max_fit_draws = 25, record_every = 1, skip_unmoved = false, first_fit = 60,
                early_every = 20, late_every = 50
            )
            rng = Xoshiro(5)
            scale = [3.0, 1.0, 0.2]
            draws = scale .* randn(rng, d, n)
            grads = -draws ./ scale .^ 2 .+ 0.1 .* randn(rng, d, n)
            ms = KineticSamplers.fresh_mass(ha, zeros(d), ones(d))
            for done in 1:n
                ms = KineticSamplers.observe_mass(
                    ha, ms, done - 1, draws[:, done], grads[:, done], true
                )
                KineticSamplers.fit_due(ha, done) || continue
                stored = sort(ms.records[ms.records .> 0])
                selection = unique(round.(Int, range(1, length(stored); length = min(25, length(stored)))))
                used = stored[selection]
                @test dense_inverse_mass(ms.inverse_mass) ≈
                    nutpie_low_rank(draws[:, used], grads[:, used], ha.gamma, 2.0) rtol = 1.0e-6
            end
            @test ms.nrecords == ha.last_fit
        end

        @testset "max_wide keeps the widest directions" begin
            vals = [50.0, 20.0, 9.0, 4.0, 1.0, 0.3, 0.01]
            vecs = Matrix(1.0I, 7, 7)
            picked, picked_vecs = KineticSamplers.largest_log_eigenvalues(vals, vecs, 4, 2)
            @test picked == [50.0, 20.0, 0.3, 0.01]
            @test picked_vecs == vecs[:, [1, 2, 6, 7]]
            picked, _ = KineticSamplers.largest_log_eigenvalues(vals, vecs, 7, 1)
            @test picked == [50.0, 1.0, 1.0, 1.0, 1.0, 0.3, 0.01]
            @test KineticSamplers.largest_log_eigenvalues(vals, vecs, 7, 7) == (vals, vecs)
            d, n = 5, 40
            rng = Xoshiro(6)
            scale = [10.0, 5.0, 3.0, 1.0, 0.1]
            draws = scale .* randn(rng, d, n)
            grads = -draws ./ scale .^ 2
            la = scheduled_low_rank(100; max_wide = 1)
            estimate, _ = KineticSamplers.fit_low_rank(
                la, reshape(draws, d, n, 1), reshape(grads, d, n, 1), collect(1:n), n,
                KineticSamplers.initial_low_rank(la, ones(d), zeros(d)), 0
            )
            @test dense_inverse_mass(estimate) ≈
                nutpie_low_rank(draws, grads, la.gamma, 2.0; max_wide = 1) rtol = 1.0e-6
        end

        @testset "a fit takes every chain of the selected steps: d = $d" for d in (6, 40)
            n, K, width = 9, 3, 14
            la = scheduled_history(100; min_draws = 4, max_fit_draws = width, max_rank = 5)
            @test KineticSamplers.full_space(la, d) == (d == 6)
            rotation = Matrix(qr(randn(Xoshiro(7), d, d)).Q)
            scale = exp.(range(-2, 2; length = d))
            X = rotation * (scale .* randn(Xoshiro(8), d, n * K))
            draws = reshape(X, d, n, K)
            grads = reshape(-rotation * (scale .^ -2 .* (rotation' * X)), d, n, K)
            previous = KineticSamplers.initial_low_rank(la, ones(d), zeros(d))
            # The last selected step is beyond the count, so it must not matter.
            steps, count = [2, 5, 9, 1], 3
            fit = @inferred KineticSamplers.fit_low_rank(la, draws, grads, steps, count, previous, 0)
            in_order(x) = reshape(permutedims(x[:, steps[1:count], :], (1, 3, 2)), d, :, 1)
            single = KineticSamplers.fit_low_rank(
                la, in_order(draws), in_order(grads), collect(1:(count * K)), count * K, previous, 0
            )
            @test any(!isone, first(fit).vals)
            @test dense_inverse_mass(first(fit)) ≈ dense_inverse_mass(first(single)) rtol = 1.0e-8
        end

        @testset "adapts to a correlated Gaussian and then samples it: vecs_eltype = $E" for
            E in (nothing, Float32)
            d = 6
            rng = Xoshiro(12)
            basis = Matrix(qr(randn(rng, d, d)).Q)
            cov = basis * Diagonal([100.0, 25.0, 1.0, 1.0, 0.04, 0.01]) * basis'
            target = CorrelatedGaussian(fill(2.0, d), cov)
            n = 1000
            history = simple(;
                step_size_rule = KineticSamplers.DualAveraging(),
                mass = KineticSamplers.HistoryMassAdaptation(; vecs_eltype = E),
                restart_step_size = true
            )
            astate, _ = KineticSamplers.run(
                Xoshiro(13), target, history, alg, KineticSamplers.init(Xoshiro(0), target, history, alg, zeros(d)),
                n
            )
            @test astate.step_size.state.t ==
                n - KineticSamplers.mass_freeze_iteration(history.mass) - 1
            params = KineticSamplers.parameters(history, astate)
            @test eltype(params.inverse_mass.vecs) == something(E, Float64)
            precision_in_metric = dense_inverse_mass(params.inverse_mass) * inv(cov)
            @test all(x -> 0.5 < x < 2, real.(eigvals(precision_in_metric)))
            _, trace = KineticSamplers.run(Xoshiro(14), target, alg, params, astate.state, 4000)
            draws = permutedims(trace.positions)
            for k in 1:d
                x = draws[:, k]
                @test abs(mean(x) - 2.0) < 5 * mcse(x)
                @test abs(std(x) - sqrt(cov[k, k])) < 5 * mcse(x; kind = std)
            end
        end
    end

    @testset "the defaults adapt from a far start and sample a correlated Gaussian: $dynamics" for
        dynamics in (EuclideanDynamics(), IsokineticDynamics())
        d = 6
        rng = Xoshiro(21)
        basis = Matrix(qr(randn(rng, d, d)).Q)
        cov = basis * Diagonal([400.0, 25.0, 1.0, 1.0, 0.01, 1.0e-4]) * basis'
        target = CorrelatedGaussian(fill(-3.0, d), cov)
        defaults = WalnutsAdaptation(1000)
        alg = WALNUTS(; dynamics)
        astate, wtrace = KineticSamplers.run(
            Xoshiro(22), target, defaults, alg,
            KineticSamplers.init(Xoshiro(0), target, defaults, alg, fill(50.0, d)), 1000
        )
        params = KineticSamplers.parameters(defaults, astate)
        precision_in_metric = dense_inverse_mass(params.inverse_mass) * inv(cov)
        @test all(x -> 0.5 < x < 2, real.(eigvals(precision_in_metric)))
        if dynamics === IsokineticDynamics()
            # The Euclidean opening's step size is scaled by √d when the isokinetic phase starts.
            opening_end = KineticSamplers.step_size(
                first(
                    KineticSamplers.run(
                        Xoshiro(22), target, defaults, WALNUTS(),
                        KineticSamplers.init(Xoshiro(0), target, defaults, WALNUTS(), fill(50.0, d)), defaults.opening
                    )
                ).step_size
            )
            @test wtrace.step_size[defaults.opening + 1] ≈ sqrt(d) * opening_end
        end
        _, trace = KineticSamplers.run(Xoshiro(23), target, alg, params, astate.state, 4000)
        draws = permutedims(trace.positions)
        for k in 1:d
            x = draws[:, k]
            @test abs(mean(x) + 3.0) < 5 * mcse(x)
            @test abs(std(x) - sqrt(cov[k, k])) < 5 * mcse(x; kind = std)
        end
    end

    @testset "draws that did not move" begin
        @test KineticSamplers.moved((; leaf_failed = false, selected_index = 1))
        @test !KineticSamplers.moved((; leaf_failed = false, selected_index = 0))
        @test !KineticSamplers.moved((; leaf_failed = true, selected_index = -4))
        @test KineticSamplers.moved((; leaf_failed = true, selected_index = 5))

        target = DiagonalGaussian([1.0, 2.0])
        diagonal = KineticSamplers.DiagonalMassAdaptation()
        ms = KineticSamplers.fresh_mass(diagonal, zeros(2), ones(2))
        skipped = KineticSamplers.observe_mass(diagonal, ms, 0, [1.0, 2.0], [-1.0, -0.5], false)
        @test skipped.draw_moments.mean == ms.draw_moments.mean
        @test skipped.draw_moments.weight == ms.draw_moments.weight
        every = KineticSamplers.DiagonalMassAdaptation(; skip_unmoved = false)
        used = KineticSamplers.observe_mass(every, ms, 0, [1.0, 2.0], [-1.0, -0.5], false)
        @test used.draw_moments.mean != ms.draw_moments.mean
    end

    @testset "KineticSamplers.converged" begin
        target = DiagonalGaussian(ones(2))
        at_step(h; inverse_mass = ones(2)) =
            KineticSamplers.init(Xoshiro(0), target, adapt, alg, zeros(2); step_size = h, inverse_mass)
        @test KineticSamplers.converged(adapt, [at_step(0.5), at_step(0.52), at_step(0.49)])
        @test !KineticSamplers.converged(adapt, [at_step(0.5), at_step(0.8)])
        @test !KineticSamplers.converged(
            adapt,
            [at_step(0.5), at_step(0.5; inverse_mass = [0.1, 1.0])]
        )
    end
end
