using KineticSamplers: MCLMC, IsokineticParameters, LowRankInverseMass

@testset "bias check" begin
    K, dim = 4, 200
    # Two stiff coordinates, which bias MCLMC's variance at large step sizes.
    target = DiagonalGaussian(vcat(fill(0.05, 2), ones(dim - 2)))
    rngs() = [Xoshiro(k) for k in 1:K]
    start = randn(Xoshiro(3), dim, K) .* target.scales

    @testset "RecordMoments sums the monitored coordinates: $name" for (name, inverse_mass) in [
            ("diagonal", fill(2.0, dim)),
            (
                "low rank", LowRankInverseMass(
                    fill(1.5, dim), Matrix(qr(randn(Xoshiro(5), dim, 3)).Q), [4.0, 0.5, 2.0]
                ),
            ),
        ]
        params = IsokineticParameters(0.5, 10.0, inverse_mass)
        chains = KineticSamplers.init_chains(rngs(), target, MCLMC(), start)
        _, plain = KineticSamplers.run(rngs(), target, MCLMC(), params, chains, 50)
        _, moments = KineticSamplers.run_recorded(
            rngs(), target, MCLMC(), params, chains, 50, KineticSamplers.RecordMoments()
        )
        Y = stack(
            k -> KineticSamplers.monitored_coordinates(inverse_mass, plain.positions[:, :, k]), 1:K
        )
        @test size(moments.moment_sums) == (KineticSamplers.monitored_count(inverse_mass), K)
        @test moments.moment_sums ≈ dropdims(sum(Y; dims = 2); dims = 2)
        @test moments.square_sums ≈ dropdims(sum(abs2, Y; dims = 2); dims = 2)
        @test moments.energy_error == plain.energy_error
        @test !haskey(moments, :positions)
    end

    sampler(params) = KineticSamplers.KineticSampler(
        MCLMC(); adaptation = params, n = 1000, recorder = KineticSamplers.NoPositions()
    )
    started(r, params) = KineticSamplers.initialize(r, target, sampler(params), start)
    warmed(r, params) = last(KineticSamplers.step(r, target, sampler(params), started(r, params)))

    stiff_variance(params, chains, r) = begin
        _, trace = KineticSamplers.run(r, target, MCLMC(), params, chains, 20_000)
        mean(var(trace.positions[1:2, :, :]; dims = 2)) / 0.05^2
    end

    # Tight enough that the stiff variance bias at h = 1.5 fails it.
    tight = KineticSamplers.BiasCheck(; max_mean_bias = 0.05, max_variance_bias = 0.03)

    @testset "the step size shrinks until the bias is within the tolerances: h = $h" for h in
        (0.3, 1.5)
        params = IsokineticParameters(h, 10.0, ones(dim))
        r = rngs()
        state = warmed(r, params)
        θ = copy(KineticSamplers.getparams(state))
        checked, rounds = KineticSamplers.tune_step_size(r, target, sampler(params), state, tight)
        tuned = KineticSamplers.parameters(checked)
        @test first(rounds).step_size == h
        @test all(
            rounds[i + 1].step_size ≈ rounds[i].step_size / min(sqrt(rounds[i].excess), 4)
                for i in 1:(length(rounds) - 1)
        )
        @test all(round -> round.rejected, rounds[1:(end - 1)])
        @test last(rounds).accepted && !any(round -> round.accepted, rounds[1:(end - 1)])
        @test tuned.step_size == last(rounds).step_size
        @test tuned.trajectory_length == params.trajectory_length && tuned.substeps == 1
        @test KineticSamplers.getparams(checked) != θ
        @test checked.phase === :sampling && checked.block == 1
        @test abs(stiff_variance(tuned, checked.chains, r) - 1) < 0.05
        if h == 0.3
            @test only(rounds).step_size == 0.3
        else
            @test length(rounds) > 1
            @test abs(stiff_variance(params, checked.chains, rngs()) - 1) > 0.1
            @test abs(first(rounds).worst_variance.bias) > 0.1
        end
    end

    @testset "the tuning reports each round" begin
        params = IsokineticParameters(1.5, 10.0, ones(dim))
        r = rngs()
        reported = []
        _, rounds = KineticSamplers.tune_step_size(
            r, target, sampler(params), started(r, params), tight;
            report = round -> push!(reported, round)
        )
        @test length(rounds) > 1
        @test reported == rounds
    end

    @testset "coordinates the check cannot resolve do not raise the substeps" begin
        params = IsokineticParameters(0.3, 10.0, ones(dim))
        r = rngs()
        # Two blocks of five steps resolve no moment to 1e-3.
        short = KineticSamplers.BiasCheck(;
            steps = 10, batch = 5, max_mean_bias = 1.0e-3, max_variance_bias = 1.0
        )
        state = started(r, params)
        measured, estimate = KineticSamplers.measure_bias(r, target, sampler(params), state, short)
        @test KineticSamplers.parameters(measured) == params && measured.block == 0
        @test estimate.substeps == 1
        @test estimate.unresolved_means > 0
        @test estimate.unresolved_variances == 0
    end

    @testset "the focus coordinates have their own tolerances" begin
        params = IsokineticParameters(1.0, 10.0, ones(dim))
        r = rngs()
        state = warmed(r, params)
        measure(check) = last(
            KineticSamplers.measure_bias(
                copy.(r), target, sampler(params), KineticSamplers.to_host(state), check
            )
        )
        # The stiff coordinates' variance bias, about 0.05, is within ESS 100's tolerance.
        wide = measure(KineticSamplers.BiasCheck(; steps = 4000))
        @test wide.accepted && wide.worst_variance.monitored in (1, 2)
        @test 0.02 < abs(wide.worst_variance.bias) < 0.1
        # At ESS 2000 the check cannot resolve it in 4000 steps, so it neither accepts nor rejects.
        tight = KineticSamplers.BiasCheck(; steps = 4000, focus = 1:2, focus_ess = 2000)
        narrow = measure(tight)
        @test !narrow.accepted && !narrow.rejected && narrow.unresolved_variances == 2
        @test narrow.worst_variance.tolerance == tight.focus_variance_bias
        # The other coordinates keep the loose tolerance.
        rest = measure(KineticSamplers.BiasCheck(; steps = 4000, focus = 3:4, focus_ess = 2000))
        @test rest.accepted && rest.worst_variance.tolerance == KineticSamplers.BiasCheck().max_variance_bias
    end

    @testset "what follows a round" begin
        check = KineticSamplers.BiasCheck(; steps = 500, max_steps = 2000)
        round(; accepted = false, rejected = false, ratio = 0.5, excess = 0.2) =
            (; accepted, rejected, ratio, excess)
        @test KineticSamplers.next_round(round(; accepted = true), 500, check) ==
            (; accepted = true, steps = 500, divisor = 1.0)
        # Undecided: twice the run length, up to `max_steps`, at the same step size.
        @test KineticSamplers.next_round(round(), 500, check) == (; accepted = false, steps = 1000, divisor = 1.0)
        @test KineticSamplers.next_round(round(; ratio = 3.0), 1500, check).steps == 2000
        # At `max_steps` an undecided round accepts, whatever its point estimates.
        @test KineticSamplers.next_round(round(), 2000, check) == (; accepted = true, steps = 2000, divisor = 1.0)
        @test KineticSamplers.next_round(round(; ratio = 2.25), 2000, check) ==
            (; accepted = true, steps = 2000, divisor = 1.0)
        @test !KineticSamplers.next_round(round(; rejected = true, ratio = 9.0, excess = 4.0), 2000, check).accepted
        # A clear excess cuts the step size by the square root of the excess, at most by 4.
        @test KineticSamplers.next_round(round(; rejected = true, ratio = 9.0, excess = 4.0), 500, check) ==
            (; accepted = false, steps = 500, divisor = 2.0)
        @test KineticSamplers.next_round(round(; rejected = true, ratio = 900.0, excess = 100.0), 500, check).divisor == 4.0
    end

    @testset "an undecided round doubles its run length" begin
        params = IsokineticParameters(1.0, 10.0, ones(dim))
        r = rngs()
        check = KineticSamplers.BiasCheck(; steps = 1000, max_steps = 4000, focus = 1:2, focus_ess = 2000)
        _, rounds = KineticSamplers.tune_step_size(
            r, target, sampler(params), warmed(r, params), check; max_rounds = 3
        )
        @test [round.steps for round in rounds] == [1000, 2000, 4000]
        @test all(round -> round.step_size == 1.0, rounds)
        @test !any(round -> round.rejected, rounds)
    end

    @testset "the tuning stops at its budget" begin
        params = IsokineticParameters(1.5, 10.0, ones(dim))
        r = rngs()
        strict = KineticSamplers.BiasCheck(;
            steps = 40, batch = 20, max_mean_bias = 1.0e-9, max_variance_bias = 1.0e-9
        )
        tuned, rounds = @test_logs (
            :warn, r"^the bias check stops at its budget of 100 coupled steps per chain after 2 rounds",
        ) KineticSamplers.tune_step_size(
            r, target, sampler(params), started(r, params), strict; max_total_steps = 100
        )
        @test length(rounds) == 2 && sum(round -> round.steps, rounds) <= 100
        @test KineticSamplers.parameters(tuned).step_size < last(rounds).step_size
        # The first round runs whatever the budget; a rejected one then stops at it.
        _, first_only = @test_logs (:warn,) match_mode = :any KineticSamplers.tune_step_size(
            r, target, sampler(params), started(r, params), strict; max_total_steps = 10
        )
        @test length(first_only) == 1
        @test_throws "max_total_steps must be positive or nothing, got 0" KineticSamplers.tune_step_size(
            r, target, sampler(params), started(r, params), strict; max_total_steps = 0
        )
    end

    @testset "the checks run on a state's chains" begin
        params = IsokineticParameters(0.5, 10.0, ones(dim))
        r = rngs()
        state = started(r, params)
        @test_throws "the state has run no block" KineticSamplers.energy_statistics(state)
        _, state = KineticSamplers.step(r, target, sampler(params), state)
        statistics = KineticSamplers.energy_statistics(state)
        @test statistics == KineticSamplers.energy_statistics(state.trace, dim)
        loose = (; max_divergent = 1, max_halved = 1)
        @test KineticSamplers.check_energy(state; desired_energy_var = 1.0, loose...) == statistics
        @test_throws "energy error variance per dimension" KineticSamplers.check_energy(
            state; desired_energy_var = 1.0e-12, loose...
        )
        other = KineticSamplers.KineticSampler(
            MCLMC(; max_step_halvings = 0); adaptation = params, n = 1000
        )
        @test_throws "the state's algorithm" KineticSamplers.measure_bias(
            r, target, other, state, KineticSamplers.BiasCheck()
        )
    end

    @testset "argument checks" begin
        params = IsokineticParameters(1.5, 10.0, ones(dim))
        r = rngs()
        state() = started(r, params)
        strict = KineticSamplers.BiasCheck(;
            steps = 40, batch = 20, max_mean_bias = 1.0e-9, max_variance_bias = 1.0e-9
        )
        tuned, rounds = @test_logs (
            :warn,
            r"^the bias check accepts no step size in max_rounds = 1 rounds, the last at step size 1.5; using step size 0.375, whose bias is not measured$",
        ) KineticSamplers.tune_step_size(r, target, sampler(params), state(), strict; max_rounds = 1)
        @test only(rounds).rejected && only(rounds).excess > 16
        @test KineticSamplers.parameters(tuned).step_size == 0.375 && !only(rounds).accepted
        @test_throws "max_rounds must be at least 1, got 0" KineticSamplers.tune_step_size(
            r, target, sampler(params), state(), strict; max_rounds = 0
        )
        @test_throws "steps must be a multiple of batch of at least 2 batches, got 300 and 250" KineticSamplers.BiasCheck(; steps = 300)
        @test_throws "steps must be a multiple of batch of at least 2 batches, got 250 and 250" KineticSamplers.BiasCheck(; steps = 250)
        @test_throws "batch must be at least 1, got 0" KineticSamplers.BiasCheck(; batch = 0)
        @test_throws "max_mean_bias must be positive, got 0" KineticSamplers.BiasCheck(; max_mean_bias = 0)
        @test_throws "max_variance_bias must be positive, got -0.1" KineticSamplers.BiasCheck(; max_variance_bias = -0.1)
        @test_throws "ess must be positive, got 0" KineticSamplers.BiasCheck(; ess = 0)
        @test_throws "focus_ess must be positive, got 0" KineticSamplers.BiasCheck(; focus_ess = 0)
        @test_throws "focus_mean_bias must be positive, got 0" KineticSamplers.BiasCheck(; focus_mean_bias = 0)
        @test_throws "focus must hold coordinate indices, got [0]" KineticSamplers.BiasCheck(; focus = [0])
        @test_throws "max_steps must be a multiple of batch of at least steps, got 1000, with steps 2000 and batch 250" KineticSamplers.BiasCheck(; max_steps = 1000)
        @test_throws "max_steps must be a multiple of batch of at least steps, got 2100, with steps 2000 and batch 250" KineticSamplers.BiasCheck(; max_steps = 2100)
        @test_throws "the bias check's focus holds coordinates beyond the dimension 200" KineticSamplers.measure_bias(
            r, target, sampler(params), state(), KineticSamplers.BiasCheck(; focus = [dim + 1])
        )
        @test_throws "steps must be a multiple of the batch 250 of at least 2 batches, got 300" KineticSamplers.measure_bias(
            r, target, sampler(params), state(), KineticSamplers.BiasCheck(); steps = 300
        )
        focused = KineticSamplers.BiasCheck(; focus = 1:2, focus_ess = 400)
        @test focused.focus == [1, 2] && focused.max_mean_bias == 0.1 && focused.focus_mean_bias == 0.05
        @test KineticSamplers.BiasCheck(; max_mean_bias = 1) isa KineticSamplers.BiasCheck{Float64}
        from_ess = KineticSamplers.BiasCheck(; ess = 400)
        @test from_ess.max_mean_bias == 0.05 && from_ess.max_variance_bias ≈ sqrt(2 / 400)
    end
end
