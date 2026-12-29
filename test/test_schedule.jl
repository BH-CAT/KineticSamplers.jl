using KineticSamplers: KineticKernel, MAMS, MCLMC, WALNUTS, IsokineticParams, Segment,
    refit_stage, trajectory_windows, default_adaptation, StepSize,
    CurvatureCap, AutocorrelationTrajectory, LowRankMassAdaptation, VarianceMass, EnergyNewton,
    tuner

# A segment's steps, adapted fields and fit spacing.
shape(segment) = (segment.steps, segment.fields, segment.every)

@testset "schedule" begin
    @testset "a Segment" begin
        @test shape(Segment(100)) == (100, (), nothing)
        @test shape(Segment(100, :step_size, :inverse_mass; every = 20)) == (100, (:step_size, :inverse_mass), 20)
        @test !Segment(100, :inverse_mass; every = 10, restart = false).restart
        @test Segment(10, :step_size; step_size = StepSize(; target = 0.5)).rules.step_size.target == 0.5
        @test_throws "a segment has at least one step, got 0" Segment(0)
        @test_throws "a segment names a field more than once: (:inverse_mass, :inverse_mass)" Segment(
            10, :inverse_mass, :inverse_mass
        )
        @test_throws "every must be a positive divisor of the segment's 100 steps, got 30" Segment(
            100, :inverse_mass; every = 30
        )
        @test_throws "restart = false applies to the fits every `every` steps, so it needs an every less than the segment's 100 steps, got nothing" Segment(
            100, :inverse_mass; restart = false
        )
        @test_throws "got 100" Segment(100, :inverse_mass; every = 100, restart = false)
    end

    @testset "refit_stage fits at the refit fractions, in whole blocks" begin
        @test shape.(refit_stage(1000)) == [
            (25, (:step_size,), nothing), (25, (:step_size, :inverse_mass), nothing),
            (150, (:step_size, :inverse_mass), 50), (500, (:step_size, :inverse_mass), 100),
            (300, (:step_size,), nothing),
        ]
        @test shape.(refit_stage(1000; block = 3)) == [
            (24, (:step_size,), nothing), (27, (:step_size, :inverse_mass), nothing),
            (144, (:step_size, :inverse_mass), 48), (495, (:step_size, :inverse_mass), 99),
            (309, (:step_size,), nothing),
        ]
        @test shape.(refit_stage(1000; refits = (0.1, 0.2, 0.3))) == [
            (50, (:step_size,), nothing), (50, (:step_size, :inverse_mass), nothing),
            (200, (:step_size, :inverse_mass), 100), (700, (:step_size,), nothing),
        ]
        @test shape.(refit_stage(500; block = 100)) == [
            (100, (:step_size, :inverse_mass), nothing), (300, (:step_size, :inverse_mass), 100),
            (100, (:step_size,), nothing),
        ]
        @test shape.(refit_stage(100; block = 100)) == [(100, (:step_size,), nothing)]
        total(num_warmup, block) = sum(segment -> segment.steps, refit_stage(num_warmup; block))
        for block in (1, 7, 100)
            @test all(n -> total(n, block) == block * max(1, round(Int, n / block)), 1:3000)
        end
        @test_throws "a warmup has at least one step, got 0" refit_stage(0; block = 100)
        rule = StepSize(; trajectory_steps = 10)
        @test all(segment -> segment.rules == (; step_size = rule), refit_stage(1000; step_size = rule))
        micro = refit_stage(1000; fields = (:step_size, :min_micro_steps))
        @test all(segment -> segment.fields[1:2] == (:step_size, :min_micro_steps), micro)
        @test shape.(refit_stage(1000; fields = ()))[[1, end]] == [(25, (), nothing), (300, (), nothing)]
        for refits in ((), (0.5, 0.2), (0.2, 1.0))
            @test_throws "refits must be one or more increasing fractions in (0, 1), got $refits" refit_stage(
                1000; refits
            )
        end
        @test shape.(trajectory_windows(50; iterations = 3)) == [(150, (:trajectory_length,), 50)]
    end

    @testset "default_adaptation per sampler" begin
        fallback = default_adaptation(nothing, 1000, 3)
        @test shape.(fallback.schedule) == [(999, (), nothing)] && fallback.rules == (;)
        walnuts = default_adaptation(WALNUTS(), 1000, 3)
        @test shape.(walnuts.schedule) == shape.(refit_stage(1000; block = 3))
        @test walnuts.rules == (; step_size = StepSize(), inverse_mass = LowRankMassAdaptation())
        mclmc = default_adaptation(MCLMC(), 1000, 3)
        @test shape.(mclmc.schedule[(end - 1):end]) ==
            [(309, (:step_size,), nothing), (150, (:trajectory_length,), 150)]
        @test mclmc.rules.step_size.limit == CurvatureCap()
        @test mclmc.rules.trajectory_length == AutocorrelationTrajectory()
        mams = default_adaptation(MAMS(), 1000, 3)
        stage = refit_stage(1000; block = 3)
        @test shape.(mams.schedule) == [
            shape.(stage); [(150, (:trajectory_length,), 150), (99, (:step_size,), nothing)]
        ]
        @test all(s -> s.rules == (; step_size = StepSize(; trajectory_steps = 10)), mams.schedule[eachindex(stage)])
        @test all(s -> isempty(s.rules), mams.schedule[(end - 1):end])
        @test mams.rules.step_size == StepSize()
    end

    @testset "a given rule replaces the default schedule's segment rules for its field" begin
        rules(adaptation) = map(s -> s.rules, first(KineticSamplers.resolved(adaptation, MAMS())))
        @test any(!isempty, rules(KineticSamplers.Adaptation(1000)))
        @test all(isempty, rules(KineticSamplers.Adaptation(1000; step_size = StepSize(; target = 0.6))))
    end

    @testset "schedule checks" begin
        d, K = 3, 4
        ℓ = DiagonalGaussian(collect(range(0.5, 2.0; length = d)))
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, KineticSamplers.LowRankInverseMass(ones(d); rank = d)))
        @test_throws "the schedule has no segments" KineticSamplers.check_schedule(Segment[], 5)
        @test_throws "segment 2 has 12 steps, not a multiple of the block of 5 steps" KineticSamplers.check_schedule(
            [Segment(10), Segment(12)], 5
        )
        @test_throws "segment 1 fits every 4 steps, not a multiple of the block of 5 steps" KineticSamplers.check_schedule(
            [Segment(20, :inverse_mass; every = 4)], 5
        )
        @test isnothing(KineticSamplers.check_schedule([Segment(20, :inverse_mass; every = 10)], 5))
        rules = (; step_size = StepSize(), inverse_mass = LowRankMassAdaptation())
        @test isnothing(KineticSamplers.check_schedule_rules([Segment(10, :step_size, :inverse_mass)], rules, start))
        @test_throws "there is a rule for width, but the params of MCLMC have only step_size, " *
            "trajectory_length, inverse_mass, substeps" KineticSamplers.check_schedule_rules(
            [Segment(10)], (; rules..., width = StepSize()), start
        )
        @test_throws "segment 2 adapts trajectory_length, which has no rule" KineticSamplers.check_schedule_rules(
            [Segment(10, :inverse_mass), Segment(10, :trajectory_length)], rules, start
        )
        @test_throws "segment 1 overrides trajectory_length, which has no rule" KineticSamplers.check_schedule_rules(
            [Segment(10; trajectory_length = AutocorrelationTrajectory())], rules, start
        )

        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, randn(Xoshiro(0), d, K))
        tuners_of(kernel) = map(
            (rule, field) -> last(tuner(rule, field, kernel, state, ℓ; steps = 100)),
            (;
                step_size = StepSize(), inverse_mass = LowRankMassAdaptation(),
                trajectory_length = AutocorrelationTrajectory(),
            ),
            (; step_size = :step_size, inverse_mass = :inverse_mass, trajectory_length = :trajectory_length)
        )
        tuners = tuners_of(start)
        active(schedule) = fill(tuners, length(schedule))
        runs(schedule) = (schedule, active(schedule))
        segment = Segment(10, :inverse_mass, :step_size, :trajectory_length)
        @test KineticSamplers.adapted_fields(segment, tuners) == (; tune = (:step_size,), fit = (:inverse_mass, :trajectory_length))
        @test KineticSamplers.unused_fields([Segment(10)], tuners) == (:step_size, :inverse_mass, :trajectory_length)
        @test KineticSamplers.unused_fields([Segment(10, :step_size, :inverse_mass)], tuners) == (:trajectory_length,)

        @test_logs (
            :warn, "the fit of inverse_mass in segment 2 restarts the tuner of step_size, which " *
                "segment 3 does not adapt, so it runs with step_size tuned for an earlier kernel",
        ) KineticSamplers.warn_stale(
            runs([Segment(10, :step_size), Segment(10, :step_size, :inverse_mass), Segment(10, :trajectory_length)])...
        )
        @test_logs (
            :warn, "the fits of inverse_mass every 10 steps in segment 1 restart the tuner of step_size, " *
                "which segment 1 does not adapt, so its later blocks run with step_size tuned for an earlier kernel",
        ) KineticSamplers.warn_stale(runs([Segment(20, :inverse_mass; every = 10), Segment(10, :step_size)])...)
        @test_logs KineticSamplers.warn_stale(
            runs([Segment(10, :inverse_mass), Segment(10, :step_size), Segment(10, :trajectory_length)])...
        )
        @test_logs KineticSamplers.warn_stale(
            runs([Segment(20, :inverse_mass; every = 10, restart = false), Segment(10, :step_size)])...
        )
        @test_logs (:warn, r"in segment 1 restarts the tuner of step_size, so the warmup ends") KineticSamplers.warn_stale(
            runs([Segment(20, :step_size, :inverse_mass; every = 10, restart = false)])...
        )
        mams = tuners_of(KineticKernel(MAMS(), IsokineticParams(0.3, 1.0, start.params.inverse_mass)))
        @test_logs (
            :warn, "the fit of trajectory_length in segment 1 restarts the tuner of step_size, so the " *
                "warmup ends with step_size tuned for an earlier kernel",
        ) KineticSamplers.warn_stale([Segment(10, :trajectory_length)], [mams])
    end

    @testset "a mass fit that lacks draws warns as its segment starts" begin
        d, block = 3, 3
        ℓ = DiagonalGaussian(collect(range(0.5, 2.0; length = d)))
        start = KineticKernel(WALNUTS(), KineticSamplers.WalnutsParams(0.5, ones(d)))
        state = KineticSamplers.init([Xoshiro(1)], ℓ, start, randn(Xoshiro(0), d, 1))
        fits = filter(s -> :inverse_mass in s.fields, refit_stage(1000; block))
        longest = maximum(s -> s.steps, fits)
        rule = LowRankMassAdaptation()
        low_rank = KineticSamplers.with_params(start, (; inverse_mass = KineticSamplers.LowRankInverseMass(ones(d); rank = d)))
        _, masses = tuner(rule, :inverse_mass, low_rank, state, ℓ; steps = longest)
        # One chain records every step: a fit after 8 blocks keeps the newer 4 blocks.
        @test KineticSamplers.held_draws(rule, d, 1, 24, block, longest) == (; draws = 12, needed = 12)
        @test_logs foreach(s -> KineticSamplers.recording(masses, low_rank, state; s.steps, block), fits)
        @test_logs (
            :warn, "the fits of the inverse mass over 12 steps in blocks of 3 hold at most 6 draws, " *
                "fewer than the 12 its rule needs, so they keep the inverse mass the segment starts with",
        ) KineticSamplers.recording(masses, low_rank, state; steps = 12, block)
        # Without the longest recording's steps, a recording keeps the last step of each block.
        @test KineticSamplers.held_draws(rule, d, 1, 24, block, nothing) == (; draws = 4, needed = 12)
        _, variances = tuner(VarianceMass(), :inverse_mass, start, state, ℓ)
        @test_logs KineticSamplers.recording(variances, start, state; steps = 3, block)
    end
end
