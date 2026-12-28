using KineticSamplers: KineticKernel, MAMS, MCLMC, IsokineticParams, MicroSteps, StepSize, CurvatureCap,
    AutocorrelationTrajectory, VarianceTrajectory, VarianceMass,
    adapted, adapted_step_size, fit!!, online, recording, restart!!, restarts, tune!!, tuner
using ADTypes: AutoForwardDiff, AutoReactant
using LinearAlgebra: eigmax
using OffsetArrays: OffsetArray
using Statistics: quantile

# A random-walk Metropolis algorithm whose params are its proposal scale.
struct ScaledWalk <: KineticSamplers.AbstractKineticAlgorithm end

struct ScaledWalkState{V, T} <: KineticSamplers.AbstractKineticState
    θ::V
    logp::T
    grad::V
end

Base.copy(s::ScaledWalkState) = ScaledWalkState(copy(s.θ), copy(s.logp), copy(s.grad))

KineticSamplers.init(rng, ℓ, ::ScaledWalk, θ) =
    ScaledWalkState(θ, KineticSamplers.logdensity_and_gradient(ℓ, θ)...)

function KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel{ScaledWalk})
    proposal = state.θ .+ kernel.params.scale .* randn(rng, length(state.θ))
    logp, grad = KineticSamplers.logdensity_and_gradient(ℓ, proposal)
    accept_prob = min(1.0, exp(logp - state.logp[]))
    accepted = rand(rng) < accept_prob
    if accepted
        copyto!(state.θ, proposal)
        state.logp[] = logp
        copyto!(state.grad, grad)
    end
    return (; accept_prob, accepted)
end

KineticSamplers.info_prototype(::ScaledWalk, θ) = (; accept_prob = zero(eltype(θ)), accepted = false)

# A rule with no hooks.
struct NoHooks end

# An unadjusted sampler with no default_mode_phase.
struct UnadjustedWalk <: KineticSamplers.AbstractKineticAlgorithm end
KineticSamplers.metropolis_adjusted(::UnadjustedWalk) = false

# Samplers that set only whether they are Metropolis-adjusted and their step-size target.
struct AdjustedTestSampler <: KineticSamplers.AbstractKineticAlgorithm end
struct UnadjustedTestSampler <: KineticSamplers.AbstractKineticAlgorithm end
KineticSamplers.metropolis_adjusted(::UnadjustedTestSampler) = false
KineticSamplers.step_size_target(::AdjustedTestSampler) = 0.7
KineticSamplers.step_size_target(::UnadjustedTestSampler) = 1.0e-3

@testset "tuners" begin
    d, K, block = 5, 3, 10
    ℓ = DiagonalGaussian(collect(range(0.5, 2.0; length = d)))
    Θ = randn(Xoshiro(0), d, K)
    record = (; stats = KineticSamplers.RecordStats())

    @testset "a StepSize tuner takes the rule and target of $(nameof(typeof(alg)))" for (alg, target, rule) in (
            (WALNUTS(), 0.8, KineticSamplers.DualAveraging), (MCLMC(), 2.6e-4, KineticSamplers.EnergyNewton),
        )
        start = KineticKernel(alg, start_params(alg, d))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, steps = tuner(StepSize(), :step_size, start, state, ℓ)
        @test steps.target == target && steps.adapter.rule isa rule
        for _ in 1:20
            (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
            kernel = tune!!(kernel, steps, stats)
        end
        @test adapted(kernel, steps, nothing, ℓ).params.step_size != start.params.step_size
        _, aimed = tuner(StepSize(; target = 1.0e-3), :step_size, start, state, ℓ)
        @test aimed.target == 1.0e-3
    end

    @testset "StepSize tunes any params field" begin
        start = KineticKernel(ScaledWalk(), (; scale = 1.0))
        rngs = Xoshiro.(1:4)
        state = KineticSamplers.init(rngs, ℓ, start, randn(Xoshiro(0), d, 4))
        rule = StepSize(KineticSamplers.DualAveraging(); target = 0.3)
        @test_throws "StepSize tunes a floating-point scale, got 1" tuner(
            rule, :scale, KineticKernel(ScaledWalk(), (; scale = 1)), state, ℓ
        )
        kernel, scales = tuner(rule, :scale, start, state, ℓ)
        @test kernel.params.scale === 1.0
        for _ in 1:200
            (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
            kernel = tune!!(kernel, scales, stats)
        end
        kernel = adapted(kernel, scales, nothing, ℓ)
        (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, 4000; record)
        @test mean(stats.accept_prob) ≈ 0.3 atol = 0.05
    end

    @testset "trajectory_steps sets the trajectory length from each step size" begin
        start = KineticKernel(MAMS(), IsokineticParams(0.3, 1.0, ones(d)))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, steps = tuner(StepSize(; trajectory_steps = 10), :step_size, start, state, ℓ)
        @test kernel.params.trajectory_length == 10 * 0.3
        for _ in 1:3
            (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
            kernel = tune!!(kernel, steps, stats)
            @test kernel.params.trajectory_length == 10 * kernel.params.step_size
        end
        kernel = adapted(kernel, steps, nothing, ℓ)
        @test kernel.params.trajectory_length == 10 * kernel.params.step_size
        free, _ = tuner(StepSize(), :step_size, start, state, ℓ)
        @test free.params.trajectory_length == 1.0
        walnuts = KineticKernel(WALNUTS(), start_params(WALNUTS(), d))
        @test_throws "trajectory_steps needs a trajectory_length in the params of WALNUTS" tuner(
            StepSize(; trajectory_steps = 10), :step_size, walnuts, state, ℓ
        )
        @test_throws "the limit of a StepSize must be a CurvatureCap or nothing, got 1.0" tuner(
            StepSize(; limit = 1.0), :step_size, start, state, ℓ
        )
        @test_throws "EnergyNewton adapts the step size of MCLMC only" tuner(
            StepSize(KineticSamplers.EnergyNewton()), :step_size, start, state, ℓ
        )
    end

    @testset "a StepSize tuner restarts from the kernel and after the fields that move it" begin
        start = KineticKernel(MAMS(), IsokineticParams(0.3, 1.0, ones(d)))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, steps = tuner(StepSize(), :step_size, start, state, ℓ)
        for _ in 1:5
            (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
            kernel = tune!!(kernel, steps, stats)
        end
        h = adapted_step_size(steps.adapter)
        kernel = adapted(kernel, steps, nothing, ℓ)
        @test kernel.params.step_size == h && adapted(kernel, steps, nothing, ℓ).params.step_size ≈ h
        @test steps.adapter.state.t == 0
        restarted = restart!!(KineticSamplers.with_params(kernel, (; step_size = 0.2)), steps, nothing, state, ℓ, (:inverse_mass,))
        @test restarted.params.step_size == 0.2 && KineticSamplers.step_size(steps.adapter) ≈ 0.2
        @test online(steps) && isnothing(recording(steps, kernel, state))
        @test restarts(steps, (:inverse_mass,)) && restarts(steps, (:trajectory_length,)) && !restarts(steps, ())
        _, unadjusted = tuner(StepSize(), :step_size, KineticKernel(MCLMC(), start.params), state, ℓ)
        @test restarts(unadjusted, (:inverse_mass,)) && !restarts(unadjusted, (:trajectory_length,))
    end

    @testset "a CurvatureCap records block ends in a ring and caps the step size" begin
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, ones(d)))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, steps = tuner(StepSize(; limit = CurvatureCap(; positions = 6)), :step_size, start, state, ℓ)
        ring = recording(steps, kernel, state)
        ends = map(1:5) do _
            (; stats, positions) = KineticSamplers.run!(
                rngs, ℓ, kernel, state, block; record = (; record..., positions = KineticSamplers.RecordPositions()),
                recording = ring
            )
            kernel = tune!!(kernel, steps, stats)
            positions[:, end, :]
        end
        @test isempty(steps.caps)
        @test Array(ring.buffers.ends.blocks) == [5]
        X = ring.buffers.ends.positions
        @test X == stack((ends[5], ends[4]); dims = 2)

        kernel = restart!!(kernel, steps, ring, state, ℓ, (:trajectory_length,))
        @test isempty(steps.caps)
        kernel = restart!!(kernel, steps, ring, state, ℓ, (:inverse_mass,))
        cap = only(steps.caps)
        λ, _ = KineticSamplers.largest_curvatures(ℓ, ones(d), X)
        @test cap.curvatures == λ && cap.positions == 2K && cap.steps == 5block
        @test cap.step_size_cap ≈ 1.2 * sqrt(d / 4) rtol = 1.0e-8
        @test cap.gradients == cld(2 * d * 2K, K)

        tight, capped = tuner(
            StepSize(; limit = CurvatureCap(; max_mode_phase = 0.01)), :step_size, start, state, ℓ
        )
        tight_ring = recording(capped, tight, state)
        (; stats) = KineticSamplers.run!(rngs, ℓ, tight, state, block; record, recording = tight_ring)
        tight = restart!!(tune!!(tight, capped, stats), capped, tight_ring, state, ℓ, (:inverse_mass,))
        h = last(capped.caps).step_size_cap
        @test h ≈ 0.01 * sqrt(d / 4) rtol = 1.0e-8
        @test tight.params.step_size == h
        for _ in 1:3
            (; stats) = KineticSamplers.run!(rngs, ℓ, tight, state, block; record, recording = tight_ring)
            tight = tune!!(tight, capped, stats)
            @test tight.params.step_size <= h
        end
        @test adapted(tight, capped, tight_ring, ℓ).params.step_size <= h && length(capped.caps) == 1
    end

    @testset "a CurvatureCap without a cap at adapted computes one" begin
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, ones(d)))
        rng = Xoshiro(1)
        state = KineticSamplers.init(rng, ℓ, start, Θ[:, 1])
        kernel, steps = tuner(StepSize(; limit = CurvatureCap()), :step_size, start, state, ℓ)
        ring = recording(steps, kernel, state)
        @test_logs (:warn, r"the step size has no curvature cap") adapted(kernel, steps, ring, ℓ)
        for _ in 1:3
            (; stats) = KineticSamplers.run!(rng, ℓ, kernel, state, block; record, recording = ring)
            kernel = tune!!(kernel, steps, stats)
        end
        @test ring.buffers.ends.positions[:, 3] == state.θ
        kernel = adapted(kernel, steps, ring, ℓ)
        @test only(steps.caps).positions == 3
        @test kernel.params.step_size <= only(steps.caps).step_size_cap
    end

    @testset "CurvatureCap checks" begin
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, ones(d)))
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, start, Θ)
        walnuts = KineticKernel(WALNUTS(), start_params(WALNUTS(), d))
        @test_throws "the curvature cap limits the step size of an unadjusted sampler, got WALNUTS" tuner(
            StepSize(; limit = CurvatureCap()), :step_size, walnuts, state, ℓ
        )
        unknown = KineticKernel(UnadjustedWalk(), IsokineticParams(0.5, 2.0, ones(d)))
        @test_throws "the curvature cap needs a method of KineticSamplers.default_mode_phase for UnadjustedWalk" tuner(
            StepSize(; limit = CurvatureCap()), :step_size, unknown, state, ℓ
        )
        baoab = KineticKernel(MCLMC(; integrator = KineticSamplers.BAOAB()), start.params)
        @test_throws "max_mode_bias needs a linear step map" tuner(
            StepSize(; limit = CurvatureCap(; max_mode_bias = 0.01)), :step_size, baoab, state, ℓ
        )
        @test_throws "positions must be at least 1, got 0" CurvatureCap(; positions = 0)
        @test_throws "iterations must be at least 1, got 0" CurvatureCap(; iterations = 0)
        @test_throws "quantile must be in [0, 1], got 2" CurvatureCap(; quantile = 2)
        @test_throws "max_mode_phase must be positive or nothing, got 0" CurvatureCap(; max_mode_phase = 0)
        @test_throws "max_mode_bias must be positive or nothing, got -1" CurvatureCap(; max_mode_bias = -1)
        @test_throws "max_mode_phase and max_mode_bias both set the phase of the curvature cap; set one" CurvatureCap(;
            max_mode_phase = 1, max_mode_bias = 0.01
        )
        @test CurvatureCap(; max_mode_phase = 1).max_mode_phase === 1.0
    end

    @testset "a trajectory tuner fits from the recording it is given, and makes each one empty" begin
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, ones(d)))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, lengths = tuner(AutocorrelationTrajectory(), :trajectory_length, start, state, ℓ)
        @test kernel.params.trajectory_length === 2.0
        @test !online(lengths) && !restarts(lengths, (:inverse_mass,))
        held = recording(lengths, kernel, state)
        for _ in 1:20
            KineticSamplers.run!(rngs, ℓ, kernel, state, 50; record = (;), recording = held)
        end
        fitted = fit!!(kernel, lengths, held, ℓ)
        (; estimate) = only(lengths.reported)
        @test fitted.params.trajectory_length == estimate
        _, damped = tuner(AutocorrelationTrajectory(; step = 0.5), :trajectory_length, start, state, ℓ)
        @test fit!!(kernel, damped, held, ℓ).params.trajectory_length ≈ sqrt(2.0 * estimate)
        @test restart!!(kernel, lengths, held, state, ℓ, (:inverse_mass,)) === kernel
        fresh = recording(lengths, kernel, state)
        @test fresh !== held && fresh.steps == 0
    end

    @testset "a trajectory tuner fits with the inverse mass its recording projected with: coordinates = $coordinates" for coordinates in (nothing, 3)
        direction = fill(1 / sqrt(d), d, 1)
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, KineticSamplers.LowRankInverseMass(ones(d), direction, [4.0])))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, lengths = tuner(AutocorrelationTrajectory(; quantile = :mean, coordinates), :trajectory_length, start, state, ℓ)
        held = recording(lengths, kernel, state)
        for _ in 1:20
            KineticSamplers.run!(rngs, ℓ, kernel, state, 50; record = (;), recording = held)
        end
        @test KineticSamplers.recorded(held).rows.inverse_mass.vals == [4.0]
        refitted = KineticSamplers.LowRankInverseMass(ones(d), direction, [1.0])
        @test fit!!(KineticSamplers.with_params(kernel, (; inverse_mass = refitted)), lengths, held, ℓ).params.trajectory_length ==
            fit!!(kernel, lengths, held, ℓ).params.trajectory_length
    end

    @testset "VarianceTrajectory fits factor times the root of the summed scaled variances" begin
        start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, ones(d)))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, masses = tuner(VarianceMass(), :inverse_mass, start, state, ℓ)
        kernel, lengths = tuner(VarianceTrajectory(; factor = 2), :trajectory_length, kernel, state, ℓ)
        moments, lengths_held = recording(masses, kernel, state), recording(lengths, kernel, state)
        for _ in 1:20
            KineticSamplers.run!(rngs, ℓ, kernel, state, 50; record = (;), recording = (moments, lengths_held))
        end
        variance, _ = KineticSamplers.pooled_variance(KineticSamplers.recorded(lengths_held).moments)
        @test fit!!(kernel, lengths, lengths_held, ℓ).params.trajectory_length ≈ 2 * sqrt(sum(variance))
        kernel = fit!!(kernel, masses, moments, ℓ)
        L = fit!!(kernel, lengths, lengths_held, ℓ).params.trajectory_length
        @test L ≈ 2 * sqrt(sum(variance ./ kernel.params.inverse_mass))
        @test L ≈ 2 * sqrt(d) rtol = 0.01
    end

    @testset "trajectory tuner checks" begin
        mclmc = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, ones(d)))
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, mclmc, Θ)
        walnuts = KineticKernel(WALNUTS(), start_params(WALNUTS(), d))
        @test_throws "the parameters of WALNUTS have no trajectory length" tuner(
            AutocorrelationTrajectory(), :trajectory_length, walnuts, state, ℓ
        )
        low_rank = KineticSamplers.with_params(
            mclmc, (; inverse_mass = LowRankInverseMass(ones(d), zeros(d, 1), ones(1)))
        )
        @test_throws "VarianceTrajectory needs a diagonal inverse mass, but the kernel's is a LowRankInverseMass" tuner(
            VarianceTrajectory(), :trajectory_length, low_rank, state, ℓ
        )
        @test_throws "the quantile of AutocorrelationTrajectory sets the trajectory length of MCLMC, got MAMS" tuner(
            AutocorrelationTrajectory(; quantile = 0.9), :trajectory_length, KineticKernel(MAMS(), mclmc.params), state, ℓ
        )
        walk = KineticKernel(ScaledWalk(), (; scale = 1.0, trajectory_length = 1.0))
        @test_throws "AutocorrelationTrajectory needs a method of KineticSamplers.window_factor for ScaledWalk" tuner(
            AutocorrelationTrajectory(), :trajectory_length, walk, state, ℓ
        )
        single = KineticSamplers.init([Xoshiro(1)], ℓ, mclmc, Θ[:, 1:1])
        @test_throws "a numeric quantile, rows and coordinates of AutocorrelationTrajectory need several chains, got 1" tuner(
            AutocorrelationTrajectory(; coordinates = 3), :trajectory_length, mclmc, single, ℓ
        )
        @test_throws "need several chains, got 1" tuner(
            AutocorrelationTrajectory(; quantile = 0.9), :trajectory_length, mclmc, single, ℓ
        )
        means, lengths = tuner(AutocorrelationTrajectory(; quantile = :mean), :trajectory_length, mclmc, single, ℓ)
        held = recording(lengths, means, single)
        KineticSamplers.run!([Xoshiro(2)], ℓ, means, single, 400; record = (;), block = 20, recording = held)
        @test isfinite(fit!!(means, lengths, held, ℓ).params.trajectory_length)
        @test first(tuner(AutocorrelationTrajectory(), :trajectory_length, mclmc, single, ℓ)).params.trajectory_length == 2.0
        @test_throws "NoHooks under trajectory_length needs a method of KineticSamplers.fit_trajectory_length" tuner(
            NoHooks(), :trajectory_length, mclmc, state, ℓ
        )
        @test_throws "NoHooks under inverse_mass needs a method of KineticSamplers.fit_inverse_mass!!" tuner(
            NoHooks(), :inverse_mass, mclmc, state, ℓ
        )
        @test_throws "NoHooks has no tuner for the params field step_size: define a method of KineticSamplers.tuner" tuner(
            NoHooks(), :step_size, mclmc, state, ℓ
        )
        @test_throws "step must be in (0, 1], got 0" AutocorrelationTrajectory(; step = 0)
        @test_throws "factor must be positive, got 0" VarianceTrajectory(; factor = 0)
    end

    @testset "the protocol's defaults do nothing" begin
        kernel = KineticKernel(MCLMC(), IsokineticParams(0.3, 1.0, ones(d)))
        part = (; rule = :none)
        @test KineticSamplers.tune!!(kernel, part, (;)) === kernel
        @test KineticSamplers.fit!!(kernel, part, nothing, ℓ) === kernel
        @test restart!!(kernel, part, nothing, nothing, ℓ, (:inverse_mass,)) === kernel
        @test adapted(kernel, part, nothing, ℓ) === kernel
        @test !restarts(part, (:inverse_mass,)) && isnothing(recording(part, kernel, nothing))
        @test_throws MethodError online(part)
    end

    @testset "MicroSteps keeps a running mean of the trajectory sizes" begin
        start = KineticKernel(WALNUTS(), WalnutsParams(0.3, ones(d)))
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, start, Θ)
        @test_throws "MicroSteps tunes an Int min_micro_steps, got 1" tuner(
            MicroSteps(), :min_micro_steps, KineticKernel(WALNUTS(), WalnutsParams(0.3, ones(d); min_micro_steps = Int32(1))), state, ℓ
        )
        kernel, micro = tuner(MicroSteps(; macro_steps_target = 4), :min_micro_steps, start, state, ℓ)
        @test kernel.params.min_micro_steps === 1
        @test online(micro) && !restarts(micro, (:inverse_mass,))
        kernel = tune!!(kernel, micro, (; trajectory_size = [8 16; 32 8]))
        @test kernel.params.min_micro_steps == 4
        kernel = tune!!(kernel, micro, (; trajectory_size = fill(64, 2, 2)))
        @test kernel.params.min_micro_steps == 10
        @test restart!!(kernel, micro, nothing, state, ℓ, (:inverse_mass,)) === kernel
        @test tune!!(kernel, micro, (; trajectory_size = [4 4])).params.min_micro_steps == 8
        _, capped = tuner(MicroSteps(; macro_steps_target = 4, max = 3), :min_micro_steps, start, state, ℓ)
        @test tune!!(kernel, capped, (; trajectory_size = [64 64])).params.min_micro_steps == 3
        _, halves = tuner(MicroSteps(; macro_steps_target = 4), :min_micro_steps, start, state, ℓ)
        @test tune!!(kernel, halves, (; trajectory_size = [8 12])).params.min_micro_steps == 3
        @test tune!!(kernel, halves, (; trajectory_size = [1 1; 1 1])).params.min_micro_steps == 1

        rngs = Xoshiro.(1:K)
        kernel, micro = tuner(MicroSteps(; macro_steps_target = 1), :min_micro_steps, start, state, ℓ)
        sizes = Int[]
        for _ in 1:3
            (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
            append!(sizes, vec(stats.trajectory_size))
            kernel = tune!!(kernel, micro, stats)
        end
        @test kernel.params.min_micro_steps == max(1, round(Int, mean(sizes), RoundNearestTiesUp))

        mclmc = KineticKernel(MCLMC(), IsokineticParams(0.3, 1.0, ones(d)))
        @test_throws "MicroSteps needs a trajectory_size in the info of MCLMC" tuner(
            MicroSteps(), :trajectory_length, mclmc, KineticSamplers.init(Xoshiro.(1:K), ℓ, mclmc, Θ), ℓ
        )
        @test_throws "macro_steps_target must be finite and positive, got 0" MicroSteps(; macro_steps_target = 0)
        @test_throws "max must be at least 1, got 0" MicroSteps(; max = 0)
    end
end

@testset "step-size and trajectory internals" begin
    d, K = 8, 4
    Q = Matrix(qr(randn(Xoshiro(4), d, d)).Q)
    Σ = Q * Diagonal(exp.(range(log(0.05), log(20.0); length = d))) * Q'
    ℓ = CorrelatedGaussian(zeros(d), Σ)
    Θ = randn(Xoshiro(5), d, K)
    rngs() = [Xoshiro(100 + k) for k in 1:K]

    @testset "EnergyNewton steps, divergences and averaging" begin
        alg = MCLMC()
        target, dim = 2.6e-4, 100
        start = KineticSamplers.EnergyNewtonAdapter(KineticSamplers.EnergyNewton(), [0.0])
        block(ξ, diverged) = (; energy_error = fill(sqrt(ξ * dim), 10, 2), diverged)
        update(ξ, diverged = falses(10, 2)) =
            KineticSamplers.update_block(start, alg, block(ξ, diverged), dim, target)
        next, statistic = update(target * 2.0^6)
        @test next.log_step_sizes ≈ [0.0, -log(2)]
        @test statistic ≈ 6 * log(2)
        @test last(update(target * 1.0e9)[1].log_step_sizes) ≈ -log(2)
        @test last(update(target * 2.0^-6)[1].log_step_sizes) ≈ log(2)
        # A divergent step counts as `winsor` times the target.
        one_diverged = falses(10, 2)
        one_diverged[3, 2] = true
        next, statistic = update(target, one_diverged)
        @test statistic ≈ log((19 + 100) / 20)
        @test last(next.log_step_sizes) ≈ -log((19 + 100) / 20) / 6
        # A block with a divergence shrinks the step size by at least `divergence_shrink`.
        rare = falses(100, 2)
        rare[1] = true
        long_block = (; energy_error = fill(sqrt(target * 1.0e-6 * dim), 100, 2), diverged = rare)
        @test last(
            KineticSamplers.update_block(
                start, alg, long_block, dim, target
            )[1].log_step_sizes
        ) ≈
            -log(1.25)
        half_diverged = [trues(5, 2); falses(5, 2)]
        @test last(update(target, half_diverged)[1].log_step_sizes) ≈ -log((10 + 1000) / 20) / 6
        # With every step diverged, no chain moved.
        next, statistic = update(target, trues(10, 2))
        @test last(next.log_step_sizes) ≈ -log(4)
        @test statistic ≈ log(100)
        # Steps that did not diverge but have no finite energy error are left out.
        @test isnan(
            last(
                KineticSamplers.update_block(
                    start, alg, (; energy_error = fill(NaN, 10, 2), diverged = falses(10, 2)), dim, target
                )
            )
        )
        # A halved step counts as `min(winsor target, max_error²)` whatever its error after
        # halving, and a step that was halved and diverged counts as diverged.
        halvings = zeros(Int, 10, 2)
        halvings[1:2] .= [1, 3]
        halved_block(diverged) = (;
            energy_error = fill(sqrt(target * dim), 10, 2), diverged, step_halvings = halvings,
        )
        @test last(
            KineticSamplers.update_block(start, alg, halved_block(falses(10, 2)), dim, target)
        ) ≈ log((18 + 200) / 20)
        tight = MCLMC(; max_error = 0.01)
        @test last(
            KineticSamplers.update_block(start, tight, halved_block(falses(10, 2)), dim, target)
        ) ≈ log((18 + 2 * 0.01^2 / target) / 20)
        first_diverged = falses(10, 2)
        first_diverged[1] = true
        @test last(
            KineticSamplers.update_block(start, tight, halved_block(first_diverged), dim, target)
        ) ≈ log((18 + 100 + 0.01^2 / target) / 20)
        # A single large error counts at most `winsor` times the target.
        errors = zeros(10, 2)
        errors[1] = 1.0e3
        next, statistic = KineticSamplers.update_block(
            start, alg, (; energy_error = errors, diverged = falses(10, 2)), dim, target
        )
        @test statistic ≈ log(100 / 20)
        averaged =
            KineticSamplers.EnergyNewtonAdapter(
            KineticSamplers.EnergyNewton(),
            log.([8.0, 1.0, 2.0, 4.0])
        )
        @test KineticSamplers.adapted_step_size(averaged) ≈ sqrt(8.0)
        @test KineticSamplers.step_size(averaged) ≈ 4.0
        @test_throws "max_factor must be greater than 1" KineticSamplers.EnergyNewton(;
            max_factor = 1
        )
        @test_throws "stuck_shrink must be at least divergence_shrink" KineticSamplers.EnergyNewton(;
            stuck_shrink = 1.1
        )
    end
    @testset "with_params replaces parameters of a struct and of a named tuple" begin
        inverse_mass = LowRankInverseMass(ones(2), zeros(2, 1), ones(1))
        for params in (WalnutsParams(0.1, ones(2)), (; step_size = 0.1, inverse_mass = ones(2)))
            kernel = KineticSamplers.with_params(
                KineticSamplers.KineticKernel(WALNUTS(), params), (; inverse_mass)
            )
            @test KineticSamplers.mass_dimension(kernel.params.inverse_mass) == 2
            @test kernel.params.inverse_mass === inverse_mass && kernel.params.step_size == 0.1
            @test nameof(typeof(kernel.params)) == nameof(typeof(params))
        end
    end
    @testset "energy statistics and the energy check" begin
        dim, target_energy_var = 50, 2.6e-4
        errors = randn(Xoshiro(7), 400, 4) .* sqrt(target_energy_var * dim)
        trace = (; energy_error = errors, diverged = falses(400, 4))
        statistics = KineticSamplers.check_energy(trace, dim; target_energy_var)
        @test statistics.energy_var ≈ mean(abs2, errors) / dim
        @test statistics.mean_energy_error ≈ mean(errors)
        @test statistics.divergent == 0
        @test KineticSamplers.energy_statistics([trace, trace], dim).energy_var ≈
            statistics.energy_var
        @test_throws "energy error variance per dimension" KineticSamplers.check_energy(
            (; trace.diverged, energy_error = 3 .* errors), dim; target_energy_var
        )
        diverged = falses(400, 4)
        diverged[1:40] .= true
        @test_throws "a fraction 0.025 of the steps diverged" KineticSamplers.check_energy(
            (; trace.energy_error, diverged), dim; target_energy_var
        )
        @test KineticSamplers.energy_statistics((; energy_error = errors), dim).divergent == 0
        @test statistics.halved == 0
        # Halved steps are counted apart and left out of the variance.
        halvings = zeros(Int, 400, 4)
        halvings[1:10] .= 1
        halved_trace = (; trace..., step_halvings = halvings)
        halved = KineticSamplers.energy_statistics(halved_trace, dim)
        @test halved.halved == 10 / 1600
        @test halved.energy_var ≈ mean(abs2, errors[11:end]) / dim
        @test KineticSamplers.energy_statistics([halved_trace, trace], dim).halved == 10 / 3200
        halvings[1:40] .= 1
        @test_throws "a fraction 0.025 of the steps were halved" KineticSamplers.check_energy(
            halved_trace, dim; target_energy_var
        )
    end
    @testset "the window's trajectory length follows the autocorrelation time" begin
        ρ, n = 0.9, 40_000
        positions = zeros(50, n, 2)
        rng = Xoshiro(6)
        for k in 1:2, j in 2:n
            positions[:, j, k] = ρ .* positions[:, j - 1, k] .+ sqrt(1 - ρ^2) .* randn(rng, 50)
        end
        τ = (1 + ρ) / (1 - ρ)
        # Projections that mix twice as fast as the coordinates, and a log density.
        fast = positions[1:10, 1:2:end, :]
        times = KineticSamplers.window_times(positions, fast, positions[1, :, :])
        # Each estimate has a relative error of about 5%.
        ratios = [times.coordinates ./ τ; times.projections ./ ((1 + ρ^2) / (1 - ρ^2))]
        @test mean(ratios) ≈ 1 rtol = 0.05
        @test all(r -> isapprox(r, 1; rtol = 0.3), ratios)
        @test times.logp ≈ τ rtol = 0.3
        all_τ = [times.coordinates; times.projections]
        adapt = KineticSamplers.AutocorrelationTrajectory()
        # By default MCLMC follows the slowest row; the mean rule takes BlackJAX's factor.
        @test KineticSamplers.window_trajectory_length(adapt, MCLMC(), times, 2.0, 30.0) ≈
            2.0 * maximum(all_τ)
        mean_rule = KineticSamplers.AutocorrelationTrajectory(; quantile = :mean)
        @test KineticSamplers.window_trajectory_length(mean_rule, MCLMC(), times, 2.0, 30.0) ≈
            0.4 * 2.0 * mean(all_τ)
        @test KineticSamplers.window_coordinates(adapt, MCLMC()) === :all
        @test KineticSamplers.window_coordinates(adapt, MAMS()) == 1000
        @test KineticSamplers.window_trajectory_length(adapt, MAMS(), times, 2.0, 30.0) ≈
            0.3 * 30.0 * length(all_τ) / sum(inv, all_τ)
        @test KineticSamplers.window_trajectory_length(
            adapt, MAMS(; refresh = KineticSamplers.LangevinRefresh()), times, 2.0, 30.0
        ) ≈ 0.23 * 30.0 * length(all_τ) / sum(inv, all_τ)
        flat = KineticSamplers.window_times(ones(3, 10, 2), zeros(0, 10, 2), ones(10, 2))
        @test isnan(flat.logp)
        @test_throws "no recorded coordinate varies over the window" KineticSamplers.window_trajectory_length(
            adapt, MCLMC(), flat, 1.0, 1.0
        )
    end
    @testset "a window too short for the autocorrelation times warns" begin
        adapt = KineticSamplers.AutocorrelationTrajectory(; quantile = :mean)
        slow = (; coordinates = [fill(1.0, 90); fill(200.0, 10)], projections = [NaN])
        @test_logs (
            :warn,
            "the trajectory length depends on the window length: the 10 of the 100 " *
                "autocorrelation times behind it that exceed 100 of the window's 1000 steps " *
                "per chain make up 96% of their sum; a window this short underestimates " *
                "them, so the trajectory length is a lower bound and a longer window gives a " *
                "longer one",
        ) KineticSamplers.warn_window_limited(adapt, MCLMC(), slow, 1000)
        @test_logs KineticSamplers.warn_window_limited(adapt, MCLMC(), slow, 10_000)
        @test_logs KineticSamplers.warn_window_limited(adapt, MAMS(), slow, 1000)
        resolved = (; coordinates = fill(50.0, 100), projections = Float64[])
        @test_logs KineticSamplers.warn_window_limited(adapt, MCLMC(), resolved, 1000)
        # With the projections alone, only their times count.
        projections = KineticSamplers.AutocorrelationTrajectory(; rows = :projections, quantile = :mean)
        fast_projections = (; coordinates = fill(200.0, 10), projections = fill(50.0, 4))
        @test_logs KineticSamplers.warn_window_limited(projections, MCLMC(), fast_projections, 1000)
        @test_logs (:warn, r"the 10 of the 14 autocorrelation times") KineticSamplers.warn_window_limited(
            adapt, MCLMC(), fast_projections, 1000
        )
    end
    @testset "the autocorrelation time of several chains together" begin
        function ar1(rng, ρ, rows, n, chains)
            x = zeros(rows, n, chains)
            x[:, 1, :] = randn(rng, rows, chains)
            for k in 1:chains, j in 2:n
                x[:, j, k] = ρ .* x[:, j - 1, k] .+ sqrt(1 - ρ^2) .* randn(rng, rows)
            end
            return x
        end
        chain_mean(x) = map(axes(x, 1)) do j
            mean(k -> only(KineticSamplers.multichain_times(x[j:j, :, k:k])), axes(x, 3))
        end
        ρ = 0.9
        τ = (1 + ρ) / (1 - ρ)
        for (n, chains, rtol) in ((400, 4, 0.15), (400, 16, 0.1), (20_000, 4, 0.02))
            times = KineticSamplers.multichain_times(ar1(Xoshiro(20), ρ, 200, n, chains))
            @test mean(times) ≈ τ rtol = rtol
        end
        # A slow component, which differs between the chains over a short window.
        slow = ar1(Xoshiro(21), 0.5, 200, 300, 4) .+ ar1(Xoshiro(22), 0.99, 200, 300, 4)
        slow_τ = (3 + 199) / 2
        times = KineticSamplers.multichain_times(slow)
        @test mean(times) ≈ slow_τ rtol = 0.15
        @test mean(times) > 2 * mean(chain_mean(slow))
        @test all(times .> chain_mean(slow) .* 0.9)

        x = ar1(Xoshiro(23), ρ, 3, 50, 2)
        offset = KineticSamplers.multichain_times(OffsetArray(x, -2, 5, 0))
        @test axes(offset) == (-1:1,)
        @test parent(offset) ≈ KineticSamplers.multichain_times(x)
        @test KineticSamplers.multichain_times(view(x, :, 1:50, :)) ≈
            KineticSamplers.multichain_times(x)
        @test isnan(only(KineticSamplers.multichain_times(ones(1, 10, 3))))
        @test only(KineticSamplers.multichain_times(repeat(reshape([0.0, 1.0], 1, 1, 2), 1, 10))) >
            10
        @test_throws "at least 2 steps" KineticSamplers.multichain_times(ones(1, 1, 3))
    end
    # AR(1) rows with coefficients `φ` (one per row) in each of `chains` chains started from
    # stationarity, plus `offsets` (rows × chains), as full traces (rows × n × chains) or as the
    # sums and square sums of consecutive blocks of `n` steps, which `MonitoredMoments` records.
    function ar1_traces(rng, φ, n, chains)
        x = zeros(length(φ), n, chains)
        x[:, 1, :] = randn(rng, length(φ), chains)
        for k in 1:chains, j in 2:n
            x[:, j, k] = φ .* x[:, j - 1, k] .+ sqrt.(1 .- φ .^ 2) .* randn(rng, length(φ))
        end
        return x
    end
    function ar1_blocks(rng, φ, n, blocks, chains; offsets = zeros(length(φ), chains))
        x = randn(rng, length(φ), chains)
        noise = sqrt.(1 .- φ .^ 2)
        return map(1:blocks) do _
            sums, squares = zero(x), zero(x)
            for _ in 1:n
                x .= φ .* x .+ noise .* randn(rng, size(x))
                sums .+= x .+ offsets
                squares .+= (x .+ offsets) .^ 2
            end
            (sums, squares)
        end
    end
    trace_blocks(x, n) = map(firstindex(x, 2):n:lastindex(x, 2)) do first
        block = view(x, :, first:(first + n - 1), :)
        (dropdims(sum(block; dims = 2); dims = 2), dropdims(sum(abs2, block; dims = 2); dims = 2))
    end
    function streamed(blocks, n)
        batches = KineticSamplers.BatchMeans(n, first(first(blocks)))
        foreach(((sums, squares),) -> KineticSamplers.add_block!(batches, sums, squares), blocks)
        return batches
    end

    @testset "batch means of a stream of blocks give the autocorrelation time" begin
        steps, n, chains, per_time = 10_000, 50, 4, 25
        τ = [1, 3, 10, 30, 100, 300, 1000]
        φ = repeat((τ .- 1) ./ (τ .+ 1); inner = per_time)
        x = ar1_traces(Xoshiro(30), φ, steps, chains)
        batches = streamed(trace_blocks(x, n), n)
        streaming = KineticSamplers.batch_times(batches)
        full = KineticSamplers.multichain_times(x)
        @test axes(streaming.times) == axes(streaming.errors) == axes(streaming.resolved) ==
            (axes(x, 1),)
        for (g, t) in enumerate(τ)
            rows = ((g - 1) * per_time + 1):(g * per_time)
            estimate, error = streaming.times[rows], streaming.errors[rows]
            # Each estimate is within its standard error of the known time, and the errors
            # describe the scatter of the estimates. Times above a hundredth of the steps
            # have few batches long enough to settle and are low by up to one error.
            z = (estimate .- t) ./ error
            @test abs(mean(z)) < (t <= steps / 100 ? 0.5 : 1)
            @test 0.5 < std(z) < 1.5
            # The streaming and full-trace estimates agree within their scatter.
            @test abs(mean(estimate) - mean(full[rows])) <
                3 * sqrt((var(estimate) + var(full[rows])) / per_time)
            t <= steps / 100 && @test all(streaming.resolved[rows])
        end

        # Rows that do not vary have no time.
        flat = KineticSamplers.batch_times(streamed(trace_blocks(ones(2, 100, chains), 10), 10))
        @test all(isnan, flat.times)
        @test_throws DimensionMismatch KineticSamplers.add_block!(batches, zeros(3, chains), zeros(3, chains))
        @test_throws DimensionMismatch KineticSamplers.add_block!(
            batches, zeros(length(φ), chains), zeros(length(φ), chains + 1)
        )
        one_chain = streamed(trace_blocks(x[:, 1:n, 1:1], n), n)
        @test_throws "at least 2 batches" KineticSamplers.batch_times(one_chain)
        @test_throws "at least 2 batches" KineticSamplers.batch_times(
            KineticSamplers.BatchMeans(n, zeros(length(φ), chains))
        )
        @test_throws "steps per block must be positive" KineticSamplers.BatchMeans(0, zeros(2, 2))
        sums, squares = first(trace_blocks(x, n))
        @inferred KineticSamplers.add_block!(KineticSamplers.BatchMeans(n, sums), sums, squares)
        @inferred KineticSamplers.batch_times(batches)
    end
    @testset "batch means keep the spread between chains" begin
        # A component that changes little over a short window differs between the chains, as
        # in `multichain_times`.
        rng = Xoshiro(31)
        slow = ar1_traces(rng, fill(0.5, 200), 300, 4) .+ ar1_traces(rng, fill(0.99, 200), 300, 4)
        streaming = KineticSamplers.batch_times(streamed(trace_blocks(slow, 10), 10))
        full = KineticSamplers.multichain_times(slow)
        per_chain = map(axes(slow, 1)) do j
            mean(k -> only(KineticSamplers.multichain_times(slow[j:j, :, k:k])), axes(slow, 3))
        end
        @test mean(streaming.times) > 2 * mean(per_chain)
        # The times are near the window length, which batch means do not resolve: few are
        # resolved, and they are lower bounds, below the full-trace estimates, beyond the
        # window's resolved range.
        @test count(streaming.resolved) <= 0.05 * length(streaming.resolved)
        @test mean(streaming.times) < mean(full)
        @test mean(streaming.times) > KineticSamplers.WINDOW_RESOLVED * 300
        # Chains that stay apart: the batch means never settle, so no time is resolved, and
        # the times exceed the window's resolved range.
        steps, n, chains = 10_000, 50, 4
        offsets = repeat(3 .* randn(rng, 1, chains), 20)
        apart = KineticSamplers.batch_times(
            streamed(ar1_blocks(rng, fill(0.5, 20), n, steps ÷ n, chains; offsets), n)
        )
        @test !any(apart.resolved)
        @test all(>(KineticSamplers.WINDOW_RESOLVED * steps), apart.times)
    end
    @testset "a time the batch means do not resolve is their largest, never negative" begin
        # Times of about a seventh of the window over few blocks, as for the neck of a funnel.
        steps, n, chains = 1500, 50, 4
        slow = fill(0.995, 2000)
        batches = streamed(ar1_blocks(Xoshiro(40), slow, n, steps ÷ n, chains), n)
        times = KineticSamplers.batch_times(batches)
        @test !all(times.resolved)
        @test all(>=(0), times.times)
        # The largest batch-means time at any batch size with at least 2 batches.
        M = n * batches.blocks * chains
        levels = filter(
            ℓ -> chains * (batches.blocks ÷ 2^ℓ) >= 2, 0:(KineticSamplers.batch_levels(batches) - 1)
        )
        largest = map(eachindex(slow)) do j
            v = (sum(batches.squares[j, :]) - sum(batches.sums[j, :])^2 / M) / (M - 1)
            maximum(levels) do ℓ
                N, b = chains * (batches.blocks ÷ 2^ℓ), n * 2^ℓ
                m = batches.means[ℓ + 1][j] / N
                b * max((batches.mean_squares[ℓ + 1][j] - N * m^2) / (N - 1), 0) / v
            end
        end
        unresolved = .!times.resolved
        @test times.times[unresolved] ≈ largest[unresolved]
    end
    @testset "batch means keep a number of levels logarithmic in the blocks" begin
        rows, chains = 30, 4
        size_after(blocks, n) = Base.summarysize(
            streamed(ar1_blocks(Xoshiro(32), fill(0.9, rows), n, blocks, chains), n)
        )
        level = Base.summarysize(zeros(rows, chains)) + 2 * Base.summarysize(zeros(rows))
        # Doubling the blocks adds one level; the steps per block add nothing.
        @test size_after(64, 10) - size_after(32, 10) <= 1.1 * level
        @test size_after(64, 10) == size_after(64, 1000)
        @test KineticSamplers.batch_levels(streamed(ar1_blocks(Xoshiro(32), [0.9], 1, 64, chains), 1)) == 7
    end
    @testset "batch means follow the axes of the rows" begin
        x = ar1_traces(Xoshiro(33), fill(0.8, 3), 400, 2)
        plain = KineticSamplers.batch_times(streamed(trace_blocks(x, 20), 20))
        offset = KineticSamplers.batch_times(
            streamed([(OffsetArray(s, -2, 0), OffsetArray(q, -2, 0)) for (s, q) in trace_blocks(x, 20)], 20)
        )
        @test axes(offset.times) == (-1:1,)
        @test parent(offset.times) == plain.times && parent(offset.errors) == plain.errors
        viewed = KineticSamplers.batch_times(
            streamed([(view(s, :, :), view(q, :, :)) for (s, q) in trace_blocks(x, 20)], 20)
        )
        @test viewed.times == plain.times
    end
    @testset "the trajectory length from batch means follows one slow row among many" begin
        steps, n, chains, h = 20_000, 100, 4, 0.5
        fast, slow = fill(0.5, 5000), 299 / 301  # times 3 and 300
        blocks = ar1_blocks(Xoshiro(34), [fast; slow], n, steps ÷ n, chains)
        m = length(fast) + 1
        logp = randn(Xoshiro(35), steps, chains)
        times = KineticSamplers.streamed_window_times(streamed(blocks, n), ones(m), logp)
        @test length(times.coordinates) == m && isempty(times.projections)
        @test times.logp ≈ 1 rtol = 0.2
        adapt = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all, quantile = 1, factor = 1)
        L = KineticSamplers.window_trajectory_length(adapt, MCLMC(), times, h, 1.0)
        # The slow row sets the trajectory length, with its own estimate.
        @test L ≈ h * times.coordinates[m]
        @test L / h ≈ 300 rtol = 0.5
        # Among fast rows alone, the largest of thousands of noisy estimates sets it, a little
        # above their common time.
        fast_times = KineticSamplers.streamed_window_times(
            streamed(ar1_blocks(Xoshiro(36), fast, n, steps ÷ n, chains), n), ones(length(fast)), logp
        )
        L_fast = KineticSamplers.window_trajectory_length(adapt, MCLMC(), fast_times, h, 1.0)
        @test 3 <= L_fast / h < 1.3 * 3
        # A slow row with a large error sets it over a faster row with a small one.
        uneven = (;
            coordinates = [59.0, 35.8], projections = Float64[], logp = 1.0,
            errors = (; coordinates = [27.8, 9.9], projections = Float64[]),
            resolved = (; coordinates = [true, true], projections = Bool[]),
        )
        @test KineticSamplers.window_trajectory_length(adapt, MCLMC(), uneven, h, 1.0) ≈ h * 59
        # The mean rule follows the fast rows.
        mean_rule = KineticSamplers.AutocorrelationTrajectory(; quantile = :mean)
        @test KineticSamplers.window_trajectory_length(mean_rule, MCLMC(), times, h, 1.0) ≈
            0.4 * h * mean(times.coordinates)
    end
    @testset "the window warning follows the time that sets a quantile trajectory length" begin
        steps, n, chains = 2000, 50, 4
        fast, slow = fill(0.5, 1000), 0.999  # times 3 and 1999
        times = KineticSamplers.streamed_window_times(
            streamed(ar1_blocks(Xoshiro(37), [fast; slow], n, steps ÷ n, chains), n),
            ones(length(fast) + 1), randn(Xoshiro(38), steps, chains)
        )
        quantile_rule = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all, quantile = 1)
        # The slow row is a small share of the summed times, but it sets the trajectory length.
        @test_logs (:warn, r"the autocorrelation time that sets the trajectory length") KineticSamplers.warn_window_limited(
            quantile_rule, MCLMC(), times, steps
        )
        mean_rule = KineticSamplers.AutocorrelationTrajectory(; quantile = :mean)
        @test_logs KineticSamplers.warn_window_limited(mean_rule, MCLMC(), times, steps)
        resolved = KineticSamplers.streamed_window_times(
            streamed(ar1_blocks(Xoshiro(39), fast, n, steps ÷ n, chains), n), ones(length(fast)),
            randn(Xoshiro(38), steps, chains)
        )
        @test_logs KineticSamplers.warn_window_limited(quantile_rule, MCLMC(), resolved, steps)
        # A full-trace quantile rule warns on the same terms.
        full = (; coordinates = [fill(3.0, 99); 400.0], projections = Float64[], logp = 1.0)
        rows_rule = KineticSamplers.AutocorrelationTrajectory(; quantile = 1)
        @test_logs (:warn, r"the autocorrelation time that sets the trajectory length") KineticSamplers.warn_window_limited(
            rows_rule, MCLMC(), full, 2000
        )
        @test_logs KineticSamplers.warn_window_limited(rows_rule, MCLMC(), full, 10_000)
    end
    @testset "MonitoredMoments sums the monitored coordinates about a center" begin
        params = KineticSamplers.IsokineticParams(0.3, 2.0, ones(d))
        chains = KineticSamplers.init_state(rngs(), ℓ, MCLMC(), Θ)
        center = collect(1.0:d)
        _, plain = run_chains(rngs(), ℓ, MCLMC(), params, chains, 20)
        recorder = KineticSamplers.MonitoredMoments(center, params.inverse_mass, KineticSamplers.Device())
        _, moments = run_chains(rngs(), ℓ, MCLMC(), params, chains, 20; record = (; recorder))
        Y = plain.positions .- center
        @test moments.sums ≈ dropdims(sum(Y; dims = 2); dims = 2)
        @test moments.square_sums ≈ dropdims(sum(abs2, Y; dims = 2); dims = 2)
    end
    @testset "WindowCoordinates records rows and projections of the positions" begin
        params = KineticSamplers.IsokineticParams(
            0.3, 2.0, LowRankInverseMass(sqrt.(diag(Σ)), Matrix(qr(randn(Xoshiro(9), d, 2)).Q), [4.0, 0.5])
        )
        # A window run records the rows and projections of the positions of a plain run.
        rows, n = [2, 5, 7], 5
        start = KineticSamplers.init_state(rngs(), ℓ, MCLMC(), Θ)
        plain_chains, plain = run_chains(rngs(), ℓ, MCLMC(), params, start, n)
        recorder = KineticSamplers.WindowCoordinates(rows, params.inverse_mass, KineticSamplers.Device())
        window_chains, window = run_chains(rngs(), ℓ, MCLMC(), params, start, n; record = (; recorder))
        @test window_chains.θ == plain_chains.θ
        @test window.coordinates == plain.positions[rows, :, :]
        (; stds, vecs) = params.inverse_mass
        @test window.projections ≈
            reshape(vecs' * (reshape(plain.positions, d, :) ./ stds), :, n, K)
    end
    @testset "largest curvatures by Lanczos and Hessian-vector products" begin
        M = LowRankInverseMass(
            exp.(0.3 .* randn(Xoshiro(11), d)), Matrix(qr(randn(Xoshiro(12), d, 3)).Q),
            [6.0, 0.3, 1.0]
        )
        L = reduce(hcat, (KineticSamplers.unwhitened(M, Float64.(1:d .== i)) for i in 1:d))
        X = randn(Xoshiro(13), d, 5)
        λ, products = KineticSamplers.largest_curvatures(ℓ, M, X)
        @test λ ≈ fill(eigmax(Symmetric(L' * ℓ.precision * L)), 5) rtol = 1.0e-6
        @test products == min(12, d) * 5
        A = Matrix(Symmetric(ℓ.precision))
        V = randn(Xoshiro(14), d, 5)
        whitened_hessian(x) = Symmetric(L' * quartic_hessian(Quartic(A), x) * L)
        exact = stack(p -> whitened_hessian(X[:, p]) * V[:, p], 1:5)
        dense_λ = [eigmax(whitened_hessian(x)) for x in eachcol(X)]
        # Central differences of the gradient.
        @test KineticSamplers.whitened_hessian_products(Quartic(A), M, X)(V) ≈ exact rtol = 1.0e-7
        λ, _ = KineticSamplers.largest_curvatures(Quartic(A), M, X; iterations = d)
        @test λ ≈ dense_λ rtol = 1.0e-7
        # The fallback through the dense Hessian of a log density of order 2.
        dense = Quartic(A; order = 2)
        @test KineticSamplers.whitened_hessian_products(dense, M, X)(V) ≈ exact rtol = 1.0e-12
        λ, _ =
            KineticSamplers.largest_curvatures(
            KineticSamplers.Target(dense), M, X; iterations = d
        )
        @test λ ≈ dense_λ rtol = 1.0e-10
        # A log density's own product.
        own = QuarticProducts(Quartic(A))
        calls = QUARTIC_PRODUCTS[]
        @test KineticSamplers.whitened_hessian_products(own, M, X)(V) ≈ exact rtol = 1.0e-12
        @test QUARTIC_PRODUCTS[] == calls + 5
        # Five positions of one chain, or two slots of two chains.
        λ_chains, products = KineticSamplers.largest_curvatures(own, M, reshape(X[:, 1:4], d, 2, 2); iterations = d)
        @test λ_chains ≈ dense_λ[[1, 3, 2, 4]] rtol = 1.0e-10
        @test QUARTIC_PRODUCTS[] == calls + 5 + products
        calls += products
        λ, products = KineticSamplers.largest_curvatures(own, M, X)
        @test products == min(12, d) * 5
        @test QUARTIC_PRODUCTS[] == calls + 5 + products
        @test λ ≈ dense_λ rtol = 1.0e-6
        @test KineticSamplers.largest_eigenvalues(V -> 2 .* V, ones(d, 2), 12) ≈ [2.0, 2.0]

        values = randn(Xoshiro(15), 37)
        @test all(
            p -> KineticSamplers.quantile_of(values, p) ≈ quantile(values, p),
            (0, 0.3, 0.99, 1)
        )
        @test KineticSamplers.mode_step_size(400.0, 50, 1.2) ≈ 1.2 * sqrt(50) / 20
        @test KineticSamplers.mode_step_size(-1.0, 50, 1.2) == Inf
        @test KineticSamplers.default_mode_phase(MCLMC()) == 1.2
        @test KineticSamplers.default_mode_phase(MCLMC(; integrator = KineticSamplers.Leapfrog())) == 0.2
    end
    @testset "the trajectory length from the projections alone" begin
        times = (; coordinates = [10.0, 20.0, NaN], projections = [100.0, 300.0], logp = 1.0)
        # With the mean, which every row moves.
        all_rows = KineticSamplers.AutocorrelationTrajectory(; quantile = :mean)
        projections = KineticSamplers.AutocorrelationTrajectory(; rows = :projections, quantile = :mean)
        h = 0.5
        @test KineticSamplers.window_trajectory_length(all_rows, MCLMC(), times, h, 1.0) ≈
            0.4 * h * (10 + 20 + 100 + 300) / 4
        @test KineticSamplers.window_trajectory_length(projections, MCLMC(), times, h, 1.0) ≈
            0.4 * h * 200
        @test (
            @test_logs (:warn, r"no projection varies over the window") KineticSamplers.window_trajectory_length(
                projections, MCLMC(), (; times..., projections = [NaN]), h, 1.0
            )
        ) ≈ 0.4 * h * (10 + 20) / 2
        @test_throws "no recorded coordinate varies over the window" KineticSamplers.window_trajectory_length(
            projections, MCLMC(), (; coordinates = [NaN], projections = [NaN], logp = 1.0), h, 1.0
        )
        @test_throws "rows must be :all or :projections" KineticSamplers.AutocorrelationTrajectory(; rows = :slowest)
    end

    @testset "the trajectory length from a quantile" begin
        times = (; coordinates = [10.0, 20.0, 30.0, NaN], projections = [400.0], logp = 1.0)
        q = KineticSamplers.AutocorrelationTrajectory(; quantile = 0.9)
        @test KineticSamplers.window_trajectory_length(q, MCLMC(), times, 0.5, 1.0) ≈
            0.5 * quantile([10.0, 20.0, 30.0, 400.0], 0.9)
        @test_throws "quantile must be in [0, 1], :mean or nothing" KineticSamplers.AutocorrelationTrajectory(; quantile = 1.5)
        @test_throws "quantile must be in [0, 1], :mean or nothing" KineticSamplers.AutocorrelationTrajectory(; quantile = :median)
    end

    @testset "targets" begin
        target = KineticSamplers.Target(ℓ)
        @test target.ℓ === ℓ && isnothing(target.backend)
        @test KineticSamplers.as_target(target) === target
        @test_throws "the backend must be nothing or ADTypes.AutoReactant()" KineticSamplers.Target(
            ℓ; backend = AutoForwardDiff()
        )
        if isnothing(Base.get_extension(KineticSamplers, :KineticSamplersReactantExt))
            @test_throws "needs Reactant: load it with `using Reactant`" KineticSamplers.Target(
                ℓ; backend = AutoReactant()
            )
        end
        @test_throws "pass the log density `target.ℓ` here" KineticSamplers.init(
            Xoshiro(0), target, MCLMC(),
            Θ[:, 1]
        )
        r, r_expected = rngs(), rngs()
        chains = KineticSamplers.init_state(r, target, MCLMC(), Θ)
        expected = KineticSamplers.init_state(r_expected, ℓ, MCLMC(), Θ)
        @test chains.u == expected.u
        params = KineticSamplers.IsokineticParams(0.3, 2.0, ones(d))
        trace = KineticSamplers.run!(r, target, KineticSamplers.KineticKernel(MCLMC(), params), chains, 5)
        _, expected_trace = run_chains(r_expected, ℓ, MCLMC(), params, expected, 5)
        @test trace.positions == expected_trace.positions
    end

    @testset "a failed WALNUTS draw counts as zero acceptance" begin
        trace = (; accept_stat = [0.9 0.7; 0.9 0.7], leaf_failed = [false true; false true])
        @test KineticSamplers.step_size_statistic(KineticSamplers.WALNUTS(), trace, d) ≈ 0.45
        @test KineticSamplers.step_size_error(KineticSamplers.WALNUTS(), trace, d, 0.8) ≈ 0.8 - 0.45
    end
    @testset "the adaptation follows metropolis_adjusted" begin
        adjusted, unadjusted = AdjustedTestSampler(), UnadjustedTestSampler()
        @test KineticSamplers.default_rule(adjusted) isa KineticSamplers.DualAveraging
        @test KineticSamplers.default_rule(unadjusted) isa KineticSamplers.EnergyNewton

        accepts = (; accept_prob = [0.4, 0.6])
        @test KineticSamplers.step_size_error(
            adjusted, accepts, 4, KineticSamplers.step_size_target(adjusted)
        ) ≈ 0.2
        dim = 100
        energies = (; energy_error = fill(sqrt(1.0e-3 * dim), 10, 2), diverged = falses(10, 2))
        @test KineticSamplers.step_size_error(
            unadjusted, energies, dim, KineticSamplers.step_size_target(unadjusted)
        ) ≈
            KineticSamplers.step_size_error(MCLMC(), energies, dim, 1.0e-3)
        # No halved steps, so the sampler needs no `max_energy_error`.
        start = KineticSamplers.EnergyNewtonAdapter(KineticSamplers.EnergyNewton(), [0.0])
        next, statistic = KineticSamplers.update_block(start, unadjusted, energies, dim, 1.0e-3)
        @test next.log_step_sizes ≈ [0.0, 0.0] && abs(statistic) < 1.0e-12
    end
    @testset "the phase of the curvature cap" begin
        # The phase of a variance bias, from the harmonic step map of the integrator.
        @test KineticSamplers.mode_variance_factor(KineticSamplers.Leapfrog(), 1.0) ≈ 4 / 3
        @test KineticSamplers.mode_variance_factor(KineticSamplers.McLachlan(), 1.2) ≈ 0.989 atol = 1.0e-3
        @test KineticSamplers.mode_variance_factor(KineticSamplers.Leapfrog(), 2.0) == Inf
        @test KineticSamplers.mode_phase_for_bias(KineticSamplers.Leapfrog(), 0.01) ≈ 0.199 atol = 1.0e-3
        @test KineticSamplers.mode_phase_for_bias(KineticSamplers.McLachlan(), 0.01) ≈ 1.187 atol = 1.0e-3
        @test KineticSamplers.mode_phase_for_bias(KineticSamplers.McLachlan(), 0.05) ≈ 1.606 atol = 1.0e-3
        biased = CurvatureCap(; max_mode_bias = 0.05)
        @test KineticSamplers.mode_phase(biased, MCLMC()) ≈ 1.606 atol = 1.0e-3
        @test KineticSamplers.mode_phase(biased, MCLMC(; integrator = KineticSamplers.Leapfrog())) ≈ 0.436 atol = 1.0e-3
        @test_throws "max_mode_bias needs a linear step map" KineticSamplers.mode_phase(
            biased, MCLMC(; integrator = KineticSamplers.BAOAB())
        )
        # A given max_mode_phase is used without asking the sampler for its default.
        @test KineticSamplers.mode_phase(CurvatureCap(; max_mode_phase = 0.5), MAMS()) == 0.5
        @test KineticSamplers.mode_phase(CurvatureCap(), MCLMC()) == 1.2
    end
end
