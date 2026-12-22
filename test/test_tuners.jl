using KineticSamplers: KineticKernel, MAMS, MCLMC, IsokineticParams, MicroSteps, StepSize, StepSizeTuner,
    adapted, adapted_step_size, online, recording, restart!!, restarts, tune!!, tuner

# A random-walk Metropolis algorithm whose params are its proposal scale.
struct ScaledWalk <: KineticSamplers.AbstractKineticAlgorithm end

struct ScaledWalkState{V, T}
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

KineticSamplers.info_vectors(::ScaledWalk, θ, indices) =
    (; accept_prob = similar(θ, indices), accepted = similar(θ, Bool, indices))

@testset "tuners" begin
    d, K, block = 5, 3, 10
    ℓ = DiagonalGaussian(collect(range(0.5, 2.0; length = d)))
    Θ = randn(Xoshiro(0), d, K)
    record = (; stats = KineticSamplers.RecordStats())

    @testset "a StepSize tuner runs as a StepSizeTuner: $(nameof(typeof(alg)))" for alg in (WALNUTS(), MCLMC())
        start = KineticKernel(alg, start_params(alg, d))
        runs = map((:old, :new)) do style
            rngs = Xoshiro.(1:K)
            state = KineticSamplers.init(rngs, ℓ, start, Θ)
            kernel, steps = style === :old ? (start, StepSizeTuner(alg, start.params.step_size)) :
                tuner(StepSize(), :step_size, start, state, ℓ)
            for _ in 1:20
                (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
                kernel = tune!!(kernel, steps, stats)
            end
            kernel = style === :old ? adapted_step_size(kernel, steps) : adapted(kernel, steps)
            (kernel.params.step_size, Array(state.θ))
        end
        @test runs[1] == runs[2]
        @test runs[1][1] != start.params.step_size
    end

    @testset "StepSize tunes any params field" begin
        start = KineticKernel(ScaledWalk(), (; scale = 1))
        rngs = Xoshiro.(1:4)
        state = KineticSamplers.init(rngs, ℓ, start, randn(Xoshiro(0), d, 4))
        kernel, scales = tuner(StepSize(KineticSamplers.DualAveraging(); target = 0.3), :scale, start, state, ℓ)
        @test kernel.params.scale === 1.0
        for _ in 1:200
            (; stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, block; record)
            kernel = tune!!(kernel, scales, stats)
        end
        kernel = adapted(kernel, scales)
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
        kernel = adapted(kernel, steps)
        @test kernel.params.trajectory_length == 10 * kernel.params.step_size
        free, _ = tuner(StepSize(), :step_size, start, state, ℓ)
        @test free.params.trajectory_length == 1.0
        walnuts = KineticKernel(WALNUTS(), start_params(WALNUTS(), d))
        @test_throws "trajectory_steps needs a trajectory_length in the params of WALNUTS" tuner(
            StepSize(; trajectory_steps = 10), :step_size, walnuts, state, ℓ
        )
        @test_throws "the limit of a StepSize must be nothing or false, got 1.0" tuner(
            StepSize(; limit = 1.0), :step_size, start, state, ℓ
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
        h = adapted_step_size(steps)
        kernel = adapted(kernel, steps)
        @test kernel.params.step_size == h && adapted(kernel, steps).params.step_size ≈ h
        @test steps.adapter.state.t == 0
        restarted = restart!!(KineticSamplers.with_params(kernel, (; step_size = 0.2)), steps, state, ℓ, (:inverse_mass,))
        @test restarted.params.step_size == 0.2 && KineticSamplers.step_size(steps.adapter) ≈ 0.2
        @test online(steps) && isnothing(recording(steps))
        @test restarts(steps, (:inverse_mass,)) && restarts(steps, (:trajectory_length,)) && !restarts(steps, ())
        _, unadjusted = tuner(StepSize(), :step_size, KineticKernel(MCLMC(), start.params), state, ℓ)
        @test restarts(unadjusted, (:inverse_mass,)) && !restarts(unadjusted, (:trajectory_length,))
    end

    @testset "the protocol's defaults do nothing" begin
        kernel = KineticKernel(MCLMC(), IsokineticParams(0.3, 1.0, ones(d)))
        part = (; rule = :none)
        @test KineticSamplers.tune!!(kernel, part, (;)) === kernel
        @test KineticSamplers.fit!!(kernel, part, ℓ) === kernel
        @test restart!!(kernel, part, nothing, ℓ, (:inverse_mass,)) === kernel
        @test adapted(kernel, part) === kernel
        @test !online(part) && !restarts(part, (:inverse_mass,)) && isnothing(recording(part))
    end

    @testset "MicroSteps keeps a running mean of the trajectory sizes" begin
        start = KineticKernel(WALNUTS(), WalnutsParams(0.3, ones(d); min_micro_steps = Int32(1)))
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, start, Θ)
        kernel, micro = tuner(MicroSteps(; macro_steps_target = 4), :min_micro_steps, start, state, ℓ)
        @test kernel.params.min_micro_steps === 1
        @test online(micro) && !restarts(micro, (:inverse_mass,))
        kernel = tune!!(kernel, micro, (; trajectory_size = [8 16; 32 8]))
        @test kernel.params.min_micro_steps == 4
        kernel = tune!!(kernel, micro, (; trajectory_size = fill(64, 2, 2)))
        @test kernel.params.min_micro_steps == 10
        @test restart!!(kernel, micro, state, ℓ, (:inverse_mass,)) === kernel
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
