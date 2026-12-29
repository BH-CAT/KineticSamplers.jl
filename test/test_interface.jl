using KineticSamplers: KineticKernel, MAMS, MCLMC, IsokineticParams, draw_momentum, draw_uniform

struct MALA <: KineticSamplers.AbstractKineticAlgorithm end

struct MALAState{V, T} <: KineticSamplers.AbstractKineticState
    θ::V
    logp::T
    grad::V
end

Base.copy(s::MALAState) = MALAState(copy(s.θ), copy(s.logp), copy(s.grad))

KineticSamplers.init(rng, ℓ, ::MALA, θ) =
    MALAState(θ, KineticSamplers.logdensity_and_gradient(ℓ, θ)...)

mala_log_proposal(to, from, grad, ε) = -sum(abs2, to .- from .- (ε^2 / 2) .* grad) / (2ε^2)

function KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel{<:MALA})
    ε = kernel.params.step_size
    θ, grad = state.θ, state.grad
    proposal = θ .+ (ε^2 / 2) .* grad .+ ε .* draw_momentum(rng, θ)
    logp′, grad′ = KineticSamplers.logdensity_and_gradient(ℓ, proposal)
    log_ratio = logp′ - state.logp[] + mala_log_proposal(θ, proposal, grad′, ε) -
        mala_log_proposal(proposal, θ, grad, ε)
    accept_prob = min(one(log_ratio), exp(log_ratio))
    accepted = draw_uniform(rng, typeof(accept_prob)) < accept_prob
    state.θ .= ifelse.(accepted, proposal, θ)
    state.grad .= ifelse.(accepted, grad′, grad)
    state.logp .= ifelse(accepted, logp′, state.logp[])
    return (; num_grads = 1, accept_prob, accepted)
end

KineticSamplers.draws_per_step(::MALA) = (1, 0, 1)
KineticSamplers.info_prototype(::MALA, θ) =
    (; num_grads = 0, accept_prob = zero(eltype(θ)), accepted = false)
# MALA's steps, with their info declared as `info`.
struct DeclaredMALA{I} <: KineticSamplers.AbstractKineticAlgorithm
    info::I
end

KineticSamplers.init(rng, ℓ, ::DeclaredMALA, θ) = KineticSamplers.init(rng, ℓ, MALA(), θ)
KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel{<:DeclaredMALA}) =
    KineticSamplers.step_single!(rng, state, ℓ, KineticKernel(MALA(), kernel.params))
KineticSamplers.info_prototype(alg::DeclaredMALA, θ) = alg.info

const MALA_CHECK_THROWS = Ref(false)
KineticSamplers.warmup_check(::MALA, stats, adapter) =
    MALA_CHECK_THROWS[] ? error("the MALA warmup check failed") : nothing

# A mass rule fitting the diagonal of the inverse mass from a Device() moments recorder,
# checked against a Host() positions recorder; it keeps the steps per chain each fit saw.
struct DiagonalFromMoments
    steps::Vector{Int}
    agree::Vector{Bool}
end

DiagonalFromMoments() = DiagonalFromMoments(Int[], Bool[])

KineticSamplers.recorders(::DiagonalFromMoments, alg) = (;
    moments = KineticSamplers.RecordMoments(),
    positions = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()),
)

function KineticSamplers.fit_inverse_mass!!(rule::DiagonalFromMoments, target, recorded, previous)
    (; moments, positions) = recorded
    sums, square_sums = Array(moments.sums), Array(moments.square_sums)
    push!(rule.steps, size(positions, 2))
    push!(rule.agree, sums ≈ dropdims(sum(positions; dims = 2); dims = 2))
    n = length(positions) ÷ size(positions, 1)
    n < 2 && return previous
    mean = vec(sum(sums; dims = 2)) ./ n
    return vec(sum(square_sums; dims = 2)) ./ n .- mean .^ 2
end

# A mass rule that keeps the names of what each fit gets, and the inverse mass as it is.
struct KeepNames
    names::Vector{Any}
end

KineticSamplers.recorders(::KeepNames, alg) = (; moments = KineticSamplers.RecordMoments())

function KineticSamplers.fit_inverse_mass!!(rule::KeepNames, target, recorded, previous)
    push!(rule.names, keys(recorded))
    return previous
end

# A mass rule whose fits write over the one before.
struct OverwrittenVariance end

KineticSamplers.recorders(::OverwrittenVariance, alg) = (; moments = KineticSamplers.RecordMoments())

function KineticSamplers.fit_inverse_mass!!(::OverwrittenVariance, target, recorded, previous)
    (; sums, square_sums, steps) = recorded.moments
    n = sum(steps)
    previous .= vec(sum(square_sums; dims = 2)) ./ n .- (vec(sum(sums; dims = 2)) ./ n) .^ 2
    return previous
end

# A trajectory rule setting the trajectory length to the square root of the summed variances of
# the coordinates, from a Device() moments recorder, checked against a Host() positions
# recorder; it keeps what each fit saw.
struct SpreadTrajectory
    fits::Vector{Any}
end

SpreadTrajectory() = SpreadTrajectory([])

KineticSamplers.recorders(::SpreadTrajectory, alg, params, Θ) = (;
    moments = KineticSamplers.RecordMoments(; center = vec(sum(Θ; dims = 2)) ./ size(Θ, 2)),
    positions = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()),
)

function KineticSamplers.fit_trajectory_length(rule::SpreadTrajectory, alg, recorded, params)
    (; moments, positions) = recorded
    sums, squares = Array(moments.sums), Array(moments.square_sums)
    N = sum(moments.steps)
    means = vec(sum(sums; dims = 2)) ./ N
    variances = vec(sum(squares; dims = 2)) ./ N .- means .^ 2
    X = reshape(positions, size(positions, 1), :)
    push!(
        rule.fits, (;
            steps = Array(moments.steps), counted = size(positions, 2), params.step_size,
            params.trajectory_length, agree = variances ≈ vec(var(X; dims = 2, corrected = false)),
        )
    )
    return (; trajectory_length = sqrt(sum(variances)), variances)
end

# A trajectory rule whose fit is `fit`.
struct ScriptedFit{F}
    fit::F
end

KineticSamplers.fit_trajectory_length(rule::ScriptedFit, alg, recorded, params) = rule.fit

@testset "warmup interface" begin
    d, K = 4, 3
    A = randn(Xoshiro(2), d, d)
    ℓ = CorrelatedGaussian(zeros(d), A * A' / d + 0.1I)
    Θ = randn(Xoshiro(1), d, K)
    Adaptation, Segment, StepSize = KineticSamplers.Adaptation, KineticSamplers.Segment, KineticSamplers.StepSize
    diagonal_warmup(n; kwargs...) = Adaptation(n; block = 10, inverse_mass = KineticSamplers.VarianceMass(), kwargs...)
    samplers = [
        ("WALNUTS", WALNUTS(), :acceptance),
        ("MAMS", MAMS(; thin = 2, shared_steps = false), :acceptance),
        ("MCLMC", MCLMC(), :energy_variance),
    ]
    total_steps(adapter) = sum(run -> run.segment.steps, adapter.segments)

    function start(alg, adapt; rngs = Xoshiro.(1:K), kwargs...)
        kernel = KineticKernel(alg, start_params(alg, d))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        return kernel, state, KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; kwargs...)
    end

    @testset "a block per step_warmup!: $name" for (name, alg, statistic) in samplers
        adapt = diagonal_warmup(3000)
        rngs = Xoshiro.(1:K)
        kernel, state, adapter = start(alg, adapt; rngs)
        @test !KineticSamplers.warmup_done(adapter)
        stats = KineticSamplers.getstats(adapter)
        @test keys(stats) == (:segment, :block, :steps, :tuned)
        @test (stats.segment, stats.block, stats.steps) == (1, 0, 0)
        @test isnan(getfield(stats.tuned.step_size, statistic))
        θ = KineticSamplers.getparams(state)
        blocks = 0
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
            blocks += 1
            @test kernel.alg === alg
        end
        @test blocks == total_steps(adapter) ÷ 10
        @test KineticSamplers.getparams(state) === θ
        stats = KineticSamplers.getstats(adapter)
        @test (stats.segment, stats.block, stats.steps) == (length(adapter.segments), blocks, total_steps(adapter))
        @test stats.tuned.step_size.value == kernel.params.step_size
        @test !isnan(getfield(stats.tuned.step_size, statistic))
        @test kernel.params.inverse_mass != ones(d)

        rngs = Xoshiro.(1:K)
        kernel, other_state, other = start(alg, adapt; rngs)
        @test KineticSamplers.warmup!(rngs, other, other_state, ℓ).params.step_size ==
            stats.tuned.step_size.value
        @test same_state(other_state, state)
        @test same_adapter(other, adapter)
    end

    windowed = [
        ("MAMS", MAMS(; thin = 2, shared_steps = false), diagonal_warmup(3000)),
        ("MCLMC", MCLMC(), diagonal_warmup(3000)),
        (
            "MCLMC, all coordinates", MCLMC(),
            diagonal_warmup(3000; trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all)),
        ),
    ]
    @testset "recorders in the warmup: $name" for (name, alg, adapt) in windowed
        Host = KineticSamplers.Host()
        record = (;
            positions = KineticSamplers.RecordPositions(; storage = Host),
            stats = KineticSamplers.RecordStats(; thin = 2, storage = Host),
            moments = KineticSamplers.RecordMoments(),
        )
        state, params, history = pooled_warmup(Xoshiro.(1:K), ℓ, adapt, alg, Θ)
        rngs = Xoshiro.(1:K)
        kernel, recorded_state, adapter = start(alg, adapt; rngs, record)
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, recorded_state, ℓ)
            stats = KineticSamplers.getstats(adapter)
            last_segment = KineticSamplers.recorded(adapter)[stats.segment]
            @test last_segment.positions[:, end, :] == recorded_state.θ
            @test last_segment.stats.logp[end, :] == recorded_state.logp
            stats.block == 150 && (saved = (copy.(rngs), deepcopy(recorded_state), KineticSamplers.to_host(adapter)))
        end
        @test KineticSamplers.leaves(kernel.params) == KineticSamplers.leaves(params)
        @test same_state(recorded_state, state)
        @test isequal(KineticSamplers.warmup_history(adapter), history)
        recorded = KineticSamplers.recorded(adapter)
        @test length(recorded) == length(adapter.segments)
        for (r, run) in zip(recorded, adapter.segments)
            n = run.segment.steps
            @test size(r.positions) == (d, n, K)
            @test size(r.stats.logp) == (n ÷ 2, K)
            @test dropdims(sum(r.positions; dims = 2); dims = 2) ≈ r.moments.sums
            @test dropdims(sum(abs2, r.positions; dims = 2); dims = 2) ≈ r.moments.square_sums
        end
        @test recorded[1].positions !== KineticSamplers.recorded(adapter)[1].positions

        saved_rngs, saved_state, saved_adapter = saved
        at_save = KineticSamplers.recorded(saved_adapter)
        for _ in 1:2
            target = KineticSamplers.Target(ℓ)
            resumed_state = KineticSamplers.to_backend(target, saved_state, saved_state.θ)
            resumed = KineticSamplers.to_backend(target, saved_adapter, resumed_state)
            KineticSamplers.warmup!(copy.(saved_rngs), resumed, resumed_state, ℓ)
            @test KineticSamplers.recorded(resumed) == recorded
            @test same_state(resumed_state, state)
            @test same_adapter(resumed, adapter)
        end
        @test KineticSamplers.recorded(saved_adapter) == at_save
        @test isempty(KineticSamplers.recorded(start(alg, adapt)[3]))
    end

    @testset "a mass rule of the user's" begin
        variances = [0.01, 1.0, 4.0, 100.0]
        diagonal = CorrelatedGaussian(zeros(d), Diagonal(variances))
        rule = DiagonalFromMoments()
        adapt = Adaptation(3000; block = 10, inverse_mass = rule)
        kernel = KineticKernel(MCLMC(), start_params(MCLMC(), d))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, diagonal, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, diagonal, kernel, adapt, state)
        kernel = KineticSamplers.warmup!(rngs, adapter, state, diagonal)
        fitting = [run.segment for run in adapter.segments if :inverse_mass in run.segment.fields]
        @test !isempty(fitting)
        @test all(rule.agree)
        @test rule.steps == reduce(vcat, [collect(every:every:s.steps) for s in fitting for every in (something(s.every, s.steps),)])
        @test kernel.params.inverse_mass isa Vector{Float64}
        @test all(0.5 .< kernel.params.inverse_mass ./ variances .< 2)
    end

    @testset "a mass rule's fits get only its own records: curvature cap = $capped" for capped in (true, false)
        rule = KeepNames([])
        limit = capped ? KineticSamplers.CurvatureCap() : nothing
        adapt = Adaptation(3000; block = 10, inverse_mass = rule, step_size = StepSize(; limit))
        kernel = KineticKernel(MCLMC(), start_params(MCLMC(), d))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; check = false)
        while adapter.total_steps < 1500
            KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
        end
        @test !isempty(rule.names)
        @test all(==((:moments,)), rule.names)
        @test haskey(adapter.held, :step_size) == capped
    end

    @testset "fits that overwrite the one before leave the caller's inverse mass" begin
        rule = OverwrittenVariance()
        inverse_mass = ones(d)
        kernel = KineticKernel(
            MCLMC(), KineticSamplers.IsokineticParams(start_params(MCLMC(), d); inverse_mass)
        )
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapt = Adaptation(3000; block = 10, inverse_mass = rule)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; check = false)
        warmed = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
        @test warmed.params.inverse_mass != ones(d)
        @test inverse_mass == ones(d)

        _, tuner = KineticSamplers.tuner(rule, :inverse_mass, kernel, state, ℓ)
        held = KineticSamplers.recording(tuner, kernel, state)
        fits = map(1:2) do _
            KineticSamplers.run!(rngs, ℓ, warmed, state, 100; record = (;), recording = held)
            KineticSamplers.fit!!(kernel, tuner, held, ℓ).params.inverse_mass
        end
        @test fits[1] === fits[2] != ones(d)
        @test inverse_mass == kernel.params.inverse_mass == ones(d)
    end

    @testset "a trajectory rule of the user's" begin
        rule = SpreadTrajectory()
        schedule = [Segment(500, :step_size); KineticSamplers.trajectory_windows(200; iterations = 2)]
        adapt = Adaptation(schedule; block = 10, step_size = StepSize(), trajectory_length = rule)
        rngs = Xoshiro.(1:K)
        kernel, state, adapter = start(MCLMC(), adapt; rngs)
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
            # Halfway through the first window.
            adapter.total_steps == 600 && (saved = (copy.(rngs), deepcopy(state), KineticSamplers.to_host(adapter)))
        end
        reported = KineticSamplers.warmup_history(adapter).fits.trajectory_length
        @test length(reported) == length(rule.fits) == 2
        first_fit, second = rule.fits
        @test all(f -> f.agree && all(==(f.counted), f.steps), rule.fits)
        @test [f.counted for f in rule.fits] == [200, 400]
        @test all(r -> keys(r) == (:variances, :estimate) && r.estimate ≈ sqrt(sum(r.variances)), reported)
        @test second.trajectory_length == first(reported).estimate
        @test kernel.params.trajectory_length == last(reported).estimate

        @test !isnothing(saved)
        saved_rngs, saved_state, saved_adapter = saved
        resumed_state = KineticSamplers.to_backend(KineticSamplers.Target(ℓ), saved_state, saved_state.θ)
        resumed = KineticSamplers.to_backend(KineticSamplers.Target(ℓ), saved_adapter, resumed_state)
        KineticSamplers.warmup!(copy.(saved_rngs), resumed, resumed_state, ℓ)
        @test same_state(resumed_state, state)
        @test same_adapter(resumed, adapter)
    end

    @testset "a trajectory rule's fit is checked" begin
        fit(x) = KineticSamplers.window_fit(ScriptedFit(x), MCLMC(), (;), nothing)
        @test fit((; trajectory_length = 2.0, τ = 3)) == (; trajectory_length = 2.0, τ = 3)
        @test_throws "must return a named tuple with a field trajectory_length" fit(2.0)
        @test fit((; trajectory_length = 2.0, steps = 1)) == (; trajectory_length = 2.0, steps = 1)
        @test_throws "returned the trajectory length -1.0" fit((; trajectory_length = -1.0))
        @test_throws "returned the trajectory length NaN" fit((; trajectory_length = NaN))
    end

    @testset "the first MAMS window runs at the trajectory length of the refit stage" begin
        rule = SpreadTrajectory()
        pooled_warmup(Xoshiro.(1:K), ℓ, diagonal_warmup(3000; trajectory_length = rule), MAMS(), Θ)
        window = first(rule.fits)
        @test window.trajectory_length ≈ 10 * window.step_size
    end

    @testset "a Device() recorder of a warmup with a steps dimension throws" begin
        adapt = diagonal_warmup(3000)
        @test_throws "the recorder positions has Device() storage" start(
            MCLMC(), adapt; record = (; positions = KineticSamplers.RecordPositions())
        )
        @test_throws "needs a steps dimension" start(
            MCLMC(), adapt;
            record = (; moments = KineticSamplers.RecordMoments(; storage = KineticSamplers.Host()))
        )
    end

    @testset "moves between blocks" begin
        adapt = diagonal_warmup(3000)
        state, params, history = pooled_warmup(Xoshiro.(1:K), ℓ, adapt, MCLMC(), Θ)
        rngs = Xoshiro.(1:K)
        kernel, moved, adapter = start(MCLMC(), adapt; rngs)
        while !KineticSamplers.warmup_done(adapter)
            KineticSamplers.setparams!!(ℓ, moved, KineticSamplers.getparams(moved))
            KineticSamplers.step_warmup!(rngs, adapter, moved, ℓ)
        end
        @test same_state(moved, state)
        @test isequal(KineticSamplers.warmup_history(adapter), history)

        rngs = Xoshiro.(1:K)
        kernel, swapped, adapter = start(MCLMC(), adapt; rngs)
        while !KineticSamplers.warmup_done(adapter)
            Θ′ = KineticSamplers.getparams(swapped)[:, [2:K; 1]]
            KineticSamplers.setparams!!(ℓ, swapped, Θ′)
            KineticSamplers.step_warmup!(rngs, adapter, swapped, ℓ)
        end
        @test KineticSamplers.warmup_done(adapter)
    end

    @testset "a warmup algorithm of the kernel's type" begin
        state, params, history = pooled_warmup(
            Xoshiro.(1:K), ℓ, diagonal_warmup(3000), MCLMC(; max_step_halvings = 0), Θ; check = false
        )
        rngs = Xoshiro.(1:K)
        adapt = diagonal_warmup(3000; warmup_alg = MCLMC(; max_step_halvings = 0))
        kernel, other_state, adapter = start(MCLMC(), adapt; rngs, check = false)
        kernel = KineticSamplers.warmup!(rngs, adapter, other_state, ℓ)
        @test kernel.alg == MCLMC()
        @test KineticSamplers.leaves(kernel.params) == KineticSamplers.leaves(params)
        @test same_state(other_state, state)
        @test isequal(KineticSamplers.warmup_history(adapter), history)
    end

    mala_schedule(n) = [Segment(n ÷ 2, :step_size), Segment(n ÷ 4, :step_size, :inverse_mass), Segment(n ÷ 4, :step_size)]
    mala_warmup(n) = Adaptation(
        mala_schedule(n); block = 10, step_size = StepSize(; target = 0.57), inverse_mass = KineticSamplers.VarianceMass()
    )

    @testset "an algorithm that defines only step_single!" begin
        rngs = Xoshiro.(1:K)
        kernel = KineticKernel(MALA(), (; step_size = 0.5, inverse_mass = ones(d)))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, mala_warmup(2000), state)
        kernel = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
        @test kernel.alg == MALA()
        stats = KineticSamplers.getstats(adapter)
        @test stats.tuned.step_size.value == kernel.params.step_size
        @test keys(stats.tuned) == (:step_size,)
        @test abs(stats.tuned.step_size.acceptance - 0.57) < 0.2
        @test kernel.params.inverse_mass != ones(d)
        @test_throws "there is no default step-size target for MALA: give StepSize a target" KineticSamplers.init_adaptation(
            rngs, ℓ, kernel, Adaptation(mala_schedule(2000); block = 10, step_size = StepSize(), inverse_mass = KineticSamplers.VarianceMass()), state
        )
    end

    @testset "a warmup check that throws leaves the warmup not done" begin
        rngs = Xoshiro.(1:K)
        kernel = KineticKernel(MALA(), (; step_size = 0.5, inverse_mass = ones(d)))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, mala_warmup(200), state)
        MALA_CHECK_THROWS[] = true
        try
            @test_throws "the MALA warmup check failed" KineticSamplers.warmup!(rngs, adapter, state, ℓ)
        finally
            MALA_CHECK_THROWS[] = false
        end
        @test !KineticSamplers.warmup_done(adapter)
        @test adapter.total_steps == 200
    end
end

@testset "a step's info is checked against info_prototype" begin
    ℓ = DiagonalGaussian(ones(3))
    params = (; step_size = 0.5, inverse_mass = ones(3))
    function sampled(alg, rng, θ)
        kernel = KineticKernel(alg, params)
        return KineticSamplers.run!(rng, ℓ, kernel, KineticSamplers.init(rng, ℓ, kernel, θ), 4)
    end
    mismatch = "does not match its columns from KineticSamplers.info_prototype"
    for (rng, θ) in ((Xoshiro(1), zeros(3)), (Xoshiro.(1:2), zeros(3, 2)))
        declared = sampled(DeclaredMALA((; num_grads = 0, accept_prob = 0.0, accepted = false)), rng, θ)
        @test declared.stats == sampled(MALA(), rng isa Xoshiro ? Xoshiro(1) : Xoshiro.(1:2), θ).stats
        @test_throws mismatch sampled(DeclaredMALA((; accept_prob = 0.0, num_grads = 0, accepted = false)), rng, θ)
        @test_throws mismatch sampled(DeclaredMALA((; num_grads = 0, accept_prob = 0.0f0, accepted = false)), rng, θ)
        @test_throws mismatch sampled(DeclaredMALA((; num_grads = 0, accept_prob = 0.0)), rng, θ)
    end
end
