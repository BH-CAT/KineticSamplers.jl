using KineticSamplers: KineticKernel, MAMS, MCLMC, IsokineticParams, draw_momentum, draw_uniform

struct MALA <: KineticSamplers.AbstractKineticAlgorithm end

struct MALAState{V, T}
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
KineticSamplers.info_vectors(::MALA, θ, indices) = (;
    num_grads = similar(θ, Int, indices), accept_prob = similar(θ, indices),
    accepted = similar(θ, Bool, indices),
)
KineticSamplers.kernel_params(::MALA, step_size, inverse_mass) = (; step_size, inverse_mass)
const MALA_CHECK_THROWS = Ref(false)
KineticSamplers.warmup_check(::MALA, adapter) =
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

struct NoMassFit end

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
    samplers = [
        ("WALNUTS", WALNUTS(), :acceptance),
        ("MAMS", MAMS(; thin = 2, shared_steps = false), :acceptance),
        ("MCLMC", MCLMC(), :energy_variance),
    ]
    stat_names(statistic) = (:phase, :block, :steps, :step_size, :trajectory_length, statistic)

    function start(alg, adapt; rngs = Xoshiro.(1:K), kwargs...)
        kernel = KineticKernel(alg, start_params(alg, d))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        return kernel, state, KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; kwargs...)
    end

    @testset "a block per step_warmup!: $name" for (name, alg, statistic) in samplers
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        rngs = Xoshiro.(1:K)
        kernel, state, adapter = start(alg, adapt; rngs)
        @test !KineticSamplers.warmup_done(adapter)
        stats = KineticSamplers.getstats(adapter)
        @test keys(stats) == stat_names(statistic)
        @test (stats.phase, stats.block, stats.steps) == (:adaptation, 0, 0)
        @test isnan(getfield(stats, statistic))
        θ = KineticSamplers.getparams(state)
        blocks = 0
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
            blocks += 1
            @test kernel.alg === alg
        end
        @test blocks == 300
        @test KineticSamplers.getparams(state) === θ
        @test count(KineticSamplers.warmup_history(adapter).refit) > 0
        @test KineticSamplers.warmup_history(adapter).windows == ()
        stats = KineticSamplers.getstats(adapter)
        @test (stats.phase, stats.block, stats.steps) == (:adaptation, 300, 3000)
        @test stats.step_size == kernel.params.step_size
        @test !isnan(getfield(stats, statistic))
        @test_throws "the warmup is done" KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)

        rngs = Xoshiro.(1:K)
        kernel, other_state, other = start(alg, adapt; rngs)
        @test KineticSamplers.warmup!(rngs, other, other_state, ℓ).params.step_size ==
            stats.step_size
        @test same_state(other_state, state)
        @test same_adapter(other, adapter)
    end

    windowed = [
        ("MAMS", MAMS(; thin = 2, shared_steps = false), KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, window_iterations = 2)),
        ("MCLMC, refit windows", MCLMC(), KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, window_iterations = 2, refit_window = 100)),
        ("MCLMC, all coordinates", MCLMC(), KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, trajectory = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all))),
    ]
    @testset "the windows of a PooledAdaptation: $name" for (name, alg, adapt) in windowed
        phases = Symbol[]
        state, params, history = pooled_warmup(
            Xoshiro.(1:K), ℓ, adapt, alg, Θ; each_block = stats -> begin
                @test !isnan(alg isa MAMS ? stats.acceptance : stats.energy_variance)
                push!(phases, stats.phase)
            end
        )
        @test :window in phases && last(phases) === (alg isa MAMS ? :final : :window)
        @test length(history.windows) == adapt.window_iterations
        rngs = Xoshiro.(1:K)
        kernel, other_state, adapter = start(alg, adapt; rngs)
        kernel = KineticSamplers.warmup!(rngs, adapter, other_state, ℓ)
        @test KineticSamplers.leaves(kernel.params) == KineticSamplers.leaves(params)
        @test same_state(other_state, state)
        @test isequal(KineticSamplers.warmup_history(adapter), history)
        @test KineticSamplers.getstats(adapter).block == length(phases)
    end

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
        steps = Dict{Symbol, Int}()
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, recorded_state, ℓ)
            stats = KineticSamplers.getstats(adapter)
            steps[stats.phase] = get(steps, stats.phase, 0) + adapt.block
            last_phase = KineticSamplers.recorded(adapter)[stats.phase]
            @test last_phase.positions[:, end, :] == recorded_state.θ
            @test last_phase.stats.logp[end, :] == recorded_state.logp
            stats.block == 150 && (saved = (copy.(rngs), deepcopy(recorded_state), KineticSamplers.to_host(adapter)))
        end
        @test KineticSamplers.leaves(kernel.params) == KineticSamplers.leaves(params)
        @test same_state(recorded_state, state)
        @test isequal(KineticSamplers.warmup_history(adapter), history)
        recorded = KineticSamplers.recorded(adapter)
        @test Set(keys(recorded)) == Set(keys(steps))
        for (phase, n) in steps
            r = recorded[phase]
            @test size(r.positions) == (d, n, K)
            @test size(r.stats.logp) == (n ÷ 2, K)
            @test dropdims(sum(r.positions; dims = 2); dims = 2) ≈ r.moments.sums
            @test dropdims(sum(abs2, r.positions; dims = 2); dims = 2) ≈ r.moments.square_sums
        end
        @test recorded.adaptation.positions !== KineticSamplers.recorded(adapter).adaptation.positions

        saved_rngs, saved_state, saved_adapter = saved
        at_save = KineticSamplers.recorded(saved_adapter)
        for _ in 1:2
            target = KineticSamplers.Target(ℓ)
            resumed = KineticSamplers.to_backend(target, saved_adapter)
            resumed_state = KineticSamplers.to_backend(target, saved_state)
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
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, mass = rule)
        kernel = KineticKernel(MCLMC(), start_params(MCLMC(), d))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, diagonal, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, diagonal, kernel, adapt, state)
        kernel = KineticSamplers.warmup!(rngs, adapter, state, diagonal)
        history = KineticSamplers.warmup_history(adapter)
        refits = findall(history.refit)
        @test !isempty(refits)
        @test all(rule.agree)
        @test length(rule.steps) == length(refits)
        since = [findfirst(!, history.burn_in) - 1; refits[begin:(end - 1)]]
        @test rule.steps == (refits .- since) .* adapt.block
        @test kernel.params.inverse_mass isa Vector{Float64}
        @test all(0.5 .< kernel.params.inverse_mass ./ variances .< 2)
        @test_throws "mass must be a rule with a method of KineticSamplers.fit_inverse_mass!!" KineticSamplers.PooledAdaptation(
            100; mass = NoMassFit()
        )
    end

    @testset "the warmup stores only the records it reads: curvature_cap = $curvature_cap" for
        curvature_cap in (true, false)

        rule = KeepNames([])
        adapt = KineticSamplers.PooledAdaptation(
            3000; block = 10, mass = rule, window = 0, curvature_cap
        )
        kernel = KineticKernel(MCLMC(), start_params(MCLMC(), d))
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; check = false)
        while adapter.steps < 1500
            KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
        end
        @test !isempty(rule.names)
        @test all(==((:moments,)), rule.names)
        history = KineticSamplers.warmup_history(adapter)
        @test length(rule.names) == count(history.refit)
        @test any(history.record) == curvature_cap
        @test isempty(adapter.store.positions) == !curvature_cap
        @test isempty(adapter.store.grads)
        @test isnothing(history.curvature) == !curvature_cap
    end

    @testset "fits that overwrite the one before leave the caller's inverse mass" begin
        rule = OverwrittenVariance()
        inverse_mass = ones(d)
        kernel = KineticKernel(
            MCLMC(), KineticSamplers.IsokineticParams(start_params(MCLMC(), d); inverse_mass)
        )
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, mass = rule)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state; check = false)
        warmed = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
        @test count(KineticSamplers.warmup_history(adapter).refit) > 1
        @test warmed.params.inverse_mass != ones(d)

        tuner = KineticSamplers.InverseMassTuner(rule, kernel)
        fits = map(1:2) do _
            KineticSamplers.run!(rngs, ℓ, warmed, state, 100; record = (;), tuner.recording)
            KineticSamplers.fit_inverse_mass!!(kernel, tuner, ℓ).params.inverse_mass
        end
        @test fits[1] === fits[2] != ones(d)
        @test inverse_mass == kernel.params.inverse_mass == ones(d)
    end

    @testset "a trajectory rule of the user's" begin
        rule = SpreadTrajectory()
        adapt = KineticSamplers.PooledAdaptation(
            3000; block = 10, window = 200, window_iterations = 2, refit_window = 100,
            trajectory = rule
        )
        rngs = Xoshiro.(1:K)
        kernel, state, adapter = start(MCLMC(), adapt; rngs)
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, ℓ)
            stats = KineticSamplers.getstats(adapter)
            # Halfway through the first window of the window stage.
            adapter.segment.phase === :window && isempty(adapter.windows) && stats.steps == 100 &&
                (saved = (copy.(rngs), deepcopy(state), KineticSamplers.to_host(adapter)))
        end
        history = KineticSamplers.warmup_history(adapter)
        refit_windows, windows = history.refit_windows, history.windows
        @test !isempty(refit_windows) && length(windows) == 2
        fits = copy(rule.fits)
        @test length(fits) == length(refit_windows) + 2
        @test all(f -> f.agree && all(==(f.counted), f.steps), fits)
        for (w, f) in zip(refit_windows, fits)
            @test w.estimate ≈ sqrt(sum(w.reported.variances))
            @test f.counted == 100
            @test keys(w) == (:steps, :estimate, :trajectory_length, :reported)
        end
        first_window, second = windows
        @test keys(second) == (:steps, :trajectory_length, :reported)
        @test keys(second.reported) == (:variances,)
        @test [f.counted for f in fits[(end - 1):end]] == [first_window.steps, second.steps]
        @test second.steps == 2 * first_window.steps
        @test fits[end].trajectory_length == first_window.trajectory_length
        @test kernel.params.trajectory_length == second.trajectory_length ≈ sqrt(sum(second.reported.variances))

        # A checkpoint inside the window stage resumes with the rule's recordings.
        @test !isnothing(saved)
        saved_rngs, saved_state, saved_adapter = saved
        resumed = KineticSamplers.to_backend(KineticSamplers.Target(ℓ), saved_adapter)
        resumed_state = KineticSamplers.to_backend(KineticSamplers.Target(ℓ), saved_state)
        KineticSamplers.warmup!(copy.(saved_rngs), resumed, resumed_state, ℓ)
        @test same_state(resumed_state, state)
        @test same_adapter(resumed, adapter)

        @test_throws "trajectory must be FixedTrajectory() or a rule with a method of KineticSamplers.fit_trajectory_length" KineticSamplers.PooledAdaptation(
            100; trajectory = NoMassFit()
        )
        @test_throws "the trajectory rule" start(
            WALNUTS(), KineticSamplers.PooledAdaptation(3000; block = 10, trajectory = rule)
        )
        @test_throws "AutocorrelationTrajectory sets the trajectory length of MAMS and MCLMC" start(
            WALNUTS(),
            KineticSamplers.PooledAdaptation(
                3000; block = 10, trajectory = KineticSamplers.AutocorrelationTrajectory()
            )
        )
    end

    @testset "a trajectory rule's fit is checked" begin
        fit(x) = KineticSamplers.window_fit(ScriptedFit(x), MCLMC(), (;), nothing)
        @test fit((; trajectory_length = 2.0, τ = 3)) == (; trajectory_length = 2.0, τ = 3)
        @test_throws "must return a named tuple with a field trajectory_length" fit(2.0)
        @test fit((; trajectory_length = 2.0, steps = 1)) == (; trajectory_length = 2.0, steps = 1)
        @test_throws "returned the trajectory length -1.0" fit((; trajectory_length = -1.0))
        @test_throws "returned the trajectory length NaN" fit((; trajectory_length = NaN))
    end

    @testset "FixedTrajectory keeps the trajectory length: $name" for (name, alg, kw) in (
            ("MCLMC", MCLMC(), (;)),
            ("MAMS, the kernel's", MAMS(; thin = 2, shared_steps = false), (; trajectory_steps = nothing)),
            ("MAMS, tied", MAMS(; thin = 2, shared_steps = false), (;)),
        )
        adapt = KineticSamplers.PooledAdaptation(
            3000; block = 10, trajectory = KineticSamplers.FixedTrajectory(), kw...
        )
        phases = Set{Symbol}()
        _, params, history = pooled_warmup(
            Xoshiro.(1:K), ℓ, adapt, alg, Θ; each_block = stats -> push!(phases, stats.phase)
        )
        @test :window ∉ phases && isempty(history.windows) && isempty(history.refit_windows)
        L = name == "MAMS, tied" ? adapt.trajectory_steps * params.step_size : sqrt(d)
        @test params.trajectory_length ≈ L
        @test history.trajectory_length == params.trajectory_length
        @test_throws "FixedTrajectory runs no window" KineticSamplers.PooledAdaptation(
            3000; trajectory = KineticSamplers.FixedTrajectory(), window = 200
        )
        @test_throws "FixedTrajectory runs no refit window" KineticSamplers.PooledAdaptation(
            3000; trajectory = KineticSamplers.FixedTrajectory(), refit_window = 100
        )
    end

    @testset "the first MAMS window runs at the trajectory length of the adaptation" begin
        rule = SpreadTrajectory()
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, trajectory = rule)
        pooled_warmup(Xoshiro.(1:K), ℓ, adapt, MAMS(), Θ)
        window = first(rule.fits)
        @test window.trajectory_length ≈ adapt.trajectory_steps * window.step_size
    end

    @testset "MAMS records are spaced by the kernel's trajectory length when untied" begin
        untied = KineticSamplers.PooledAdaptation(100; trajectory_steps = nothing)
        @test KineticSamplers.block_time(untied, MAMS(), 0.1, 2.0, 10) == 20.0
        @test KineticSamplers.block_time(KineticSamplers.PooledAdaptation(100), MAMS(), 0.1, 2.0, 10) ==
            10 * 10 * 0.1
        @test_throws "trajectory_steps must be positive or nothing" KineticSamplers.PooledAdaptation(
            100; trajectory_steps = 0
        )
    end

    @testset "a Device() recorder of a warmup with a steps dimension throws" begin
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        @test_throws "the recorder positions has Device() storage" start(
            MCLMC(), adapt; record = (; positions = KineticSamplers.RecordPositions())
        )
        @test_throws "needs a steps dimension" start(
            MCLMC(), adapt;
            record = (; moments = KineticSamplers.RecordMoments(; storage = KineticSamplers.Host()))
        )
    end

    @testset "moves between blocks" begin
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 200)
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
        @test sum(KineticSamplers.warmup_history(adapter).restarted) ==
            sum(history.restarted) == 0
    end

    @testset "a warmup algorithm of the kernel's type" begin
        adapt = KineticSamplers.PooledAdaptation(
            3000; block = 10, window = 200, refit_window = 100,
            warmup_alg = MCLMC(; max_step_halvings = 0)
        )
        state, params, history = pooled_warmup(
            Xoshiro.(1:K), ℓ, KineticSamplers.PooledAdaptation(3000; block = 10, window = 200, refit_window = 100),
            MCLMC(; max_step_halvings = 0), Θ; check = false
        )
        rngs = Xoshiro.(1:K)
        kernel, other_state, adapter = start(MCLMC(), adapt; rngs, check = false)
        kernel = KineticSamplers.warmup!(rngs, adapter, other_state, ℓ)
        @test kernel.alg == MCLMC()
        @test KineticSamplers.leaves(kernel.params) == KineticSamplers.leaves(params)
        @test same_state(other_state, state)
        @test isequal(KineticSamplers.warmup_history(adapter), history)
        @test_throws "does not have the type of the kernel's algorithm" start(
            MAMS(), KineticSamplers.PooledAdaptation(3000; warmup_alg = MCLMC())
        )
    end

    @testset "an algorithm that defines only step_single! and kernel_params" begin
        adapt = KineticSamplers.PooledAdaptation(2000; block = 10, window = 0, target_accept = 0.57)
        rngs = Xoshiro.(1:K)
        kernel = KineticKernel(MALA(), (; step_size = 0.5, inverse_mass = ones(d)))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state)
        kernel = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
        @test kernel.alg == MALA()
        stats = KineticSamplers.getstats(adapter)
        @test stats.step_size == kernel.params.step_size
        @test isnothing(stats.trajectory_length)
        @test abs(stats.acceptance - 0.57) < 0.2
        @test count(KineticSamplers.warmup_history(adapter).refit) > 0
        @test_throws "no default step-size target for MALA: set target_accept" KineticSamplers.init_adaptation(
            rngs, ℓ, kernel, KineticSamplers.PooledAdaptation(2000), state
        )
    end

    @testset "a warmup check that throws leaves the warmup not done" begin
        adapt = KineticSamplers.PooledAdaptation(200; block = 10, window = 0, target_accept = 0.57)
        rngs = Xoshiro.(1:K)
        kernel = KineticKernel(MALA(), (; step_size = 0.5, inverse_mass = ones(d)))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adapt, state)
        MALA_CHECK_THROWS[] = true
        try
            @test_throws "the MALA warmup check failed" KineticSamplers.warmup!(rngs, adapter, state, ℓ)
        finally
            MALA_CHECK_THROWS[] = false
        end
        @test !KineticSamplers.warmup_done(adapter)
        @test KineticSamplers.getstats(adapter).steps == 200
    end
end
