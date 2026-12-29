using KineticSamplers: Adaptation, Segment, StepSize, VarianceMass,
    VarianceTrajectory, EnergyNewton, DualAveraging, init_adaptation, step_warmup!, warmup!, warmup_done,
    warmup_history, getstats, recorded, KineticKernel, IsokineticParams, MCLMC, MAMS
using Statistics: quantile

# A slice sampler along a random direction scaled by the inverse mass, with no gradients.
struct DirectionSlice <: KineticSamplers.AbstractKineticAlgorithm end

struct DirectionSliceState{V, T} <: KineticSamplers.AbstractKineticState
    θ::V
    logp::T
end

Base.copy(s::DirectionSliceState) = DirectionSliceState(copy(s.θ), copy(s.logp))

KineticSamplers.init(rng, ℓ, ::DirectionSlice, θ) =
    DirectionSliceState(θ, fill(LogDensityProblems.logdensity(ℓ, θ)))

function KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel{DirectionSlice})
    (; width, inverse_mass) = kernel.params
    u = sqrt.(inverse_mass) .* normalize(randn(rng, length(state.θ)))
    level = state.logp[] + log(rand(rng))
    lo = -width * rand(rng)
    hi = lo + width
    shrinks = 0
    while true
        t = lo + (hi - lo) * rand(rng)
        θ = state.θ .+ t .* u
        logp = LogDensityProblems.logdensity(ℓ, θ)
        if logp > level
            copyto!(state.θ, θ)
            state.logp[] = logp
            return (; shrinks)
        end
        shrinks += 1
        t < 0 ? (lo = t) : (hi = t)
    end
    return
end

KineticSamplers.info_prototype(::DirectionSlice, θ) = (; shrinks = 0)

# An online rule for the slice width: wider while the mean shrinks per step are below `target`.
struct WidthRule
    target::Float64
end

mutable struct WidthTuner
    const rule::WidthRule
    const field::Symbol
end

function KineticSamplers.tuner(rule::WidthRule, field::Symbol, kernel::KineticKernel, state, target; steps = nothing)
    width = float(getproperty(kernel.params, field))
    return KineticSamplers.with_params(kernel, NamedTuple{(field,)}((width,))), WidthTuner(rule, field)
end

function KineticSamplers.tune!!(kernel, tuner::WidthTuner, stats)
    width = getproperty(kernel.params, tuner.field)
    factor = mean(stats.shrinks) < tuner.rule.target ? 1.1 : 0.9
    return KineticSamplers.with_params(kernel, NamedTuple{(tuner.field,)}((factor * width,)))
end

KineticSamplers.online(::WidthTuner) = true

# A rule whose online update turns its field into a vector.
struct GrowingRule end
mutable struct GrowingTuner end
KineticSamplers.tuner(::GrowingRule, field::Symbol, kernel::KineticKernel, state, target; steps = nothing) =
    kernel, GrowingTuner()
KineticSamplers.tune!!(kernel, ::GrowingTuner, stats) =
    KineticSamplers.with_params(kernel, (; scale = [1.0, 2.0]))
KineticSamplers.online(::GrowingTuner) = true

struct NoKindRule end
struct NoKindTuner end
KineticSamplers.tuner(::NoKindRule, field::Symbol, kernel, state, target; steps = nothing) = (kernel, NoKindTuner())

function warmed_up(alg, params, ℓ, adaptation, Θ; seed = 1, kwargs...)
    K = size(Θ, 2)
    rngs = Xoshiro.(seed .+ (1:K))
    kernel = KineticKernel(alg, params)
    state = KineticSamplers.init(rngs, ℓ, kernel, Θ)
    adapter = init_adaptation(rngs, ℓ, kernel, adaptation, state; kwargs...)
    return warmup!(rngs, adapter, state, ℓ), adapter, state
end

@testset "warmup by Adaptation" begin
    d = 6
    low_rank(d) = KineticSamplers.LowRankInverseMass(ones(d); rank = d)
    scales = collect(range(0.5, 3.0; length = d))
    ℓ = DiagonalGaussian(scales)
    Θ(K; seed = 7) = randn(Xoshiro(seed), d, K)

    @testset "default schedules: $(nameof(typeof(alg))), K = $K" for (alg, params) in [
                (WALNUTS(), WalnutsParams(1.0, low_rank(d))),
                (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d))),
                (MAMS(), IsokineticParams(sqrt(d) / 5, sqrt(d), low_rank(d))),
            ], K in (1, 4)
        kernel, adapter, _ = warmed_up(alg, params, ℓ, Adaptation(1000), Θ(K))
        @test warmup_done(adapter)
        @test kernel.alg === alg
        @test kernel.params.inverse_mass isa KineticSamplers.LowRankInverseMass
        history = warmup_history(adapter)
        @test history.segment[end] == length(adapter.segments)
        @test history.steps[end] == sum(run -> run.segment.steps, adapter.segments)
        @test getstats(adapter) == last(adapter.history)
        @test_throws "the warmup is done" step_warmup!(Xoshiro.(1:K), adapter, KineticSamplers.init(Xoshiro.(1:K), ℓ, kernel, Θ(K)), ℓ)
    end

    @testset "a slice sampler tunes its width and fits a variance inverse mass" begin
        params = (; width = 1.0, inverse_mass = ones(d))
        schedule = [Segment(200, :width), Segment(1600, :width, :inverse_mass), Segment(200, :width)]
        adaptation = Adaptation(schedule; block = 10, width = WidthRule(1.0), inverse_mass = VarianceMass())
        kernel, adapter, _ = warmed_up(DirectionSlice(), params, ℓ, adaptation, Θ(4))
        @test kernel.params.width != 1.0
        @test all(abs.(log.(kernel.params.inverse_mass ./ scales .^ 2)) .< 0.5)
        gradient_rule = Adaptation(schedule; block = 10, width = WidthRule(1.0), inverse_mass = KineticSamplers.LowRankMassAdaptation())
        @test_throws "records the chains' grad, which the state of DirectionSlice does not have" warmed_up(
            DirectionSlice(), params, ℓ, gradient_rule, Θ(4)
        )
    end

    @testset "StepSize tunes a random walk's scale" begin
        adaptation = Adaptation([Segment(1000, :scale)]; block = 10, scale = StepSize(DualAveraging(); target = 0.3))
        kernel, adapter, _ = warmed_up(ScaledWalk(), (; scale = 1.0), ℓ, adaptation, Θ(4))
        @test kernel.params.scale != 1.0
        @test abs(mean(warmup_history(adapter).tuned.scale.acceptance[(end - 20):end]) - 0.3) < 0.1
    end

    @testset "unused rules" begin
        walnuts = (WALNUTS(), WalnutsParams(1.0, ones(d)))
        kernel, adapter, _ = @test_logs (
            :warn, "no segment adapts inverse_mass, which has a rule, so the warmup leaves inverse_mass as it starts",
        ) warmed_up(walnuts..., ℓ, Adaptation([Segment(100, :step_size)]; inverse_mass = VarianceMass()), Θ(2))
        @test kernel.params.inverse_mass == ones(d)
        @test keys(adapter.tuners) == (:step_size,)
        # The default low-rank rule is dropped before its tuner would need a low-rank start.
        kernel, adapter, _ = warmed_up(walnuts..., ℓ, Adaptation([Segment(100, :step_size)]), Θ(2))
        @test kernel.params.step_size != 1.0
        @test kernel.params.inverse_mass == ones(d)
        @test keys(adapter.tuners) == (:step_size,)
        # The default trajectory rule of MCLMC is dropped by a schedule that never fits it.
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), ones(d)))
        schedule = [Segment(500, :step_size), Segment(500, :step_size, :inverse_mass), Segment(500, :step_size)]
        kernel, adapter, _ = warmed_up(mclmc..., ℓ, Adaptation(schedule; block = 50, inverse_mass = VarianceMass()), Θ(2))
        @test keys(adapter.tuners) == (:step_size, :inverse_mass)
        @test kernel.params.trajectory_length == sqrt(d)
    end

    @testset "init checks" begin
        walnuts = (WALNUTS(), WalnutsParams(1.0, ones(d)))
        run_with(adaptation; alg = walnuts) = warmed_up(alg..., ℓ, adaptation, Θ(2))
        @test_throws "the schedule has no segments" run_with(Adaptation(Segment[]))
        @test_throws "segment 1 has 15 steps, not a multiple of the block of 10 steps" run_with(
            Adaptation([Segment(15)]; block = 10)
        )
        @test_throws "there is a rule for width, but the params of WALNUTS have only" run_with(
            Adaptation([Segment(100)]; width = WidthRule(1.0))
        )
        @test_throws "segment 1 adapts trajectory_length, which has no rule" run_with(
            Adaptation([Segment(100, :trajectory_length)])
        )
        @test_throws "no method matching online(::NoKindTuner)" run_with(
            Adaptation([Segment(100, :step_size)]; step_size = NoKindRule())
        )
        @test_throws "LowRankMassAdaptation fits a LowRankInverseMass, but the kernel's inverse_mass has type Vector{Float64}" run_with(
            Adaptation([Segment(100, :inverse_mass; inverse_mass = KineticSamplers.LowRankMassAdaptation())]; inverse_mass = VarianceMass())
        )
        @test_throws "does not have the type of the kernel's algorithm" run_with(
            Adaptation(100; warmup_alg = MCLMC())
        )
        @test_throws "a warmup has at least one step" Adaptation(0)
        @test_throws "block must be at least 1" Adaptation(100; block = 0)
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d)))
        @test_logs (:warn, r"no common divisor of at least 10 steps") match_mode = :any run_with(
            Adaptation([Segment(15), Segment(15, :step_size)]; step_size = StepSize()); alg = mclmc
        )
        @test_logs (:warn, r"restarts the tuner of step_size, so the warmup ends with step_size tuned") match_mode = :any run_with(
            Adaptation([Segment(100, :step_size), Segment(100, :step_size, :inverse_mass)]);
            alg = (WALNUTS(), WalnutsParams(1.0, low_rank(d)))
        )
    end

    @testset "a params field that changes its type throws, naming the rule and the field" begin
        adaptation = Adaptation([Segment(100, :scale)]; block = 10, scale = GrowingRule())
        @test_throws "tune!! of the rule GrowingRule for scale in segment 1 changed the params field scale" warmed_up(
            ScaledWalk(), (; scale = 1.0), ℓ, adaptation, Θ(2)
        )
    end

    @testset "fits in a segment run in the listed order" begin
        params = IsokineticParams(sqrt(d) / 4, 1.0, ones(d))
        rules = (;
            inverse_mass = VarianceMass(), trajectory_length = VarianceTrajectory(),
            step_size = StepSize(EnergyNewton()),
        )
        fitted(fit) = first(
            warmed_up(MCLMC(), params, ℓ, Adaptation([Segment(500, :step_size), Segment(2000, :step_size, fit...), Segment(500, :step_size)]; block = 50, rules...), Θ(4))
        ).params.trajectory_length
        # After the diagonal fit, the preconditioned variances are about 1, so L ≈ √d.
        @test fitted((:inverse_mass, :trajectory_length)) ≈ sqrt(d) rtol = 0.25
        @test fitted((:trajectory_length, :inverse_mass)) ≈ sqrt(sum(abs2, scales)) rtol = 0.25
    end

    @testset "MAMS ties the trajectory length to the step size in the refit stage only" begin
        _, adapter, _ = warmed_up(MAMS(), IsokineticParams(sqrt(d) / 5, sqrt(d), low_rank(d)), ℓ, Adaptation(1000), Θ(4))
        history = warmup_history(adapter)
        h, L = history.tuned.step_size.value, history.tuned.trajectory_length.value
        refit = findall(s -> haskey(adapter.segments[s].segment.rules, :step_size), history.segment)
        @test !isempty(refit)
        @test L[refit] == 10 .* h[refit]
        after = findall(==(length(adapter.segments)), history.segment)
        @test !isempty(after) && all(L[after] .!= 10 .* h[after])
    end

    @testset "a fitting tuner's recording holds the blocks of its segment, which drops it at its end" begin
        schedule = [Segment(100, :step_size), Segment(200, :step_size, :inverse_mass), Segment(100, :step_size)]
        rngs = Xoshiro.(1:2)
        kernel = KineticKernel(WALNUTS(), WalnutsParams(1.0, ones(d)))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ(2))
        adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(schedule; block = 10, inverse_mass = VarianceMass()), state)
        @test adapter.slots == [:inverse_mass] && isempty(adapter.held)
        while !(adapter.segment == 2 && adapter.steps == 190)
            step_warmup!(rngs, adapter, state, ℓ)
        end
        @test adapter.held[:inverse_mass].steps == 190
        @test adapter.scratch[:inverse_mass].steps == 0
        step_warmup!(rngs, adapter, state, ℓ)
        @test isempty(adapter.held)
        warmup!(rngs, adapter, state, ℓ)
        @test isempty(adapter.held) && isempty(adapter.scratch) && isempty(adapter.templates)
    end

    @testset "the default warmup holds no recordings at its end" begin
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d)))
        rngs = Xoshiro.(1:4)
        kernel = KineticKernel(mclmc...)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ(4))
        adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(600), state)
        @test collect(keys(adapter.held)) == [:step_size]
        ring = adapter.held[:step_size]
        warmup!(rngs, adapter, state, ℓ)
        @test ring.steps == 600
        @test isempty(adapter.held) && isempty(adapter.scratch) && isempty(adapter.templates)
        @test all(run -> isempty(run.held), adapter.segments)
    end

    @testset "a segment's last fit restarts its dependent tuners, whatever restart says" begin
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), ones(d)))
        schedule = [Segment(400, :step_size, :inverse_mass; every = 100, restart = false), Segment(200, :step_size)]
        kernel, adapter, _ = warmed_up(mclmc..., ℓ, Adaptation(schedule; block = 10, inverse_mass = VarianceMass()), Θ(4))
        caps = warmup_history(adapter).fits.step_size
        @test length(caps) == 1
        @test kernel.params.step_size <= only(caps).step_size_cap
    end

    @testset "a StepSize means only what it states" begin
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d)))
        cap = KineticSamplers.CurvatureCap(; iterations = 8)
        schedule = [
            Segment(100, :step_size, :inverse_mass), Segment(100, :step_size; step_size = StepSize(; target = 1.0e-3)),
            Segment(100, :step_size; step_size = StepSize(; limit = cap)),
        ]
        rngs = Xoshiro.(1:4)
        kernel = KineticKernel(mclmc...)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ(4))
        adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(schedule; block = 10), state)
        while !(adapter.segment == 3 && adapter.steps > 0)
            step_warmup!(rngs, adapter, state, ℓ)
        end
        own, base_ring = adapter.segments[3].held[:step_size], adapter.held[:step_size]
        @test own !== base_ring && own.steps == 10
        @test isempty(adapter.segments[2].held)
        warmup!(rngs, adapter, state, ℓ)
        @test isempty(adapter.segments[3].held)
        base, uncapped, capped = adapter.tuners.step_size, (run.overrides.step_size for run in adapter.segments[2:3])...
        @test base.limit == KineticSamplers.CurvatureCap() && isnothing(uncapped.limit)
        @test capped.limit == cap && !isempty(capped.caps)
        @test warmup_history(adapter).fits.step_size == [base.caps; capped.caps]
        _, adapter, _ = warmed_up(mclmc..., ℓ, Adaptation(schedule[1:2]; block = 10, step_size = StepSize(; target = 1.0e-3)), Θ(4))
        @test isnothing(adapter.tuners.step_size.limit)
    end

    @testset "the end-of-warmup check uses the last segment's step-size target" begin
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d)))
        schedule = [Segment(500, :step_size), Segment(1000, :step_size; step_size = StepSize(; target = 1.0e-3))]
        adaptation = Adaptation(schedule; block = 10, step_size = StepSize(; target = 1.0e-8))
        logs, (_, adapter, _) = Test.collect_test_logs() do
            warmed_up(mclmc..., ℓ, adaptation, Θ(4))
        end
        @test KineticSamplers.final_tuners(adapter).step_size.target == 1.0e-3
        @test !any(log -> occursin("target_energy_var", string(log.message)), logs)
    end

    @testset "field = nothing removes a default rule and its segments' fits" begin
        mclmc = (MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d)))
        kernel, adapter, _ = warmed_up(mclmc..., ℓ, Adaptation(1000; trajectory_length = nothing), Θ(2))
        @test kernel.params.trajectory_length == sqrt(d)
        @test !haskey(adapter.tuners, :trajectory_length)
        @test !any(run -> :trajectory_length in run.segment.fields, adapter.segments)
        kernel, adapter, _ = warmed_up(WALNUTS(), WalnutsParams(1.0, ones(d)), ℓ, Adaptation(1000; inverse_mass = nothing), Θ(2))
        @test kernel.params.inverse_mass == ones(d)
        @test all(run -> isempty(KineticSamplers.fit_fields(run)), adapter.segments)
    end

    @testset "a warmup whose last block moves no chain warns" begin
        unmoved = (:warn, "no chain moved in the last block of the warmup; check the log density and its gradient near the chains' positions")
        fixed(h; kwargs...) = warmed_up(
            MCLMC(), IsokineticParams(h, sqrt(d), ones(d)), ℓ, Adaptation([Segment(20)]; block = 10), Θ(3); kwargs...
        )
        @test_logs unmoved match_mode = :any fixed(1.0e3)
        @test_logs fixed(1.0e3; check = false)
        logs, _ = Test.collect_test_logs(() -> fixed(0.5))
        @test !any(log -> occursin("no chain moved", string(log.message)), logs)

        block(; kwargs...) = [map(x -> fill(x, 10, 3), NamedTuple(kwargs))]
        @test_logs unmoved KineticSamplers.warmup_check(MAMS(), block(; accepted = false), nothing)
        @test_logs KineticSamplers.warmup_check(MAMS(), [block(; accepted = false); block(; accepted = true)], nothing)
        @test_logs unmoved KineticSamplers.warmup_check(WALNUTS(), block(; selected_index = 0), nothing)
        @test_logs KineticSamplers.warmup_check(WALNUTS(), block(; selected_index = -2), nothing)
        @test_logs KineticSamplers.warmup_check(WALNUTS(), [], nothing)
    end

    @testset "a warmup resumed mid-segment from a checkpoint matches an uninterrupted one" begin
        alg, params = MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d))
        kernel = KineticKernel(alg, params)
        rngs = Xoshiro.(1:3)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ(3))
        adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(600), state)
        for _ in 1:7
            step_warmup!(rngs, adapter, state, ℓ)
        end
        @test 0 < adapter.steps < adapter.segments[adapter.segment].segment.steps
        saved = (KineticSamplers.to_host(adapter), copy(state), copy.(rngs))
        expected = warmup!(rngs, adapter, state, ℓ)
        resumed_state, resumed_rngs = saved[2], saved[3]
        resumed_adapter = KineticSamplers.to_backend(KineticSamplers.Target(ℓ), saved[1], resumed_state)
        resumed = warmup!(resumed_rngs, resumed_adapter, resumed_state, ℓ)
        @test KineticSamplers.leaves(resumed.params) == KineticSamplers.leaves(expected.params)
        @test resumed_state.θ == state.θ
        @test warmup_history(resumed_adapter).tuned == warmup_history(adapter).tuned
    end

    @testset "a restored adapter shares no mutable state with its host copy" begin
        function mutables!(ids, x)
            (x isa Union{Symbol, String, Module, Function, Type} || isbits(x)) && return ids
            if ismutable(x)
                objectid(x) in ids && return ids
                push!(ids, objectid(x))
            end
            x isa AbstractDict && return foldl(mutables!, Iterators.flatten(pairs(x)); init = ids)
            x isa Array && return isbitstype(eltype(x)) ? ids : foldl(mutables!, x; init = ids)
            return foldl((ids, f) -> isdefined(x, f) ? mutables!(ids, getfield(x, f)) : ids, fieldnames(typeof(x)); init = ids)
        end
        mutables(x) = mutables!(Set{UInt}(), x)
        alg, params = MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), low_rank(d))
        kernel = KineticKernel(alg, params)
        rngs = Xoshiro.(1:3)
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ(3))
        adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(600), state)
        foreach(_ -> step_warmup!(rngs, adapter, state, ℓ), 1:7)
        host = KineticSamplers.to_host(adapter)
        restored = KineticSamplers.to_backend(KineticSamplers.Target(ℓ), host, state)
        @test isdisjoint(mutables(host), mutables(adapter))
        @testset "$name" for name in fieldnames(typeof(host))
            @test isdisjoint(mutables(getfield(restored, name)), mutables(getfield(host, name)))
        end
    end

    @testset "user recordings by segment" begin
        record = (; stats = KineticSamplers.RecordStats(1, KineticSamplers.Host()))
        rngs = Xoshiro.(1:2)
        kernel = KineticKernel(WALNUTS(), WalnutsParams(1.0, low_rank(d)))
        state = KineticSamplers.init(rngs, ℓ, kernel, Θ(2))
        adapter = init_adaptation(rngs, ℓ, kernel, Adaptation([Segment(30, :step_size), Segment(20, :step_size)]; block = 10), state; record)
        warmup!(rngs, adapter, state, ℓ)
        by_segment = recorded(adapter)
        @test length(by_segment) == 2
        @test size(by_segment[1].stats.logp) == (30, 2) && size(by_segment[2].stats.logp) == (20, 2)
    end
end

@testset "warmup by Adaptation: tuning and checkpoints" begin
    d, K = 8, 4
    Q = Matrix(qr(randn(Xoshiro(4), d, d)).Q)
    Σ = Q * Diagonal(exp.(range(log(0.05), log(20.0); length = d))) * Q'
    ℓ = CorrelatedGaussian(zeros(d), Σ)
    Θ = randn(Xoshiro(5), d, K)
    rngs() = [Xoshiro(100 + k) for k in 1:K]
    low_rank = KineticSamplers.LowRankInverseMass(ones(d); rank = d)

    # The warmup of `adaptation` for `alg` from `Θ`, the default step size and `inverse_mass`:
    # the chains' state, the params on the host, the history and the adapter.
    function warmed(r, ℓ, adaptation, alg, Θ; inverse_mass = low_rank, kwargs...)
        params = start_params(alg, size(Θ, 1))
        params = alg isa WALNUTS ? WalnutsParams(params; inverse_mass) : IsokineticParams(params; inverse_mass)
        kernel = KineticKernel(alg, params)
        state = KineticSamplers.init(r, ℓ, kernel, Θ)
        adapter = init_adaptation(r, ℓ, kernel, adaptation, state; kwargs...)
        kernel = warmup!(r, adapter, state, ℓ)
        return state, KineticSamplers.to_host(kernel.params), warmup_history(adapter), adapter
    end
    fit_count(adapter, name) = sum(
        run.segment.steps ÷ something(run.segment.every, run.segment.steps)
            for run in adapter.segments if name in KineticSamplers.fit_fields(run);
        init = 0
    )

    @testset "the default warmup fits the covariance and reaches the target: $(nameof(typeof(alg)))" for (alg, steps) in [
            (MCLMC(), 10_000), (MAMS(), 1000),
        ]
        r = rngs()
        state, params, history, adapter = warmed(r, ℓ, Adaptation(steps), alg, Θ)
        @test history.steps == adapter.block .* eachindex(history.steps)
        @test length(history.fits.trajectory_length) == fit_count(adapter, :trajectory_length)
        @test params.trajectory_length == history.tuned.trajectory_length.value[end] > 0
        # The generalized eigenvalues of the covariance and the inverse mass.
        ratios = eigvals(Symmetric(Σ), Symmetric(dense_inverse_mass(params.inverse_mass)))
        @test all(x -> 0.5 < x < 2, ratios)
        _, trace = run_chains(r, ℓ, alg, params, state, 2000)
        if alg isa MCLMC
            @test 1 / 3 < mean(abs2, trace.energy_error) / d / 2.6e-4 < 3
        else
            @test abs(mean(trace.accept_prob) - 0.9) < 0.05
        end
    end

    @testset "the default WALNUTS warmup of one chain from a far start samples a correlated Gaussian: $(nameof(typeof(dynamics)))" for
        dynamics in (EuclideanDynamics(), IsokineticDynamics())
        n = 6
        rng = Xoshiro(21)
        basis = Matrix(qr(randn(rng, n, n)).Q)
        cov = basis * Diagonal([400.0, 25.0, 1.0, 1.0, 0.01, 1.0e-4]) * basis'
        target = CorrelatedGaussian(fill(-3.0, n), cov)
        r = [Xoshiro(22)]
        far = fill(50.0, n, 1)
        mass = KineticSamplers.LowRankInverseMass(ones(n); rank = n)
        if dynamics isa IsokineticDynamics
            # Isokinetic dynamics move at a fixed speed, so a Euclidean warmup leaves the far start.
            state, params, _, _ = warmed(r, target, Adaptation(300), WALNUTS(), far; inverse_mass = mass)
            far, mass = Array(KineticSamplers.getparams(state)), params.inverse_mass
        end
        state, params, _, _ = warmed(
            r, target, Adaptation(1000), WALNUTS(; dynamics), far; inverse_mass = mass
        )
        precision_in_metric = dense_inverse_mass(params.inverse_mass) * inv(cov)
        @test all(x -> 0.5 < x < 2, real.(eigvals(precision_in_metric)))
        _, trace = run_chains(r, target, WALNUTS(; dynamics), params, state, 4000)
        for k in 1:n
            x = trace.positions[k, :, 1]
            @test abs(mean(x) + 3.0) < 5 * mcse(x)
            @test abs(std(x) - sqrt(cov[k, k])) < 5 * mcse(x; kind = std)
        end
    end

    @testset "fits of the inverse mass keep the velocities: $(nameof(typeof(alg)))" for alg in (MCLMC(), MAMS())
        counting = FreezingTarget(KineticSamplers.Target(ℓ))
        adaptation = Adaptation(3000; block = 10, inverse_mass = VarianceMass(), trajectory_length = nothing)
        _, _, _, adapter = warmed(rngs(), KineticSamplers.Target(counting), adaptation, alg, Θ; inverse_mass = ones(d))
        @test fit_count(adapter, :inverse_mass) > 0
        @test length(counting.starts) == 1

        state = KineticSamplers.init(rngs(), ℓ, KineticKernel(alg, IsokineticParams(0.5, sqrt(d), ones(d))), Θ)
        u = copy(state.u)
        old, new = (KineticKernel(alg, IsokineticParams(0.5, sqrt(d), m)) for m in (ones(d), fill(2.0, d)))
        @test KineticSamplers.refresh_chains!(rngs(), state, ℓ, old, new) === state
        @test state.u == u
    end

    @testset "init fixes the adapter's types: $(nameof(typeof(alg)))" for alg in (MCLMC(), MAMS())
        r = rngs()
        kernel = KineticKernel(alg, IsokineticParams(0.5, sqrt(d), low_rank))
        state = KineticSamplers.init(r, ℓ, kernel, Θ)
        adapter = init_adaptation(r, ℓ, kernel, Adaptation(1000; block = 10), state)
        @test @inferred(step_warmup!(r, adapter, state, ℓ)) isa KineticKernel
        @test @inferred(getstats(adapter)).block == 1
        warmup!(r, adapter, state, ℓ)
        @test typeof(KineticSamplers.to_host(adapter)) == typeof(adapter)
    end

    @testset "EnergyNewton reaches the target from any start" begin
        adaptation = Adaptation([Segment(3000, :step_size)]; block = 50, step_size = StepSize(EnergyNewton()))
        adapted = map((0.05, 20.0)) do h
            r = rngs()
            kernel = KineticKernel(MCLMC(), IsokineticParams(h, sqrt(d), ones(d)))
            state = KineticSamplers.init(r, ℓ, kernel, Θ)
            adapter = init_adaptation(r, ℓ, kernel, adaptation, state)
            final = warmup!(r, adapter, state, ℓ).params.step_size
            (; value, energy_variance) = warmup_history(adapter).tuned.step_size
            @test length(value) == 60
            @test all(x -> abs(x / final - 1) < 0.25, value[15:end])
            @test abs(mean(filter(isfinite, log.(energy_variance[31:end] ./ 2.6e-4)))) < 0.5
            final
        end
        @test adapted[1] ≈ adapted[2] rtol = 0.1
    end

    @testset "tune!! follows the warmup's step sizes: $(nameof(typeof(alg)))" for (alg, params) in [
            (WALNUTS(), WalnutsParams(0.3, ones(6))), (MCLMC(), IsokineticParams(0.3, sqrt(6), ones(6))),
        ]
        n = 10
        target = DiagonalGaussian(collect(range(0.5, 2.0; length = 6)))
        r = [Xoshiro(i) for i in 1:K]
        start = KineticKernel(alg, params)
        state = KineticSamplers.init(r, target, start, randn(Xoshiro(9), 6, K))
        _, tuner = KineticSamplers.tuner(StepSize(), :step_size, start, state, target)
        adapter = init_adaptation(
            r, target, start, Adaptation([Segment(400, :step_size)]; block = n, step_size = StepSize()), state;
            record = (; stats = KineticSamplers.RecordStats(; storage = KineticSamplers.Host())),
        )
        warmed_kernel = warmup!(r, adapter, state, target)
        values = warmup_history(adapter).tuned.step_size.value
        stats = only(recorded(adapter)).stats
        kernel = start
        replayed = map(eachindex(values)) do b
            block_stats = map(x -> x[(b - 1) * n .+ (1:n), :], stats)
            kernel = KineticSamplers.tune!!(kernel, tuner, block_stats)
            @test kernel.params.inverse_mass === start.params.inverse_mass
            kernel.params.step_size
        end
        @test replayed[begin:(end - 1)] == values[begin:(end - 1)]
        @test KineticSamplers.adapted(kernel, tuner, nothing, target).params.step_size == values[end] ==
            warmed_kernel.params.step_size
    end

    @testset "run! records a window as the warmup does: $(nameof(typeof(alg)))" for alg in (MCLMC(), MAMS())
        n = 10
        target = DiagonalGaussian(collect(range(0.5, 2.0; length = 6)))
        r = [Xoshiro(i) for i in 1:K]
        kernel = KineticKernel(alg, IsokineticParams(0.3, sqrt(6), ones(6)))
        state = KineticSamplers.init(r, target, kernel, randn(Xoshiro(9), 6, K))
        rule = KineticSamplers.AutocorrelationTrajectory()
        schedule = [Segment(300, :step_size), Segment(200, :trajectory_length), Segment(100, :step_size)]
        adapter = init_adaptation(r, target, kernel, Adaptation(schedule; block = n, trajectory_length = rule), state)
        saved = nothing
        while !warmup_done(adapter)
            adapter.segment == 2 && adapter.steps == 0 && isnothing(saved) &&
                (saved = (copy.(r), copy(state), kernel))
            kernel = step_warmup!(r, adapter, state, target)
        end
        (; estimate) = only(warmup_history(adapter).fits.trajectory_length)
        window_rngs, window_state, window_kernel = saved
        tuner_rngs, tuner_state = copy.(window_rngs), copy(window_state)
        params = KineticSamplers.to_host(window_kernel).params
        record = KineticSamplers.recorders(rule, alg, params, Array(window_state.θ))
        window = KineticSamplers.run!(window_rngs, target, window_kernel, window_state, 200; record, block = n)
        fit = KineticSamplers.fit_trajectory_length(rule, alg, window, params)
        @test fit.trajectory_length == estimate
        tuned, tuner = KineticSamplers.tuner(rule, :trajectory_length, window_kernel, tuner_state, target)
        held = KineticSamplers.recording(tuner, tuned, tuner_state; steps = 200)
        KineticSamplers.run!(tuner_rngs, target, tuned, tuner_state, 200; record = (;), recording = held, block = n)
        fitted = KineticSamplers.fit!!(tuned, tuner, held, target)
        @test fitted.params.trajectory_length == estimate
        @test fitted.params.step_size == window_kernel.params.step_size
        @test only(tuner.reported) == merge(Base.structdiff(fit, NamedTuple{(:trajectory_length,)}), (; estimate))
    end

    @testset "a chain that does not move is not restarted at another chain" begin
        adaptation = Adaptation([Segment(500, :step_size)]; block = 10)
        freezing = FreezingTarget(KineticSamplers.Target(ℓ); frozen = 3)
        state, _, _, _ = warmed(
            rngs(), KineticSamplers.Target(freezing), adaptation, MCLMC(), Θ; inverse_mass = ones(d), check = false
        )
        @test length(freezing.starts) == 1
        @test allunique(eachcol(state.θ))
    end

    @testset "an MCLMC warmup ends with the energy check: $name" for (name, schedule) in [
            ("step size last", [Segment(2000, :step_size)]),
            ("window last", [Segment(2000, :step_size); KineticSamplers.trajectory_windows(400)]),
        ]
        # The step size cannot move far enough to reach the target.
        stuck = Adaptation(
            schedule; block = 10, step_size = StepSize(EnergyNewton(; max_factor = 1.001); target = 1.0e-9)
        )
        warning = (:warn, r"may give biased draws.*energy error variance per dimension")
        _, params, _, _ = @test_logs warning match_mode = :any warmed(rngs(), ℓ, stuck, MCLMC(), Θ; inverse_mass = ones(d))
        _, unchecked, _, _ = warmed(rngs(), ℓ, stuck, MCLMC(), Θ; inverse_mass = ones(d), check = false)
        @test KineticSamplers.leaves(params) == KineticSamplers.leaves(unchecked)
        logs, _ = Test.collect_test_logs() do
            warmed(rngs(), ℓ, Adaptation(schedule; block = 10), MCLMC(), Θ; inverse_mass = ones(d))
        end
        @test !any(log -> occursin("may give biased draws", string(log.message)), logs)
    end

    @testset "the default block follows the warmup's length" begin
        block(alg, n) = KineticSamplers.default_block(alg, n)
        @test block(MCLMC(), 75_000) == 250
        @test block(MCLMC(; integrator = KineticSamplers.Leapfrog()), 75_000) == 250
        @test block(MAMS(), 7500) == 25
        @test block(WALNUTS(), 4800) == 16
        @test block(MCLMC(), 100) == 10
        @test block(MAMS(), 100) == 1
        @test block(MCLMC(), 10^6) == 1000
        @test block(MAMS(), 10^5) == 100
    end

    @testset "trajectory windows iterate over one recording: coordinates = $(repr(coordinates))" for coordinates in (:all, 3)
        rule = KineticSamplers.AutocorrelationTrajectory(; coordinates, quantile = 1, factor = 1)
        schedule = [KineticSamplers.refit_stage(4000; block = 10); KineticSamplers.trajectory_windows(300; iterations = 2)]
        _, params, history, _ = warmed(rngs(), ℓ, Adaptation(schedule; block = 10, trajectory_length = rule), MCLMC(), Θ)
        first_window, second = history.fits.trajectory_length
        columns = KineticSamplers.projected_columns(params.inverse_mass)
        @test !isempty(columns)
        for w in (first_window, second)
            @test length(w.coordinates) == (coordinates === :all ? d : coordinates)
            @test all(isfinite, w.coordinates)
            @test length(w.projections) == length(columns) && all(isfinite, w.projections)
            @test isfinite(w.logp)
            coordinates === :all && @test length(w.errors.coordinates) == d && all(>(0), w.errors.coordinates)
        end
        @test first_window.estimate != second.estimate
        @test params.trajectory_length == second.estimate
        τ = [second.coordinates; second.projections]
        coordinates === :all || @test params.trajectory_length ≈ params.step_size * maximum(τ)
    end

    @testset "one MAMS chain fits its trajectory length as a vector and as a matrix" begin
        alg = MAMS(; refresh = KineticSamplers.LangevinRefresh())
        rule = KineticSamplers.AutocorrelationTrajectory()
        schedule = [KineticSamplers.refit_stage(1000; block = 10); KineticSamplers.trajectory_windows(200)]
        adaptation = Adaptation(schedule; block = 10, trajectory_length = rule)
        lengths = map((Xoshiro(1) => Θ[:, 1], [Xoshiro(1)] => Θ[:, 1:1])) do (rng, θ)
            _, params, history, _ = warmed(rng, ℓ, adaptation, alg, θ)
            @test length(only(history.fits.trajectory_length).coordinates) == d
            params.trajectory_length
        end
        @test first(lengths) ≈ last(lengths) rtol = 1.0e-6
    end

    @testset "the trajectory length from the projections alone" begin
        rule = KineticSamplers.AutocorrelationTrajectory(; rows = :projections, quantile = :mean)
        _, params, history, _ = warmed(rngs(), ℓ, Adaptation(4000; block = 10, trajectory_length = rule), MCLMC(), Θ)
        window = last(history.fits.trajectory_length)
        @test params.trajectory_length ≈ 0.4 * params.step_size * mean(filter(isfinite, window.projections))
    end

    @testset "the curvature cap follows every fit of the inverse mass" begin
        rules = (; inverse_mass = VarianceMass(), trajectory_length = nothing)
        _, params_off, off, _ = warmed(
            rngs(), ℓ, Adaptation(3000; block = 10, step_size = StepSize(), rules...), MCLMC(), Θ; inverse_mass = ones(d)
        )
        _, params_on, on, adapter = warmed(rngs(), ℓ, Adaptation(3000; block = 10, rules...), MCLMC(), Θ; inverse_mass = ones(d))
        @test isempty(off.fits.step_size)
        # Up to the first fit the warmup runs as without the cap.
        before = findall(==(1), on.segment)
        @test on.tuned.step_size.value[before] == off.tuned.step_size.value[before]
        @test on.steps == off.steps
        caps = on.fits.step_size
        @test length(caps) == fit_count(adapter, :inverse_mass)
        (; step_size_cap, curvatures) = last(caps)
        @test step_size_cap ≈ 1.2 * sqrt(d / quantile(curvatures, 0.99))
        after = findall(==(length(adapter.segments)), on.segment)
        @test all(<=(step_size_cap), on.tuned.step_size.value[after])
        @test params_on.step_size <= step_size_cap
    end

    @testset "a log density and its target on the host give the same warmup" begin
        adaptation = Adaptation(3000; block = 10, inverse_mass = VarianceMass())
        chains, params, history = pooled_warmup(rngs(), KineticSamplers.Target(ℓ), adaptation, MCLMC(), Θ)
        expected_chains, expected_params, expected = pooled_warmup(rngs(), ℓ, adaptation, MCLMC(), Θ)
        @test isequal(history, expected)
        @test KineticSamplers.leaves(params) == KineticSamplers.leaves(expected_params)
        @test chains.θ == expected_chains.θ
    end

    @testset "the curvature cap limits the step size along stiff directions" begin
        dim = 200
        directions = Matrix(qr(randn(Xoshiro(16), dim, 2)).Q)
        stiff = StiffGaussian(directions, 400.0)
        start = randn(Xoshiro(17), dim, K)
        stiff_variance(adaptation) = begin
            r = rngs()
            chains, params, history = pooled_warmup(r, stiff, adaptation, MCLMC(), start)
            _, trace = run_chains(r, stiff, MCLMC(), params, chains, 20_000)
            projected = directions' * reshape(trace.positions, dim, :)
            params, history, mean(var(projected; dims = 2)) * 400
        end
        params, history, ratio = stiff_variance(Adaptation(5000; inverse_mass = nothing))
        cap = 1.2 * sqrt(dim / 400)
        @test only(history.fits.step_size).step_size_cap ≈ cap rtol = 1.0e-6
        @test params.step_size <= cap
        @test abs(ratio - 1) < 0.05
        params, _, ratio = stiff_variance(Adaptation(5000; inverse_mass = nothing, step_size = StepSize()))
        @test params.step_size > 1.5 * cap
        @test abs(ratio - 1) > 0.1
    end

    @testset "a serialized state continues the warmup from any block: $name" for (name, alg, adaptation) in [
            ("MCLMC, batch means", MCLMC(), Adaptation(4000; block = 10)),
            (
                "MCLMC, traced rows", MCLMC(),
                Adaptation(
                    4000; block = 10,
                    trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = 3)
                ),
            ),
            ("MAMS", MAMS(), Adaptation(1000)),
        ]
        expected_rngs = rngs()
        kernel = KineticKernel(alg, IsokineticParams(start_params(alg, d); inverse_mass = low_rank))
        state = KineticSamplers.init(expected_rngs, ℓ, kernel, Θ)
        adapter = init_adaptation(expected_rngs, ℓ, kernel, adaptation, state)
        # Saving the state and adapter does not change the warmup.
        saved = []
        while !warmup_done(adapter)
            kernel = step_warmup!(expected_rngs, adapter, state, ℓ)
            io = IOBuffer()
            serialize(
                io, (
                    KineticSamplers.to_host(state), KineticSamplers.to_host(adapter),
                    map(KineticSamplers.saved_generator, expected_rngs),
                )
            )
            push!(saved, take!(io))
        end
        expected, expected_adapter = state, adapter
        unsaved, _, _, unsaved_adapter = warmed(rngs(), ℓ, adaptation, alg, Θ)
        @test same_state(unsaved, expected) && same_adapter(unsaved_adapter, expected_adapter)
        history = warmup_history(expected_adapter)
        @test history.block == eachindex(saved)
        segments = history.segment
        stops = Int[]
        for i in unique(segments)
            blocks = findall(==(i), segments)
            append!(stops, (first(blocks), last(blocks)))
        end
        filter!(<(lastindex(saved)), unique!(stops))
        target = KineticSamplers.Target(ℓ)
        function restored(block)
            host_state, host_adapter, generators = deserialize(IOBuffer(saved[block]))
            r = [Xoshiro(1) for _ in 1:K]
            foreach(KineticSamplers.restore_generator!, r, generators)
            state = KineticSamplers.to_backend(target, host_state, host_state.θ)
            return r, state, KineticSamplers.to_backend(target, host_adapter, state)
        end
        function finished(r, state, adapter)
            warmup!(r, adapter, state, ℓ)
            return same_state(state, expected) && same_adapter(adapter, expected_adapter)
        end
        @testset "stopped after block $block" for block in stops
            r, state, adapter = restored(block)
            stats = getstats(adapter)
            @test (stats.segment, stats.block, stats.steps) == (history.segment[block], block, history.steps[block])
            @test finished(r, state, adapter)
            @test r == expected_rngs
            r, state, adapter = restored(block)
            KineticSamplers.setparams!!(ℓ, state, copy(KineticSamplers.getparams(state)))
            @test finished(r, state, adapter)
            r, state, adapter = restored(block)
            moved = KineticSamplers.getparams(state) .+ 0.1
            KineticSamplers.setparams!!(ℓ, state, moved)
            @test KineticSamplers.getparams(state) == moved
            @test !finished(r, state, adapter)
        end
    end
end
