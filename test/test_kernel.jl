using OffsetArrays: OffsetArray

function reference_chain(
        draws, target, inv_mass, h, cfg, θ, num_transitions, adapter;
        momentum_factor = nothing
    )
    logp, grad = target(θ)
    return map(1:num_transitions) do _
        step = adapter isa StepSizeAdapter ? KineticSamplers.step_size(adapter) : h
        num_macro_steps = 0
        adapt = function (α)
            num_macro_steps += 1
            adapter = KineticSamplers.update(adapter, α)
            return nothing
        end
        result = RW.transition(
            draws, target, inv_mass, step, cfg, θ, grad, logp, adapt; momentum_factor
        )
        θ, grad, logp = result.θ, result.grad, result.logp
        (; θ, grad, logp, result.depth, result.selected_index, num_macro_steps, adapter)
    end
end

# The reference implementation names its settings with symbols.
const UTURNS = (; endpoint = EndpointUTurn(), generalized = GeneralizedUTurn())
const STEP_SELECTIONS = (; deterministic = DeterministicSelection(), randomized = RandomizedSelection())

function kernel_chain(draws, target, inv_mass, h, cfg, θ, num_transitions, adapter)
    alg = WALNUTS(;
        cfg.max_error, cfg.max_step_halvings, cfg.max_depth, uturn = UTURNS[cfg.uturn],
        cfg.min_depth, step_selection = STEP_SELECTIONS[cfg.step_selection]
    )
    counting = CountingTarget(target)
    state = KineticSamplers.init(Xoshiro(0), counting, alg, θ)
    return map(1:num_transitions) do _
        step = adapter isa StepSizeAdapter ? KineticSamplers.step_size(adapter) : h
        counting.num_grads[] = 0
        state, adapter, stats = KineticSamplers.transition(
            draws, counting, alg, inv_mass, step,
            cfg.min_micro_steps, state, adapter
        )
        (; state.θ, state.grad, state.logp, stats, adapter, counted_grads = counting.num_grads[])
    end
end

config(;
    max_error = 0.5, max_step_halvings = 5, max_depth = 10, min_micro_steps = 1,
    uturn = :endpoint, min_depth = 0, step_selection = :deterministic
) = (; max_error, max_step_halvings, max_depth, min_micro_steps, uturn, min_depth, step_selection)

scripted_draws(seed, d, num_transitions, cfg) =
    ScriptedDraws(
    randn(Xoshiro(seed), d, num_transitions),
    rand(Xoshiro(seed + 1), Bool, num_transitions * cfg.max_depth),
    rand(Xoshiro(seed + 2), num_transitions * (2 * 2^cfg.max_depth + cfg.max_depth))
)

@testset "iterative kernel" begin
    @testset "WALNUTS and WalnutsParams" begin
        alg = WALNUTS()
        @test (alg.max_error, alg.max_step_halvings, alg.max_depth) == (0.5, 5, 10)
        @test WALNUTS(; max_error = 0.25f0).max_error === 0.25f0
        @test_throws "max_error must be finite and positive" WALNUTS(; max_error = 0.0)
        @test_throws "max_error must be finite and positive" WALNUTS(; max_error = Inf)
        @test_throws "max_step_halvings must be at least 1" WALNUTS(; max_step_halvings = 0)
        @test_throws "max_depth must be at least 1" WALNUTS(; max_depth = 0)
        @test alg.uturn === GeneralizedUTurn()
        @test WALNUTS(; uturn = EndpointUTurn()).uturn === EndpointUTurn()
        @test alg.min_depth == 0
        @test_throws "min_depth must be between 0 and max_depth" WALNUTS(; min_depth = 11)
        @test alg.step_selection === DeterministicSelection()
        @test WALNUTS(; step_selection = RandomizedSelection()).step_selection ===
            RandomizedSelection()
        @test !KineticSamplers.record_failures(alg)
        @test KineticSamplers.record_failures(WALNUTS(; record_failures = true))
        @test_throws "record_failures must be a Bool" WALNUTS(; record_failures = 1)
        @test_throws MethodError WALNUTS(0.5, 5, 10)
        params = WalnutsParams(0.3, ones(2))
        @test (params.step_size, params.inverse_mass, params.min_micro_steps) == (0.3, ones(2), 1)
        @test_throws "step_size must be finite and positive" WalnutsParams(0.0, ones(2))
        @test_throws "min_micro_steps must be at least 1" WalnutsParams(
            0.3, ones(2);
            min_micro_steps = 0
        )
        M = ones(2)
        @test WalnutsParams(0.3, M, 2) === WalnutsParams(0.3, M; min_micro_steps = 2)
        @test WalnutsParams{Float64, Vector{Float64}, Int}(0.3, M, 2) ===
            WalnutsParams(0.3, M, 2)
        @test_throws "step_size must be finite and positive" WalnutsParams(0.0, ones(2), 1)
        @test_throws "min_micro_steps must be at least 1" WalnutsParams(0.3, ones(2), 0)
    end

    @testset "init checks the log density" begin
        @test_throws "must implement LogDensityProblems with gradients" KineticSamplers.init(
            Xoshiro(0), θ -> -sum(abs2, θ), WALNUTS(), zeros(2)
        )
        @test_throws DimensionMismatch KineticSamplers.init(Xoshiro(0), Funnel(3), WALNUTS(), zeros(2))
        state = KineticSamplers.init(Xoshiro(0), Funnel(3), WALNUTS(), [0.5, 1.0, -1.0])
        @test (state.logp, state.grad) == Funnel(3)([0.5, 1.0, -1.0])
    end

    configs = [
        ("defaults", config()),
        ("max_depth = 3", config(; max_depth = 3)),
        ("min_micro_steps = 2", config(; min_micro_steps = 2)),
        ("max_error = 0.05", config(; max_error = 0.05)),
        ("max_step_halvings = 2", config(; max_step_halvings = 2)),
        ("generalized U-turn", config(; uturn = :generalized)),
        ("generalized U-turn, max_depth = 3", config(; uturn = :generalized, max_depth = 3)),
        ("generalized U-turn, max_error = 0.05", config(; uturn = :generalized, max_error = 0.05)),
        ("min_depth = 3", config(; min_depth = 3)),
        ("generalized U-turn, min_depth = 2", config(; uturn = :generalized, min_depth = 2)),
        ("randomized", config(; step_selection = :randomized)),
        (
            "randomized, generalized U-turn, min_depth = 2, max_error = 0.05",
            config(; step_selection = :randomized, uturn = :generalized, min_depth = 2, max_error = 0.05),
        ),
    ]
    targets = [
        ("Gaussian", DiagonalGaussian(collect(range(1.0, 10.0; length = 5))), fill(0.5, 5), 0.8),
        ("funnel, d = 5", Funnel(5), [2.0, 0.1, -0.2, 0.3, 0.05], 0.6),
        ("funnel, d = 10", Funnel(10), vcat(-1.0, fill(0.2, 9)), 1.0),
    ]
    @testset "matches the reference: $tname, $cname, $(adapt ? "Adam" : "fixed step"), $source" for
        (tname, target, θ0, h) in targets, (cname, cfg) in configs, adapt in (false, true),
            source in (:scripted, :rng)
        num_transitions = 150
        d = length(θ0)
        inv_mass = ones(d)
        adapter = adapt ? StepSizeAdapter(h, KineticSamplers.walnutpie_step_size_rule()) :
            KineticSamplers.NoAdaptation()
        if source === :scripted
            draws_ref = scripted_draws(5, d, num_transitions, cfg)
            draws_kernel = scripted_draws(5, d, num_transitions, cfg)
        else
            draws_ref, draws_kernel = Xoshiro(5), Xoshiro(5)
        end
        expected = reference_chain(
            draws_ref, target, inv_mass, h, cfg, θ0, num_transitions,
            adapter
        )
        actual = kernel_chain(
            draws_kernel, target, inv_mass, h, cfg, θ0, num_transitions,
            adapter
        )
        @test all(a.θ == e.θ for (a, e) in zip(actual, expected))
        @test all(a.grad == e.grad for (a, e) in zip(actual, expected))
        @test all(a.logp == e.logp for (a, e) in zip(actual, expected))
        @test all(a.stats.depth == e.depth for (a, e) in zip(actual, expected))
        @test all(a.stats.selected_index == e.selected_index for (a, e) in zip(actual, expected))
        @test all(a.stats.num_macro_steps == e.num_macro_steps for (a, e) in zip(actual, expected))
        @test all(a.stats.num_grads == a.counted_grads for a in actual)
        if adapt
            @test all(
                a.adapter.log_step_size == e.adapter.log_step_size
                    for (a, e) in zip(actual, expected)
            )
        end
        if source === :scripted
            @test draws_kernel.used == draws_ref.used
        else
            @test rand(draws_kernel) == rand(draws_ref)
        end
    end

    @testset "low-rank inverse mass" begin
        d = 6
        rng = Xoshiro(3)
        stds = exp.(0.3 .* randn(rng, d))
        vecs = Matrix(qr(randn(rng, d, 2)).Q)
        vals = [9.0, 0.2]
        inv_mass = LowRankInverseMass(stds, vecs, vals)
        D = Diagonal(stds)
        dense = D * (I + vecs * Diagonal(vals .- 1) * vecs') * D
        factor = inv(D) * (I + vecs * Diagonal(vals .^ -0.5 .- 1) * vecs')

        @testset "operations agree with the dense matrix" begin
            ρ = randn(rng, d)
            @test KineticSamplers.velocity(inv_mass, ρ) ≈ dense * ρ
            @test KineticSamplers.logp_momentum(ρ, inv_mass) ≈ -0.5 * dot(ρ, dense * ρ)
            @test KineticSamplers.momentum(inv_mass, ρ) ≈ factor * ρ
            @test factor * factor' ≈ inv(dense)
            @test KineticSamplers.velocity(LowRankInverseMass(stds, vecs, ones(2)), ρ) ≈
                stds .^ 2 .* ρ
            @test_throws DimensionMismatch LowRankInverseMass(stds, vecs, ones(3))
            @test_throws DimensionMismatch LowRankInverseMass(stds[1:5], vecs, vals)
        end

        @testset "Float32 columns compute in Float32 and keep the kinetic energy" begin
            narrow = LowRankInverseMass(stds, Float32.(vecs), vals)
            ρ = randn(rng, d)
            v = KineticSamplers.velocity(narrow, ρ)
            @test eltype(v) == Float64
            @test v ≈ dense * ρ rtol = 1.0e-6
            @test KineticSamplers.velocity(narrow, -ρ) == -v
            @test KineticSamplers.mass_diagonal(narrow) ≈ diag(dense) rtol = 1.0e-6
            @test KineticSamplers.momentum(narrow, ρ) ≈ factor * ρ rtol = 1.0e-6
            z = randn(rng, d)
            p = KineticSamplers.momentum(narrow, z)
            @test dot(p, KineticSamplers.velocity(narrow, p)) ≈ dot(z, z) rtol = 1.0e-6
        end

        targets = [
            ("correlated Gaussian", CorrelatedGaussian(fill(0.3, d), 2 .* dense), 0.9),
            ("funnel", Funnel(d), 0.6),
        ]
        @testset "matches the reference with the dense matrix: $tname, $uturn" for
            (tname, target, h) in targets, uturn in (:endpoint, :generalized)
            cfg = config(; uturn)
            θ0 = [1.0, 0.1, -0.2, 0.3, 0.05, -0.1]
            expected = reference_chain(
                Xoshiro(5), target, dense, h, cfg, θ0, 100, KineticSamplers.NoAdaptation();
                momentum_factor = factor
            )
            actual = kernel_chain(
                Xoshiro(5), target, inv_mass, h, cfg, θ0, 100, KineticSamplers.NoAdaptation()
            )
            @test all(isapprox(a.θ, e.θ; rtol = 1.0e-6) for (a, e) in zip(actual, expected))
            @test all(a.stats.depth == e.depth for (a, e) in zip(actual, expected))
            @test all(
                a.stats.num_macro_steps == e.num_macro_steps for (a, e) in zip(actual, expected)
            )
        end

        @testset "samples a correlated Gaussian" begin
            cov = 4 .* dense
            target = CorrelatedGaussian(fill(1.0, d), cov)
            alg = WALNUTS(; uturn = GeneralizedUTurn())
            _, trace = KineticSamplers.run(
                Xoshiro(11), target, alg, WalnutsParams(0.5, inv_mass),
                KineticSamplers.init(Xoshiro(0), target, alg, zeros(d)), 4000
            )
            draws = permutedims(trace.positions[:, 201:end])
            for k in 1:d
                x = draws[:, k]
                @test abs(mean(x) - 1.0) < 4 * mcse(x)
                @test abs(std(x) - sqrt(cov[k, k])) < 4 * mcse(x; kind = std)
            end
        end
    end

    @testset "isokinetic dynamics" begin
        @test WALNUTS().dynamics === EuclideanDynamics()
        @test WALNUTS(; dynamics = IsokineticDynamics()).dynamics === IsokineticDynamics()
        alg = WALNUTS(; dynamics = IsokineticDynamics())
        @test_throws "isokinetic dynamics need at least 2 dimensions" KineticSamplers.kernel_step(
            Xoshiro(1), DiagonalGaussian([1.0]), alg, WalnutsParams(0.5, [1.0]),
            KineticSamplers.init(Xoshiro(0), DiagonalGaussian([1.0]), alg, [0.0])
        )
    end

    d_iso = 6
    B_iso = randn(Xoshiro(12), d_iso, d_iso)
    cov_iso = B_iso * B_iso' ./ d_iso + 0.1I
    low_rank_iso = LowRankInverseMass(
        sqrt.(diag(cov_iso)), Matrix(qr(randn(Xoshiro(13), d_iso, 2)).Q), [3.0, 0.5]
    )
    iso_cases = [
        ("generalized U-turn", WALNUTS(; dynamics = IsokineticDynamics()), diag(cov_iso)),
        ("endpoint U-turn", WALNUTS(; dynamics = IsokineticDynamics(), uturn = EndpointUTurn()), diag(cov_iso)),
        (
            "randomized step selection",
            WALNUTS(; dynamics = IsokineticDynamics(), step_selection = RandomizedSelection()), diag(cov_iso),
        ),
        ("step halvings", WALNUTS(; dynamics = IsokineticDynamics(), max_error = 0.05), diag(cov_iso)),
        ("low-rank inverse mass", WALNUTS(; dynamics = IsokineticDynamics()), low_rank_iso),
    ]
    @testset "isokinetic dynamics sample a correlated Gaussian: $name" for (name, alg, inv_mass) in
        iso_cases
        target = CorrelatedGaussian(fill(1.0, d_iso), cov_iso)
        params = WalnutsParams(0.5 * sqrt(d_iso), inv_mass)
        _, trace = KineticSamplers.run(
            Xoshiro(14), target, alg, params, KineticSamplers.init(Xoshiro(0), target, alg, zeros(d_iso)),
            20_000
        )
        for k in 1:d_iso
            x = trace.positions[k, 1001:end]
            @test abs((mean(x) - 1) / mcse(x)) < 5
            @test abs((mean(abs2, x .- 1) - cov_iso[k, k]) / mcse(abs2.(x .- 1))) < 5
        end
    end

    @testset "configurations reach each kind of stop" begin
        θ0 = [2.0, 0.1, -0.2, 0.3, 0.05]
        shallow = kernel_chain(
            Xoshiro(1), Funnel(5), ones(5), 0.6, config(; max_depth = 3), θ0,
            300, KineticSamplers.NoAdaptation()
        )
        @test any(a.stats.depth == 3 for a in shallow)
        tight = kernel_chain(
            Xoshiro(1), Funnel(5), ones(5), 0.6,
            config(; max_error = 0.05, max_step_halvings = 2), θ0, 300,
            KineticSamplers.NoAdaptation()
        )
        @test any(a.stats.leaf_failed for a in tight)
        @test any(!a.stats.leaf_failed for a in tight)
    end

    @testset "KineticSamplers.run equals repeated KineticSamplers.kernel_step" begin
        θ0 = [2.0, 0.1, -0.2, 0.3, 0.05]
        alg = WALNUTS()
        params = WalnutsParams(0.6, ones(5); min_micro_steps = 2)
        stepped = KineticSamplers.init(Xoshiro(0), Funnel(5), alg, θ0)
        rng = Xoshiro(4)
        infos = map(1:40) do _
            stepped, info = KineticSamplers.kernel_step(rng, Funnel(5), alg, params, stepped)
            (; stepped.θ, info)
        end
        state, trace = KineticSamplers.run(
            Xoshiro(4), Funnel(5), alg, params,
            KineticSamplers.init(Xoshiro(0), Funnel(5), alg, θ0), 40
        )
        @test trace.positions == reduce(hcat, [s.θ for s in infos])
        @test trace.logp == map(eachcol(trace.positions)) do θ
            LogDensityProblems.logdensity(Funnel(5), θ)
        end
        for name in keys(infos[1].info)
            @test getfield(trace, name) == [getfield(s.info, name) for s in infos]
        end
        @test state.θ == stepped.θ
    end

    @testset "record_failures" begin
        target = SteppedGaussian(3, 50.0)
        params = WalnutsParams(0.4, ones(3))
        state = KineticSamplers.init(Xoshiro(0), target, WALNUTS(), zeros(3))
        _, plain = KineticSamplers.run(Xoshiro(6), target, WALNUTS(), params, state, 200)
        alg = WALNUTS(; record_failures = true)
        _, trace = KineticSamplers.run(Xoshiro(6), target, alg, params, state, 200)
        @test !haskey(plain, :failure_θ)
        for name in keys(plain)
            @test getfield(trace, name) == getfield(plain, name)
        end
        failed = trace.leaf_failed
        @test 0 < count(failed) < 200
        @test all(isnan, trace.failure_θ[:, .!failed])
        @test all(isnan, trace.failure_ρ[:, .!failed])
        @test all(isnan, trace.failure_step[.!failed])
        @test all(abs.(trace.failure_step[failed]) .== 0.4)
        replays = map(findall(failed)) do i
            θ, ρ = trace.failure_θ[:, i], trace.failure_ρ[:, i]
            KineticSamplers.replay_failure(target, alg, params, θ, ρ, trace.failure_step[i])
        end
        @test !any(r.ok for r in replays)
        @test all(r.num_steps == [1, 2, 4, 8, 16] for r in replays)
        @test any(all(>(alg.max_error), abs.(r.energy_change)) for r in replays)

        adapt = WalnutsAdaptation(40; opening = 10)
        _, adapt_trace = KineticSamplers.run(
            Xoshiro(6), target, adapt, alg, KineticSamplers.init(Xoshiro(0), target, adapt, alg, zeros(3)), 40
        )
        @test size(adapt_trace.failure_θ) == (3, 40)
        @test_throws "replay_failure needs step_selection = DeterministicSelection()" KineticSamplers.replay_failure(
            target, WALNUTS(; step_selection = RandomizedSelection()), params, zeros(3), ones(3), 0.4
        )
    end

    @testset "arbitrary axes" begin
        scales = collect(range(1.0, 3.0; length = 5))
        cfg = config()
        plain = kernel_chain(
            Xoshiro(9), DiagonalGaussian(scales), ones(5), 0.7, cfg, zeros(5),
            50, KineticSamplers.NoAdaptation()
        )
        offset(v) = OffsetArray(v, -2:2)
        shifted = kernel_chain(
            Xoshiro(9), DiagonalGaussian(offset(scales)), offset(ones(5)), 0.7,
            cfg, offset(zeros(5)), 50, KineticSamplers.NoAdaptation()
        )
        @test all(axes(s.θ) == (-2:2,) && axes(s.grad) == (-2:2,) for s in shifted)
        @test all(parent(s.θ) == p.θ for (s, p) in zip(shifted, plain))

        state = KineticSamplers.init(Xoshiro(0), DiagonalGaussian(scales), WALNUTS(), zeros(5))
        @test_throws DimensionMismatch KineticSamplers.kernel_step(
            Xoshiro(1), DiagonalGaussian(scales), WALNUTS(),
            WalnutsParams(0.7, ones(4)), state
        )
    end
end

@testset "parameters copied with fields replaced" begin
    params = WalnutsParams(0.5, ones(3); min_micro_steps = 2)
    inverse_mass = LowRankInverseMass(ones(3), zeros(3, 0), zeros(0))
    changed = WalnutsParams(params; step_size = 0.25, inverse_mass)
    @test changed.step_size == 0.25
    @test changed.inverse_mass === inverse_mass
    @test changed.min_micro_steps == 2
    @test params.inverse_mass == ones(3)
    @test_throws MethodError WalnutsParams(params; trajectory_length = 1.0)
    isokinetic = KineticSamplers.IsokineticParams(0.1, 2.0, ones(3), 4)
    longer = KineticSamplers.IsokineticParams(isokinetic; trajectory_length = 3.0)
    @test longer.trajectory_length == 3.0
    @test longer.substeps == 4
end
