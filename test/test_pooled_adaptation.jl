using KineticSamplers: MAMS, MCLMC
using ADTypes: AutoForwardDiff, AutoReactant
using LinearAlgebra: eigmax
using Statistics: quantile
using OffsetArrays: OffsetArray
using Random: MersenneTwister

struct AdjustedTestSampler <: KineticSamplers.AbstractKineticAlgorithm end
struct UnadjustedTestSampler <: KineticSamplers.AbstractKineticAlgorithm end
KineticSamplers.metropolis_adjusted(::UnadjustedTestSampler) = false
KineticSamplers.step_size_target(::AdjustedTestSampler) = 0.7
KineticSamplers.step_size_target(::UnadjustedTestSampler) = 1.0e-3

# Samplers without the methods of the window or the curvature cap.
struct WindowedTestSampler <: KineticSamplers.AbstractKineticAlgorithm end
struct CappedTestSampler <: KineticSamplers.AbstractKineticAlgorithm end
KineticSamplers.metropolis_adjusted(::CappedTestSampler) = false
KineticSamplers.has_window(adapt::KineticSamplers.PooledAdaptation, ::WindowedTestSampler) = true
KineticSamplers.has_window(adapt::KineticSamplers.PooledAdaptation, ::CappedTestSampler) = false
KineticSamplers.step_size_target(::WindowedTestSampler) = 0.8
KineticSamplers.step_size_target(::CappedTestSampler) = 2.6e-4

@testset "pooled adaptation" begin
    @testset "the store keeps or drops a record's chains together: K = $K" for K in (1, 4)
        ha = scheduled_history(
            10_000; min_draws = 12, max_fit_draws = 24, capacity = 32
        )
        n = 300
        expected = thinned_store(
            n, trues(n); discard = ha.discard, min_draws = cld(ha.min_draws, K),
            capacity = ha.capacity ÷ K
        )
        store = KineticSamplers.PooledMassStore(zeros(2, K))
        agree = map(1:n) do r
            # Each position records its record number and chain.
            Θ = [fill(Float64(r), 1, K); reshape(collect(1.0:K), 1, K)]
            KineticSamplers.observe!(store, ha, Θ, -Θ)
            records, stride = expected[r]
            held = KineticSamplers.held_records(store)
            store.records == records && store.stride == stride && held.draws == -held.grads &&
                all(k -> held.draws[:, :, k] == [records'; fill(k, 1, length(records))], 1:K)
        end
        @test all(agree)
        # The store holds one slot per record it can hold, and its records fill distinct slots.
        @test size(store.positions) == (2, KineticSamplers.store_capacity(ha, K) * K)
        @test allunique(store.slots)
        @test_throws "a record of 3 chains for a store of $K" KineticSamplers.observe!(
            store, ha, zeros(2, 3), zeros(2, 3)
        )
    end

    @testset "Float32 records give a Float64 fit close to that of Float64 records" begin
        d32, K32 = 6, 4
        ha = scheduled_history(1000; max_rank = 4, max_wide = 2, min_draws = 12, max_fit_draws = 48)
        narrow = scheduled_history(
            1000; max_rank = 4, max_wide = 2, min_draws = 12, max_fit_draws = 48,
            store_eltype = Float32
        )
        @test KineticSamplers.store_eltype(narrow, Float64) === Float32
        @test KineticSamplers.store_eltype(ha, Float64) === Float64
        # A Gaussian whose covariance has eigenvalues far from the cutoffs of the fit.
        Q = Matrix(qr(randn(Xoshiro(6), d32, d32)).Q)
        λ = [0.01, 0.01, 1, 1, 100, 100]
        draws = [Q * (sqrt.(λ) .* randn(Xoshiro(r), d32, K32)) for r in 1:40]
        precision = Q * Diagonal(1 ./ λ) * Q'
        θ = zeros(d32)
        fits = map((ha, narrow)) do mass
            store = KineticSamplers.PooledMassStore(zeros(d32, K32), KineticSamplers.store_eltype(mass, Float64))
            for X in draws
                KineticSamplers.observe!(store, mass, X, -precision * X)
            end
            previous = KineticSamplers.initial_low_rank(mass, ones(d32), θ)
            stiff = KineticSamplers.initial_stiff_summary(mass.stiff, previous)
            held = KineticSamplers.held_records(store)
            fit = KineticSamplers.fit_draws(mass, held.draws, held.grads, previous, 500, stiff)
            first(fit), store
        end
        (wide_fit, wide_store), (narrow_fit, narrow_store) = fits
        @test eltype(narrow_store.positions) === Float32
        @test eltype(narrow_fit.stds) === eltype(narrow_fit.vals) === Float64
        @test narrow_fit.stds ≈ wide_fit.stds rtol = 1.0e-5
        @test narrow_fit.vals ≈ wide_fit.vals rtol = 1.0e-3
        @test count(!isone, wide_fit.vals) > 0
        @test eltype(KineticSamplers.record_positions(narrow_store, 10)) === Float64
        @test_throws "store_eltype must be nothing or a floating-point type, got Int64" KineticSamplers.HistoryMassAdaptation(;
            store_eltype = Int
        )
        @test_throws "store_eltype = Float32 sets the element type of the records of a PooledAdaptation" KineticSamplers.fresh_mass(
            narrow, θ, ones(d32)
        )
    end

    @testset "HistoryMassAdaptation fits draws and gradients of evenly spaced steps" begin
        d6, steps6, chains6 = 6, 30, 2
        mass = scheduled_history(1000; max_rank = 4, max_wide = 2, min_draws = 12, max_fit_draws = 24)
        rotation = Matrix(qr(randn(Xoshiro(7), d6, d6)).Q)
        λ = [0.01, 0.1, 1, 1, 10, 100]
        X = rotation * (sqrt.(λ) .* randn(Xoshiro(8), d6, steps6 * chains6))
        draws = reshape(X, d6, steps6, chains6)
        grads = reshape(-(rotation * Diagonal(1 ./ λ) * rotation') * X, d6, steps6, chains6)
        previous = KineticSamplers.init_inverse_mass(mass, ones(d6))
        fit(draws, grads) =
            KineticSamplers.fit_inverse_mass!!(mass, nothing, (; draws, grads), previous)
        spaced = KineticSamplers.fit_selection(steps6, mass.max_fit_draws ÷ chains6)
        full = fit(draws, grads)
        @test count(!isone, full.inverse_mass.vals) > 0
        @test length(spaced) == 12 && extrema(spaced) == (1, 30)
        low_rank, _ = KineticSamplers.fit_draws(
            mass, draws[:, spaced, :], grads[:, spaced, :], previous.inverse_mass, 500, previous.stiff
        )
        @test KineticSamplers.leaves(full.inverse_mass) == KineticSamplers.leaves(low_rank)
        @test all(r -> r.storage.discard == mass.discard, KineticSamplers.recorders(mass, MCLMC()))
        @test fit(draws[:, 1:5, :], grads[:, 1:5, :]) === previous
        # Wrappers give the fit of the plain arrays; other axes than 1-based throw.
        for wrap in (x -> view(x, :, :, :), x -> PermutedDimsArray(permutedims(x, (1, 3, 2)), (1, 3, 2)))
            @test KineticSamplers.leaves(fit(wrap(draws), wrap(grads))) == KineticSamplers.leaves(full)
        end
        @test_throws "offset arrays are not supported" fit(OffsetArray(draws, 0, -1, 0), OffsetArray(grads, 0, -1, 0))
        @test_throws "draws must be d × steps × K, got an array of size (6, 60)" fit(X, X)
        @test_throws "draws (6, 30, 2) and gradients (6, 29, 2) differ" fit(
            draws, grads[:, 2:end, :]
        )
        @test_throws "fewer than one per chain for 30 chains" fit(zeros(d6, 2, 30), zeros(d6, 2, 30))
    end

    @testset "an InverseMassTuner fits what its recording holds" begin
        target = CorrelatedGaussian(zeros(3), Diagonal([0.1, 1.0, 20.0]))
        mass = KineticSamplers.HistoryMassAdaptation(; record_every = 10, min_draws = 12)
        kernel = KineticSamplers.KineticKernel(
            MCLMC(), KineticSamplers.IsokineticParams(0.3, 1.5, ones(3))
        )
        generators = Xoshiro.(1:2)
        state = KineticSamplers.init(generators, target, kernel, randn(Xoshiro(3), 3, 2))
        tuner = KineticSamplers.InverseMassTuner(mass, kernel)
        start = KineticSamplers.init_inverse_mass(mass, ones(3))
        mass_leaves(x) = KineticSamplers.leaves(x)
        started = KineticSamplers.init_inverse_mass(kernel, tuner, target)
        @test mass_leaves(started.params.inverse_mass) == mass_leaves(start.inverse_mass)
        @test started.params.step_size == 0.3
        run(n) = KineticSamplers.run!(
            generators, target, kernel, state, n; record = (;), block = 10, tuner.recording
        )
        # The newer 5 of 10 steps of 2 chains are fewer than 12 draws.
        run(100)
        unfitted = KineticSamplers.fit_inverse_mass!!(kernel, tuner, target)
        @test mass_leaves(unfitted.params.inverse_mass) == mass_leaves(start.inverse_mass)
        run(900)
        expected = KineticSamplers.fit_inverse_mass!!(
            mass, target, KineticSamplers.recorded(tuner.recording), start
        )
        refit = KineticSamplers.fit_inverse_mass!!(kernel, tuner, target)
        @test refit.alg === kernel.alg
        @test refit.params.step_size == 0.3 && refit.params.trajectory_length == 1.5
        fitted = refit.params.inverse_mass
        @test mass_leaves(fitted) == mass_leaves(expected.inverse_mass) != mass_leaves(start.inverse_mass)
    end

    d, K = 8, 4
    Q = Matrix(qr(randn(Xoshiro(4), d, d)).Q)
    Σ = Q * Diagonal(exp.(range(log(0.05), log(20.0); length = d))) * Q'
    ℓ = CorrelatedGaussian(zeros(d), Σ)
    Θ = randn(Xoshiro(5), d, K)
    rngs() = [Xoshiro(100 + k) for k in 1:K]
    chains_at(alg, Θ) = KineticSamplers.init_state(rngs(), ℓ, alg, Θ)

    @testset "warmup fits the covariance and reaches the target: $name" for (name, alg, steps) in [
            ("MCLMC", MCLMC(), 10_000), ("MAMS", MAMS(), 1000),
        ]
        adapt = KineticSamplers.PooledAdaptation(steps)
        phases, infos = Symbol[], []
        hook(info) = (push!(phases, info.phase); push!(infos, info))
        r = rngs()
        chains, params, history = pooled_warmup(r, ℓ, adapt, alg, Θ; each_block = hook)
        @test count(==(:adaptation), phases) == length(history.step_size)
        @test [info.steps for info in infos if info.phase === :adaptation] == history.steps
        n = KineticSamplers.block_length(adapt, alg)
        @test history.steps == n .* eachindex(history.steps)
        uncapped = isnothing(history.curvature) ? params.step_size : history.curvature.step_size
        nwindow = ceil(Int, KineticSamplers.window_length(adapt) * max(1, uncapped / params.step_size))
        @test last(info.steps for info in infos if info.phase === :window) ==
            only(history.windows).steps == cld(nwindow, n) * n
        @test count(==(:window), phases) > 0
        @test (count(==(:final), phases) > 0) == (alg isa MAMS)
        @test count(history.refit) == length(adapt.refits)
        @test params.trajectory_length == history.trajectory_length > 0
        @test history.trajectory_length == only(history.windows).trajectory_length
        # The generalized eigenvalues of the covariance and the inverse mass.
        ratios = eigvals(Symmetric(Σ), Symmetric(dense_inverse_mass(params.inverse_mass)))
        @test all(x -> 0.5 < x < 2, ratios)
        chains, trace = run_chains(r, ℓ, alg, params, chains, 2000)
        if alg isa MCLMC
            ξ = mean(abs2, trace.energy_error) / d
            @test 1 / 3 < ξ / 2.6e-4 < 3
        else
            @test abs(mean(trace.accept_prob) - 0.9) < 0.05
        end
    end

    @testset "refits restart the chains and keep the columns" begin
        alg = MCLMC()
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        counting = FreezingTarget(KineticSamplers.Target(ℓ))
        _, _, history =
            pooled_warmup(rngs(), KineticSamplers.Target(counting), adapt, alg, Θ)
        @test length(counting.starts) == 1 + count(history.refit)
        @test history.windows == ()

        r = rngs()
        chains = KineticSamplers.init_state(r, ℓ, alg, Θ)
        pstate = KineticSamplers.init(adapt, alg, chains)
        columns = size(KineticSamplers.fitted_mass(pstate.fit).vecs)
        while pstate.steps < adapt.num_warmup
            params = KineticSamplers.current_parameters(adapt, pstate)
            from = Array(chains.θ)
            chains, trace = run_chains(r, ℓ, alg, params, chains, 10)
            restart = KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, trace)
            @test isnothing(restart) == !last(pstate.history).refit
            if last(pstate.history).refit
                @test restart == axes(Θ, 2)
                @test size(KineticSamplers.fitted_mass(pstate.fit).vecs) == columns
                @test length(pstate.step_size.log_step_sizes) == 1
            end
        end
        @test count(record -> record.refit, pstate.history) == length(adapt.refits)
    end

    @testset "init_adaptation fixes the adapter's types: $name" for (name, alg) in
        (("MCLMC", MCLMC()), ("MAMS", MAMS()))
        r = rngs()
        kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(0.5, sqrt(d), ones(d)))
        state = KineticSamplers.init(r, ℓ, kernel, Θ)
        adapt = KineticSamplers.PooledAdaptation(1000; block = 10, window = 100)
        adapter = KineticSamplers.init_adaptation(r, ℓ, kernel, adapt, state)
        T = typeof(adapter)
        @test [name for name in fieldnames(T) if !isconcretetype(fieldtype(T, name))] ==
            [:fit, :last_fit, :window_record]
        @test @inferred(KineticSamplers.step_warmup!(r, adapter, state, ℓ)) === adapter.kernel
        @test @inferred(KineticSamplers.getstats(adapter)).block == 1
        KineticSamplers.warmup!(r, adapter, state, ℓ)
        @test any(KineticSamplers.warmup_history(adapter).refit)
        @test typeof(KineticSamplers.to_host(adapter)) == typeof(adapter)
    end

    @testset "EnergyNewton reaches the target from any start" begin
        alg = MCLMC()
        adapt = KineticSamplers.PooledAdaptation(1000; refits = ())
        n = 50
        adapted = map((0.05, 20.0)) do h
            r = rngs()
            chains = KineticSamplers.init_state(r, ℓ, alg, Θ)
            pstate = KineticSamplers.init(adapt, alg, chains; step_size = h)
            for _ in 1:60
                params = KineticSamplers.current_parameters(adapt, pstate)
                from = Array(chains.θ)
                chains, trace = run_chains(r, ℓ, alg, params, chains, n)
                KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, trace)
            end
            final = KineticSamplers.adapted_step_size(pstate.step_size)
            history = KineticSamplers.warmup_history(pstate)
            @test all(x -> abs(x / final - 1) < 0.25, history.step_size[15:end])
            @test abs(mean(filter(isfinite, history.error[31:end]))) < 0.5
            final
        end
        @test adapted[1] ≈ adapted[2] rtol = 0.1
    end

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
        @test_throws "EnergyNewton adapts the step size of MCLMC only" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(
                1000; refits = (),
                step_size_rule = KineticSamplers.EnergyNewton()
            ),
            MAMS(), chains_at(MAMS(), Θ)
        )
        @test_throws "max_factor must be greater than 1" KineticSamplers.EnergyNewton(;
            max_factor = 1
        )
        @test_throws "stuck_shrink must be at least divergence_shrink" KineticSamplers.EnergyNewton(;
            stuck_shrink = 1.1
        )
    end

    @testset "tune!! follows the warmup's step sizes: $(nameof(typeof(alg)))" for (alg, params, kw) in [
            (WALNUTS(), WalnutsParams(0.3, ones(6)), (;)),
            (MCLMC(), KineticSamplers.IsokineticParams(0.3, sqrt(6), ones(6)), (; curvature_cap = false)),
        ]
        n = 10
        target = DiagonalGaussian(collect(range(0.5, 2.0; length = 6)))
        generators = [Xoshiro(i) for i in 1:K]
        kernel = KineticSamplers.KineticKernel(alg, params)
        state = KineticSamplers.init(generators, target, kernel, randn(Xoshiro(9), 6, K))
        adapt = KineticSamplers.PooledAdaptation(400; block = n, refits = (), window = 0, kw...)
        adapter = KineticSamplers.init_adaptation(
            generators, target, kernel, adapt, state;
            record = (; stats = KineticSamplers.RecordStats(; storage = KineticSamplers.Host())),
        )
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(generators, adapter, state, target)
        end
        history = KineticSamplers.warmup_history(adapter)
        stats = KineticSamplers.recorded(adapter).adaptation.stats
        # The warmup restarts its rule when the burn-in ends.
        tuner = KineticSamplers.StepSizeTuner(alg, history.step_size[1])
        replayed = map(eachindex(history.step_size)) do b
            if b > 1 && history.burn_in[b - 1] && !history.burn_in[b]
                tuner = KineticSamplers.StepSizeTuner(alg, history.step_size[b])
            end
            block_stats = map(x -> x[(b - 1) * n .+ (1:n), :], stats)
            tuned = KineticSamplers.tune!!(kernel, tuner, block_stats)
            @test tuned.params.inverse_mass === kernel.params.inverse_mass
            tuned.params.step_size
        end
        @test replayed[begin:(end - 1)] == history.step_size[(begin + 1):end]
        @test KineticSamplers.adapted_step_size(tuner) == kernel.params.step_size
        start = KineticSamplers.KineticKernel(alg, params)
        adapted = KineticSamplers.adapted_step_size(start, tuner)
        @test adapted.params.step_size == kernel.params.step_size
        @test adapted.params.inverse_mass === params.inverse_mass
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

    @testset "StepSizeTuner targets" begin
        @test KineticSamplers.StepSizeTuner(WALNUTS(), 0.1).target == 0.8
        @test KineticSamplers.StepSizeTuner(MCLMC(), 0.1).target == 2.6e-4
        @test KineticSamplers.StepSizeTuner(MAMS(), 0.1, 0.7).target == 0.7
        @test KineticSamplers.StepSizeTuner(MCLMC(), 0.1, 1.0e-3).target == 1.0e-3
        @test_throws "EnergyNewton adapts the step size of MCLMC only" KineticSamplers.StepSizeTuner(
            MAMS(), 0.1; rule = KineticSamplers.EnergyNewton()
        )
    end

    @testset "run! records a window as the warmup does: $(nameof(typeof(alg)))" for (alg, window) in [
            (MCLMC(), (; refit_window = 100)), (MAMS(), (;)),
        ]
        n = 10
        target = DiagonalGaussian(collect(range(0.5, 2.0; length = 6)))
        generators = [Xoshiro(i) for i in 1:K]
        kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(0.3, sqrt(6), ones(6)))
        state = KineticSamplers.init(generators, target, kernel, randn(Xoshiro(9), 6, K))
        adapt = KineticSamplers.PooledAdaptation(3000; block = n, window = 200, window_iterations = 2, window...)
        adapter = KineticSamplers.init_adaptation(generators, target, kernel, adapt, state)
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            next = first(adapter.schedule)
            if isnothing(saved) && KineticSamplers.in_window(next)
                saved = (copy.(generators), copy(state), kernel, next.length)
            end
            kernel = KineticSamplers.step_warmup!(generators, adapter, state, target)
        end
        history = KineticSamplers.warmup_history(adapter)
        # MCLMC's first window is a refit window of the adaptation, MAMS's the first of the window stage.
        estimate = alg isa MCLMC ? first(history.refit_windows).estimate :
            first(history.windows).trajectory_length
        window_rngs, window_state, window_kernel, window_steps = saved
        tuner_rngs, tuner_state = copy.(window_rngs), copy(window_state)
        rule = KineticSamplers.trajectory_rule(adapt, alg)
        params = KineticSamplers.to_host(window_kernel).params
        record = KineticSamplers.recorders(rule, alg, params, Array(window_state.θ))
        recorded = KineticSamplers.run!(
            window_rngs, target, window_kernel, window_state, window_steps; record, block = n
        )
        fit = KineticSamplers.fit_trajectory_length(
            rule, alg, recorded, params
        )
        @test fit.trajectory_length == estimate
        tuner = KineticSamplers.TrajectoryTuner(rule, window_kernel, tuner_state)
        KineticSamplers.run!(
            tuner_rngs, target, window_kernel, tuner_state, window_steps;
            record = (;), tuner.recording, block = n
        )
        fitted = KineticSamplers.fit_trajectory_length!!(window_kernel, tuner)
        @test fitted.params.trajectory_length == estimate
        @test fitted.params.step_size == window_kernel.params.step_size
        @test only(tuner.reported) == Base.structdiff(fit, NamedTuple{(:trajectory_length,)})
    end

    @testset "a TrajectoryTuner needs a trajectory length" begin
        target = DiagonalGaussian([1.0, 2.0])
        kernel = KineticSamplers.KineticKernel(WALNUTS(), WalnutsParams(0.3, ones(2)))
        state = KineticSamplers.init([Xoshiro(1)], target, kernel, randn(Xoshiro(2), 2, 1))
        @test_throws "the parameters of WALNUTS have no trajectory length" KineticSamplers.TrajectoryTuner(
            KineticSamplers.AutocorrelationTrajectory(), kernel, state
        )
    end

    @testset "records follow every block until the first fit, then are a record length apart: $(nameof(typeof(alg)))" for (alg, block, length, steps) in [
            (MCLMC(), 10, 40.0, 2000), (MAMS(), 1, 20.0, 200),
        ]
        for record_length in (nothing, length)
            mass = KineticSamplers.HistoryMassAdaptation(; max_rank = 100, max_wide = 80, min_draws = 4)
            adapt = KineticSamplers.PooledAdaptation(
                steps; block, record_length, record_steps = 1, mass, window = 0,
                curvature_cap = false
            )
            _, _, history = pooled_warmup(rngs(), ℓ, adapt, alg, Θ)
            spacing = something(record_length, sqrt(d))
            last_refit = adapt.refits[end] * adapt.num_warmup
            since = 0.0
            burn_in = history.burn_in
            first_fit = something(findfirst(history.refit), lastindex(history.refit) + 1)
            expected = map(eachindex(history.step_size)) do b
                since += block * history.step_size[b] * (alg isa MCLMC ? 1 : adapt.trajectory_steps)
                record = !burn_in[b] && history.restarted[b] == 0 &&
                    history.steps[b] <= last_refit && (b <= first_fit || since >= spacing)
                record && (since = 0.0)
                # The burn-in ends after its last block.
                burn_in[b] && (b == lastindex(burn_in) || !burn_in[b + 1]) && (since = 0.0)
                record
            end
            @test history.record == expected
            @test first_fit <= lastindex(history.refit)
            @test all(history.record[(findlast(history.burn_in) + 1):first_fit])
            isnothing(record_length) ||
                @test !all(history.record[history.steps .<= last_refit])
        end
    end

    @testset "stuck chains restart at chains that move" begin
        @test KineticSamplers.unmoved_chains([1.0 2.0; 3.0 4.0], [1.0 5.0; 3.0 4.0]) ==
            [true, false]
        @test_throws DimensionMismatch KineticSamplers.unmoved_chains(zeros(2, 3), zeros(2, 2))
        @test KineticSamplers.restart_sources([false, true, true, false, true]) == [1, 1, 4, 4, 1]
        @test KineticSamplers.restart_sources([true, true]) == [1, 2]
        @test KineticSamplers.restart_sources([false, false]) == [1, 2]

        alg = MCLMC()
        adapt = KineticSamplers.PooledAdaptation(1000; refits = ())
        r = rngs()
        chains = KineticSamplers.init_state(r, ℓ, alg, Θ)
        pstate = KineticSamplers.init(adapt, alg, chains; step_size = 0.05)
        chains, trace =
            run_chains(
            r, ℓ, alg, KineticSamplers.current_parameters(adapt, pstate),
            chains, 10
        )
        @test !any(trace.diverged)
        # Chain 2 ends where it started, having diverged on every step.
        from = copy(chains.θ)
        from[:, [1, 3, 4]] .+= 1
        stuck_trace = merge(trace, (; diverged = copy(trace.diverged)))
        stuck_trace.diverged[:, 2] .= true
        target = KineticSamplers.burn_in_target(adapt, alg)
        moving = (; energy_error = trace.energy_error[:, [1, 3, 4]], diverged = falses(10, 3))
        expected, _ = KineticSamplers.update_block(pstate.step_size, alg, moving, d, target)
        pooled, _ =
            KineticSamplers.update_block(pstate.step_size, alg, stuck_trace, d, target)
        @test last(pooled.log_step_sizes) < last(expected.log_step_sizes)
        restart = KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, stuck_trace)
        @test restart == [1, 1, 3, 4]
        @test pstate.step_size.log_step_sizes == expected.log_step_sizes
        @test KineticSamplers.warmup_history(pstate).restarted == [1]
        @test only(KineticSamplers.warmup_history(pstate).divergent) == 0.25

        # A block after which stuck chains restart stores no record.
        pstate = KineticSamplers.init(adapt, alg, chains; step_size = 0.05)
        pstate.burn_in = false
        pstate.since_record = Inf
        restart = KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, stuck_trace)
        @test restart == [1, 1, 3, 4]
        @test KineticSamplers.warmup_history(pstate).record == [false]
        @test isempty(pstate.store.records)
        KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(chains.θ .+ 1, chains.θ), chains, trace)
        @test KineticSamplers.warmup_history(pstate).record == [false, true]
        @test length(pstate.store.records) == 1
        # Without refits only the curvature cap reads the records, and it reads the positions.
        @test KineticSamplers.record_positions(pstate.store, K) == chains.θ
        @test isempty(pstate.store.grads)

        # With every chain stuck, the step size shrinks by `stuck_shrink`, no chain restarts,
        # and the burn-in goes on past its limit.
        pstate = KineticSamplers.init(adapt, alg, chains; step_size = 0.05)
        pstate.steps = 10 * KineticSamplers.burn_in_limit(adapt)
        restart = KineticSamplers.observe_block!(
            pstate, adapt, trues(K), chains, merge(trace, (; diverged = trues(10, K)))
        )
        @test isnothing(restart)
        @test last(pstate.step_size.log_step_sizes) ≈ first(pstate.step_size.log_step_sizes) - log(4)
        @test KineticSamplers.warmup_history(pstate).restarted == [0]
        @test pstate.burn_in && isempty(pstate.burn_in_logp)
        KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(chains.θ .+ 1, chains.θ), chains, trace)
        @test !pstate.burn_in

        # Over blocks of 4 steps, a chain is stuck once it has not moved for 12.
        pstate = KineticSamplers.init(adapt, alg, chains; step_size = 0.05)
        chains, trace =
            run_chains(
            r, ℓ, alg, KineticSamplers.current_parameters(adapt, pstate),
            chains, 4
        )
        from = copy(chains.θ)
        from[:, [1, 3, 4]] .+= 1
        @test isnothing(KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, trace))
        @test isnothing(KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, trace))
        @test pstate.unmoved == [0, 8, 0, 0]
        restart = KineticSamplers.observe_block!(pstate, adapt, KineticSamplers.unmoved_chains(from, chains.θ), chains, trace)
        @test restart == [1, 1, 3, 4]
        @test KineticSamplers.warmup_history(pstate).restarted == [0, 0, 1]
        @test pstate.unmoved == zeros(Int, K)
    end

    @testset "a warmup restarts stuck chains and warns after the burn-in" begin
        alg = MCLMC()
        adapt = KineticSamplers.PooledAdaptation(2000; block = 10, window = 0)
        freezing = FreezingTarget(KineticSamplers.Target(ℓ); frozen = 3)
        starts = freezing.starts
        _, _, history = @test_logs pooled_warmup(
            rngs(), KineticSamplers.Target(freezing), adapt, alg, Θ; check = false
        )
        @test history.restarted[1:3] == [1, 1, 1]
        @test all(history.burn_in[1:3])
        @test !any(history.restarted[4:end] .> 0)
        @test all(Θ -> Θ[:, 2] == Θ[:, 1], starts[2:4])
        @test length(starts) == 4 + count(history.refit)

        # Every block restarts chain 2, so no block stores a record.
        uncapped =
            KineticSamplers.PooledAdaptation(2000; block = 10, window = 0, curvature_cap = false)
        _, _, history = @test_logs (:warn, r"no refit of the inverse mass ran") (
            :warn, r"restarts of stuck chains after the burn-in",
        ) pooled_warmup(
            rngs(),
            KineticSamplers.Target(FreezingTarget(KineticSamplers.Target(ℓ); frozen = typemax(Int))),
            uncapped, alg, Θ; check = false
        )
        @test all(==(1), history.restarted)
        @test any(!, history.burn_in)
        @test !any(history.record)
    end

    @testset "a refit waits for enough records" begin
        adapt =
            KineticSamplers.PooledAdaptation(
            3000; block = 10, record_length = 100.0, record_steps = 0, window = 0
        )
        _, _, history =
            @test_logs pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ; check = false)
        held = cumsum(history.record) .* K
        first_due = adapt.refits[1] * adapt.num_warmup
        first_ready = findfirst(eachindex(held)) do b
            history.steps[b] >= first_due && held[b] >= adapt.mass.min_draws
        end
        @test findfirst(history.refit) == first_ready
        # The refits due by the first fit run as one.
        @test history.steps[first_ready] >= adapt.refits[2] * adapt.num_warmup
        fits = history.steps[history.refit]
        @test all(>=(adapt.min_refit_blocks * 10), diff(fits))
        @test 1 < length(fits) < length(adapt.refits)
    end

    @testset "a warmup too short for its refits runs" begin
        adapt = KineticSamplers.PooledAdaptation(1000; block = 10, window = 0)
        _, _, history = @test_logs (:warn, r"the warmup is short for its refits") match_mode = :any pooled_warmup(
            rngs(), ℓ, adapt, MCLMC(), Θ; check = false
        )
        @test last(history.steps) == 1000
        fits = history.steps[history.refit]
        @test !isempty(fits)
        @test all(>=(adapt.min_refit_blocks * 10), diff(fits))
    end

    @testset "a warmup without a refit warns once" begin
        adapt =
            KineticSamplers.PooledAdaptation(
            3000; block = 10, record_length = 1.0e9, record_steps = 0, window = 0
        )
        _, _, history = @test_logs (
            :warn,
            "no refit of the inverse mass ran: when the last refit, at 0.7 of the warmup, was " *
                "due (2100 steps per chain), the records held 0 draws, fewer than " *
                "mass.min_draws = $(adapt.mass.min_draws), so the inverse mass is the initial one",
        ) (:warn, "the step size has no curvature cap: the adaptation stored no records") pooled_warmup(
            rngs(), ℓ, adapt, MCLMC(; max_step_halvings = 0), Θ; check = false
        )
        @test !any(history.refit)
        # Without a fit or records, no cap is computed.
        @test isempty(history.caps) && isnothing(history.curvature)
    end

    @testset "records follow the steps until the first fit" begin
        adapt = KineticSamplers.PooledAdaptation(
            3000; block = 10, record_length = 1.0e9, window = 0
        )
        mass_records = cld(adapt.mass.min_draws, K)
        spacing = KineticSamplers.first_record_steps(adapt, K)
        @test spacing == floor(Int, (0.05 * 3000 - 0.025 * 3000) / (2 * mass_records))
        @test KineticSamplers.first_record_steps(
            KineticSamplers.PooledAdaptation(3000; record_steps = 7), K
        ) == 7
        @test KineticSamplers.first_record_steps(KineticSamplers.PooledAdaptation(3000; refits = ()), K) == 0
        _, _, history = pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ; check = false)
        first_fit = findfirst(history.refit)
        @test !isnothing(first_fit)
        # The first fit runs once its refit is due and the records hold enough draws.
        @test history.steps[first_fit] >= adapt.refits[1] * adapt.num_warmup
        @test count(history.record[1:first_fit]) >= mass_records
        @test history.steps[first_fit] < adapt.refits[2] * adapt.num_warmup
        # Once fit, the record length alone spaces the records, here never.
        @test !any(history.record[(first_fit + 1):end])
    end

    @testset "an MCLMC warmup ends with the energy check" begin
        adapt = KineticSamplers.PooledAdaptation(2000; block = 10, window = 200)
        _, params, _ = pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ)
        @test params.step_size > 0
        for window in (0, 400)
            # The step size cannot move far enough to reach the target.
            stuck = KineticSamplers.PooledAdaptation(
                4000; block = 10, window, target_energy_var = 1.0e-9,
                step_size_rule = KineticSamplers.EnergyNewton(; max_factor = 1.001)
            )
            warning = (:warn, r"may give biased draws.*energy error variance per dimension")
            _, params, _ = @test_logs warning match_mode = :any pooled_warmup(
                rngs(), ℓ, stuck, MCLMC(), Θ
            )
            _, unchecked, _ = pooled_warmup(rngs(), ℓ, stuck, MCLMC(), Θ; check = false)
            @test KineticSamplers.leaves(params) == KineticSamplers.leaves(unchecked)
        end
    end

    @testset "block lengths follow the budget" begin
        @test KineticSamplers.block_length(KineticSamplers.PooledAdaptation(75_000), MCLMC()) ==
            250
        @test KineticSamplers.block_length(
            KineticSamplers.PooledAdaptation(75_000),
            MCLMC(; integrator = KineticSamplers.Leapfrog())
        ) == 250
        @test KineticSamplers.block_length(KineticSamplers.PooledAdaptation(7500), MAMS()) == 25
        @test KineticSamplers.block_length(
            KineticSamplers.PooledAdaptation(4800),
            KineticSamplers.WALNUTS()
        ) == 16
        @test KineticSamplers.block_length(KineticSamplers.PooledAdaptation(100), MCLMC()) == 10
        @test KineticSamplers.block_length(KineticSamplers.PooledAdaptation(100), MAMS()) == 1
        @test KineticSamplers.block_length(KineticSamplers.PooledAdaptation(10^6), MCLMC()) == 1000
        @test KineticSamplers.block_length(KineticSamplers.PooledAdaptation(10^5), MAMS()) == 100
        @test KineticSamplers.block_length(
            KineticSamplers.PooledAdaptation(10^5),
            AdjustedTestSampler()
        ) == 100
        @test KineticSamplers.block_length(
            KineticSamplers.PooledAdaptation(100; block = 7),
            MCLMC()
        ) == 7
        @test_logs (:warn, r"7.5 blocks of 20 steps apart.*needs num_warmup = 4000") KineticSamplers.init(
            KineticSamplers.PooledAdaptation(3000; block = 20), MCLMC(), chains_at(MCLMC(), Θ)
        )
        @test_logs (:warn, r"fewer than min_refit_blocks = 10") KineticSamplers.init(
            KineticSamplers.PooledAdaptation(3000; block = 10, refits = (0.5, 0.99)), MCLMC(),
            chains_at(MCLMC(), Θ)
        )
        @test_logs KineticSamplers.init(
            KineticSamplers.PooledAdaptation(3000; block = 20, min_refit_blocks = 5), MCLMC(),
            chains_at(MCLMC(), Θ)
        )
        @test_throws "min_refit_blocks must be a nonnegative integer" KineticSamplers.PooledAdaptation(
            6000; min_refit_blocks = 2.5
        )
        @test_throws "record_length must be positive or nothing" KineticSamplers.PooledAdaptation(
            6000; record_length = 0
        )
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

    @testset "the warmup warns when the window sets the trajectory length" begin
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
            mean(k -> only(KineticSamplers.autocorrelation_times(x[j:j, :, k])), axes(x, 3))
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
        one_chain = ar1(Xoshiro(24), ρ, 1, 2000, 1)
        @test only(KineticSamplers.multichain_times(one_chain)) ≈
            only(KineticSamplers.autocorrelation_times(one_chain[:, :, 1])) rtol = 0.01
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
            mean(k -> only(KineticSamplers.autocorrelation_times(slow[j:j, :, k])), axes(slow, 3))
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
        times = KineticSamplers.streamed_window_times(streamed(blocks, n), m, Int[], logp)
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
            streamed(ar1_blocks(Xoshiro(36), fast, n, steps ÷ n, chains), n), length(fast), Int[], logp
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
            length(fast) + 1, Int[], randn(Xoshiro(38), steps, chains)
        )
        quantile_rule = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all, quantile = 1)
        # The slow row is a small share of the summed times, but it sets the trajectory length.
        @test_logs (:warn, r"the autocorrelation time that sets the trajectory length") KineticSamplers.warn_window_limited(
            quantile_rule, MCLMC(), times, steps
        )
        mean_rule = KineticSamplers.AutocorrelationTrajectory(; quantile = :mean)
        @test_logs KineticSamplers.warn_window_limited(mean_rule, MCLMC(), times, steps)
        resolved = KineticSamplers.streamed_window_times(
            streamed(ar1_blocks(Xoshiro(39), fast, n, steps ÷ n, chains), n), length(fast), Int[],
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

    @testset "windows from batch means over every coordinate" begin
        adapt = KineticSamplers.PooledAdaptation(
            4000; window_iterations = 2,
            trajectory = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all, quantile = 1, factor = 1)
        )
        chains, params, history = pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ)
        first_window, second = history.windows
        columns = KineticSamplers.projected_columns(params.inverse_mass)
        for w in (first_window.reported, second.reported)
            @test length(w.coordinates) == d && all(isfinite, w.coordinates)
            @test length(w.projections) == length(columns) && all(isfinite, w.projections)
            @test length(w.errors.coordinates) == d && all(>(0), w.errors.coordinates)
            @test isfinite(w.logp)
        end
        # The second window's times come from the batches of both windows.
        @test second.steps == 2 * first_window.steps
        @test params.trajectory_length == second.trajectory_length
        τ = [second.reported.coordinates; second.reported.projections]
        @test params.trajectory_length ≈ params.step_size * maximum(τ)
        @test_throws "coordinates must be a positive integer, :all or nothing" KineticSamplers.AutocorrelationTrajectory(;
            coordinates = :some
        )
    end

    @testset "the burn-in ends once the log density settles" begin
        @test !KineticSamplers.log_density_settled(collect(1.0:10.0))
        @test KineticSamplers.log_density_settled(zeros(10) .+ 0.01 .* (-1) .^ (1:10))
        @test !KineticSamplers.log_density_settled(zeros(9))
        far = Θ .+ 30
        adapt = KineticSamplers.PooledAdaptation(10_000; window = 0)
        _, _, history = pooled_warmup(rngs(), ℓ, adapt, MCLMC(), far)
        ended = findfirst(!, history.burn_in)
        @test !isnothing(ended) && ended > 1
        @test all(history.burn_in[1:(ended - 1)]) && !any(history.burn_in[ended:end])
        @test history.steps[ended - 1] < KineticSamplers.burn_in_limit(adapt) + 500
        @test !any(history.record[1:(ended - 1)])
        @test history.logp[ended - 1] > history.logp[1]
        # The burn-in ends half way to the first refit at the latest.
        _, _, history = pooled_warmup(
            rngs(), ℓ, KineticSamplers.PooledAdaptation(10_000; window = 0, block = 10), MCLMC(), Θ
        )
        ended = findfirst(!, history.burn_in)
        @test history.steps[ended - 1] >= KineticSamplers.burn_in_limit(adapt) ||
            KineticSamplers.log_density_settled(history.logp[1:(ended - 1)])
        @test KineticSamplers.burn_in_target(adapt, MCLMC()) ≈ 2.6e-4
        @test KineticSamplers.burn_in_target(adapt, MAMS()) == 0.9
        loose = KineticSamplers.PooledAdaptation(100; burn_in_factor = 30, burn_in_accept = 0.6)
        @test KineticSamplers.burn_in_target(loose, MCLMC()) ≈ 30 * 2.6e-4
        @test KineticSamplers.burn_in_target(loose, MAMS()) == 0.6
        @test KineticSamplers.burn_in_target(
            KineticSamplers.PooledAdaptation(100; target_accept = 0.5, burn_in_accept = 0.6), MAMS()
        ) == 0.5
        @test_throws "target_accept sets the acceptance target of MAMS and WALNUTS" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; target_accept = 0.8), MCLMC(), (; θ = zeros(3, 4))
        )
        @test_throws "target_energy_var sets the energy error target of MCLMC; MAMS aims" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; target_energy_var = 1.0e-4), MAMS(), (; θ = zeros(3, 4))
        )
        @test_throws "target_accept must be in (0, 1)" KineticSamplers.PooledAdaptation(
            1000; target_accept = 1.5
        )
        @test_throws "target_energy_var must be positive" KineticSamplers.PooledAdaptation(
            1000; target_energy_var = 0.0
        )
        @test_throws MethodError KineticSamplers.PooledAdaptation(1000; target = 0.5)
        @test_throws MethodError KineticSamplers.check_energy(
            (; energy_error = zeros(4, 2), diverged = falses(4, 2)), 3; target = 2.6e-4
        )
    end

    @testset "windows record projections and iterate" begin
        adapt = KineticSamplers.PooledAdaptation(4000; window_iterations = 2)
        chains, params, history = pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ)
        first_window, second = history.windows
        times = first_window.reported
        @test !isempty(times.projections) && all(isfinite, times.projections)
        @test isfinite(times.logp)
        @test second.trajectory_length == params.trajectory_length
        @test first_window.trajectory_length != second.trajectory_length
        # The second window's times come from the rows recorded over both windows.
        @test first_window.steps >= KineticSamplers.window_length(adapt)
        @test second.steps == 2 * first_window.steps
        columns = KineticSamplers.projected_columns(params.inverse_mass)
        @test length(times.projections) == length(columns)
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

    @testset "Hessian-vector products" begin
        A = Matrix(Symmetric(ℓ.precision))
        x, V = randn(Xoshiro(13), d), randn(Xoshiro(14), d, 3)
        @test !KineticSamplers.has_hessian_vector_product(Quartic(A))
        @test_throws "the log density has no Hessian-vector product" (
            KineticSamplers.logdensity_and_hessian_vector_product(Quartic(A), x, V[:, 1])
        )
        @test_throws "pass `hvp` to StiffDirections" KineticSamplers.negative_hessian_products(
            KineticSamplers.Target(Quartic(A))
        )
        # The fallback through the dense Hessian of a log density of order 2.
        dense = Quartic(A; order = 2)
        @test KineticSamplers.has_hessian_vector_product(dense)
        @test KineticSamplers.has_hessian_vector_product(typeof(dense))
        logp, Hv = KineticSamplers.logdensity_and_hessian_vector_product(dense, x, V[:, 1])
        @test logp == LogDensityProblems.logdensity(dense, x)
        @test Hv ≈ -(quartic_hessian(dense, x) * V[:, 1]) rtol = 1.0e-12
        @test KineticSamplers.negative_hessian_products(KineticSamplers.Target(dense))(x, V) ≈
            quartic_hessian(dense, x) * V rtol = 1.0e-12
        # A log density's own product.
        own = QuarticProducts(Quartic(A))
        @test KineticSamplers.has_hessian_vector_product(own)
        calls = QUARTIC_PRODUCTS[]
        @test KineticSamplers.negative_hessian_products(KineticSamplers.Target(own))(x, V) ≈
            quartic_hessian(dense, x) * V rtol = 1.0e-12
        @test QUARTIC_PRODUCTS[] == calls + 3
    end

    @testset "stiff directions take the Hessian-vector product of the target" begin
        dim = 40
        directions = Matrix(qr(randn(Xoshiro(18), dim, 2)).Q)
        gaussian = StiffGaussian(directions, 100.0)
        start = randn(Xoshiro(19), dim, K)
        calls = Ref(0)
        explicit(θ, V) = (calls[] += 1; stack(v -> precision(gaussian, v), eachcol(V)))
        settings = (; directions = 2, block = 6, from = 0.1)
        θ, V = randn(Xoshiro(20), dim), randn(Xoshiro(21), dim, 3)
        target = KineticSamplers.Target(gaussian)
        default =
            KineticSamplers.stiff_with_products(
            KineticSamplers.StiffDirections(; settings...),
            target
        )
        @test default.hvp(θ, V) == explicit(θ, V)
        given = KineticSamplers.StiffDirections(explicit; settings...)
        @test KineticSamplers.stiff_with_products(given, target) === given
        function stiff_warmup(stiff, ℓ)
            mass = KineticSamplers.HistoryMassAdaptation(; max_rank = 100, max_wide = 80, stiff)
            adapt = KineticSamplers.PooledAdaptation(3000; block = 10, mass, window = 0)
            return pooled_warmup(
                rngs(), ℓ, adapt, MCLMC(), start
            )
        end
        calls[] = 0
        chains, params, history =
            stiff_warmup(KineticSamplers.StiffDirections(; settings...), gaussian)
        @test calls[] == 0
        expected_chains, expected_params, expected = stiff_warmup(given, gaussian)
        @test calls[] > 0
        @test isequal(history, expected)
        # The Hessian-vector products of the stiff directions and the curvature cap take no
        # steps from the warmup.
        @test history.steps == 10 .* eachindex(history.steps)
        @test last(history.steps) == 3000
        @test KineticSamplers.leaves(params) == KineticSamplers.leaves(expected_params)
        @test chains.θ == expected_chains.θ
        @test_throws "pass `hvp` to StiffDirections" stiff_warmup(
            KineticSamplers.StiffDirections(; settings...), CorrelatedGaussian(zeros(dim), I(dim))
        )
    end

    @testset "largest curvatures by Lanczos and Hessian-vector products" begin
        M = LowRankInverseMass(
            exp.(0.3 .* randn(Xoshiro(11), d)), Matrix(qr(randn(Xoshiro(12), d, 3)).Q),
            [6.0, 0.3, 1.0]
        )
        L = reduce(hcat, (KineticSamplers.unwhitened(M, Float64.(1:d .== i)) for i in 1:d))
        X = randn(Xoshiro(13), d, 5)
        λ, products = KineticSamplers.largest_curvatures(ℓ, M, X; width = K)
        @test λ ≈ fill(eigmax(Symmetric(L' * ℓ.precision * L)), 5) rtol = 1.0e-6
        @test products == min(12, d) * K * cld(5, K)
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
            KineticSamplers.Target(dense), M, X; iterations = d,
            width = 2
        )
        @test λ ≈ dense_λ rtol = 1.0e-10
        # A log density's own product.
        own = QuarticProducts(Quartic(A))
        calls = QUARTIC_PRODUCTS[]
        @test KineticSamplers.whitened_hessian_products(own, M, X)(V) ≈ exact rtol = 1.0e-12
        @test QUARTIC_PRODUCTS[] == calls + 5
        λ, products = KineticSamplers.largest_curvatures(own, M, X; width = 2)
        @test products == min(12, d) * 2 * cld(5, 2)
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

    @testset "the curvature cap follows every refit" begin
        uncapped =
            KineticSamplers.PooledAdaptation(3000; block = 10, window = 0, curvature_cap = false)
        capped = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        _, params_off, off = pooled_warmup(rngs(), ℓ, uncapped, MCLMC(), Θ)
        _, params_on, on = pooled_warmup(rngs(), ℓ, capped, MCLMC(), Θ)
        @test isnothing(off.curvature) && isempty(off.caps)
        # Up to the first fit the warmup runs as without the cap; the fit computes the first cap.
        refits = findall(on.refit)
        b = first(refits)
        @test on.burn_in[1:b] == off.burn_in[1:b]
        @test on.step_size[1:b] == off.step_size[1:b]
        @test on.gradients[1:(b - 1)] == off.gradients[1:(b - 1)]
        @test first.(on.caps) == on.steps[refits]
        # The Lanczos steps of the caps take no steps from the warmup.
        @test on.steps == off.steps == 10 .* eachindex(on.steps)
        (; step_size_cap, gradients, positions, curvatures) = on.curvature
        @test last(on.caps) == (on.steps[last(refits)], step_size_cap)
        @test gradients == 2 * min(12, d) * cld(positions, K)
        @test positions == min(200, count(on.record[1:last(refits)]) * K)
        @test step_size_cap ≈ 1.2 * sqrt(d / quantile(curvatures, 0.99))
        # Every block runs at most at the cap in force when it starts.
        caps_at = [(s, c) for (s, c) in on.caps]
        in_force(i) = last(caps_at[findlast(c -> first(c) < on.steps[i], caps_at)])
        @test all(i -> on.step_size[i] <= in_force(i), (b + 1):length(on.step_size))
        @test params_on.step_size <= step_size_cap
        @test_throws "the curvature cap limits the step size of MCLMC only" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; curvature_cap = true), MAMS(), (; θ = Θ)
        )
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
        _, params, history = pooled_warmup(
            rngs(), ℓ,
            KineticSamplers.PooledAdaptation(
                4000; block = 10, trajectory = KineticSamplers.AutocorrelationTrajectory(; rows = :projections, quantile = :mean)
            ),
            MCLMC(), Θ
        )
        win = only(history.windows).reported
        @test params.trajectory_length ≈
            0.4 * params.step_size * mean(filter(isfinite, win.projections))
    end

    @testset "the trajectory length from a quantile and partial refit steps" begin
        times = (; coordinates = [10.0, 20.0, 30.0, NaN], projections = [400.0], logp = 1.0)
        q = KineticSamplers.AutocorrelationTrajectory(; quantile = 0.9)
        @test KineticSamplers.window_trajectory_length(q, MCLMC(), times, 0.5, 1.0) ≈
            0.5 * quantile([10.0, 20.0, 30.0, 400.0], 0.9)
        @test_throws "the quantile of AutocorrelationTrajectory sets the trajectory length of MCLMC" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; trajectory = q), MAMS(), (; θ = Θ)
        )
        @test_throws "quantile must be in [0, 1], :mean or nothing" KineticSamplers.AutocorrelationTrajectory(; quantile = 1.5)
        @test_throws "quantile must be in [0, 1], :mean or nothing" KineticSamplers.AutocorrelationTrajectory(; quantile = :median)
        @test_throws "refit_trajectory_step must be in (0, 1]" KineticSamplers.PooledAdaptation(
            1000; refit_trajectory_step = 0
        )
        adapt = KineticSamplers.PooledAdaptation(
            4000; block = 10, refit_window = 120, refit_trajectory_step = 0.5
        )
        _, _, history = pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ)
        L = sqrt(d)
        for w in history.refit_windows
            @test w.trajectory_length ≈ sqrt(L * w.estimate)
            L = w.trajectory_length
        end
    end

    @testset "refit windows set the trajectory length of the adaptation" begin
        adapt = KineticSamplers.PooledAdaptation(4000; block = 10, refit_window = 120)
        phases = Tuple{Symbol, Int}[]
        hook(info) = (push!(phases, (info.phase, info.block)))
        _, params, history =
            pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ; each_block = hook)
        n_window = KineticSamplers.refit_window_length(adapt, MCLMC())
        @test n_window == 120
        @test KineticSamplers.refit_window_length(KineticSamplers.PooledAdaptation(4000), MCLMC()) == 0
        @test length(history.refit_windows) == count(history.refit)
        @test [w.steps for w in history.refit_windows] == history.steps[history.refit]
        @test all(w -> w.trajectory_length > 0, history.refit_windows)
        # The refit windows run between adaptation blocks and add no adaptation steps.
        @test history.steps == 10 .* eachindex(history.steps)
        window_blocks = count(p -> first(p) === :window, phases)
        @test window_blocks ==
            length(history.refit_windows) * cld(n_window, 10) + only(history.windows).steps ÷ 10
        @test issorted(last.(phases)) && allunique(last.(phases))
        # The last window starts at the trajectory length the refit windows reached.
        off = KineticSamplers.PooledAdaptation(4000; block = 10, refit_window = 0)
        _, _, without = pooled_warmup(rngs(), ℓ, off, MCLMC(), Θ)
        @test isempty(without.refit_windows)
        @test KineticSamplers.refit_window_length(
            KineticSamplers.PooledAdaptation(4000; window = 0, refit_window = 120), MCLMC()
        ) == 0
        @test KineticSamplers.refit_window_length(adapt, MAMS()) == 0
        @test_throws "refit_window sets the trajectory length of MCLMC during adaptation" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; refit_window = 10), MAMS(), (; θ = Θ)
        )
        @test_throws "refit_window must be nonnegative" KineticSamplers.PooledAdaptation(
            1000; refit_window = -1
        )
        @test_throws "record_steps must be nonnegative" KineticSamplers.PooledAdaptation(
            1000; record_steps = -1
        )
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
        # A log density and its target on the host give the same warmup.
        adapt = KineticSamplers.PooledAdaptation(3000; block = 10, window = 0)
        chains, params, history = pooled_warmup(rngs(), target, adapt, MCLMC(), Θ)
        expected_chains, expected_params, expected =
            pooled_warmup(rngs(), ℓ, adapt, MCLMC(), Θ)
        @test isequal(history, expected)
        @test KineticSamplers.leaves(params) == KineticSamplers.leaves(expected_params)
        @test chains.θ == expected_chains.θ
    end

    @testset "the curvature cap limits the step size along stiff directions" begin
        dim = 200
        directions = Matrix(qr(randn(Xoshiro(16), dim, 2)).Q)
        stiff = StiffGaussian(directions, 400.0)
        start = randn(Xoshiro(17), dim, K)
        stiff_variance(adapt) = begin
            r = rngs()
            chains, params, history = pooled_warmup(
                r, stiff, adapt, MCLMC(), start
            )
            _, trace = run_chains(r, stiff, MCLMC(), params, chains, 20_000)
            projected = directions' * reshape(trace.positions, dim, :)
            params, history, mean(var(projected; dims = 2)) * 400
        end
        adapt = KineticSamplers.PooledAdaptation(5000; refits = ())
        params, history, ratio = stiff_variance(adapt)
        cap = 1.2 * sqrt(dim / 400)
        @test history.curvature.step_size_cap ≈ cap rtol = 1.0e-6
        @test params.step_size <= cap
        @test abs(ratio - 1) < 0.05
        params, _, ratio = stiff_variance(
            KineticSamplers.PooledAdaptation(5000; refits = (), curvature_cap = false)
        )
        @test params.step_size > 1.5 * cap
        @test abs(ratio - 1) > 0.1
    end

    @testset "a WALNUTS warmup runs its draws whatever the tree depth" begin
        isotropic = CorrelatedGaussian(zeros(d), I(d))
        adapt = KineticSamplers.PooledAdaptation(300; block = 10, refits = ())
        histories = map((isotropic, ℓ)) do target
            blocks = Ref(0)
            hook(info) = (blocks[] += 1)
            _, _, history = pooled_warmup(
                rngs(), target, adapt, KineticSamplers.WALNUTS(), Θ; each_block = hook
            )
            @test blocks[] == 30
            history
        end
        @test all(h -> h.steps == 10 .* (1:30), histories)
        # The ill-conditioned target takes deeper trees for the same draws.
        @test last(histories[2].gradients) > 2 * last(histories[1].gradients)
    end

    @testset "a failed WALNUTS draw counts as zero acceptance" begin
        trace = (; accept_stat = [0.9 0.7; 0.9 0.7], leaf_failed = [false true; false true])
        @test KineticSamplers.step_size_statistic(KineticSamplers.WALNUTS(), trace, d) ≈ 0.45
        @test KineticSamplers.step_size_error(KineticSamplers.WALNUTS(), trace, d, 0.8) ≈ 0.8 - 0.45
    end

    @testset "init names a sampler method the window or curvature cap needs" begin
        adapt = KineticSamplers.PooledAdaptation(1000)
        start = zeros(3, 4)
        @test_throws "the window needs a method of KineticSamplers.window_parameters for WindowedTestSampler" KineticSamplers.init(
            adapt, WindowedTestSampler(), (; θ = start)
        )
        @test_throws "the curvature cap needs a method of KineticSamplers.default_mode_phase for CappedTestSampler" KineticSamplers.init(
            adapt, CappedTestSampler(), (; θ = start)
        )
        for given in (
                KineticSamplers.PooledAdaptation(1000; curvature_cap = false),
                KineticSamplers.PooledAdaptation(1000; max_mode_phase = 1.0),
            )
            @test isnothing(KineticSamplers.check_sampler_methods(given, CappedTestSampler()))
        end
        @test_throws "burn_in_accept sets the burn-in acceptance target of MAMS and WALNUTS; MCLMC uses burn_in_factor" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; burn_in_accept = 0.6), MCLMC(), (; θ = start)
        )
        @test_throws "MAMS uses burn_in_accept" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(1000; burn_in_factor = 5), MAMS(), (; θ = start)
        )
        for (alg, kw) in (
                (MCLMC(), (; window = 0)), (MAMS(), (; trajectory = KineticSamplers.FixedTrajectory())),
                (WALNUTS(), (;)),
            )
            @test_throws "the final phase follows the windows and this warmup runs none" KineticSamplers.init(
                KineticSamplers.PooledAdaptation(1000; final = 100, kw...), alg, (; θ = start)
            )
        end
    end

    @testset "the adaptation follows metropolis_adjusted" begin
        adapt = KineticSamplers.PooledAdaptation(1000; burn_in_factor = 5, burn_in_accept = 0.6)
        adjusted, unadjusted = AdjustedTestSampler(), UnadjustedTestSampler()
        @test KineticSamplers.step_size_rule(adapt, adjusted) isa KineticSamplers.DualAveraging
        @test KineticSamplers.step_size_rule(adapt, unadjusted) isa KineticSamplers.EnergyNewton
        @test KineticSamplers.burn_in_target(adapt, adjusted) == 0.6
        @test KineticSamplers.burn_in_target(adapt, unadjusted) ≈ 5.0e-3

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

        @test KineticSamplers.block_energy(adjusted, accepts, 4).energy_var === NaN
        @test KineticSamplers.block_energy(unadjusted, energies, dim).energy_var ≈ 1.0e-3
        @test KineticSamplers.kept_draw(adjusted, (; accepted = false, diverged = false)) == false
        @test KineticSamplers.kept_draw(unadjusted, (; accepted = false, diverged = false)) == true
    end

    @testset "argument checks" begin
        @test_throws "num_warmup must be at least 1" KineticSamplers.PooledAdaptation(0)
        # The phase of a variance bias, from the harmonic step map of the integrator.
        @test KineticSamplers.mode_variance_factor(KineticSamplers.Leapfrog(), 1.0) ≈ 4 / 3
        @test KineticSamplers.mode_variance_factor(KineticSamplers.McLachlan(), 1.2) ≈ 0.989 atol = 1.0e-3
        @test KineticSamplers.mode_variance_factor(KineticSamplers.Leapfrog(), 2.0) == Inf
        @test KineticSamplers.mode_phase_for_bias(KineticSamplers.Leapfrog(), 0.01) ≈ 0.199 atol = 1.0e-3
        @test KineticSamplers.mode_phase_for_bias(KineticSamplers.McLachlan(), 0.01) ≈ 1.187 atol = 1.0e-3
        @test KineticSamplers.mode_phase_for_bias(KineticSamplers.McLachlan(), 0.05) ≈ 1.606 atol = 1.0e-3
        biased = KineticSamplers.PooledAdaptation(100; max_mode_bias = 0.05)
        @test KineticSamplers.mode_phase(biased, MCLMC()) ≈ 1.606 atol = 1.0e-3
        @test KineticSamplers.mode_phase(biased, MCLMC(; integrator = KineticSamplers.Leapfrog())) ≈ 0.436 atol = 1.0e-3
        @test_throws "max_mode_bias needs a linear step map" KineticSamplers.mode_phase(
            biased, MCLMC(; integrator = KineticSamplers.BAOAB())
        )
        @test_throws "max_mode_bias must be positive or nothing, got 0" KineticSamplers.PooledAdaptation(
            100; max_mode_bias = 0
        )
        @test_throws "max_mode_phase and max_mode_bias both set the phase of the curvature cap; set one" KineticSamplers.PooledAdaptation(
            100; max_mode_phase = 1.0, max_mode_bias = 0.01
        )
        # A given max_mode_phase is used without asking the sampler for its default.
        @test KineticSamplers.mode_phase(KineticSamplers.PooledAdaptation(100; max_mode_phase = 0.5), MAMS()) == 0.5
        @test KineticSamplers.mode_phase(KineticSamplers.PooledAdaptation(100), MCLMC()) == 1.2
        @test_throws "refits must be increasing fractions" KineticSamplers.PooledAdaptation(
            100; refits = (0.5, 0.2)
        )
        @test KineticSamplers.PooledAdaptation(100).mass ==
            scheduled_history(100; max_rank = 100, max_wide = 80)
        @test KineticSamplers.PooledAdaptation(
            100; mass = KineticSamplers.HistoryMassAdaptation(; first_fit = 7)
        ).mass == scheduled_history(100; first_fit = 7)
        @test_throws "burn_in_factor must be at least 1" KineticSamplers.PooledAdaptation(
            100; burn_in_factor = 0.5
        )
        @test_throws "burn_in_accept must be in (0, 1) or nothing" KineticSamplers.PooledAdaptation(
            100; burn_in_accept = 1
        )
        @test_throws "window_iterations must be at least 1" KineticSamplers.PooledAdaptation(
            100; window_iterations = 0
        )
        @test_throws "curvature_positions must be at least 1" KineticSamplers.PooledAdaptation(
            100; curvature_positions = 0
        )
        @test_throws "curvature_quantile must be in [0, 1]" KineticSamplers.PooledAdaptation(
            100; curvature_quantile = 1.5
        )
        @test_throws "max_mode_phase must be positive or nothing" KineticSamplers.PooledAdaptation(
            100; max_mode_phase = 0
        )
        @test_throws "fewer than one per chain for 13 chains" KineticSamplers.init(
            KineticSamplers.PooledAdaptation(
                100; mass = KineticSamplers.HistoryMassAdaptation(; max_fit_draws = 12)
            ),
            MCLMC(), (; θ = zeros(3, 13))
        )
    end

    @testset "a serialized state continues the warmup in every phase: $name" for (name, alg, adapt) in [
            (
                "MCLMC, batch means", MCLMC(),
                KineticSamplers.PooledAdaptation(
                    4000; block = 10, refit_window = 60, window = 200, window_iterations = 2,
                    final = 100
                ),
            ),
            (
                "MCLMC, traced rows", MCLMC(),
                KineticSamplers.PooledAdaptation(
                    4000; block = 10, refit_window = 60, window = 200, window_iterations = 2,
                    final = 100, trajectory = KineticSamplers.AutocorrelationTrajectory(; coordinates = 3)
                ),
            ),
            ("MAMS", MAMS(), KineticSamplers.PooledAdaptation(1000)),
        ]
        expected_rngs = rngs()
        kernel = KineticSamplers.KineticKernel(alg, start_params(alg, size(Θ, 1)))
        state = KineticSamplers.init(expected_rngs, ℓ, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(expected_rngs, ℓ, kernel, adapt, state)
        # Saving the state and adapter does not change the warmup.
        saved = []
        positions = []
        flags = []
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(expected_rngs, adapter, state, ℓ)
            io = IOBuffer()
            serialize(
                io, (
                    KineticSamplers.to_host(state), KineticSamplers.to_host(adapter),
                    map(KineticSamplers.saved_generator, expected_rngs),
                )
            )
            push!(saved, take!(io))
            stats = KineticSamplers.getstats(adapter)
            push!(positions, (; stats.phase, stats.block, stats.steps))
            push!(flags, (; adapter.burn_in, refit = stats.phase === :adaptation && last(adapter.history).refit))
        end
        expected, expected_adapter = state, adapter
        chains, params, history = pooled_warmup(rngs(), ℓ, adapt, alg, Θ)
        @test chains.θ == KineticSamplers.getparams(expected)
        @test KineticSamplers.leaves(params) == KineticSamplers.leaves(KineticSamplers.to_host(kernel.params))
        @test isequal(history, KineticSamplers.warmup_history(expected_adapter))
        @test [p.block for p in positions] == eachindex(positions)
        last_adaptation = findlast(p -> p.phase === :adaptation, positions)
        refit_window = findfirst(p -> p.phase === :window, positions)
        window = findnext(p -> p.phase === :window, positions, last_adaptation)
        final = findfirst(p -> p.phase === :final, positions)
        stops = [
            ("adaptation", findfirst(p -> p.phase === :adaptation && p.steps >= 0.3 * adapt.num_warmup, positions)),
            ("last adaptation block", last_adaptation),
            ("window", window + 1),
            ("last window block", final - 1),
            ("final phase", final + 1),
        ]
        burn_in = findfirst(i -> i > 1 && flags[i].burn_in, eachindex(flags))
        @test !isnothing(burn_in)
        push!(stops, ("burn-in", burn_in), ("last refit", findlast(f -> f.refit, flags)))
        # The last block of the first window after the adaptation, before the next window.
        boundary = findfirst(
            b -> b > last_adaptation && positions[b].phase === positions[b + 1].phase === :window &&
                positions[b + 1].steps < positions[b].steps,
            firstindex(positions):(lastindex(positions) - 1)
        )
        if adapt.window_iterations > 1
            @test !isnothing(boundary)
            push!(stops, ("window boundary", boundary))
        end
        if alg isa MCLMC
            push!(
                stops, ("refit window", refit_window + 1),
                ("last refit-window block", findnext(p -> p.phase === :adaptation, positions, refit_window) - 1),
            )
            @test flags[refit_window - 1].refit
        end
        target = KineticSamplers.Target(ℓ)
        function restored(block)
            host_state, host_adapter, generators = deserialize(IOBuffer(saved[block]))
            r = [Xoshiro(1) for _ in 1:K]
            foreach(KineticSamplers.restore_generator!, r, generators)
            return r, KineticSamplers.to_backend(target, host_state),
                KineticSamplers.to_backend(target, host_adapter)
        end
        function finished(r, state, adapter)
            KineticSamplers.warmup!(r, adapter, state, ℓ)
            return same_state(state, expected) && same_adapter(adapter, expected_adapter)
        end
        @testset "stopped after a block: $stage" for (stage, block) in stops
            r, state, adapter = restored(block)
            stats = KineticSamplers.getstats(adapter)
            @test (; stats.phase, stats.block, stats.steps) == positions[block]
            # The records are released when the adaptation ends.
            store = adapter.store
            if any(segment -> segment.phase === :adaptation, adapter.schedule)
                @test isempty(store.records) == flags[block].burn_in
            else
                @test isempty(store.records) && isempty(store.slots)
                @test size(store.positions, 2) == size(store.grads, 2) == 0
            end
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
