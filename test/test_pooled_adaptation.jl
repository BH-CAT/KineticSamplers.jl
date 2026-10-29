using Walnuts: MAMS, MCLMC

@testset "pooled adaptation" begin
    @testset "the store keeps or drops a record's chains together: K = $K" for K in (1, 4)
        ha = Walnuts.HistoryMassAdaptation(
            10_000; min_draws = 12, max_fit_draws = 24, capacity = 32
        )
        n = 300
        expected = comrade_store(
            n, trues(n); discard = ha.discard, min_draws = cld(ha.min_draws, K),
            capacity = ha.capacity ÷ K
        )
        store = Walnuts.PooledMassStore(zeros(2, K))
        agree = map(1:n) do r
            # Each position records its record number and chain.
            Θ = [fill(Float64(r), 1, K); reshape(collect(1.0:K), 1, K)]
            Walnuts.observe!(store, ha, Θ, -Θ)
            records, stride = expected[r]
            store.records == records && store.stride == stride &&
                all(store.positions[i] == [fill(records[i], 1, K); reshape(1:K, 1, K)]
                    for i in eachindex(records))
        end
        @test all(agree)
        selected = Walnuts.fit_selection(length(store.records), Walnuts.fit_records(ha, K))
        chains_fit = reduce(hcat, store.positions[selected])[2, :]
        @test all(k -> count(==(k), chains_fit) == length(selected), 1:K)
    end

    d, K = 8, 4
    Q = Matrix(qr(randn(Xoshiro(4), d, d)).Q)
    Σ = Q * Diagonal(exp.(range(log(0.05), log(20.0); length = d))) * Q'
    ℓ = CorrelatedGaussian(zeros(d), Σ)
    Θ = randn(Xoshiro(5), d, K)
    rngs() = [Xoshiro(100 + k) for k in 1:K]

    @testset "warmup fits the covariance and reaches the target: $name" for (name, alg) in [
            ("MCLMC", MCLMC()), ("MAMS", MAMS()),
        ]
        adapt = Walnuts.PooledAdaptation(20_000)
        phases = Symbol[]
        hook(chains, info) = (push!(phases, info.phase); chains)
        r = rngs()
        chains, params, history = Walnuts.warmup(r, adapt, alg, ℓ, Θ; between_blocks = hook)
        @test count(==(:adaptation), phases) == length(history.step_size)
        @test (count(==(:window), phases) > 0) == (alg isa MCLMC)
        @test count(history.refit) == length(adapt.refits)
        # The generalized eigenvalues of the covariance and the inverse mass.
        ratios = eigvals(Symmetric(Σ), Symmetric(dense_inverse_mass(params.inverse_mass)))
        @test all(x -> 0.5 < x < 2, ratios)
        chains, trace = Walnuts.run(r, alg, ℓ, params, chains, 2000)
        if alg isa MCLMC
            ξ = mean(abs2, trace.energy_error) / d
            @test 1 / 3 < ξ / 2.6e-4 < 3
            @test params.trajectory_length == history.trajectory_length > 0
        else
            @test abs(mean(trace.accept_prob) - 0.9) < 0.05
        end
    end

    @testset "refits restart the chains and keep the columns" begin
        alg = MCLMC()
        adapt = Walnuts.PooledAdaptation(6000; block = 10, window = 0)
        starts = Ref(0)
        start(rngs, Θ) = (starts[] += 1; Walnuts.init_chains(alg, ℓ, Θ; rngs))
        _, _, history = Walnuts.warmup(rngs(), adapt, alg, ℓ, Θ; start)
        @test starts[] == 1 + count(history.refit)
        @test !haskey(history, :trajectory_length)

        pstate = Walnuts.init(adapt, alg, Θ)
        columns = size(pstate.inverse_mass.vecs)
        r = rngs()
        chains = Walnuts.init_chains(alg, ℓ, Θ; rngs = r)
        while pstate.gradients < adapt.num_warmup
            params = Walnuts.current_parameters(adapt, pstate)
            chains, trace = Walnuts.run(r, alg, ℓ, params, chains, 10)
            if Walnuts.observe_block!(pstate, adapt, chains, trace)
                @test size(pstate.inverse_mass.vecs) == columns
                @test length(pstate.step_size.log_step_sizes) == 1
            end
        end
        @test count(pstate.history.refit) == length(adapt.refits)
    end

    @testset "EnergyNewton reaches the target from any start" begin
        alg = MCLMC()
        adapt = Walnuts.PooledAdaptation(1000; refits = ())
        n = 50
        adapted = map((0.05, 20.0)) do h
            pstate = Walnuts.init(adapt, alg, Θ; step_size = h)
            r = rngs()
            chains = Walnuts.init_chains(alg, ℓ, Θ; rngs = r)
            for _ in 1:60
                params = Walnuts.current_parameters(adapt, pstate)
                chains, trace = Walnuts.run(r, alg, ℓ, params, chains, n)
                Walnuts.observe_block!(pstate, adapt, chains, trace)
            end
            final = Walnuts.adapted_step_size(pstate.step_size)
            @test all(x -> abs(x / final - 1) < 0.25, pstate.history.step_size[15:end])
            @test abs(mean(filter(isfinite, pstate.history.error[31:end]))) < 0.5
            final
        end
        @test adapted[1] ≈ adapted[2] rtol = 0.1
    end

    @testset "EnergyNewton steps, divergences and averaging" begin
        alg = MCLMC()
        adapt = Walnuts.PooledAdaptation(1000; refits = ())
        target, dim = 2.6e-4, 100
        start = Walnuts.EnergyNewtonAdapter(Walnuts.EnergyNewton(), [0.0])
        block(ξ, diverged) = (; energy_error = fill(sqrt(ξ * dim), 10, 2), diverged)
        update(ξ, diverged = falses(10, 2)) =
            Walnuts.update_block(start, adapt, alg, block(ξ, diverged), dim)
        next, statistic = update(target * 2.0^6)
        @test next.log_step_sizes ≈ [0.0, -log(2)]
        @test statistic ≈ 6 * log(2)
        @test last(update(target * 1.0e9)[1].log_step_sizes) ≈ -log(2)
        @test last(update(target * 2.0^-6)[1].log_step_sizes) ≈ log(2)
        one_diverged = falses(10, 2)
        one_diverged[3, 2] = true
        @test last(update(target, one_diverged)[1].log_step_sizes) ≈ -log(1.25)
        @test last(update(target * 2.0^-6, one_diverged)[1].log_step_sizes) ≈ -log(1.25)
        next, statistic = update(target, trues(10, 2))
        @test last(next.log_step_sizes) ≈ -log(1.25)
        @test isnan(statistic)
        # A single large error counts at most `winsor` times the target.
        errors = zeros(10, 2)
        errors[1] = 1.0e3
        next, statistic = Walnuts.update_block(
            start, adapt, alg, (; energy_error = errors, diverged = falses(10, 2)), dim
        )
        @test statistic ≈ log(100 / 20)
        averaged = Walnuts.EnergyNewtonAdapter(Walnuts.EnergyNewton(), log.([8.0, 1.0, 2.0, 4.0]))
        @test Walnuts.adapted_step_size(averaged) ≈ sqrt(8.0)
        @test Walnuts.step_size(averaged) ≈ 4.0
        @test_throws "EnergyNewton adapts the step size of MCLMC only" Walnuts.init(
            Walnuts.PooledAdaptation(1000; refits = (), step_size = Walnuts.EnergyNewton()),
            MAMS(), Θ
        )
        @test_throws "max_factor must be greater than 1" Walnuts.EnergyNewton(; max_factor = 1)
    end

    @testset "records are a record length apart: $(nameof(typeof(alg)))" for (alg, block, length) in [
            (MCLMC(), 10, 40.0), (MAMS(), 1, 20.0),
        ]
        for record_length in (nothing, length)
            mass = Walnuts.HistoryMassAdaptation(4000; max_rank = 100, max_wide = 80, min_draws = 4)
            adapt = Walnuts.PooledAdaptation(4000; block, record_length, mass, window = 0)
            _, _, history = Walnuts.warmup(rngs(), adapt, alg, ℓ, Θ)
            spacing = something(record_length, sqrt(d))
            last_refit = adapt.refits[end] * adapt.num_warmup
            since = 0.0
            expected = map(eachindex(history.step_size)) do b
                since += block * history.step_size[b] * (alg isa MCLMC ? 1 : adapt.trajectory_steps)
                record = history.gradients[b] <= last_refit && since >= spacing
                record && (since = 0.0)
                record
            end
            @test history.record == expected
            @test any(history.record)
            isnothing(record_length) ||
                @test !all(history.record[history.gradients .<= last_refit])
        end
    end

    @testset "a refit without enough draws is skipped with a warning" begin
        adapt = Walnuts.PooledAdaptation(6000; block = 10, record_length = 1.0e9, window = 0)
        _, _, history = @test_logs (
            :warn,
            "skipped the refit at 0.05 of the warmup (300 gradients per chain): its records " *
                "hold 0 draws, fewer than mass.min_draws = $(adapt.mass.min_draws)",
        ) match_mode = :any Walnuts.warmup(rngs(), adapt, MCLMC(), ℓ, Θ; check = false)
        @test !any(history.refit)
    end

    @testset "an MCLMC warmup ends with the energy check" begin
        adapt = Walnuts.PooledAdaptation(4000; block = 10, window = 400)
        _, params, _ = Walnuts.warmup(rngs(), adapt, MCLMC(), ℓ, Θ)
        @test params.step_size > 0
        for window in (0, 400)
            # The step size cannot move far enough to reach the target.
            stuck = Walnuts.PooledAdaptation(
                4000; block = 10, window, target = 1.0e-9,
                step_size = Walnuts.EnergyNewton(; max_factor = 1.001)
            )
            @test_throws "energy error variance per dimension" Walnuts.warmup(
                rngs(), stuck, MCLMC(), ℓ, Θ
            )
            _, params, _ = Walnuts.warmup(rngs(), stuck, MCLMC(), ℓ, Θ; check = false)
            @test params.step_size > 0
        end
    end

    @testset "block lengths follow the budget" begin
        @test Walnuts.block_length(Walnuts.PooledAdaptation(150_000), MCLMC()) == 250
        @test Walnuts.block_length(Walnuts.PooledAdaptation(150_000), MCLMC(; integrator = :leapfrog)) == 500
        @test Walnuts.block_length(Walnuts.PooledAdaptation(150_000), MAMS()) == 25
        @test Walnuts.block_length(Walnuts.PooledAdaptation(150_000), Walnuts.WALNUTS()) == 16
        @test Walnuts.block_length(Walnuts.PooledAdaptation(100), MCLMC()) == 10
        @test Walnuts.block_length(Walnuts.PooledAdaptation(10^7), MAMS()) == 100
        @test Walnuts.block_length(Walnuts.PooledAdaptation(100; block = 7), MCLMC()) == 7
        @test_throws "fewer than min_refit_blocks = 10, so the step size cannot settle" Walnuts.init(
            Walnuts.PooledAdaptation(6000; block = 20), MCLMC(), Θ
        )
        @test Walnuts.init(
            Walnuts.PooledAdaptation(6000; block = 20, min_refit_blocks = 5), MCLMC(), Θ
        ) isa Walnuts.PooledState
        @test_throws "min_refit_blocks must be a nonnegative integer" Walnuts.PooledAdaptation(
            6000; min_refit_blocks = 2.5
        )
        @test_throws "record_length must be positive or nothing" Walnuts.PooledAdaptation(
            6000; record_length = 0
        )
    end

    @testset "energy statistics and the energy check" begin
        dim, target = 50, 2.6e-4
        errors = randn(Xoshiro(7), 400, 4) .* sqrt(target * dim)
        trace = (; energy_error = errors, diverged = falses(400, 4))
        statistics = Walnuts.check_energy(trace, dim; target)
        @test statistics.energy_var ≈ mean(abs2, errors) / dim
        @test statistics.mean_energy_error ≈ mean(errors)
        @test statistics.divergent == 0
        @test Walnuts.energy_statistics([trace, trace], dim).energy_var ≈ statistics.energy_var
        @test_throws "energy error variance per dimension" Walnuts.check_energy(
            (; trace.diverged, energy_error = 3 .* errors), dim; target
        )
        diverged = falses(400, 4)
        diverged[1:40] .= true
        @test_throws "a fraction 0.025 of the steps diverged" Walnuts.check_energy(
            (; trace.energy_error, diverged), dim; target
        )
        @test Walnuts.energy_statistics((; energy_error = errors), dim).divergent == 0
    end

    @testset "the window's trajectory length follows the autocorrelation time" begin
        ρ, n = 0.9, 40_000
        positions = zeros(50, n, 2)
        rng = Xoshiro(6)
        for k in 1:2, j in 2:n
            positions[:, j, k] = ρ .* positions[:, j - 1, k] .+ sqrt(1 - ρ^2) .* randn(rng, 50)
        end
        adapt = Walnuts.PooledAdaptation(1000)
        τ = (1 + ρ) / (1 - ρ)
        @test Walnuts.window_trajectory_length(adapt, positions, 2.0) ≈ 0.4 * 2.0 * τ rtol = 0.1
        @test_throws "no recorded coordinate of chain 1 varies over the window" Walnuts.window_trajectory_length(
            adapt, ones(3, 10, 2), 1.0
        )
    end

    @testset "argument checks" begin
        @test_throws "num_warmup must be at least 1" Walnuts.PooledAdaptation(0)
        @test_throws "refits must be increasing fractions" Walnuts.PooledAdaptation(
            100; refits = (0.5, 0.2)
        )
        @test_throws "mass.num_warmup must equal num_warmup = 100" Walnuts.PooledAdaptation(
            100; mass = Walnuts.HistoryMassAdaptation(50)
        )
        @test_throws "fewer than one per chain for 13 chains" Walnuts.init(
            Walnuts.PooledAdaptation(
                100; mass = Walnuts.HistoryMassAdaptation(100; max_fit_draws = 12)
            ),
            MCLMC(), zeros(3, 13)
        )
    end
end
