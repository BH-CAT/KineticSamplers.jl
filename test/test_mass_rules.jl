using KineticSamplers: KineticKernel, MCLMC, IsokineticParams, VarianceMass, DiagonalMassAdaptation,
    LowRankMassAdaptation, InverseMassTuner, LowRankInverseMass, fit!!,
    recording, recorded, restart!!, tuner

# Runs `blocks` blocks of `block` steps into `held`, and returns the positions and gradients of
# every step (`d × n × K`).
function record_blocks!(rngs, ℓ, kernel, state, held, blocks, block)
    steps = map(1:blocks) do _
        (; draws, grads) = KineticSamplers.run!(
            rngs, ℓ, kernel, state, block;
            record = (; draws = KineticSamplers.RecordPositions(), grads = KineticSamplers.RecordGradients()),
            recording = held
        )
        (draws, grads)
    end
    return cat(first.(steps)...; dims = 2), cat(last.(steps)...; dims = 2)
end

@testset "mass rules" begin
    d, K, block = 4, 3, 10
    ℓ = DiagonalGaussian(collect(range(0.5, 2.0; length = d)))
    Θ = randn(Xoshiro(0), d, K)
    start = KineticKernel(MCLMC(), IsokineticParams(0.5, 2.0, fill(1.5, d)))
    low_rank(rank) = KineticSamplers.with_params(start, (; inverse_mass = LowRankInverseMass(fill(1.5, d); rank)))

    @testset "a Recording with a spacing keeps one block per spacing steps" begin
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kept = KineticSamplers.spaced_recording(
            (; draws = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host())), 25
        )
        outs = map(1:10) do _
            Array(KineticSamplers.run!(rngs, ℓ, start, state, block; recording = kept).positions)
        end
        @test recorded(kept).draws == cat(outs[[3, 5, 8, 10]]...; dims = 2)
        @test kept.steps == 100
    end

    @testset "VarianceMass fits Stan's regularized variances of the pooled draws" begin
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, masses = tuner(VarianceMass(), :inverse_mass, start, state, ℓ)
        @test kernel.params.inverse_mass == start.params.inverse_mass
        held = recording(masses, kernel, state)
        @test held.recorders.moments.center == vec(sum(Θ; dims = 2)) ./ K
        draws, _ = record_blocks!(rngs, ℓ, kernel, state, held, 5, block)
        x = reshape(draws, d, :)
        n = size(x, 2)
        expected = n / (n + 5) .* vec(var(x; dims = 2)) .+ 1.0e-3 * 5 / (n + 5)
        @test fit!!(kernel, masses, held, ℓ).params.inverse_mass ≈ expected rtol = 1.0e-12
    end

    @testset "DiagonalMassAdaptation matches walnutpie's discounted moments" begin
        for chains in (1, 2)
            rngs = Xoshiro.(1:chains)
            state = KineticSamplers.init(rngs, ℓ, start, Θ[:, 1:chains])
            rule = DiagonalMassAdaptation(; init_count = 3)
            kernel, masses = tuner(rule, :inverse_mass, start, state, ℓ)
            held = recording(masses, kernel, state)
            draws, grads = record_blocks!(rngs, ℓ, kernel, state, held, 3, block)
            m0 = start.params.inverse_mass
            # walnutpie's moments: as if 3 draws of mean 0 and variance `v` came first.
            start_moments(v) = (; weight = 3.0, mean = zero(v), sum_sq_dev = 3.0 .* v)
            function observe(m, discount, y)
                delta = y .- m.mean
                weight = discount * m.weight + 1
                mean = m.mean .+ delta ./ weight
                return (; weight, mean, sum_sq_dev = discount .* m.sum_sq_dev .+ delta .* (y .- mean))
            end
            moments = map(1:chains) do k
                θm, gm = start_moments(m0), start_moments(inv.(m0))
                for t in axes(draws, 2)
                    discount = 1 - 1 / (3 + (t - 1))
                    θm = observe(θm, discount, draws[:, t, k])
                    gm = observe(gm, discount, grads[:, t, k])
                end
                (θm, gm)
            end
            mixture(ms) = mean(m.sum_sq_dev ./ m.weight for m in ms) .+
                mean(m.mean .^ 2 for m in ms) .- mean(m.mean for m in ms) .^ 2
            expected = sqrt.(mixture(first.(moments)) ./ mixture(last.(moments)))
            @test fit!!(kernel, masses, held, ℓ).params.inverse_mass ≈ expected rtol = 1.0e-10
        end
    end

    @testset "LowRankMassAdaptation keeps the draws of the second half and fits from them" begin
        settings = (; max_wide = 2, max_fit_draws = 24)
        correlated = CorrelatedGaussian(zeros(d), [i == j ? 1.0 : 0.95 for i in 1:d, j in 1:d])
        for record_every in (2, nothing)
            rngs = Xoshiro.(1:K)
            state = KineticSamplers.init(rngs, correlated, start, Θ)
            rule = LowRankMassAdaptation(; record_every, settings...)
            kernel, masses = tuner(rule, :inverse_mass, low_rank(3), state, correlated; steps = 200)
            @test kernel.params.inverse_mass isa LowRankInverseMass
            held = recording(masses, kernel, state; steps = 200)
            draws, grads = record_blocks!(rngs, correlated, kernel, state, held, 20, block)
            if isnothing(record_every)
                # 200 steps, half discarded, at most 2 * 24 / 3 = 16 held: a record per 7 steps,
                # so every 5th step of a block, and a block per 14 steps.
                @test held.spacing == 14
                ends = filter(s -> s ÷ 14 > (s - block) ÷ 14, block:block:200)
                ends = ends[(floor(Int, 0.5 * length(ends)) + 1):end]
                ends = sort!([ends .- 5; ends])
            else
                ends = filter(s -> s > 100, 2:2:200)
            end
            stored = recorded(held).draws
            @test stored.center == vec(sum(Θ; dims = 2)) ./ K
            @test only(stored.blocks) == draws[:, ends, :] .- stored.center
            @test only(recorded(held).grads.blocks) == grads[:, ends, :]
            fitted = fit!!(kernel, masses, held, correlated).params.inverse_mass
            @test any(!=(1), fitted.vals)
        end
    end

    @testset "store_eltype sets the element type of the records" begin
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        rule = LowRankMassAdaptation(; store_eltype = Float32, record_every = 1)
        kernel, masses = tuner(rule, :inverse_mass, low_rank(d), state, ℓ; steps = 100)
        held = recording(masses, kernel, state; steps = 100)
        draws, _ = record_blocks!(rngs, ℓ, kernel, state, held, 10, block)
        stored = recorded(held).draws
        @test only(stored.blocks) == Float32.(draws[:, 51:100, :] .- stored.center)
        fitted = fit!!(kernel, masses, held, ℓ).params.inverse_mass
        @test eltype(fitted.stds) == Float64
    end

    @testset "the low-rank rule fits the rank of the params" begin
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, start, Θ)
        rule = LowRankMassAdaptation()
        @test_throws "LowRankMassAdaptation fits a LowRankInverseMass, but the kernel's inverse_mass has type Vector{Float64}: start from LowRankInverseMass(diagonal; rank)" tuner(
            rule, :inverse_mass, start, state, ℓ
        )
        @test_throws "the inverse mass has rank 5, but LowRankMassAdaptation needs between 1 and 4: 0 stiff directions and at most 4 fit from the draws" tuner(
            rule, :inverse_mass, low_rank(5), state, ℓ
        )
        kernel, _ = tuner(rule, :inverse_mass, low_rank(2), state, ℓ)
        @test size(kernel.params.inverse_mass.vecs) == (d, 2)
        @test_throws "rank must be at least 1, got 0" LowRankInverseMass(ones(d); rank = 0)
        narrow = LowRankInverseMass(fill(4.0, d); rank = 2, vecs_eltype = Float32)
        @test narrow.stds == fill(2.0, d) && narrow.vecs == zeros(Float32, d, 2) && narrow.vals == ones(2)
    end

    @testset "an explicit record_every holds at most 4 times the bound" begin
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, start, Θ)
        rule = LowRankMassAdaptation(; record_every = 1)
        @test tuner(rule, :inverse_mass, low_rank(d), state, ℓ; steps = 2 * 4 * 128) isa Tuple
        @test_throws "record_every = 1 holds about 1028 steps per chain of 2056, 192.750 KiB" tuner(
            rule, :inverse_mass, low_rank(d), state, ℓ; steps = 2056
        )
    end

    @testset "each recording starts empty at the chains, and restart!! restarts the fit from the kernel" begin
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, ℓ, start, Θ)
        kernel, masses = tuner(VarianceMass(), :inverse_mass, start, state, ℓ)
        old = recording(masses, kernel, state)
        record_blocks!(rngs, ℓ, kernel, state, old, 2, block)
        fresh = recording(masses, kernel, state; steps = 50)
        @test fresh !== old && fresh.steps == 0
        @test fresh.recorders.moments.center == vec(sum(state.θ; dims = 2)) ./ K
        moved = KineticSamplers.with_params(kernel, (; inverse_mass = fill(3.0, d)))
        @test restart!!(moved, masses, old, state, ℓ, (:inverse_mass,)) === moved
        @test masses.fit == fill(3.0, d)
    end

    @testset "a diagonal rule needs a diagonal inverse mass" begin
        state = KineticSamplers.init(Xoshiro.(1:K), ℓ, start, Θ)
        low_rank = KineticSamplers.with_params(
            start, (; inverse_mass = LowRankInverseMass(ones(d), zeros(d, 1), ones(1)))
        )
        @test_throws "VarianceMass fits a diagonal inverse mass, but the kernel's is a LowRankInverseMass" tuner(
            VarianceMass(), :inverse_mass, low_rank, state, ℓ
        )
        @test_throws "VarianceMass fits a floating-point inverse mass, but the kernel's has element type Int64" tuner(
            VarianceMass(), :inverse_mass, KineticSamplers.with_params(start, (; inverse_mass = ones(Int, d))), state, ℓ
        )
        @test_throws "DiagonalMassAdaptation has no tuner for the params field step_size" tuner(
            DiagonalMassAdaptation(), :step_size, start, state, ℓ
        )
    end
end

const HOST = KineticSamplers.Target(nothing)

# The low-rank fit of `rule` to the draws and gradients (`d × n`) of one chain, from the inverse
# mass `previous`, and the summary of its stiff directions.
function low_rank_fit(rule, draws, grads, previous; target = HOST)
    draws, grads = KineticSamplers.KeptSteps([draws]), KineticSamplers.KeptSteps([grads])
    picks = KineticSamplers.chain_columns(draws, previous.stds, axes(only(draws.blocks), 2))
    return KineticSamplers.fit_low_rank(
        rule, target, draws, grads, picks, previous,
        KineticSamplers.initial_hessian_summary(rule.hessian, KineticSamplers.as_target(target), previous)
    )
end

@testset "low-rank fit" begin
    @testset "LowRankMassAdaptation checks its settings" begin
        @test_throws "eigval_cutoff must be greater than 1" LowRankMassAdaptation(; eigval_cutoff = 1.0)
        @test_throws "record_every must be at least 1 or nothing" LowRankMassAdaptation(; record_every = 0)
        @test_throws "max_wide must be nonnegative or nothing" LowRankMassAdaptation(; max_wide = -1)
        @test_throws "storage must be KineticSamplers.Host() or KineticSamplers.Device()" LowRankMassAdaptation(;
            storage = KineticSamplers.Host(; discard = 0.2)
        )
    end

    @testset "max_wide keeps the widest directions" begin
        vals = [50.0, 20.0, 9.0, 4.0, 1.0, 0.3, 0.01]
        vecs = Matrix(1.0I, 7, 7)
        picked, picked_vecs = KineticSamplers.largest_log_eigenvalues(vals, vecs, 4, 2)
        @test picked == [50.0, 20.0, 0.3, 0.01]
        @test picked_vecs == vecs[:, [1, 2, 6, 7]]
        picked, _ = KineticSamplers.largest_log_eigenvalues(vals, vecs, 7, 1)
        @test picked == [50.0, 1.0, 1.0, 1.0, 1.0, 0.3, 0.01]
        @test KineticSamplers.largest_log_eigenvalues(vals, vecs, 7, 7) == (vals, vecs)
    end

    estimate_cases = [
        ("full space", 5, 12, 5, (;), true),
        ("full space, fewer draws than dimensions", 8, 3, 8, (;), true),
        ("full space, rank 2", 8, 12, 2, (;), true),
        ("span of the draws", 60, 12, 24, (; max_fit_draws = 12), false),
        ("span of the draws, rank 3", 60, 12, 3, (; max_fit_draws = 12), false),
    ]
    @testset "the fit matches nutpie's: $name" for (name, d, n, rank, settings, full) in estimate_cases
        rule = LowRankMassAdaptation(; settings...)
        @test KineticSamplers.full_space(rule, d) == full
        rng = Xoshiro(d + n)
        mixing = randn(rng, d, d)
        draws = mixing * randn(rng, d, n) .+ randn(rng, d)
        grads = -(inv(mixing * mixing') * draws) .+ 0.1 .* randn(rng, d, n)
        estimate, _ = low_rank_fit(rule, draws, grads, LowRankInverseMass(ones(d); rank))
        @test size(estimate.vecs, 2) == rank
        # γ = 1e-5 makes the covariances ill-conditioned, and the reference forms their
        # square roots from eigenvalues, which agrees to about the sixth digit.
        @test dense_inverse_mass(estimate) ≈
            nutpie_low_rank(draws, grads, rule.gamma, 2.0; max_rank = rank) rtol = 1.0e-4
        kept = estimate.vecs[:, estimate.vals .!= 1]
        @test kept' * kept ≈ I atol = 1.0e-12
    end

    @testset "the fit matches nutpie's over several parts of the columns" begin
        # Three parts of at most KineticSamplers.FIT_COLUMNS columns, the last one partly filled.
        # The reference's square roots lose the small eigenvalues of the covariances at
        # γ = 1e-5 in this dimension, so γ = 1, with directions strong enough to exceed the
        # cutoff.
        d, n = 4000, 2 * KineticSamplers.FIT_COLUMNS + 5
        rule = LowRankMassAdaptation(; max_fit_draws = n, gamma = 1.0)
        @test !KineticSamplers.full_space(rule, d)
        rng = Xoshiro(16)
        scale = exp.(0.5 .* randn(rng, d))
        U = Matrix(qr(randn(rng, d, 2)).Q)
        λ = [1.0e6, 1.0e-6]
        z = randn(rng, d, n)
        draws = scale .* (z .+ U * ((sqrt.(λ) .- 1) .* (U' * z))) .+ 1
        grads = -(z .+ U * ((1 ./ sqrt.(λ) .- 1) .* (U' * z))) ./ scale
        estimate, _ = low_rank_fit(rule, draws, grads, LowRankInverseMass(ones(d); rank = 6))
        stds, vecs, vals = nutpie_low_rank_factors(draws, grads, rule.gamma, 2.0; max_rank = 6)
        @test length(vals) == 6
        @test sort(estimate.vals) ≈ sort(vals) rtol = 1.0e-8
        apply(stds, vecs, vals, x) = stds .* (x .+ vecs * ((vals .- 1) .* (vecs' * x)))
        probes = randn(rng, d, 4)
        @test apply(estimate.stds, estimate.vecs, estimate.vals, probes) ≈
            apply(stds, vecs, vals, probes) rtol = 1.0e-8
        @test estimate.vecs' * estimate.vecs ≈ I atol = 1.0e-12
    end

    @testset "span_basis stays orthonormal for nearly parallel columns" begin
        base = normalize(randn(Xoshiro(14), 2000))
        data = reduce(hcat, (normalize(base .+ 1.0e-8 .* randn(Xoshiro(i), 2000)) for i in 1:8))
        W = KineticSamplers.span_basis(HOST, data)
        @test size(W) == size(data)
        @test W' * W ≈ I atol = 1.0e-12
        @test data ≈ W * (W' * data) atol = 1.0e-12
        wide = KineticSamplers.span_basis(HOST, randn(Xoshiro(15), 3, 5))
        @test size(wide) == (3, 5)
        @test wide' * wide ≈ Diagonal([1, 1, 1, 0, 0]) atol = 1.0e-12
    end

    @testset "outside_span" begin
        d = 500
        vecs = Matrix(qr(randn(Xoshiro(1), d, 4)).Q)
        vecs[:, 4] .= 0
        directions = hcat(
            normalize(vecs[:, 1:3] * randn(Xoshiro(2), 3)), normalize(randn(Xoshiro(3), d)),
            normalize(vecs[:, 1] .+ 1.0e-3 .* randn(Xoshiro(4), d))
        )
        B = KineticSamplers.outside_span(HOST, vecs, directions)
        @test size(B) == size(directions)
        @test B' * B ≈ Diagonal([1, 1, 0]) atol = 1.0e-12
        @test vecs' * B ≈ zeros(4, 3) atol = 1.0e-12
        outside = directions .- vecs * (vecs' * directions)
        @test outside ≈ B * (B' * outside) atol = 1.0e-12
    end

    @testset "spd_mean is accurate for ill-conditioned matrices" begin
        Q = Matrix(qr(randn(Xoshiro(3), 8, 8)).Q)
        b = Symmetric(Q * Diagonal(10.0 .^ range(0, 12; length = 8)) * Q')
        @test KineticSamplers.spd_mean(b, b) ≈ I atol = 1.0e-8
        @test KineticSamplers.spd_mean(4 .* b, b) ≈ 2I atol = 1.0e-8
        B = randn(Xoshiro(4), 8, 8)
        a = Symmetric(B * B' + I)
        x = KineticSamplers.spd_mean(a, b)
        @test x ≈ x'
        # The product amplifies roundoff in x by b's condition number.
        @test x * b * x ≈ a rtol = 1.0e-5
    end

    @testset "few draws in many dimensions add no spurious directions" begin
        # An exact Gaussian with exact gradients; its low-rank directions (variance 10)
        # are below what 60 draws can resolve in 10⁴ dimensions.
        d, n = 10_000, 60
        rng = Xoshiro(5)
        s = exp.(range(log(0.01), 0; length = d))[randperm(rng, d)]
        U = Matrix(qr(randn(rng, d, 5)).Q)
        z = randn(rng, d, n)
        draws = s .* (z .+ U * ((sqrt(10.0) - 1) .* (U' * z)))
        y = draws ./ s
        grads = -(y .+ U * ((1 / 10 - 1) .* (U' * y))) ./ s
        rule = LowRankMassAdaptation(; max_fit_draws = n)
        estimate, _ = low_rank_fit(rule, draws, grads, LowRankInverseMass(ones(d); rank = 10))
        @test estimate.vals == ones(length(estimate.vals))
    end

    @testset "Float32 draws give the Float64 estimate" begin
        d, n = 2000, 60
        rng = Xoshiro(6)
        U = Matrix(qr(randn(rng, d, 3)).Q)
        z = randn(rng, d, n)
        draws = z .+ U * (9 .* (U' * z))
        grads = -(draws .+ U * ((1 / 100 - 1) .* (U' * draws)))
        rule = LowRankMassAdaptation(; max_fit_draws = n)
        estimate(T) = first(low_rank_fit(rule, T.(draws), T.(grads), LowRankInverseMass(ones(T, d); rank = 10)))
        single, double = estimate(Float32), estimate(Float64)
        @test eltype(single.vecs) === Float32
        @test count(!=(1), double.vals) >= 3
        @test single.vals ≈ double.vals rtol = 1.0e-3
        @test single.stds ≈ double.stds rtol = 1.0e-3
    end

    @testset "a coordinate that does not vary keeps the previous estimate" begin
        d, n = 4, 6
        draws, grads = randn(Xoshiro(1), d, n), randn(Xoshiro(2), d, n)
        draws[2, :] .= 0.5
        grads[2, :] .= -0.25
        previous = LowRankInverseMass(fill(2.0, d); rank = d)
        estimate, _ = low_rank_fit(LowRankMassAdaptation(), draws, grads, previous)
        @test dense_inverse_mass(estimate) == dense_inverse_mass(previous)
    end

    @testset "LowRankMassAdaptation fits evenly spaced steps of every chain" begin
        d, steps, chains = 6, 30, 2
        rule = LowRankMassAdaptation(; max_wide = 2, min_draws = 12, max_fit_draws = 24)
        rotation = Matrix(qr(randn(Xoshiro(7), d, d)).Q)
        λ = [0.01, 0.1, 1, 1, 10, 100]
        X = rotation * (sqrt.(λ) .* randn(Xoshiro(8), d, steps * chains))
        draws = reshape(X, d, steps, chains)
        grads = reshape(-(rotation * Diagonal(1 ./ λ) * rotation') * X, d, steps, chains)
        start = LowRankInverseMass(ones(d); rank = 4)
        previous = KineticSamplers.init_inverse_mass(rule, nothing, start)
        fit(draws, grads) = KineticSamplers.fit_inverse_mass!!(rule, nothing, (; draws, grads), previous)
        spaced = KineticSamplers.fit_selection(steps, rule.max_fit_draws ÷ chains)
        @test length(spaced) == 12 && extrema(spaced) == (1, 30)
        full = fit(draws, grads)
        @test count(!isone, full.inverse_mass.vals) > 0
        by_chain(x) = reshape(permutedims(x[:, spaced, :], (1, 3, 2)), d, :)
        expected, _ = low_rank_fit(rule, by_chain(draws), by_chain(grads), start)
        @test KineticSamplers.leaves(full.inverse_mass) == KineticSamplers.leaves(expected)
        center = randn(Xoshiro(9), d)
        shifted = KineticSamplers.KeptSteps([draws[:, 1:10, :] .- center, draws[:, 11:20, :] .- center, draws[:, 21:30, :] .- center], center)
        @test dense_inverse_mass(fit(shifted, KineticSamplers.KeptSteps([grads[:, i:(i + 9), :] for i in (1, 11, 21)])).inverse_mass) ≈
            dense_inverse_mass(full.inverse_mass) rtol = 1.0e-9
        @test fit(draws[:, 1:5, :], grads[:, 1:5, :]) === previous
        one = fit(draws[:, :, 1], grads[:, :, 1])
        @test KineticSamplers.leaves(one) == KineticSamplers.leaves(fit(draws[:, :, 1:1], grads[:, :, 1:1]))
        @test count(!isone, one.inverse_mass.vals) > 0
        for wrap in (x -> view(x, :, :, :), x -> PermutedDimsArray(permutedims(x, (1, 3, 2)), (1, 3, 2)))
            @test KineticSamplers.leaves(fit(wrap(draws), wrap(grads))) == KineticSamplers.leaves(full)
        end
        @test_throws "fewer than one per chain for 30 chains" fit(zeros(d, 2, 30), zeros(d, 2, 30))
        rngs = Xoshiro.(1:30)
        kernel = KineticKernel(MCLMC(), IsokineticParams(0.5, 1.0, LowRankInverseMass(ones(d); rank = 4)))
        state = KineticSamplers.init(rngs, DiagonalGaussian(ones(d)), kernel, zeros(d, 30))
        @test_throws "fewer than one per chain for 30 chains" tuner(rule, :inverse_mass, kernel, state, DiagonalGaussian(ones(d)))
    end

    @testset "HessianConditioning" begin
        hvp(x, v) = v
        hessian = KineticSamplers.HessianConditioning(hvp)
        @test (hessian.draws, hessian.directions, hessian.block, hessian.iterations) == (2, 8, 16, 3)
        @test_throws "block must be greater than directions = 8, got 8" KineticSamplers.HessianConditioning(hvp; block = 8)
        @test_throws "iterations must be at least 1" KineticSamplers.HessianConditioning(hvp; iterations = 0)
        @test isnothing(KineticSamplers.HessianConditioning().hvp)
        @test KineticSamplers.hessian_slots(hessian) == 8
    end

    @testset "hessian_correction finds the largest curvatures and continues its block" begin
        d = 50
        Q = Matrix(qr(randn(Xoshiro(7), d, d)).Q)
        λ = vcat([100.0, 30.0, 10.0], range(1.0, 2.0; length = d - 3))
        A = Q * Diagonal(λ) * Q'
        inv_mass = LowRankInverseMass(ones(d), zeros(d, 2), ones(2))
        grads = randn(Xoshiro(8), d, 6)
        correct(hessian, draws, basis) =
            KineticSamplers.hessian_correction(hessian, HOST, inv_mass, draws, grads, basis)[3]
        hessian = KineticSamplers.HessianConditioning(
            (x, V) -> A * V; draws = 1, directions = 3, block = 6, iterations = 20
        )
        summary = correct(hessian, zeros(d, 1), zeros(d, 6))
        @test summary.curvatures ≈ [100.0, 30.0, 10.0] rtol = 1.0e-8
        @test abs.(summary.basis[:, 1:3]' * Q[:, 1:3]) ≈ I(3) atol = 1.0e-6
        @test 1.5 < summary.bulk <= 2.0 + 1.0e-12
        @test summary.active == 3 && summary.cap == summary.bulk
        # One iteration from the previous block keeps its directions.
        once = KineticSamplers.HessianConditioning(
            (x, V) -> A * V; draws = 1, directions = 3, block = 6, iterations = 1
        )
        @test correct(once, zeros(d, 1), summary.basis).curvatures ≈ [100.0, 30.0, 10.0] rtol = 1.0e-8
        # The curvature along each direction is the power mean over the draws.
        scaled = KineticSamplers.HessianConditioning(
            (x, V) -> x[1] .* (A * V); draws = 2, directions = 3, block = 6, iterations = 20,
            power = 8
        )
        draws = vcat([1.0 2.0], zeros(d - 1, 2))
        @test correct(scaled, draws, zeros(d, 6)).curvatures ≈
            ((1 + 2^8) / 2)^(1 / 8) .* [100.0, 30.0, 10.0] rtol = 1.0e-8
    end

    @testset "a Hessian that is not finite keeps the previous estimate" begin
        d, n = 40, 12
        draws, grads = randn(Xoshiro(1), d, n), randn(Xoshiro(2), d, n)
        hessian = KineticSamplers.HessianConditioning((x, V) -> NaN .* V; directions = 2, block = 4)
        previous = LowRankInverseMass(fill(2.0, d); rank = 5)
        estimate, summary = low_rank_fit(LowRankMassAdaptation(; max_fit_draws = n, hessian), draws, grads, previous)
        @test estimate === previous && all(isnan, summary.curvatures)
    end

    @testset "a fit on the host infers its type: $what" for (what, hvp) in (
            ("no Hessian", nothing), ("a Hessian", (x, V) -> 2 .* V), ("a Hessian that is not finite", (x, V) -> NaN .* V),
        )
        d, n = 40, 12
        rng = Xoshiro(3)
        recorded = (; draws = randn(rng, d, n, 1), grads = randn(rng, d, n, 1))
        hessian = isnothing(hvp) ? nothing : KineticSamplers.HessianConditioning(hvp; directions = 2, block = 4)
        for max_fit_draws in (n, 4 * d)
            rule = LowRankMassAdaptation(; max_fit_draws, min_draws = 4, hessian)
            previous = KineticSamplers.init_inverse_mass(rule, nothing, LowRankInverseMass(ones(d); rank = 5))
            @test @inferred(KineticSamplers.fit_inverse_mass!!(rule, nothing, recorded, previous)) isa typeof(previous)
        end
    end

    @testset "whiten_on_top scales the whitened coordinates" begin
        d = 7
        rng = Xoshiro(8)
        inv_mass = LowRankInverseMass(
            exp.(randn(rng, d)), Matrix(qr(randn(rng, d, 2)).Q), [4.0, 0.5]
        )
        directions = Matrix(qr(randn(rng, d, 2)).Q)
        shrink = [0.1, 1.0]
        vecs, vals = KineticSamplers.whiten_on_top(HOST, inv_mass, directions, shrink)
        D = Diagonal(inv_mass.stds)
        A = I + inv_mass.vecs * Diagonal(sqrt.(inv_mass.vals) .- 1) * inv_mass.vecs'
        B = I + directions * Diagonal(shrink .- 1) * directions'
        @test dense_inverse_mass(LowRankInverseMass(inv_mass.stds, vecs, vals)) ≈
            D * A * B * A * D
    end

    @testset "stiff directions the draws cannot resolve are found from the Hessian" begin
        # Precision I + 9 U Uᵀ: 5 directions of curvature 10, below what 60 draws resolve in
        # 5000 dimensions.
        d, n = 5000, 60
        rng = Xoshiro(9)
        U = Matrix(qr(randn(rng, d, 5)).Q)
        precision(v) = v .+ U * (9 .* (U' * v))
        z = randn(rng, d, n)
        draws = z .+ U * ((1 / sqrt(10) - 1) .* (U' * z))
        grads = -precision(draws)
        λmax(e) = begin
            C(x) = e.stds .* (x .+ e.vecs * ((sqrt.(e.vals) .- 1) .* (e.vecs' * x)))
            x = normalize(randn(Xoshiro(10), d))
            λ = 0.0
            for _ in 1:200
                y = C(precision(C(x)))
                λ, x = dot(x, y), normalize(y)
            end
            λ
        end
        estimate(hessian) = low_rank_fit(
            LowRankMassAdaptation(; max_fit_draws = n, hessian), draws, grads,
            LowRankInverseMass(ones(d); rank = 10 + KineticSamplers.hessian_slots(hessian))
        )
        # A first fit starts from the gradients alone, whose stiff part is small against
        # 5000 dimensions of bulk, so it takes more than the default iterations.
        hessian = KineticSamplers.HessianConditioning((x, v) -> precision(v); iterations = 10)
        without, no_summary = estimate(nothing)
        @test λmax(without) > 9
        @test no_summary == (;)
        with_hessian, summary = estimate(hessian)
        @test λmax(with_hessian) < 1.2
        @test count(<(0.2), with_hessian.vals) == 5
        @test length(summary.curvatures) == hessian.directions
        @test summary.active == count(>(summary.cap), summary.curvatures)
        @test summary.cap == hessian.level * summary.bulk
        @test 0.9 < summary.bulk < 1.1
        @test count(ψ -> 9 < ψ < 11, summary.curvatures) == 5
    end

    @testset "records on the chains' backend give the same warmup as on the host" begin
        dim, K = 60, 2
        target = StiffGaussian(Matrix(qr(randn(Xoshiro(11), dim, 2)).Q), 10.0)
        fitted = map((KineticSamplers.Host(), KineticSamplers.Device())) do storage
            rngs = Xoshiro.(1:K)
            kernel = KineticKernel(WALNUTS(), WalnutsParams(0.1, LowRankInverseMass(ones(dim); rank = 6)))
            state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(13), dim, K))
            adaptation = KineticSamplers.Adaptation(
                400; block = 5, inverse_mass = LowRankMassAdaptation(; max_fit_draws = 24, storage)
            )
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
            for _ in 1:30
                KineticSamplers.step_warmup!(rngs, adapter, state, target)
            end
            adapter = KineticSamplers.to_backend(KineticSamplers.Target(target), KineticSamplers.to_host(adapter), state)
            KineticSamplers.warmup!(rngs, adapter, state, target).params.inverse_mass
        end
        @test any(!=(1), first(fitted).vals)
        @test KineticSamplers.leaves(fitted[1]) == KineticSamplers.leaves(fitted[2])
    end

    @testset "stiff directions raise the adapted step size" begin
        # 5 directions of curvature 10 in 3000 dimensions, which fits of 20 draws miss.
        target = StiffGaussian(Matrix(qr(randn(Xoshiro(11), 3000, 5)).Q), 10.0)
        hessian = KineticSamplers.HessianConditioning((x, v) -> precision(target, v))
        schedule = [
            KineticSamplers.Segment(50, :step_size),
            KineticSamplers.Segment(100, :step_size, :inverse_mass; every = 10, restart = false),
            KineticSamplers.Segment(100, :step_size),
        ]
        adapted = map((nothing, hessian)) do hessian
            rngs = [Xoshiro(12)]
            inverse_mass = LowRankInverseMass(ones(3000); rank = 20 + KineticSamplers.hessian_slots(hessian))
            kernel = KineticKernel(WALNUTS(), WalnutsParams(0.1, inverse_mass))
            state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(13), 3000, 1))
            adaptation = KineticSamplers.Adaptation(
                schedule; block = 1, inverse_mass = LowRankMassAdaptation(; max_fit_draws = 20, hessian)
            )
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
            KineticSamplers.warmup!(rngs, adapter, state, target).params
        end
        @test count(<(0.5), adapted[2].inverse_mass.vals) == 5
        @test count(<(0.5), adapted[1].inverse_mass.vals) < 5
        @test adapted[2].step_size > 1.15 * adapted[1].step_size
    end

    @testset "Hessian-vector products" begin
        d = 8
        Q = Matrix(qr(randn(Xoshiro(4), d, d)).Q)
        A = Q * Diagonal(exp.(range(log(0.05), log(20.0); length = d))) * Q'
        x, V = randn(Xoshiro(13), d), randn(Xoshiro(14), d, 3)
        @test !KineticSamplers.has_hessian_vector_product(Quartic(A))
        @test_throws "the log density has no Hessian-vector product" (
            KineticSamplers.logdensity_and_hessian_vector_product(Quartic(A), x, V[:, 1])
        )
        @test_throws "pass `hvp` to HessianConditioning" KineticSamplers.negative_hessian_products(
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
        dim, K = 40, 4
        directions = Matrix(qr(randn(Xoshiro(18), dim, 2)).Q)
        gaussian = StiffGaussian(directions, 100.0)
        start = randn(Xoshiro(19), dim, K)
        calls = Ref(0)
        explicit(θ, V) = (calls[] += 1; stack(v -> precision(gaussian, v), eachcol(V)))
        settings = (; directions = 2, block = 6)
        θ, V = randn(Xoshiro(20), dim), randn(Xoshiro(21), dim, 3)
        target = KineticSamplers.Target(gaussian)
        default = KineticSamplers.hessian_products(target, KineticSamplers.HessianConditioning(; settings...))
        @test default(θ, V) == explicit(θ, V)
        given = KineticSamplers.HessianConditioning(explicit; settings...)
        @test KineticSamplers.hessian_products(target, given) === explicit
        function conditioned_warmup(hessian, ℓ)
            rngs = [Xoshiro(100 + k) for k in 1:K]
            kernel = KineticKernel(MCLMC(), IsokineticParams(0.5, sqrt(dim), LowRankInverseMass(ones(dim); rank = 12)))
            state = KineticSamplers.init(rngs, ℓ, kernel, start)
            adaptation = KineticSamplers.Adaptation(
                3000; block = 10, trajectory_length = nothing, inverse_mass = LowRankMassAdaptation(; hessian)
            )
            adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, adaptation, state)
            return state, KineticSamplers.warmup!(rngs, adapter, state, ℓ).params, KineticSamplers.warmup_history(adapter)
        end
        calls[] = 0
        chains, params, history = conditioned_warmup(KineticSamplers.HessianConditioning(; settings...), gaussian)
        @test calls[] == 0
        expected_chains, expected_params, expected = conditioned_warmup(given, gaussian)
        @test calls[] > 0
        @test isequal(history, expected)
        # The Hessian-vector products of the stiff directions and the curvature cap take no
        # steps from the warmup.
        @test history.steps == 10 .* eachindex(history.steps)
        @test last(history.steps) == 3000
        @test KineticSamplers.leaves(params) == KineticSamplers.leaves(expected_params)
        @test chains.θ == expected_chains.θ
        @test_throws "pass `hvp` to HessianConditioning" conditioned_warmup(
            KineticSamplers.HessianConditioning(; settings...), CorrelatedGaussian(zeros(dim), I(dim))
        )
    end
end
