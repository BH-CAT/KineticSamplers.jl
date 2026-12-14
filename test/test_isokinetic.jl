using KineticSamplers: MAMS, MCLMC, IsokineticAdaptation, IsokineticParams, IsokineticState,
    FixedTrajectory, AutocorrelationTrajectory, Leapfrog, McLachlan, BAOAB, LangevinRefresh
using LinearAlgebra: Adjoint, dot, norm

struct TrajectoryIsokinetic <: KineticSamplers.AbstractIsokinetic end

@testset "sampler types" begin
    @test WALNUTS() isa KineticSamplers.AbstractKineticAlgorithm
    @test !(WALNUTS() isa KineticSamplers.AbstractIsokinetic)
    @test MAMS() isa KineticSamplers.AbstractIsokinetic
    @test MCLMC() isa KineticSamplers.AbstractIsokinetic
    @test KineticSamplers.AbstractIsokinetic <: KineticSamplers.AbstractKineticAlgorithm
end

function correlated_target(d)
    A = randn(Xoshiro(1), d, d)
    return CorrelatedGaussian(zeros(d), A * A' / d + 0.1I)
end

"""
    NaNAway(θ0)

A standard Gaussian whose log density is NaN everywhere except at `θ0`.
"""
struct NaNAway{V}
    θ0::V
end

(target::NaNAway)(θ) = (θ == target.θ0 ? -0.5 * sum(abs2, θ) : NaN, -θ)
LogDensityProblems.dimension(target::NaNAway) = length(target.θ0)
LogDensityProblems.capabilities(::Type{<:NaNAway}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(target::NaNAway, θ) = first(target(θ))
LogDensityProblems.logdensity_and_gradient(target::NaNAway, θ) = target(θ)

"""
    CountingVecs(vecs)

`vecs`, counting its products with vectors, by itself or by its adjoint, in `count[]`.
"""
struct CountingVecs{M} <: AbstractMatrix{Float64}
    vecs::M
    count::Base.RefValue{Int}
end

CountingVecs(vecs) = CountingVecs(vecs, Ref(0))
Base.size(A::CountingVecs) = size(A.vecs)
Base.getindex(A::CountingVecs, i::Int, j::Int) = A.vecs[i, j]
Base.:*(A::CountingVecs, x::AbstractVector) = (A.count[] += 1; A.vecs * x)
Base.:*(A::Adjoint{<:Any, <:CountingVecs}, x::AbstractVector) =
    (parent(A).count[] += 1; parent(A).vecs' * x)

function integrate(alg, ℓ, inv_mass, state, h, n)
    kinetic_change = 0.0
    for _ in 1:n
        state, k = KineticSamplers.isokinetic_step(alg.integrator, ℓ, inv_mass, state, h)
        kinetic_change += k
    end
    return state, kinetic_change
end

@testset "init names the method the autocorrelation window needs" begin
    @test_throws "AutocorrelationTrajectory needs a method of KineticSamplers.autocorrelation_trajectory_length for TrajectoryIsokinetic" KineticSamplers.init(
        Xoshiro(0), DiagonalGaussian(ones(3)),
        IsokineticAdaptation(1000; trajectory = AutocorrelationTrajectory()),
        TrajectoryIsokinetic(), zeros(3)
    )
end

@testset "isokinetic samplers" begin
    @testset "constructors" begin
        @test MAMS().integrator === McLachlan() && MAMS().thin == 1
        @test MCLMC().integrator === McLachlan()
        @test MCLMC(; integrator = Leapfrog()).integrator === Leapfrog()
        @test MCLMC(; integrator = Leapfrog()) isa MCLMC{Float64, Leapfrog}
        @test KineticSamplers.gradients_per_step(MAMS(; integrator = Leapfrog())) == 1
        @test KineticSamplers.gradients_per_step(MCLMC()) == 2
        @test KineticSamplers.gradients_per_step(MCLMC(; integrator = BAOAB())) == 1
        @test KineticSamplers.default_mode_phase(MCLMC(; integrator = BAOAB())) == 1.2
        @test_throws "BAOAB refreshes the velocity inside each MCLMC step, which MAMS does not" MAMS(;
            integrator = BAOAB()
        )
        @test MCLMC().divergence_threshold == 0.25
        @test_throws "divergence_threshold must be positive" MCLMC(; divergence_threshold = 0)
        @test MCLMC().max_error == 0.25 && MCLMC().max_step_halvings == 3
        @test MCLMC(; divergence_threshold = 0.5).max_error == 0.5
        @test MCLMC(; max_error = 0.1f0).max_error isa Float64
        @test MCLMC(; divergence_threshold = 1) isa MCLMC{Float64}
        @test MCLMC(McLachlan(), 1, 1, 3) == MCLMC(; divergence_threshold = 1.0, max_error = 1.0)
        @test_throws "max_error must be positive and at most divergence_threshold" MCLMC(;
            max_error = 0.3
        )
        @test_throws "max_error must be positive and at most divergence_threshold" MCLMC(;
            max_error = 0
        )
        @test_throws "max_step_halvings must be nonnegative" MCLMC(; max_step_halvings = -1)
        @test_throws "thin must be at least 1" MAMS(; thin = 0)
        @test_throws MethodError MAMS(:mclachlan, 1, true, :full)
        @test_throws "step_size must be finite and positive" IsokineticParams(0.0, 1.0, ones(2))
        @test_throws "trajectory_length must be positive" IsokineticParams(0.1, 0.0, ones(2))
        @test IsokineticParams(0.1, Inf, ones(2)).trajectory_length == Inf
        @test IsokineticParams(0.1, 1.0, ones(2)).substeps == 1
        @test_throws "substeps must be a positive integer, got 0" IsokineticParams(
            0.1, 1.0, ones(2), 0
        )
        @test_throws "substeps must be a positive integer, got 2.0" IsokineticParams(
            0.1, 1.0, ones(2), 2.0
        )
        @test_throws "MAMS takes substeps = 1, got 2" KineticSamplers.kernel_step(
            Xoshiro(1), DiagonalGaussian(ones(3)), MAMS(),
            IsokineticParams(0.1, 1.0, ones(3), 2),
            KineticSamplers.init(Xoshiro(1), DiagonalGaussian(ones(3)), MAMS(), zeros(3))
        )
        @test_throws "isokinetic dynamics need at least 2 dimensions" KineticSamplers.init(
            Xoshiro(0), DiagonalGaussian([1.0]), MAMS(), [0.0]
        )
        state = KineticSamplers.init(Xoshiro(1), DiagonalGaussian(ones(3)), MAMS(), zeros(3))
        @test sum(abs2, state.u) ≈ 1
        @test_throws DimensionMismatch KineticSamplers.kernel_step(
            Xoshiro(1), DiagonalGaussian(ones(3)), MAMS(),
            IsokineticParams(0.1, 1.0, ones(2)), state
        )
    end

    @testset "whitening factors the inverse mass" begin
        d = 6
        vecs = Matrix(qr(randn(Xoshiro(2), d, 2)).Q)[:, 1:2]
        inv_mass = LowRankInverseMass(collect(range(0.5, 2.0; length = d)), vecs, [4.0, 0.25])
        Σ = Diagonal(inv_mass.stds) * (I + vecs * Diagonal(inv_mass.vals .- 1) * vecs') *
            Diagonal(inv_mass.stds)
        L =
            reduce(
            hcat,
            KineticSamplers.unwhitened(inv_mass, e) for e in eachcol(Matrix(1.0I, d, d))
        )
        Lt =
            reduce(hcat, KineticSamplers.whitened(inv_mass, e) for e in eachcol(Matrix(1.0I, d, d)))
        @test L * L' ≈ Σ
        @test Lt ≈ L'
        @test KineticSamplers.whitened([4.0, 9.0], [1.0, 1.0]) == [2.0, 3.0]
    end

    targets = [
        ("diagonal mass", correlated_target(8), ones(8)),
        (
            "low-rank mass", correlated_target(8),
            LowRankInverseMass(
                fill(0.8, 8), Matrix(qr(randn(Xoshiro(3), 8, 2)).Q)[:, 1:2], [2.0, 0.5]
            ),
        ),
    ]
    @testset "integrator is second order and reversible: $integrator, $name" for
        integrator in (McLachlan(), Leapfrog()), (name, ℓ, inv_mass) in targets
        alg = MCLMC(; integrator)
        start = KineticSamplers.init(Xoshiro(5), ℓ, alg, randn(Xoshiro(4), 8))
        errors = map((0.2, 0.1)) do h
            state, k = integrate(alg, ℓ, inv_mass, start, h, round(Int, 2 / h))
            abs(k - (state.logp - start.logp))
        end
        @test 3.5 < errors[1] / errors[2] < 4.5
        there, k_there = integrate(alg, ℓ, inv_mass, start, 0.1, 30)
        flipped = IsokineticState(there.θ, -there.u, there.logp, there.grad)
        back, k_back = integrate(alg, ℓ, inv_mass, flipped, 0.1, 30)
        @test back.θ ≈ start.θ atol = 1.0e-12
        @test back.u ≈ -start.u atol = 1.0e-12
        @test k_there + k_back ≈ 0 atol = 1.0e-10
    end

    @testset "a zero gradient leaves the velocity unchanged" begin
        u = [0.6, 0.8]
        new_u, k = KineticSamplers.isokinetic_velocity(ones(2), u, zeros(2), 0.5)
        @test new_u == u
        @test k == 0
    end

    @testset "a velocity against the gradient survives rounding" begin
        g = randn(Xoshiro(1), 5)
        e = (1 / norm(g)) .* g
        @test dot(-e, e) < -1
        # δ = 20 makes ζ² far below the rounding error of u ⋅ e.
        new_u, k = KineticSamplers.isokinetic_velocity(-e, g, 20 * 4 / norm(g))
        @test isfinite(k)
        @test norm(new_u) ≈ 1
    end

    @testset "trajectories pass on the whitened gradient: $integrator" for integrator in
        (Leapfrog(), McLachlan())
        d = 6
        vecs = CountingVecs(Matrix(qr(randn(Xoshiro(2), d, 2)).Q)[:, 1:2])
        inv_mass = LowRankInverseMass(fill(0.8, d), vecs, [2.0, 0.5])
        alg = MAMS(; integrator)
        ℓ = correlated_target(d)
        state = KineticSamplers.init(Xoshiro(4), ℓ, alg, randn(Xoshiro(3), d))
        _, info =
            KineticSamplers.kernel_step(
            Xoshiro(5), ℓ, alg, IsokineticParams(0.3, 2.0, inv_mass),
            state
        )
        # Each product with the inverse mass is one product with vecs' and one with vecs.
        @test vecs.count[] == 2 * (1 + 2 * info.num_grads)
        vecs.count[] = 0
        alg = MCLMC(; integrator)
        state = KineticSamplers.init(Xoshiro(4), ℓ, alg, randn(Xoshiro(3), d))
        params = IsokineticParams(0.3, 2.0, inv_mass)
        _, trace = KineticSamplers.run(Xoshiro(5), ℓ, alg, params, state, 10)
        # MCLMC also whitens the gradient it starts each of the 10 steps from.
        @test vecs.count[] == 2 * (10 + 2 * sum(trace.num_grads))
    end

    @testset "the number of steps has the requested mean" begin
        for μ in (1.0, 1.7, 5.0, 12.3)
            s = KineticSamplers.num_steps_scale(μ)
            n = ceil.(Int, rand(Xoshiro(6), 200_000) .* s)
            @test mean(n) ≈ μ rtol = 0.01
        end
    end

    @testset "MAMS samples a correlated Gaussian: $integrator" for integrator in (McLachlan(), Leapfrog())
        ℓ = correlated_target(8)
        Σ = inv(ℓ.precision)
        alg = MAMS(; integrator)
        params = IsokineticParams(0.5, 3.0, ones(8))
        _, trace =
            KineticSamplers.run(
            Xoshiro(7), ℓ, alg, params, KineticSamplers.init(Xoshiro(0), ℓ, alg, zeros(8)),
            20_000
        )
        @test 0.5 < mean(trace.accept_prob) < 1
        @test mean(trace.num_steps) ≈ 6 rtol = 0.05
        @test all(trace.num_grads .== KineticSamplers.gradients_per_step(alg) .* trace.num_steps)
        for j in 1:8
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - Σ[j, j]) / mcse(abs2.(x))) < 5
        end
    end

    @testset "Langevin MAMS samples a correlated Gaussian: $integrator" for integrator in
        (McLachlan(), Leapfrog())
        ℓ = correlated_target(8)
        Σ = inv(ℓ.precision)
        alg = MAMS(; integrator, refresh = LangevinRefresh())
        params = IsokineticParams(0.5, 3.0, ones(8))
        _, trace =
            KineticSamplers.run(
            Xoshiro(7), ℓ, alg, params, KineticSamplers.init(Xoshiro(0), ℓ, alg, zeros(8)),
            20_000
        )
        @test 0.5 < mean(trace.accept_prob) < 1
        @test all(==(6), trace.num_steps)
        for j in 1:8
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - Σ[j, j]) / mcse(abs2.(x))) < 5
        end
    end

    @testset "Langevin MAMS refreshes the velocity between steps and stays put on rejection" begin
        d = 5
        ℓ = correlated_target(d)
        params = IsokineticParams(0.4, 2.0, ones(d))
        state = KineticSamplers.init(Xoshiro(4), ℓ, MAMS(), randn(Xoshiro(3), d))
        # 5 steps: one velocity at the start, a noise draw after each of the first 4 steps.
        draws = ScriptedDraws(randn(Xoshiro(1), d, 5), Bool[], [0.999999])
        _, info = KineticSamplers.kernel_step(draws, ℓ, MAMS(; refresh = LangevinRefresh()), params, state)
        @test draws.used == [5, 0, 1]
        @test info.num_steps == 5
        # Without noise the trajectory is that of a full-refresh transition of 5 steps.
        quiet = ScriptedDraws([randn(Xoshiro(1), d, 1) zeros(d, 4)], Bool[], [0.0])
        refreshed, _ = KineticSamplers.kernel_step(quiet, ℓ, MAMS(; refresh = LangevinRefresh()), params, state)
        full = ScriptedDraws(randn(Xoshiro(1), d, 1), Bool[], [0.5, 0.0])
        expected, full_info = KineticSamplers.kernel_step(full, ℓ, MAMS(), params, state)
        @test full_info.num_steps == 5
        @test refreshed.θ ≈ expected.θ
        # A rejection keeps the start.
        reject = ScriptedDraws(randn(Xoshiro(1), d, 5), Bool[], [1.0])
        stayed, info = KineticSamplers.kernel_step(reject, ℓ, MAMS(; refresh = LangevinRefresh()), params, state)
        @test !info.accepted
        @test stayed.θ == state.θ && stayed.logp == state.logp
        @test MAMS(; refresh = LangevinRefresh()) isa MAMS{McLachlan, LangevinRefresh}
        @test KineticSamplers.draws_per_step(MAMS(; thin = 2, refresh = LangevinRefresh())) == (2, 0, 2)
        @test KineticSamplers.draws_per_step(MAMS(; thin = 2)) == (2, 0, 4)
    end

    @testset "thinned MAMS keeps every thin-th transition" begin
        ℓ = correlated_target(4)
        params = IsokineticParams(0.5, 1.5, ones(4))
        state = KineticSamplers.init(Xoshiro(19), ℓ, MAMS(), ones(4))
        _, every = KineticSamplers.run(Xoshiro(20), ℓ, MAMS(), params, state, 60)
        _, thinned = KineticSamplers.run(Xoshiro(20), ℓ, MAMS(; thin = 5), params, state, 12)
        blocks = reshape(1:60, 5, 12)
        @test thinned.positions == every.positions[:, 5:5:60]
        @test thinned.logp == every.logp[5:5:60]
        @test thinned.num_grads == vec(sum(every.num_grads[blocks]; dims = 1))
        @test thinned.num_steps == vec(sum(every.num_steps[blocks]; dims = 1))
        @test thinned.accept_prob ≈ vec(mean(every.accept_prob[blocks]; dims = 1))
        @test thinned.energy_error ≈ vec(mean(every.energy_error[blocks]; dims = 1))
        @test thinned.accepted == vec(any(every.accepted[blocks]; dims = 1))
        @test_throws "the autocorrelation window needs MAMS with thin = 1" KineticSamplers.warmup(
            Xoshiro(21), ℓ,
            IsokineticAdaptation(1000; trajectory = AutocorrelationTrajectory()), MAMS(; thin = 2),
            ones(4)
        )
    end

    @testset "non-finite energies: $(nameof(typeof(alg)))" for alg in (MAMS(), MCLMC())
        θ0 = [0.1, 0.2, 0.3]
        ℓ = NaNAway(θ0)
        state = KineticSamplers.init(Xoshiro(8), ℓ, alg, θ0)
        new_state, info = KineticSamplers.kernel_step(
            Xoshiro(8), ℓ, alg, IsokineticParams(0.1, 1.0, ones(3)), state
        )
        @test new_state.θ == θ0
        @test !isfinite(info.energy_error)
        if alg isa MAMS
            @test !info.accepted && info.accept_prob == 0
        else
            @test info.diverged
            @test new_state.u != state.u && sum(abs2, new_state.u) ≈ 1
        end
    end

    @testset "MCLMC diverges at a large finite energy error" begin
        ℓ = DiagonalGaussian(ones(3))
        state = KineticSamplers.init(Xoshiro(8), ℓ, MCLMC(), [0.1, 0.2, 0.3])
        params = IsokineticParams(100.0, 1.0, ones(3))
        new_state, info = KineticSamplers.kernel_step(Xoshiro(8), ℓ, MCLMC(), params, state)
        @test isfinite(info.energy_error) && abs(info.energy_error) > 0.25 * sqrt(3)
        @test info.diverged
        @test new_state.θ == state.θ && new_state.logp == state.logp
        @test new_state.u != state.u && sum(abs2, new_state.u) ≈ 1
        unbounded = MCLMC(; divergence_threshold = Inf)
        moved, info = KineticSamplers.kernel_step(Xoshiro(8), ℓ, unbounded, params, state)
        @test !info.diverged && moved.θ != state.θ
    end

    @testset "MCLMC halves a step until its energy error is within max_error" begin
        d = 8
        ℓ = correlated_target(d)
        alg = MCLMC(; max_error = 0.01, max_step_halvings = 6)
        state = KineticSamplers.init(Xoshiro(8), ℓ, alg, randn(Xoshiro(3), d))
        params = IsokineticParams(2.0, 3.0, ones(d))
        new_state, info = KineticSamplers.kernel_step(Xoshiro(8), ℓ, alg, params, state)
        k = info.step_halvings
        @test 0 < k <= 6 && !info.diverged
        @test abs(info.energy_error) <= 0.01 * sqrt(d)
        @test info.num_grads == KineticSamplers.gradients_per_step(alg) * (2^(k + 1) - 1)
        rng = Xoshiro(8)
        u = KineticSamplers.partial_refresh(rng, state.u, 1.0, 3.0)
        start = IsokineticState(state.θ, u, state.logp, state.grad)
        energy_error(n) = let (moved, kinetic_change) = integrate(alg, ℓ, ones(d), start, 2.0 / n, n)
            kinetic_change - (moved.logp - start.logp)
        end
        moved, _ = integrate(alg, ℓ, ones(d), start, 2.0 / 2^k, 2^k)
        @test new_state.θ ≈ moved.θ rtol = 1.0e-12
        @test info.energy_error ≈ energy_error(2^k) rtol = 1.0e-10
        @test abs(energy_error(2^(k - 1))) > 0.01 * sqrt(d)
        plain, plain_info = KineticSamplers.kernel_step(
            Xoshiro(8), ℓ, MCLMC(; max_error = 0.01, max_step_halvings = 0), params, state
        )
        @test plain_info.step_halvings == 0 &&
            plain_info.num_grads == KineticSamplers.gradients_per_step(alg)
        @test plain_info.energy_error ≈ energy_error(1) rtol = 1.0e-10
        small = IsokineticParams(0.05, 3.0, ones(d))
        unhalved, unhalved_info = KineticSamplers.kernel_step(Xoshiro(8), ℓ, alg, small, state)
        reference, reference_info = KineticSamplers.kernel_step(Xoshiro(8), ℓ, MCLMC(), small, state)
        @test unhalved_info.step_halvings == 0
        @test unhalved.θ == reference.θ && unhalved.u == reference.u
        @test unhalved_info == reference_info
    end

    @testset "MCLMC diverges when the halvings run out" begin
        ℓ = DiagonalGaussian(ones(3))
        alg = MCLMC(; max_step_halvings = 1)
        state = KineticSamplers.init(Xoshiro(8), ℓ, alg, [0.1, 0.2, 0.3])
        new_state, info =
            KineticSamplers.kernel_step(
            Xoshiro(8), ℓ, alg, IsokineticParams(100.0, 1.0, ones(3)),
            state
        )
        @test info.diverged && info.step_halvings == 1
        @test info.num_grads == 3 * KineticSamplers.gradients_per_step(alg)
        @test new_state.θ == state.θ
    end

    @testset "MCLMC adaptation stays near the mode from a far too large first step" begin
        d = 8
        scales = collect(range(1.0e-3, 3.0e-3; length = d))
        ℓ = DiagonalGaussian(scales)
        adapt = IsokineticAdaptation(2000; trajectory = FixedTrajectory(), mass = ones(d))
        state, params, traces = KineticSamplers.warmup(Xoshiro(30), ℓ, adapt, MCLMC(), zeros(d))
        @test any(traces.main.diverged)
        @test minimum(traces.main.logp) > -1000
        @test 0.1 < params.step_size / (sqrt(d) * minimum(scales)) < 10
    end

    @testset "MCLMC with a small step samples a correlated Gaussian" begin
        ℓ = correlated_target(8)
        Σ = inv(ℓ.precision)
        alg = MCLMC()
        params = IsokineticParams(0.5, 3.0, ones(8))
        state = KineticSamplers.init(Xoshiro(9), ℓ, alg, zeros(8))
        _, trace = KineticSamplers.run(Xoshiro(10), ℓ, alg, params, state, 100_000)
        @test !any(trace.diverged)
        @test var(trace.energy_error) / 8 < 1.0e-3
        @test all(trace.num_grads .== KineticSamplers.gradients_per_step(alg))
        for j in 1:8
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - Σ[j, j]) / mcse(abs2.(x))) < 5
        end
    end

    # The variance of the coordinates with scale `stiff` relative to it, under MCLMC with
    # `integrator` at phase per step `x` along them, in `d` dimensions with unit bulk scales.
    function stiff_variance_factor(integrator, x; d = 1000, n_stiff = 10, steps = 60_000)
        h = 0.05 * sqrt(d)
        stiff = 0.05 / x
        scales = [fill(stiff, n_stiff); ones(d - n_stiff)]
        ℓ = DiagonalGaussian(scales)
        alg = MCLMC(; integrator, max_step_halvings = 0)
        params = IsokineticParams(h, 12 * sqrt(d), ones(d))
        rng = Xoshiro(14)
        state = KineticSamplers.init(rng, ℓ, alg, scales .* randn(Xoshiro(13), d))
        total, count = 0.0, 0
        for block in 1:(steps ÷ 1000)
            state, trace = KineticSamplers.run(rng, ℓ, alg, params, state, 1000)
            block > 5 || continue
            total += sum(abs2, trace.positions[1:n_stiff, :]) / stiff^2
            count += n_stiff * 1000
        end
        return total / count
    end

    @testset "MCLMC with BAOAB keeps a stiff mode's variance" begin
        @test abs(stiff_variance_factor(BAOAB(), 1.5) - 1) < 0.12
        # McLachlan narrows it: by 0.675 at x = 2.2 (see the stiff-mode docs).
        @test stiff_variance_factor(McLachlan(), 2.2) < 0.8
    end

    @testset "a BAOAB step refreshes the velocity in its middle" begin
        d = 8
        ℓ = correlated_target(d)
        lf = MCLMC(; integrator = Leapfrog())
        state = KineticSamplers.init(Xoshiro(8), ℓ, lf, randn(Xoshiro(3), d))
        noise = KineticSamplers.draw_momentum(Xoshiro(8), state.u)
        h, L = 0.05, 3.0
        new_state, info = KineticSamplers.kernel_step(
            Xoshiro(8), ℓ, MCLMC(; integrator = BAOAB()), IsokineticParams(h, L, ones(d)), state
        )
        u, k1 = KineticSamplers.isokinetic_velocity(state.u, state.grad, h / 2)
        θ = state.θ .+ (h / 2) .* u
        u = KineticSamplers.refreshed(u, noise, h, L)
        θ = θ .+ (h / 2) .* u
        logp, grad = ℓ(θ)
        u, k2 = KineticSamplers.isokinetic_velocity(u, grad, h / 2)
        @test info.step_halvings == 0 && info.num_grads == 1
        @test new_state.θ ≈ θ rtol = 1.0e-12
        @test new_state.u ≈ u rtol = 1.0e-12
        @test info.energy_error ≈ k1 + k2 - (logp - state.logp) rtol = 1.0e-10
        # A halved step: half its leapfrog substeps, the refresh, then the rest.
        alg = MCLMC(; integrator = BAOAB(), max_error = 0.01, max_step_halvings = 6)
        halved, info = KineticSamplers.kernel_step(Xoshiro(8), ℓ, alg, IsokineticParams(2.0, L, ones(d)), state)
        k = info.step_halvings
        @test 0 < k <= 6 && !info.diverged
        @test info.num_grads == 2^(k + 1) - 1
        n = 2^k
        first_half, k1 = integrate(lf, ℓ, ones(d), state, 2.0 / n, n ÷ 2)
        mid = IsokineticState(
            first_half.θ, KineticSamplers.refreshed(first_half.u, noise, 2.0, L), first_half.logp,
            first_half.grad
        )
        moved, k2 = integrate(lf, ℓ, ones(d), mid, 2.0 / n, n ÷ 2)
        @test halved.θ ≈ moved.θ rtol = 1.0e-12
        @test halved.u ≈ moved.u rtol = 1.0e-12
        @test info.energy_error ≈ k1 + k2 - (moved.logp - state.logp) rtol = 1.0e-10
    end

    @testset "an MCLMC step of n substeps: $integrator, n = $n" for
        integrator in (McLachlan(), Leapfrog()), n in (1, 3)
        d = 8
        ℓ = correlated_target(d)
        alg = MCLMC(; integrator, max_step_halvings = 0)
        state = KineticSamplers.init(Xoshiro(8), ℓ, alg, randn(Xoshiro(3), d))
        h, L = 0.3, 3.0
        new_state, info =
            KineticSamplers.kernel_step(Xoshiro(8), ℓ, alg, IsokineticParams(h, L, ones(d), n), state)
        rng = Xoshiro(8)
        u = KineticSamplers.partial_refresh(rng, state.u, h / 2, L)
        start = IsokineticState(state.θ, u, state.logp, state.grad)
        moved, kinetic_change = integrate(alg, ℓ, ones(d), start, h / n, n)
        @test info.step_halvings == 0 && info.num_grads == KineticSamplers.gradients_per_step(alg) * n
        @test new_state.θ ≈ moved.θ rtol = 1.0e-12
        @test new_state.u ≈ KineticSamplers.partial_refresh(rng, moved.u, h / 2, L) rtol = 1.0e-12
        @test info.energy_error ≈ kinetic_change - (moved.logp - start.logp) rtol = 1.0e-10
    end

    @testset "a BAOAB step of n substeps refreshes at the middle of its time: n = $n" for n in (2, 3)
        d = 8
        ℓ = correlated_target(d)
        lf = MCLMC(; integrator = Leapfrog())
        state = KineticSamplers.init(Xoshiro(8), ℓ, lf, randn(Xoshiro(3), d))
        noise = KineticSamplers.draw_momentum(Xoshiro(8), state.u)
        h, L = 0.3, 3.0
        new_state, info = KineticSamplers.kernel_step(
            Xoshiro(8), ℓ, MCLMC(; integrator = BAOAB(), max_step_halvings = 0),
            IsokineticParams(h, L, ones(d), n), state
        )
        s = h / n
        if iseven(n)
            first_half, k1 = integrate(lf, ℓ, ones(d), state, s, n ÷ 2)
            mid = IsokineticState(
                first_half.θ, KineticSamplers.refreshed(first_half.u, noise, h, L),
                first_half.logp, first_half.grad
            )
            moved, k2 = integrate(lf, ℓ, ones(d), mid, s, n ÷ 2)
            kinetic_change = k1 + k2
        else
            before, k1 = integrate(lf, ℓ, ones(d), state, s, n ÷ 2)
            u, k2 = KineticSamplers.isokinetic_velocity(before.u, before.grad, s / 2)
            θ = before.θ .+ (s / 2) .* u
            u = KineticSamplers.refreshed(u, noise, h, L)
            θ = θ .+ (s / 2) .* u
            logp, grad = ℓ(θ)
            u, k3 = KineticSamplers.isokinetic_velocity(u, grad, s / 2)
            moved, k4 = integrate(lf, ℓ, ones(d), IsokineticState(θ, u, logp, grad), s, n ÷ 2)
            kinetic_change = k1 + k2 + k3 + k4
        end
        @test info.step_halvings == 0 && info.num_grads == n
        @test new_state.θ ≈ moved.θ rtol = 1.0e-12
        @test new_state.u ≈ moved.u rtol = 1.0e-12
        @test info.energy_error ≈ kinetic_change - (moved.logp - state.logp) rtol = 1.0e-10
    end

    @testset "MCLMC halves a step of substeps" begin
        d = 8
        ℓ = correlated_target(d)
        alg = MCLMC(; max_error = 0.01, max_step_halvings = 6)
        state = KineticSamplers.init(Xoshiro(8), ℓ, alg, randn(Xoshiro(3), d))
        n, h, L = 3, 6.0, 3.0
        new_state, info =
            KineticSamplers.kernel_step(Xoshiro(8), ℓ, alg, IsokineticParams(h, L, ones(d), n), state)
        k = info.step_halvings
        @test 0 < k <= 6 && !info.diverged
        @test info.num_grads == KineticSamplers.gradients_per_step(alg) * n * (2^(k + 1) - 1)
        u = KineticSamplers.partial_refresh(Xoshiro(8), state.u, h / 2, L)
        start = IsokineticState(state.θ, u, state.logp, state.grad)
        moved, _ = integrate(alg, ℓ, ones(d), start, h / (n * 2^k), n * 2^k)
        @test new_state.θ ≈ moved.θ rtol = 1.0e-12
        @test abs(info.energy_error) <= 0.01 * sqrt(d)
        fewer, kinetic_change = integrate(alg, ℓ, ones(d), start, h / (n * 2^(k - 1)), n * 2^(k - 1))
        @test abs(kinetic_change - (fewer.logp - start.logp)) > 0.01 * sqrt(d)
    end

    @testset "KineticSamplers.run equals repeated KineticSamplers.kernel_step: $alg" for alg in
        (MAMS(), MCLMC(), MCLMC(; max_error = 0.01, max_step_halvings = 3))
        ℓ = correlated_target(4)
        params = IsokineticParams(0.4, 2.0, ones(4))
        start = KineticSamplers.init(Xoshiro(11), ℓ, alg, zeros(4))
        stepped = start
        rng = Xoshiro(12)
        infos = map(1:30) do _
            stepped, info = KineticSamplers.kernel_step(rng, ℓ, alg, params, stepped)
            (; stepped.θ, info)
        end
        state, trace = KineticSamplers.run(Xoshiro(12), ℓ, alg, params, start, 30)
        @test trace.positions == reduce(hcat, [s.θ for s in infos])
        @test trace.logp ≈ map(eachcol(trace.positions)) do θ
            LogDensityProblems.logdensity(ℓ, θ)
        end
        for name in keys(infos[1].info)
            @test getfield(trace, name) == [getfield(s.info, name) for s in infos]
        end
        @test state.θ == stepped.θ
        @test start.θ == zeros(4)
    end

    @testset "arbitrary axes: $(nameof(typeof(alg)))" for alg in (MAMS(), MCLMC())
        scales = collect(range(1.0, 3.0; length = 5))
        offset(v) = OffsetArray(v, -2:2)
        plain_state =
            KineticSamplers.init(Xoshiro(13), DiagonalGaussian(scales), alg, zeros(5))
        shifted_state = KineticSamplers.init(
            Xoshiro(13), DiagonalGaussian(offset(scales)), alg, offset(zeros(5))
        )
        @test axes(shifted_state.u) == (-2:2,)
        _, plain = KineticSamplers.run(
            Xoshiro(14), DiagonalGaussian(scales), alg, IsokineticParams(0.5, 2.0, ones(5)),
            plain_state, 20
        )
        _, shifted = KineticSamplers.run(
            Xoshiro(14), DiagonalGaussian(offset(scales)), alg,
            IsokineticParams(0.5, 2.0, offset(ones(5))), shifted_state, 20
        )
        @test axes(shifted.positions, 1) == -2:2
        @test parent(shifted.positions) ≈ plain.positions rtol = 1.0e-12
    end

    @testset "IsokineticAdaptation" begin
        adapt = IsokineticAdaptation(1000)
        @test adapt.target_accept == 0.9
        @test KineticSamplers.trajectory_rule(adapt, MAMS()) === FixedTrajectory()
        @test KineticSamplers.trajectory_rule(adapt, MCLMC()) == AutocorrelationTrajectory()
        @test KineticSamplers.mass_adaptation(adapt, MAMS()).num_warmup == 925
        @test KineticSamplers.mass_adaptation(adapt, MCLMC()).num_warmup == 647
        @test KineticSamplers.main_length(adapt, MCLMC()) == 647
        @test KineticSamplers.window_final_lengths(adapt, 925) == (139, 139)
        fixed = IsokineticAdaptation(1000; trajectory = FixedTrajectory())
        @test KineticSamplers.trajectory_rule(fixed, MCLMC()) === FixedTrajectory()
        @test KineticSamplers.mass_adaptation(fixed, MCLMC()).num_warmup == 925
        @test KineticSamplers.mass_adaptation(adapt, MCLMC()) == scheduled_low_rank(647)
        @test adapt.mass == KineticSamplers.LowRankMassAdaptation()
        @test KineticSamplers.main_length(IsokineticAdaptation(76; trajectory = FixedTrajectory()), MAMS()) ==
            1
        @test_throws "num_warmup = 75 leaves no main-phase iterations after the opening" IsokineticAdaptation(
            75; trajectory = FixedTrajectory()
        )
        @test_throws "and the other phases of AutocorrelationTrajectory" IsokineticAdaptation(
            79; trajectory = AutocorrelationTrajectory(), window_fraction = 0.45,
            final_fraction = 0.45
        )
        # Without a given rule, the main phase is checked once the sampler sets the rule.
        @test KineticSamplers.main_length(IsokineticAdaptation(80), MCLMC()) == 3
        @test_throws "leaves no main-phase iterations" KineticSamplers.main_length(
            IsokineticAdaptation(75), MCLMC()
        )
        diagonal = KineticSamplers.DiagonalMassAdaptation()
        @test KineticSamplers.mass_adaptation(IsokineticAdaptation(1000; mass = diagonal), MAMS()) ===
            diagonal
        @test KineticSamplers.trajectory_factor(AutocorrelationTrajectory(), MAMS()) == 0.3
        @test KineticSamplers.trajectory_factor(AutocorrelationTrajectory(), MCLMC()) == 0.4
        @test KineticSamplers.trajectory_factor(AutocorrelationTrajectory(; factor = 0.5), MAMS()) ==
            0.5
        @test_throws "opening must be nonnegative" IsokineticAdaptation(1000; opening = -1)
        @test_throws "target_accept must be in (0, 1)" IsokineticAdaptation(1000; target_accept = 1)
        @test_throws "warmup_steps must be finite and at least 1" IsokineticAdaptation(
            1000;
            warmup_steps = 0.5
        )
        @test_throws "window_fraction and final_fraction must be nonnegative" IsokineticAdaptation(
            1000; window_fraction = 0.6, final_fraction = 0.5
        )
        @test_throws "factor must be positive or nothing" AutocorrelationTrajectory(; factor = 0)
        @test IsokineticAdaptation(1000; window_fraction = 1 // 10).final_fraction isa Float64
        @test_throws "an IsokineticAdaptation takes factor only" IsokineticAdaptation(
            1000; trajectory = AutocorrelationTrajectory(; coordinates = :all)
        )
        @test_throws "a fixed inverse mass must be finite and positive" IsokineticAdaptation(
            1000;
            mass = [1.0, -1.0]
        )
    end

    @testset "MAMS dual averaging restarts once the estimate stops changing" begin
        ℓ = correlated_target(4)
        restarting = IsokineticAdaptation(100; restart_step_size = true)
        keeping = IsokineticAdaptation(100)
        freeze = KineticSamplers.mass_adaptation(restarting, MAMS()).final_start
        run_for(adapt, n) = first(
            KineticSamplers.run(
                Xoshiro(22), ℓ, adapt, MAMS(),
                KineticSamplers.init(Xoshiro(23), ℓ, adapt, MAMS(), ones(4)), n
            )
        )
        @test !keeping.restart_step_size
        restarted, kept = run_for(restarting, freeze), run_for(keeping, freeze)
        @test restarted.step_size.state.t == 0 && kept.step_size.state.t == freeze
        @test KineticSamplers.parameters(restarting, restarted).step_size ≈
            KineticSamplers.step_size(restarted.step_size)
        @test run_for(restarting, freeze + 5).step_size.state.t == 5
    end

    @testset "autocorrelation times" begin
        φ = 0.8
        x = zeros(2, 100_000)
        rng = Xoshiro(15)
        for t in 2:size(x, 2)
            x[1, t] = φ * x[1, t - 1] + randn(rng)
        end
        τ = KineticSamplers.autocorrelation_times(x)
        @test τ[1] ≈ (1 + φ) / (1 - φ) rtol = 0.1
        @test isnan(τ[2])
    end

    @testset "KineticSamplers.run equals repeated adaptation steps: $(nameof(typeof(alg)))" for alg in
        (MAMS(), MCLMC())
        ℓ = correlated_target(4)
        adapt = IsokineticAdaptation(100)
        astate = KineticSamplers.init(Xoshiro(16), ℓ, adapt, alg, ones(4))
        stepped = astate
        rng = Xoshiro(17)
        step_sizes = map(1:40) do _
            stepped, info = KineticSamplers.kernel_step(rng, ℓ, adapt, alg, stepped)
            info.step_size
        end
        ran, trace = KineticSamplers.run(Xoshiro(17), ℓ, adapt, alg, astate, 40)
        @test trace.step_size == step_sizes
        @test ran.state.θ == stepped.state.θ
        @test KineticSamplers.parameters(adapt, ran).step_size ==
            KineticSamplers.parameters(adapt, stepped).step_size
    end

    warmup_cases = [
        ("MAMS, defaults", MAMS(), 2000, (;)),
        ("MAMS, autocorrelation", MAMS(), 2000, (; trajectory = AutocorrelationTrajectory())),
        ("MAMS, diagonal mass", MAMS(), 2000, (; mass = KineticSamplers.DiagonalMassAdaptation())),
        ("MAMS, McLachlan", MAMS(; integrator = McLachlan()), 2000, (;)),
        ("MAMS, thinned", MAMS(; thin = 3), 700, (;)),
        ("MCLMC, defaults", MCLMC(), 2000, (;)),
        ("MCLMC, fixed", MCLMC(), 2000, (; trajectory = FixedTrajectory())),
        ("MAMS, no opening", MAMS(), 2000, (; opening = 0)),
    ]
    @testset "warmup from a far start, then sampling: $name" for (name, alg, num_warmup, options) in
        warmup_cases
        ℓ = correlated_target(8)
        Σ = inv(ℓ.precision)
        adapt = IsokineticAdaptation(num_warmup; options...)
        rng = Xoshiro(18)
        state, params, traces = KineticSamplers.warmup(rng, ℓ, adapt, alg, fill(5.0, 8))
        phases = KineticSamplers.trajectory_rule(adapt, alg) isa FixedTrajectory ? (:main,) :
            (:main, :window, :final)
        @test keys(traces) == (adapt.opening > 0 ? (:opening, phases...) : phases)
        @test sum(trace -> length(trace.logp), traces) == num_warmup
        _, trace = KineticSamplers.run(rng, ℓ, alg, params, state, 20_000)
        if alg isa MAMS
            @test 0.8 < mean(trace.accept_prob) < 0.97
        else
            @test 1.0e-4 < var(trace.energy_error) / 8 < 2.0e-3
        end
        for j in 1:8
            x = trace.positions[j, :]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - Σ[j, j]) / mcse(abs2.(x))) < 5
        end
    end
end
