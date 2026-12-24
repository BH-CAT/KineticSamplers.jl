using ADTypes: AutoEnzyme, AutoReactant
using Enzyme: Enzyme
using LinearAlgebra: eigmax
using Reactant: Reactant, @code_hlo, @compile, @trace, ConcreteRNumber, ReactantRNG

Reactant.set_default_backend("cpu")

"""
    advanced(rngs, target, alg, params, chains, n; record = (; positions, stats))

`chains` after `KineticSamplers.run!` of `n` steps and what `record` recorded, merged into one
named tuple, as `(chains, trace)`.
"""
function advanced(
        rngs, target, alg, params, chains, n;
        record = (; positions = KineticSamplers.RecordPositions(), stats = KineticSamplers.RecordStats())
    )
    recorded = KineticSamplers.run!(rngs, target, KineticSamplers.KineticKernel(alg, params), chains, n; record)
    return chains, merged(recorded)
end

"""
    EnzymeTarget(logp, dim)

The log density `logp` on `dim` dimensions as a LogDensityProblems object whose gradient comes
from Enzyme, so that it can be traced by Reactant.
"""
struct EnzymeTarget{F}
    logp::F
    dim::Int
end

LogDensityProblems.capabilities(::Type{<:EnzymeTarget}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(target::EnzymeTarget) = target.dim
LogDensityProblems.logdensity(target::EnzymeTarget, θ) = target.logp(θ)
LogDensityProblems.logdensity_and_gradient(target::EnzymeTarget, θ) =
    (target.logp(θ), Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(target.logp), θ)[1])

"""
    TestLogp(kind; scales=Float64[], A=zeros(0, 0))

The log density of `kind`:

- `:gaussian`: independent coordinates with standard deviations `scales`;
- `:funnel`: Neal's funnel, `v ~ Normal(0, 3)` and `xᵢ | v ~ Normal(0, exp(v / 2))` for
  `θ = [v; x]`;
- `:stepped`: a standard Gaussian that drops by 50 where the first coordinate exceeds 1;
- `:tagged`: a standard Gaussian with a small sine term, which tags the gradient: each copy of it
  in a compiled program contains one cosine;
- `:correlated`: a zero-mean Gaussian with precision matrix `A`;
- `:quartic`: that of `Quartic(A)`.

All kinds share one type, so that the Julia code Reactant compiles for one serves them all.
"""
struct TestLogp
    kind::Symbol
    scales::Vector{Float64}
    A::Matrix{Float64}
end

TestLogp(kind; scales = Float64[], A = zeros(0, 0)) = TestLogp(kind, scales, A)

gaussian_logp(scales) = TestLogp(:gaussian; scales)

function (f::TestLogp)(θ)
    f.kind === :gaussian && return -0.5 * sum(abs2, θ ./ f.scales)
    f.kind === :stepped && return -0.5 * sum(abs2, θ) - 50 * sum(θ[1:1] .> 1)
    f.kind === :tagged && return -0.5 * sum(abs2, θ) + 1.0e-3 * sum(sin, θ)
    f.kind === :correlated && return -0.5 * sum(θ .* (f.A * θ))
    f.kind === :quartic && return LogDensityProblems.logdensity(Quartic(f.A), θ)
    f.kind === :funnel || throw(ArgumentError("unknown log density $(repr(f.kind))"))
    v = θ[1:1]
    x = θ[2:end]
    return -sum(abs2, v) / 18 - (length(x) / 2) * sum(v) - 0.5 * sum(abs2.(x) .* exp.(-v))
end

chunk_draws(d, n) = ScriptedDraws(
    randn(Xoshiro(1), d, n), rand(Xoshiro(2), Bool, 12n),
    rand(Xoshiro(3), 2400n)
)

traced(x) = Reactant.to_rarray(x; track_numbers = Number)

# Whether `x`, or anything it holds through its fields and elements, is a Reactant array,
# number or generator.
function holds_device(x, seen = IdDict{Any, Nothing}())
    x isa Union{Reactant.RArray, Reactant.RNumber, ReactantRNG} && return true
    x isa Union{Type, Module, Symbol, AbstractString, Number} && return false
    if ismutable(x)
        haskey(seen, x) && return false
        seen[x] = nothing
    end
    if x isa AbstractArray
        isbitstype(eltype(x)) && return false
        return any(i -> isassigned(x, i) && holds_device(x[i], seen), eachindex(x))
    end
    return any(i -> isdefined(x, i) && holds_device(getfield(x, i), seen), 1:nfields(x))
end

# A mass rule whose fit, the variances of the steps since the last, stays on the device.
struct DeviceVariance end

KineticSamplers.recorders(::DeviceVariance, alg) = (; moments = KineticSamplers.RecordMoments())

function KineticSamplers.fit_inverse_mass!!(::DeviceVariance, target, recorded, previous)
    (; moments) = recorded
    n = sum(moments.steps)
    means = sum(moments.sums; dims = 2) ./ n
    variances = sum(moments.square_sums; dims = 2) ./ n .- means .^ 2
    # Broadcasting over `vec` of a device array gives a host array.
    return variances[:, 1]
end

"""
    compiled_warmup(rngs, target, adaptation, alg, Θ; inverse_mass = LowRankInverseMass(ones(d); rank = d), kwargs...)

The warmup of `adaptation` for `alg` from the `d × K` positions `Θ` with the default step size
and `inverse_mass`, as `(state, params, history, adapter)` with `params` on the host.
"""
function compiled_warmup(rngs, target, adaptation, alg, Θ; inverse_mass = full_rank(size(Θ, 1)), kwargs...)
    kernel = with_inverse_mass(alg, size(Θ, 1), inverse_mass)
    state = KineticSamplers.init(rngs, target, kernel, Θ)
    adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; kwargs...)
    kernel = KineticSamplers.warmup!(rngs, adapter, state, target)
    return state, KineticSamplers.to_host(kernel.params), KineticSamplers.warmup_history(adapter), adapter
end

full_rank(d) = LowRankInverseMass(ones(d); rank = d)

with_inverse_mass(alg, d, inverse_mass) =
    KineticSamplers.with_params(KineticSamplers.KineticKernel(alg, start_params(alg, d)), (; inverse_mass))

program_kinds(target) = sort(collect(first.(keys(target.programs))))

@testset "KineticSamplers under Reactant" begin
    targets = [
        (
            "Gaussian", EnzymeTarget(gaussian_logp(collect(range(1.0, 5.0; length = 5))), 5),
            fill(0.5, 5), 0.8,
        ),
        ("funnel", EnzymeTarget(TestLogp(:funnel), 10), vcat(-1.0, fill(0.2, 9)), 1.0),
    ]
    # Longer orbits with more micro steps accumulate more rounding between XLA and Julia.
    configs = [
        ("defaults", WALNUTS(), 1, 1.0e-10),
        ("max_depth = 3", WALNUTS(; max_depth = 3), 1, 1.0e-10),
        ("min_micro_steps = 2", WALNUTS(), 2, 1.0e-10),
        (
            "max_error = 0.05, max_step_halvings = 2",
            WALNUTS(; max_error = 0.05, max_step_halvings = 2), 1, 1.0e-10,
        ),
        ("endpoint U-turn", WALNUTS(; uturn = EndpointUTurn()), 1, 1.0e-10),
        (
            "randomized step selection, min_depth = 2",
            WALNUTS(; step_selection = RandomizedSelection(), uturn = GeneralizedUTurn(), min_depth = 2), 1,
            1.0e-6,
        ),
        ("isokinetic", WALNUTS(; dynamics = IsokineticDynamics()), 1, 1.0e-10),
        (
            "isokinetic, randomized step selection",
            WALNUTS(; dynamics = IsokineticDynamics(), step_selection = RandomizedSelection()), 1, 1.0e-6,
        ),
    ]
    @testset "compiled run matches the CPU: $tname, $cname" for (tname, ℓ, θ0, h) in targets,
            (cname, alg, m0, rtol) in configs
        n = 30
        d = length(θ0)
        params = WalnutsParams(h, ones(d); min_micro_steps = m0)
        state = KineticSamplers.init(Xoshiro(0), ℓ, alg, θ0)
        draws_cpu = chunk_draws(d, n)
        expected_state, expected = KineticSamplers.run(draws_cpu, ℓ, alg, params, state, n)

        sample(draws, params, state) = KineticSamplers.run(draws, ℓ, alg, params, state, n)
        args = (Reactant.to_rarray(chunk_draws(d, n)), traced(params), traced(state))
        θ_in = Array(args[3].θ)
        new_state, trace = (@compile sample(args...))(args...)

        for name in (:depth, :trajectory_size, :num_macro_steps, :num_grads, :leaf_failed)
            @test Array(getfield(trace, name)) == getfield(expected, name)
        end
        @test Array(trace.accept_stat) ≈ expected.accept_stat rtol = max(rtol, 1.0e-9) atol = rtol
        @test Array(trace.positions) ≈ expected.positions rtol = rtol atol = rtol
        @test Array(trace.logp) ≈ expected.logp rtol = rtol atol = rtol
        @test Array(new_state.θ) ≈ expected_state.θ rtol = rtol atol = rtol
        @test Array(args[1].used) == draws_cpu.used
        @test KineticSamplers.check_draws(args[1]) === args[1]
        @test Array(args[3].θ) == θ_in
    end

    isokinetic_algs = (
        KineticSamplers.MAMS(), KineticSamplers.MAMS(; thin = 3),
        KineticSamplers.MCLMC(; max_step_halvings = 0),
        KineticSamplers.MCLMC(; max_error = 0.01, max_step_halvings = 3),
        KineticSamplers.MCLMC(; integrator = KineticSamplers.BAOAB(), max_step_halvings = 0),
        KineticSamplers.MCLMC(;
            integrator = KineticSamplers.BAOAB(), max_error = 0.01, max_step_halvings = 3
        ),
    )
    @testset "compiled isokinetic run matches the CPU: $tname, $alg, $mass" for
        (tname, ℓ, θ0, h) in targets, alg in isokinetic_algs, mass in (:diagonal, :low_rank)
        n = 30
        d = length(θ0)
        m = alg isa KineticSamplers.MAMS ? alg.thin : 1
        rng = Xoshiro(9)
        inv_mass = mass === :diagonal ? exp.(0.2 .* randn(rng, d)) :
            LowRankInverseMass(
                exp.(0.2 .* randn(rng, d)), Matrix(qr(randn(rng, d, 2)).Q), [4.0, 0.3]
            )
        params = KineticSamplers.IsokineticParams(h / 2, 1.5, inv_mass)
        state = KineticSamplers.init(Xoshiro(10), ℓ, alg, θ0)
        draws() = ScriptedDraws(
            randn(Xoshiro(1), d, 2n * m), rand(Xoshiro(2), Bool, 1), rand(Xoshiro(3), 2n * m)
        )
        expected_state, expected = KineticSamplers.run(draws(), ℓ, alg, params, state, n)

        sample(draws, params, state) = KineticSamplers.run(draws, ℓ, alg, params, state, n)
        args = (Reactant.to_rarray(draws()), traced(params), traced(state))
        new_state, trace = (@compile sample(args...))(args...)
        discrete = alg isa KineticSamplers.MAMS ? (:num_steps, :num_grads, :accepted) :
            (:num_grads, :step_halvings, :diverged)
        for name in discrete
            @test Array(getfield(trace, name)) == getfield(expected, name)
        end
        @test Array(trace.energy_error) ≈ expected.energy_error rtol = 1.0e-8 atol = 1.0e-10
        @test Array(trace.positions) ≈ expected.positions rtol = 1.0e-10 atol = 1.0e-10
        @test Array(trace.logp) ≈ expected.logp rtol = 1.0e-10 atol = 1.0e-10
        @test Array(new_state.θ) ≈ expected_state.θ rtol = 1.0e-10 atol = 1.0e-10
        # MAMS draws one velocity and two uniforms per transition; MCLMC two velocities per step.
        @test Array(args[1].used) ==
            (alg isa KineticSamplers.MAMS ? [n * m, 0, 2n * m] : [2n, 0, 0])
    end

    @testset "compiled MCLMC with substeps matches the CPU: $integrator" for
        integrator in (KineticSamplers.McLachlan(), KineticSamplers.BAOAB())
        _, ℓ, θ0, h = targets[2]
        n, d = 30, length(θ0)
        alg = KineticSamplers.MCLMC(; integrator, max_error = 0.01, max_step_halvings = 3)
        inv_mass = exp.(0.2 .* randn(Xoshiro(9), d))
        state = KineticSamplers.init(Xoshiro(10), ℓ, alg, θ0)
        draws() = ScriptedDraws(randn(Xoshiro(1), d, 2n), rand(Xoshiro(2), Bool, 1), rand(Xoshiro(3), 1))
        sample(draws, params, state) = KineticSamplers.run(draws, ℓ, alg, params, state, n)
        params(substeps) = KineticSamplers.IsokineticParams(2h, 1.5, inv_mass, substeps)
        program = @compile sample(Reactant.to_rarray(draws()), traced(params(3)), traced(state))
        # The substeps are traced: one program runs every count.
        for substeps in (3, 2)
            expected_state, expected = KineticSamplers.run(draws(), ℓ, alg, params(substeps), state, n)
            new_state, trace = program(Reactant.to_rarray(draws()), traced(params(substeps)), traced(state))
            @test Array(trace.num_grads) == expected.num_grads
            @test Array(trace.step_halvings) == expected.step_halvings
            @test Array(trace.positions) ≈ expected.positions rtol = 1.0e-10 atol = 1.0e-10
            @test Array(new_state.θ) ≈ expected_state.θ rtol = 1.0e-10 atol = 1.0e-10
            @test all(>=(substeps), expected.num_grads .÷ KineticSamplers.gradients_per_step(alg))
            @test any(>(0), expected.step_halvings)
        end
    end

    @testset "compiled run records failures as on the CPU" begin
        ℓ = EnzymeTarget(TestLogp(:stepped), 3)
        alg = WALNUTS(; record_failures = true)
        n = 30
        params = WalnutsParams(0.4, ones(3))
        state = KineticSamplers.init(Xoshiro(0), ℓ, alg, zeros(3))
        _, expected = KineticSamplers.run(chunk_draws(3, n), ℓ, alg, params, state, n)
        sample(draws, params, state) = KineticSamplers.run(draws, ℓ, alg, params, state, n)
        args = (Reactant.to_rarray(chunk_draws(3, n)), traced(params), traced(state))
        _, trace = (@compile sample(args...))(args...)
        @test any(expected.leaf_failed)
        @test Array(trace.leaf_failed) == expected.leaf_failed
        for name in (:failure_θ, :failure_ρ, :failure_step)
            @test isapprox(
                Array(getfield(trace, name)), getfield(expected, name);
                nans = true, rtol = 1.0e-12
            )
        end
    end

    @testset "compiled run with a low-rank inverse mass matches the CPU: $tname, $uturn, $dynamics" for
        (tname, ℓ, θ0, h) in targets, uturn in (EndpointUTurn(), GeneralizedUTurn()),
            dynamics in (EuclideanDynamics(), IsokineticDynamics())
        n = 30
        d = length(θ0)
        rng = Xoshiro(8)
        vecs = Matrix(qr(randn(rng, d, 2)).Q)
        inv_mass = LowRankInverseMass(exp.(0.2 .* randn(rng, d)), vecs, [4.0, 0.3])
        params = WalnutsParams(h, inv_mass)
        alg = WALNUTS(; uturn, dynamics)
        state = KineticSamplers.init(Xoshiro(0), ℓ, alg, θ0)
        expected_state, expected = KineticSamplers.run(chunk_draws(d, n), ℓ, alg, params, state, n)

        sample(draws, params, state) = KineticSamplers.run(draws, ℓ, alg, params, state, n)
        args = (Reactant.to_rarray(chunk_draws(d, n)), traced(params), traced(state))
        new_state, trace = (@compile sample(args...))(args...)
        for name in (:depth, :num_macro_steps, :num_grads, :leaf_failed)
            @test Array(getfield(trace, name)) == getfield(expected, name)
        end
        @test Array(trace.positions) ≈ expected.positions rtol = 1.0e-9 atol = 1.0e-9
        @test Array(new_state.θ) ≈ expected_state.θ rtol = 1.0e-9 atol = 1.0e-9
    end

    # With 12 draws in 60 dimensions the covariances are ill-conditioned, and XLA's and LAPACK's
    # decompositions agree only to about 1e-4.
    @testset "compiled low-rank fit matches the CPU: $name" for (name, d, rank, settings, rtol) in [
            ("full space", 5, 5, (;), 1.0e-8),
            ("span of the draws, rank 3", 60, 3, (; max_fit_draws = 12), 1.0e-3),
        ]
        n = 12
        rule = KineticSamplers.LowRankMassAdaptation(; settings...)
        rng = Xoshiro(4)
        mixing = randn(rng, d, d)
        draws = reshape(mixing * randn(rng, d, n), d, n, 1)
        grads = -(inv(mixing * mixing') * draws[:, :, 1]) .+ 0.1 .* randn(rng, d, n)
        grads = reshape(grads, d, n, 1)
        previous = LowRankInverseMass(ones(d); rank)
        estimate(draws, grads, steps, previous) =
            first(KineticSamplers.fit_low_rank(rule, draws, grads, steps, n, previous))
        args = Reactant.to_rarray.((draws, grads, collect(1:n), previous))
        compiled = (@compile estimate(args...))(args...)
        concrete = LowRankInverseMass(Array(compiled.stds), Array(compiled.vecs), Array(compiled.vals))
        @test dense_inverse_mass(concrete) ≈
            dense_inverse_mass(estimate(draws, grads, collect(1:n), previous)) rtol = rtol
    end

    @testset "compiled low-rank fit over several row blocks matches the CPU" begin
        d, n = 2 * KineticSamplers.FIT_BLOCK_ROWS + 100, 12
        rule = KineticSamplers.LowRankMassAdaptation(; max_fit_draws = 12, gamma = 1.0)
        rng = Xoshiro(16)
        scale = exp.(0.5 .* randn(rng, d))
        U = Matrix(qr(randn(rng, d, 2)).Q)
        z = randn(rng, d, n)
        draws = reshape(scale .* (z .+ U * ([999.0, -0.999] .* (U' * z))) .+ 1, d, n, 1)
        grads = reshape(-(z .+ U * ([-0.999, 999.0] .* (U' * z))) ./ scale, d, n, 1)
        previous = LowRankInverseMass(ones(d); rank = 6)
        estimate(draws, grads, steps, previous) =
            first(KineticSamplers.fit_low_rank(rule, draws, grads, steps, n, previous))
        expected = estimate(draws, grads, collect(1:n), previous)
        @test count(!=(1), expected.vals) == 6
        args = Reactant.to_rarray.((draws, grads, collect(1:n), previous))
        compiled = (@compile estimate(args...))(args...)
        @test Array(compiled.stds) ≈ expected.stds rtol = 1.0e-10
        @test sort(Array(compiled.vals)) ≈ sort(expected.vals) rtol = 1.0e-8
        probes = randn(rng, d, 4)
        apply(e, x) = e.stds .* (x .+ e.vecs * ((e.vals .- 1) .* (e.vecs' * x)))
        concrete = LowRankInverseMass(Array(compiled.stds), Array(compiled.vecs), Array(compiled.vals))
        @test apply(concrete, probes) ≈ apply(expected, probes) rtol = 1.0e-8
    end

    @testset "compiled low-rank fit with stiff directions matches the CPU" begin
        d, n = 200, 20
        rng = Xoshiro(5)
        U = Matrix(qr(randn(rng, d, 3)).Q)
        precision(v) = v .+ U * (9 .* (U' * v))
        stiff = KineticSamplers.StiffDirections((x, v) -> precision(v); draws = 4, iterations = 4)
        rule = KineticSamplers.LowRankMassAdaptation(; max_fit_draws = n, stiff)
        z = randn(rng, d, n)
        draws = z .+ U * ((1 / sqrt(10) - 1) .* (U' * z))
        grads = reshape(-precision(draws), d, n, 1)
        draws = reshape(draws, d, n, 1)
        previous = LowRankInverseMass(ones(d); rank = 4 + stiff.directions)
        estimate(draws, grads, steps, previous) =
            KineticSamplers.fit_low_rank(rule, draws, grads, steps, n, previous)
        expected, expected_summary = estimate(draws, grads, collect(1:n), previous)
        @test count(<(0.2), expected.vals) == 3
        args = Reactant.to_rarray.((draws, grads, collect(1:n), previous))
        compiled, summary = (@compile estimate(args...))(args...)
        concrete = LowRankInverseMass(Array(compiled.stds), Array(compiled.vecs), Array(compiled.vals))
        # As above, XLA's and LAPACK's decompositions of the ill-conditioned covariances agree
        # only to about 1e-5.
        @test dense_inverse_mass(concrete) ≈ dense_inverse_mass(expected) rtol = 1.0e-4
        @test count(>(2 * expected_summary.cap), expected_summary.curvatures) == 3
        @test Int(summary.active) == expected_summary.active
        @test Array(summary.curvatures) ≈ expected_summary.curvatures rtol = 1.0e-4
        @test Float64(summary.bulk) ≈ expected_summary.bulk rtol = 1.0e-4
        @test Float64(summary.cap) ≈ expected_summary.cap rtol = 1.0e-4
    end

    @testset "one loop per level and one copy of the gradient" begin
        d = 10
        ℓ = EnzymeTarget(TestLogp(:tagged), d)
        alg = WALNUTS()
        sample(draws, params, state) = KineticSamplers.run(draws, ℓ, alg, params, state, 5)
        args = (
            Reactant.to_rarray(chunk_draws(d, 5)), traced(WalnutsParams(0.8, ones(d))),
            traced(KineticSamplers.init(Xoshiro(0), ℓ, alg, fill(0.3, d))),
        )
        hlo = string(@code_hlo sample(args...))
        @test count("stablehlo.while", hlo) == 5
        @test count("stablehlo.cosine", hlo) == 1
    end

    @testset "MCLMC chains halve in one loop with batched gradients: $integrator" for integrator in
        (KineticSamplers.McLachlan(), KineticSamplers.BAOAB())
        d, K = 10, 3
        ℓ = EnzymeTarget(TestLogp(:tagged), d)
        alg = KineticSamplers.MCLMC(; integrator, max_step_halvings = 3)
        params = KineticSamplers.IsokineticParams(0.4, 1.5, ones(d))
        chains = KineticSamplers.init_state(Xoshiro.(1:K), ℓ, alg, randn(Xoshiro(1), d, K))
        rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        sample(rngs, params, chains) = run_chains(rngs, ℓ, alg, params, chains, 5)
        hlo = string(@code_hlo sample(rngs, traced(params), traced(chains)))
        # The run and the halving steps; the first step and a halving step each have one
        # gradient of all chains.
        @test count("stablehlo.while", hlo) == 2
        @test count("stablehlo.cosine", hlo) == 2 * KineticSamplers.gradients_per_step(alg)
    end

    @testset "MAMS chains integrate in one loop with batched gradients: $refresh" for refresh in
        (KineticSamplers.FullRefresh(), KineticSamplers.LangevinRefresh())
        d, K = 10, 3
        ℓ = EnzymeTarget(TestLogp(:tagged), d)
        alg = KineticSamplers.MAMS(; refresh)
        params = KineticSamplers.IsokineticParams(0.4, 1.5, ones(d))
        chains = KineticSamplers.init_state(Xoshiro.(1:K), ℓ, alg, randn(Xoshiro(1), d, K))
        rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        sample(rngs, params, chains) = run_chains(rngs, ℓ, alg, params, chains, 5)
        hlo = string(@code_hlo sample(rngs, traced(params), traced(chains)))
        # The run and the trajectories, with one gradient of all chains.
        @test count("stablehlo.while", hlo) == 2
        @test count("stablehlo.cosine", hlo) == KineticSamplers.gradients_per_step(alg)
    end

    @testset "ReactantRNG run samples a standard normal" begin
        d = 10
        ℓ = EnzymeTarget(gaussian_logp(ones(d)), d)
        alg = WALNUTS()
        rng = ReactantRNG(Reactant.to_rarray(UInt64[7, 11]))
        sample(rng, params, state) = KineticSamplers.run(rng, ℓ, alg, params, state, 2000)
        args = (
            rng, traced(WalnutsParams(0.6, ones(d))),
            traced(KineticSamplers.init(Xoshiro(0), ℓ, alg, zeros(d))),
        )
        _, trace = (@compile sample(args...))(args...)
        @test Array(rng.seed) != UInt64[7, 11]
        draws = permutedims(Array(trace.positions))
        for j in axes(draws, 2)
            x = draws[:, j]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - 1) / mcse(abs2.(x))) < 5
        end
    end

    @testset "compiled chains match separate chains: $name" for (name, alg, mass) in [
            ("MCLMC, low rank", KineticSamplers.MCLMC(; max_step_halvings = 0), :low_rank),
            (
                "MCLMC, halving, low rank",
                KineticSamplers.MCLMC(; max_error = 1.0e-4, max_step_halvings = 3), :low_rank,
            ),
            (
                "MCLMC with BAOAB, halving, low rank",
                KineticSamplers.MCLMC(;
                    integrator = KineticSamplers.BAOAB(), max_error = 1.0e-4, max_step_halvings = 3
                ),
                :low_rank,
            ),
            ("MAMS, low rank", KineticSamplers.MAMS(), :low_rank),
            ("MAMS, thin = 2", KineticSamplers.MAMS(; thin = 2), :diagonal),
            (
                "MAMS, separate steps", KineticSamplers.MAMS(; thin = 2, shared_steps = false),
                :diagonal,
            ),
            ("MAMS, Langevin, low rank", KineticSamplers.MAMS(; refresh = KineticSamplers.LangevinRefresh()), :low_rank),
            ("WALNUTS", WALNUTS(; max_depth = 5), :walnuts),
        ]
        d, K, n = 6, 3, 30
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        rng = Xoshiro(9)
        inv_mass = mass === :low_rank ? LowRankInverseMass(
                exp.(0.2 .* randn(rng, d)), Matrix(qr(randn(rng, d, 2)).Q), [4.0, 0.3]
            ) : ones(d)
        params = alg isa WALNUTS ? WalnutsParams(0.6, inv_mass) :
            KineticSamplers.IsokineticParams(0.4, 1.5, inv_mass)
        chains = KineticSamplers.init_state(Xoshiro.(1:K), ℓ, alg, randn(Xoshiro(1), d, K))
        bounds = KineticSamplers.draws_per_step(alg)
        langevin = alg isa KineticSamplers.MAMS && alg.refresh isa KineticSamplers.LangevinRefresh
        shared = alg isa KineticSamplers.MAMS && alg.shared_steps && !langevin
        # Langevin MAMS also draws a noise vector after each step but the last.
        noise = langevin ? n * 8 : 0
        source(k) = ScriptedDraws(
            randn(Xoshiro(20k), d, n * bounds[1] + noise),
            rand(Xoshiro(30k), Bool, n * bounds[2] + 1), rand(Xoshiro(40k), n * bounds[3] + 1)
        )
        expected = if shared
            sources = [source(k) for k in 1:K]
            states = [KineticSamplers.unstack_chain(chains, k) for k in 1:K]
            steps = map(1:n) do i
                uniforms = KineticSamplers.shared_uniforms(sources[1], Float64, alg.thin)
                map(1:K) do k
                    states[k], info = KineticSamplers.kernel_step(
                        KineticSamplers.SharedSteps(sources[k], uniforms), ℓ, alg, params, states[k]
                    )
                    (; θ = states[k].θ, states[k].logp, info.num_steps, info.accepted)
                end
            end
            map(1:K) do k
                trace = (;
                    positions = reduce(hcat, (steps[i][k].θ for i in 1:n)),
                    logp = [steps[i][k].logp for i in 1:n],
                    num_steps = [steps[i][k].num_steps for i in 1:n],
                    accepted = [steps[i][k].accepted for i in 1:n],
                )
                (; state = states[k], trace, sources[k].used)
            end
        else
            map(1:K) do k
                draws = source(k)
                state, trace =
                    KineticSamplers.run(draws, ℓ, alg, params, KineticSamplers.unstack_chain(chains, k), n)
                (; state, trace, draws.used)
            end
        end

        sample(rngs, params, chains) = run_chains(rngs, ℓ, alg, params, chains, n)
        sources = [Reactant.to_rarray(source(k)) for k in 1:K]
        args = (sources, traced(params), traced(chains))
        new_chains, trace = (@compile sample(args...))(args...)
        @test size(trace.positions) == (d, n, K) && size(trace.logp) == (n, K)
        for k in 1:K
            @test Array(trace.positions)[:, :, k] ≈ expected[k].trace.positions rtol = 1.0e-9 atol = 1.0e-9
            @test Array(trace.logp)[:, k] ≈ expected[k].trace.logp rtol = 1.0e-9 atol = 1.0e-9
            @test Array(new_chains.θ)[:, k] ≈ expected[k].state.θ rtol = 1.0e-9 atol = 1.0e-9
            @test Array(sources[k].used) == expected[k].used
            if alg isa KineticSamplers.MCLMC
                @test Array(trace.step_halvings)[:, k] == expected[k].trace.step_halvings
            end
            if alg isa KineticSamplers.MAMS
                @test Array(trace.num_steps)[:, k] == expected[k].trace.num_steps
                @test Array(trace.accepted)[:, k] == expected[k].trace.accepted
            end
        end
        if alg isa KineticSamplers.MAMS
            num_steps = reduce(hcat, (expected[k].trace.num_steps for k in 1:K))
            # Equal numbers of steps let the batched loop end every pass for all chains at once.
            @test all(allequal, eachrow(num_steps)) == (shared || langevin)
            @test allequal(num_steps) == langevin
        end
        if alg isa KineticSamplers.MCLMC && alg.max_step_halvings > 0
            halvings = reduce(hcat, (expected[k].trace.step_halvings for k in 1:K))
            @test any(>(1), halvings)
            @test any(row -> !allequal(row), eachrow(halvings))
        end

        start(rngs, Θ) = KineticSamplers.init_state(rngs, ℓ, alg, Θ)
        Θ = randn(Xoshiro(1), d, K)
        rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        compiled_chains = (@compile start(rngs, Reactant.to_rarray(Θ)))(rngs, Reactant.to_rarray(Θ))
        @test Array(compiled_chains.θ) == Θ
        @test Array(compiled_chains.logp) ≈ chains.logp rtol = 1.0e-12
        args = (rngs, traced(params), compiled_chains)
        _, trace = (@compile sample(args...))(args...)
        positions = Array(trace.positions)
        @test allunique(positions[:, end, k] for k in 1:K)
        @test all(Array(rngs[k].seed) != UInt64[k, 2k] for k in 1:K)
    end

    @testset "run! records with a Reactant target as a compiled loop of step!: $chains" for chains in
        (:one, :several)
        d, K, n = 5, 3, 12
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        alg = KineticSamplers.MCLMC()
        kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(0.5, 2.0, ones(d)))
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        one = chains === :one
        Θ = one ? randn(Xoshiro(1), d) : randn(Xoshiro(1), d, K)
        seeds() = one ? ReactantRNG(Reactant.to_rarray(UInt64[1, 3])) :
            [ReactantRNG(Reactant.to_rarray(UInt64[k, 3k])) for k in 1:K]
        start() = KineticSamplers.init(one ? Xoshiro(1) : [Xoshiro(k) for k in 1:K], target, kernel, Θ)
        # The same steps compiled by hand, recording the positions and log densities.
        function stepped!(rngs, state, params, P, L)
            k = KineticSamplers.KineticKernel(alg, params)
            i = KineticSamplers.traced(0)
            @trace track_numbers = false while i < n
                i += 1
                KineticSamplers.step!(rngs, state, ℓ, k)
                KineticSamplers.record_step!(P, i, state.θ, state)
                KineticSamplers.record_step!(L, i, state.logp, state)
            end
            return nothing
        end
        state = start()
        P = KineticSamplers.steps_buffer(state.θ, state, n)
        L = KineticSamplers.steps_buffer(state.logp, state, n)
        args = (seeds(), state, traced(kernel.params), P, L)
        (@compile stepped!(args...))(args...)
        P, L = Array(P), Array(L)
        record = (;
            positions = KineticSamplers.RecordPositions(),
            hosted = KineticSamplers.RecordPositions(; thin = 2, storage = KineticSamplers.Host()),
            stats = KineticSamplers.RecordStats(; storage = KineticSamplers.Host()),
            moments = KineticSamplers.RecordMoments(), maximum = MaxLogp(),
        )
        chains_state = start()
        recorded = KineticSamplers.run!(seeds(), target, kernel, chains_state, n; record, block = 4)
        @test recorded.positions isa Reactant.ConcreteRArray && recorded.hosted isa Array
        @test Array(recorded.positions) ≈ P
        @test Array(chains_state.θ) ≈ Array(state.θ)
        steps(x, j) = selectdim(x, one ? ndims(x) : ndims(x) - 1, j)
        @test recorded.hosted ≈ steps(P, 2:2:n)
        @test recorded.stats.logp ≈ L
        @test Array(recorded.moments.sums) ≈ dropdims(sum(P; dims = 2); dims = 2)
        @test Array(recorded.maximum) ≈ dropdims(maximum(L; dims = 1); dims = 1)
        # A user recorder in one program with the built-in ones, compiled once for every block.
        @test count(key -> first(key) === :block, keys(target.programs)) == 1
        test_recorder(MaxLogp(), seeds(), target, kernel, start(), n; block = 4)
    end

    @testset "init_buffers records a compiled loop of step! with a move" begin
        d, K, n = 5, 3, 12
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        alg = KineticSamplers.MCLMC()
        kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(0.5, 2.0, ones(d)))
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        Θ, Θ′ = randn(Xoshiro(1), d, K), randn(Xoshiro(2), d, K)
        seeds() = [ReactantRNG(Reactant.to_rarray(UInt64[k, 3k])) for k in 1:K]
        start() = KineticSamplers.init([Xoshiro(k) for k in 1:K], target, kernel, Θ)
        record = (;
            positions = KineticSamplers.RecordPositions(; thin = 2),
            stats = KineticSamplers.RecordStats(; storage = KineticSamplers.Host()),
        )
        function iteration!(rngs, state, Θ′, kernel, buffers, offset)
            @trace track_numbers = false for i in 1:n
                info = KineticSamplers.step!(rngs, state, ℓ, kernel)
                KineticSamplers.record!(record, buffers, offset + i, state, info)
            end
            KineticSamplers.setparams!!(ℓ, state, Θ′)
            return nothing
        end
        state = start()
        buffers = KineticSamplers.init_buffers(record, state, alg, 2n)
        @test buffers.stats.logp isa Reactant.ConcreteRArray
        args = (seeds(), state, Reactant.to_rarray(Θ′), KineticSamplers.KineticKernel(alg, traced(kernel.params)))
        program = @compile iteration!(args..., buffers, ConcreteRNumber(0))
        program(args..., buffers, ConcreteRNumber(0))
        @test Array(KineticSamplers.getparams(state)) == Θ′
        program(args..., buffers, ConcreteRNumber(n))

        reference, rngs = start(), seeds()
        first = KineticSamplers.run!(rngs, target, kernel, reference, n; record)
        KineticSamplers.setparams!!(target, reference, Θ′)
        second = KineticSamplers.run!(rngs, target, kernel, reference, n; record)
        @test Array(buffers.positions) ≈ cat(Array(first.positions), Array(second.positions); dims = 2)
        @test Array(buffers.stats.logp) ≈ vcat(first.stats.logp, second.stats.logp)
        @test Array(state.θ) == Θ′
    end

    @testset "a target compiles the programs it runs once" begin
        d, K, n = 6, 2, 20
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        Θ = randn(Xoshiro(1), d, K)
        new_rngs() = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        # A host generator seeds a ReactantRNG with two numbers drawn from it.
        seeded = [ReactantRNG(Reactant.to_rarray(rand(Xoshiro(k), UInt64, 2))) for k in 1:K]
        host_rngs = [Xoshiro(k) for k in 1:K]
        @test Array(KineticSamplers.init_state(host_rngs, target, alg, Θ).u) ==
            Array(KineticSamplers.init_state(seeded, target, alg, Θ).u)
        @test host_rngs == [(rng = Xoshiro(k); rand(rng, UInt64, 2); rng) for k in 1:K]
        # The target's programs are those compiled by hand.
        start(rngs, Θ) = KineticSamplers.init_state(rngs, ℓ, alg, Θ)
        sample(rngs, params, chains) = run_chains(rngs, ℓ, alg, params, chains, n)
        by_hand, by_target = new_rngs(), new_rngs()
        chains = (@compile start(by_hand, Reactant.to_rarray(Θ)))(by_hand, Reactant.to_rarray(Θ))
        target_chains = KineticSamplers.init_state(by_target, target, alg, Θ)
        @test Array(target_chains.u) == Array(chains.u)
        params = KineticSamplers.IsokineticParams(0.5, 2.0, exp.(0.1 .* randn(Xoshiro(2), d)))
        _, trace = (@compile sample(by_hand, traced(params), chains))(
            by_hand, traced(params), chains
        )
        kernel = KineticSamplers.KineticKernel(alg, params)
        θ = target_chains.θ
        target_trace = KineticSamplers.run!(by_target, target, kernel, target_chains, n)
        @test target_trace.positions isa Reactant.ConcreteRArray
        @test target_chains.θ === θ
        @test Array(target_trace.positions) == Array(trace.positions)
        @test Array(target_trace.stats.logp) == Array(trace.logp)
        @test sort(collect(first.(keys(target.programs)))) == [:block, :start]
        # Values of the same shapes reuse the programs.
        KineticSamplers.run!(by_target, target, kernel, target_chains, n)
        KineticSamplers.init_state(by_target, target, alg, Θ .+ 1)
        @test length(target.programs) == 2
        # Buffers on the host hold one block on the device, so runs of any length share a block.
        hosted = (; positions = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()))
        θ_before = Array(target_chains.θ)
        long = KineticSamplers.run!(by_target, target, kernel, target_chains, 4n; block = n, record = hosted)
        @test long.positions isa Array && size(long.positions) == (d, 4n, K)
        @test long.positions[:, end, :] == Array(target_chains.θ) != θ_before
        KineticSamplers.run!(by_target, target, kernel, target_chains, 8n; block = n, record = hosted)
        @test length(target.programs) == 3
        # Chains on the host would be copied to the device and left unchanged.
        host_chains = KineticSamplers.init_state([Xoshiro(k) for k in 1:K], ℓ, alg, Θ)
        @test_throws "the chains and the recorders' buffers must be on the device" KineticSamplers.run!(
            by_target, target, kernel, host_chains, n
        )
    end

    @testset "positions set with a compiled target go into the chains' memory" begin
        d, K = 6, 2
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        Θ = randn(Xoshiro(1), d, K)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        kernel = KineticSamplers.KineticKernel(alg, KineticSamplers.IsokineticParams(0.5, 2.0, ones(d)))
        state = KineticSamplers.init(Xoshiro.(1:K), target, kernel, Θ)
        # Positions set between steps keep the velocities.
        Θ′ = randn(Xoshiro(3), d, K)
        chain_leaves = KineticSamplers.leaves(state)
        u = Array(state.u)
        programs = length(target.programs)
        @test KineticSamplers.setparams!!(target, state, Θ′) === state
        @test all(map(===, KineticSamplers.leaves(state), chain_leaves))
        @test Array(KineticSamplers.getparams(state)) == Θ′
        @test Array(state.u) == u
        for k in 1:K
            logp, grad = KineticSamplers.logdensity_and_gradient(ℓ, Θ′[:, k])
            @test Array(state.logp)[k] ≈ logp
            @test Array(state.grad)[:, k] ≈ grad
        end
        @test length(target.programs) == programs + 1
        KineticSamplers.setparams!!(target, state, Θ′ .+ 1)
        @test length(target.programs) == programs + 1
        KineticSamplers.setparams!!(target, state, copy(KineticSamplers.getparams(state)))
        @test Array(KineticSamplers.getparams(state)) == Θ′ .+ 1
        KineticSamplers.setparams!!(target, state, KineticSamplers.getparams(state))
        @test Array(KineticSamplers.getparams(state)) == Θ′ .+ 1
    end

    @testset "setparams!! traces inside the caller's compiled function" begin
        d, K = 6, 2
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        Θ = randn(Xoshiro(1), d, K)
        Θ′ = randn(Xoshiro(3), d, K)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        params = KineticSamplers.IsokineticParams(0.5, 2.0, ones(d))
        kernel = KineticSamplers.KineticKernel(KineticSamplers.MCLMC(), params)
        rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 5k])) for k in 1:K]
        state = KineticSamplers.init(Xoshiro.(1:K), target, kernel, Θ)
        function iteration!(rngs, state, Θ′, kernel)
            KineticSamplers.step!(rngs, state, ℓ, kernel)
            KineticSamplers.setparams!!(ℓ, state, Θ′)
            return nothing
        end
        args = (rngs, state, Reactant.to_rarray(Θ′), KineticSamplers.KineticKernel(kernel.alg, traced(params)))
        # The program writes into the buffers of `state` and allocates no new ones.
        program = @compile assert_nonallocating = true iteration!(args...)
        program(args...)
        @test Array(KineticSamplers.getparams(state)) == Θ′
        for k in 1:K
            logp, grad = KineticSamplers.logdensity_and_gradient(ℓ, Θ′[:, k])
            @test Array(state.logp)[k] ≈ logp
            @test Array(state.grad)[:, k] ≈ grad
        end
    end

    @testset "compiled step! of a kernel matches the host: $name" for (name, alg) in [
            ("MCLMC", KineticSamplers.MCLMC()), ("WALNUTS", WALNUTS(; max_depth = 4)),
        ]
        d, K, m = 4, 2, 5
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        params = alg isa WALNUTS ? WalnutsParams(0.6, ones(d)) :
            KineticSamplers.IsokineticParams(0.4, 1.5, ones(d))
        kernel = KineticSamplers.KineticKernel(alg, params)
        Θ = randn(Xoshiro(1), d, K)
        bounds = KineticSamplers.draws_per_step(alg)
        source(k) = ScriptedDraws(
            randn(Xoshiro(20k), d, m * bounds[1]), rand(Xoshiro(30k), Bool, m * bounds[2] + 1),
            rand(Xoshiro(40k), m * bounds[3] + 1)
        )
        function steps!(sources, state, kernel)
            @trace track_numbers = false for _ in 1:m
                KineticSamplers.step!(sources, state, ℓ, kernel)
            end
            return nothing
        end
        for (sources, start) in ((() -> [source(k) for k in 1:K], Θ), (() -> source(1), Θ[:, 1]))
            rngs() = start isa AbstractMatrix ? Xoshiro.(1:K) : Xoshiro(1)
            expected = KineticSamplers.init(rngs(), ℓ, kernel, start)
            host_sources = sources()
            for _ in 1:m
                KineticSamplers.step!(host_sources, expected, ℓ, kernel)
            end
            state = traced(KineticSamplers.init(rngs(), ℓ, kernel, start))
            device_sources = Reactant.to_rarray(sources())
            args = (device_sources, state, KineticSamplers.KineticKernel(alg, traced(params)))
            (@compile steps!(args...))(args...)
            @test Array(state.θ) ≈ expected.θ rtol = 1.0e-9
            @test Array(state.logp) ≈ expected.logp rtol = 1.0e-9
            @test Array(state.grad) ≈ expected.grad rtol = 1.0e-9
        end

        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        state = KineticSamplers.init(Xoshiro.(1:K), target, kernel, Θ)
        @test state.θ isa Reactant.ConcreteRArray && Array(state.θ) == Θ
        single = KineticSamplers.init(Xoshiro(1), target, kernel, Θ[:, 1])
        @test single.logp isa Reactant.ConcreteRArray{Float64, 0}
        @test_throws "call step! inside Reactant.@compile" KineticSamplers.step!(
            Xoshiro.(1:K), state, target, kernel
        )
    end

    @testset "compiled curvature matches the dense Hessian: $name" for (name, quartic) in [
            ("forward over Enzyme's gradient", A -> EnzymeTarget(TestLogp(:quartic; A), 5)),
            ("forward over an analytic gradient", Quartic),
            ("the log density's own product", A -> QuarticProducts(Quartic(A))),
        ]
        d = 5
        B = randn(Xoshiro(1), d, d)
        A = B' * B ./ d + I
        ℓ = quartic(A)
        M = LowRankInverseMass(
            exp.(0.3 .* randn(Xoshiro(2), d)), Matrix(qr(randn(Xoshiro(3), d, 2)).Q), [4.0, 0.3]
        )
        L = stack(i -> KineticSamplers.unwhitened(M, Float64.(1:d .== i)), 1:d)
        X, V = randn(Xoshiro(4), d, 3), randn(Xoshiro(5), d, 3)
        whitened_hessian(x) = Symmetric(L' * quartic_hessian(Quartic(A), x) * L)
        ext = Base.get_extension(KineticSamplers, :KineticSamplersReactantExt)
        products(X, V, M) = ext.whitened_hessian(ℓ, Enzyme.Forward, M, X)(V)
        calls = QUARTIC_PRODUCTS[]
        args = Reactant.to_rarray.((X, V, M))
        @test Array((@compile products(args...))(args...)) ≈
            stack(p -> whitened_hessian(X[:, p]) * V[:, p], 1:3) rtol = 1.0e-12
        @test (QUARTIC_PRODUCTS[] > calls) == (ℓ isa QuarticProducts)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        λ, num_products =
            KineticSamplers.largest_curvatures(target, M, X; iterations = d, width = 2)
        @test λ ≈ [eigmax(whitened_hessian(x)) for x in eachcol(X)] rtol = 1.0e-10
        @test num_products == d * 2 * 2
        @test first(only(keys(target.programs))) === :curvature
        # Too few steps to converge, so the estimates depend on the starts, which come from `rng`:
        # each group of columns draws its own.
        short(rng) = first(
            KineticSamplers.largest_curvatures(
                target, M, X[:, [1, 1, 1, 1]]; iterations = 2, width = 2, rng
            )
        )
        estimates = short(Xoshiro(1))
        @test estimates == short(Xoshiro(1))
        @test estimates != short(Xoshiro(2))
        @test allunique(estimates)
        @test all(<=(first(λ) * (1 + 1.0e-10)), estimates)
        # The host Lanczos on exact products agrees.
        host_λ, _ =
            KineticSamplers.largest_curvatures(QuarticProducts(Quartic(A)), M, X; iterations = d)
        @test λ ≈ host_λ rtol = 1.0e-10
    end

    @testset "the backend's mode differentiates the gradient in Hessian-vector products" begin
        @test KineticSamplers.forward_mode(AutoReactant()) === Enzyme.Forward
        strong = Enzyme.set_strong_zero(Enzyme.Forward)
        backend = AutoReactant(; mode = AutoEnzyme(; mode = strong))
        @test KineticSamplers.forward_mode(backend) === strong
        d = 5
        B = randn(Xoshiro(1), d, d)
        A = B' * B ./ d + I
        ℓ = EnzymeTarget(TestLogp(:quartic; A), d)
        X = randn(Xoshiro(4), d, 3)
        λ, _ =
            KineticSamplers.largest_curvatures(
            KineticSamplers.Target(ℓ; backend), ones(d), X;
            iterations = d
        )
        exact = [eigmax(Symmetric(quartic_hessian(Quartic(A), x))) for x in eachcol(X)]
        @test λ ≈ exact rtol = 1.0e-10
        reverse = AutoReactant(; mode = AutoEnzyme(; mode = Enzyme.Reverse))
        @test_throws "must be a forward mode" KineticSamplers.Target(ℓ; backend = reverse)
    end

    @testset "stiff directions take the compiled Hessian-vector product" begin
        d = 6
        scales = collect(range(0.5, 2.0; length = d))
        target =
            KineticSamplers.Target(EnzymeTarget(gaussian_logp(scales), d); backend = AutoReactant())
        explicit(θ, V) = V ./ scales .^ 2
        settings = (; draws = 2, directions = 2, block = 4, iterations = 5)
        given = KineticSamplers.StiffDirections(explicit; settings...)
        @test KineticSamplers.stiff_with_products(given, target) === given
        stiff =
            KineticSamplers.stiff_with_products(
            KineticSamplers.StiffDirections(; settings...),
            target
        )
        θ, V = randn(Xoshiro(1), d), randn(Xoshiro(2), d, 4)
        @test stiff.hvp(θ, V) ≈ explicit(θ, V) rtol = 1.0e-12
        @test first(only(keys(target.programs))) === :hvp
        inverse_mass = LowRankInverseMass(ones(d), zeros(d, 1), ones(1))
        draws, grads = randn(Xoshiro(3), d, 2), randn(Xoshiro(4), d, 4)
        correct(stiff) =
            KineticSamplers.stiff_correction(
            stiff, inverse_mass, draws, grads, zeros(d, 4),
            Float64
        )
        vecs, vals, summary = correct(stiff)
        expected_vecs, expected_vals, expected = correct(given)
        @test summary.curvatures ≈ expected.curvatures rtol = 1.0e-10
        @test vals ≈ expected_vals rtol = 1.0e-10
        @test vecs * ((vals .- 1) .* vecs') ≈
            expected_vecs * ((expected_vals .- 1) .* expected_vecs') atol = 1.0e-8
        @test length(target.programs) == 1
    end

    @testset "a warmup with a compiled target" begin
        d, K, n = 6, 2, 20
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        adaptation = KineticSamplers.Adaptation(
            4000; block = n, trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = 3)
        )
        Θ = randn(Xoshiro(1), d, K)
        rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        chains, params, history, _ = compiled_warmup(rngs, target, adaptation, alg, Θ)
        @test program_kinds(target) == [:block, :curvature, :restart, :start]
        L = stack(i -> KineticSamplers.unwhitened(params.inverse_mass, Float64.(1:d .== i)), 1:d)
        λ = eigmax(Symmetric(L' * Diagonal(1 ./ scales .^ 2) * L))
        cap = last(history.fits.step_size)
        @test all(x -> isapprox(x, λ; rtol = 1.0e-10), cap.curvatures)
        @test params.step_size <= cap.step_size_cap
        @test isfinite(params.trajectory_length) && params.trajectory_length > 0
        @test all(w -> all(isfinite, w.projections), history.fits.trajectory_length)
        @test chains.θ isa Reactant.ConcreteRArray
        @test !all(isone, params.inverse_mass.stds)
        # A block that records the positions compiles its own program.
        programs = length(target.programs)
        advanced(rngs, target, alg, params, chains, n)
        @test length(target.programs) == programs + 1
        # The window block records the rows and projections of the positions of a run, and runs
        # in the memory of its chains and trace.
        seeds() = [ReactantRNG(Reactant.to_rarray(UInt64[k, 3k])) for k in 1:K]
        start() = KineticSamplers.init_state([Xoshiro(k) for k in 1:K], target, alg, Θ)
        plain_chains, plain = advanced(seeds(), target, alg, params, start(), n)
        rows = [1, 2, 6]
        recorder = KineticSamplers.WindowCoordinates(rows, params.inverse_mass, KineticSamplers.Device())
        block_chains = start()
        θ_memory = block_chains.θ
        _, window = advanced(seeds(), target, alg, params, block_chains, n; record = (; recorder))
        @test block_chains.θ === θ_memory
        @test Array(block_chains.θ) ≈ Array(plain_chains.θ)
        positions = Array(plain.positions)
        @test Array(window.coordinates) ≈ positions[rows, :, :]
        (; stds, vecs) = params.inverse_mass
        @test Array(window.projections) ≈
            reshape(vecs' * (reshape(positions, d, :) ./ stds), :, n, K)
        @test length(target.programs) == programs + 2
        # Equal host generators give equal warmups.
        host_warmup() = compiled_warmup([Xoshiro(k) for k in 1:K], target, adaptation, alg, Θ)
        first_chains, first_params, first_history = host_warmup()
        second_chains, second_params, second_history = host_warmup()
        @test Array(first_chains.θ) == Array(second_chains.θ)
        @test KineticSamplers.leaves(first_params) == KineticSamplers.leaves(second_params)
        @test isequal(first_history, second_history)

        # Chain 2 keeps its position in every block, so it restarts after each.
        freezing = FreezingTarget(
            KineticSamplers.Target(ℓ; backend = AutoReactant()); frozen = typemax(Int)
        )
        frozen = KineticSamplers.Adaptation(
            [KineticSamplers.Segment(400, :step_size)]; block = n, step_size = KineticSamplers.StepSize()
        )
        _, _, history, _ = compiled_warmup(
            rngs, KineticSamplers.Target(freezing), frozen, alg, Θ; inverse_mass = ones(d), check = false
        )
        @test all(==(1), history.restarted)
        @test length(freezing.starts) == 1 + length(history.restarted)
        @test program_kinds(freezing.target) == [:block, :restart, :start]
    end

    @testset "a compiled block flags the chains it leaves where they started" begin
        target = KineticSamplers.Target(
            EnzymeTarget(gaussian_logp([1.0e-6, 1.0e-6]), 2); backend = AutoReactant()
        )
        # Steps from the mode are far longer than its width, so every proposal is rejected.
        starts = [1.0e3 0.0 -1.0e3; 1.0e3 0.0 1.0e3]
        kernel = KineticSamplers.KineticKernel(
            KineticSamplers.MAMS(), KineticSamplers.IsokineticParams(0.1, 0.5, ones(2))
        )
        rngs = Xoshiro.(1:3)
        state = KineticSamplers.init(rngs, target, kernel, starts)
        record = (; unmoved = KineticSamplers.UnmovedChains())
        for _ in 1:2
            start = Array(state.θ)
            (; unmoved) = KineticSamplers.run!(rngs, target, kernel, state, 10; record)
            @test vec(all(Array(state.θ) .== start; dims = 1)) == [false, true, false]
            @test Array(unmoved.unmoved) == [false, true, false]
        end
    end

    @testset "a compiled run! adds to a Recording: $name" for (name, Θ) in (
            ("one chain", randn(Xoshiro(4), 2)), ("several chains", randn(Xoshiro(4), 2, 3)),
        )
        target = KineticSamplers.Target(EnzymeTarget(gaussian_logp([1.0, 2.0]), 2); backend = AutoReactant())
        kernel = KineticSamplers.KineticKernel(
            KineticSamplers.MCLMC(), KineticSamplers.IsokineticParams(0.1, 0.5, [1.0, 2.0])
        )
        rngs = Θ isa AbstractVector ? Xoshiro(1) : Xoshiro.(axes(Θ, 2))
        state = KineticSamplers.init(rngs, target, kernel, Θ)
        (; inverse_mass) = first(KineticSamplers.tuner(DeviceVariance(), :inverse_mass, kernel, state, target)).params
        @test inverse_mass isa Reactant.ConcreteRArray && Array(inverse_mass) == [1.0, 2.0]
        recording = KineticSamplers.Recording(
            (;
                moments = KineticSamplers.RecordMoments(; center = [0.5, -0.5]),
                draws = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()),
            )
        )
        outs = map(1:3) do _
            (; positions) = KineticSamplers.run!(rngs, target, kernel, state, 4; recording)
            Array(positions)
        end
        @test count(==(:block), first.(keys(target.programs))) == 1
        (; moments, draws) = KineticSamplers.recorded(recording)
        @test draws == cat(outs...; dims = 2)
        @test Array(moments.sums) ≈ dropdims(sum(draws .- [0.5, -0.5]; dims = 2); dims = 2)
        @test all(==(12), Array(moments.steps))
    end

    @testset "a compiled run! feeds the recordings of a mass and a trajectory tuner" begin
        d = 6
        target = KineticSamplers.Target(
            EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d);
            backend = AutoReactant()
        )
        kernel = KineticSamplers.KineticKernel(
            KineticSamplers.MCLMC(), KineticSamplers.IsokineticParams(0.5, 2.0, ones(d))
        )
        rngs = Xoshiro.(1:3)
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(4), d, 3))
        _, masses = KineticSamplers.tuner(DeviceVariance(), :inverse_mass, kernel, state, target)
        kernel, lengths = KineticSamplers.tuner(
            KineticSamplers.AutocorrelationTrajectory(), :trajectory_length, kernel, state, target
        )
        moments = KineticSamplers.recording(masses, kernel, state)
        windows = KineticSamplers.recording(lengths, kernel, state)
        for _ in 1:4
            KineticSamplers.run!(
                rngs, target, kernel, state, 100; record = (;), block = 50, recording = (moments, windows)
            )
        end
        @test count(==(:block), first.(keys(target.programs))) == 1
        @test all(==(400), Array(KineticSamplers.recorded(moments).moments.steps))
        fitted = KineticSamplers.fit!!(kernel, lengths, windows, target)
        @test fitted.params.trajectory_length > 0 && length(lengths.reported) == 1
        @test fitted.params.inverse_mass === kernel.params.inverse_mass
    end

    @testset "a compiled run! records for the mass rules: $(nameof(typeof(rule)))" for rule in (
            KineticSamplers.VarianceMass(), KineticSamplers.DiagonalMassAdaptation(),
            KineticSamplers.LowRankMassAdaptation(; store_eltype = Float32, max_fit_draws = 24),
        )
        d, K, block = 4, 3, 10
        target = KineticSamplers.Target(
            EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d);
            backend = AutoReactant()
        )
        diagonal = fill(1.5, d)
        inverse_mass = rule isa KineticSamplers.LowRankMassAdaptation ?
            KineticSamplers.LowRankInverseMass(diagonal; rank = d) : diagonal
        start = KineticSamplers.KineticKernel(
            KineticSamplers.MCLMC(), KineticSamplers.IsokineticParams(0.5, 2.0, inverse_mass)
        )
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, target, start, randn(Xoshiro(4), d, K))
        kernel, masses = KineticSamplers.tuner(rule, :inverse_mass, start, state, target; steps = 200)
        held = KineticSamplers.recording(masses, kernel, state; steps = 200)
        rule isa KineticSamplers.VarianceMass && @test held.recorders.moments.center ≈
            vec(sum(Array(state.θ); dims = 2)) ./ K
        positions = map(1:20) do _
            run = KineticSamplers.run!(
                rngs, target, kernel, state, block; record = (; positions = KineticSamplers.RecordPositions()),
                recording = held
            )
            Array(run.positions)
        end
        @test count(==(:block), first.(keys(target.programs))) == 1
        fitted = KineticSamplers.fit!!(kernel, masses, held, target).params.inverse_mass
        @test typeof(fitted) == typeof(kernel.params.inverse_mass)
        draws = reshape(cat(positions...; dims = 2), d, :)
        if rule isa KineticSamplers.VarianceMass
            n = size(draws, 2)
            @test Array(fitted) ≈ n / (n + 5) .* vec(var(draws; dims = 2)) .+ 1.0e-3 * 5 / (n + 5) rtol = 1.0e-10
        elseif rule isa KineticSamplers.DiagonalMassAdaptation
            @test all(x -> isfinite(x) && x > 0, Array(fitted)) && Array(fitted) != fill(1.5, d)
        else
            # A record per 7 steps: every 5th step of a block, and a block per 14 steps.
            ends = filter(s -> s ÷ 14 > (s - block) ÷ 14, block:block:200)
            ends = ends[(length(ends) ÷ 2 + 1):end]
            ends = sort!([ends .- 5; ends])
            kept = KineticSamplers.recorded(held).draws
            @test kept == Float32.(cat(positions...; dims = 2)[:, ends, :])
            @test Array(fitted.stds) != fill(sqrt(1.5), d)
        end
    end

    @testset "a compiled run! records the curvature cap's ring" begin
        d, K, block = 4, 3, 10
        scales = collect(range(0.5, 2.0; length = d))
        target = KineticSamplers.Target(EnzymeTarget(gaussian_logp(scales), d); backend = AutoReactant())
        start = KineticSamplers.KineticKernel(
            KineticSamplers.MCLMC(), KineticSamplers.IsokineticParams(0.5, 2.0, ones(d))
        )
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, target, start, randn(Xoshiro(4), d, K))
        kernel, steps = KineticSamplers.tuner(
            KineticSamplers.StepSize(; limit = KineticSamplers.CurvatureCap(; positions = 6)),
            :step_size, start, state, target
        )
        ring = KineticSamplers.recording(steps, kernel, state)
        ends = map(1:3) do _
            run = KineticSamplers.run!(
                rngs, target, kernel, state, block;
                record = (; positions = KineticSamplers.RecordPositions()), recording = ring
            )
            Array(run.positions)[:, end, :]
        end
        @test count(==(:block), first.(keys(target.programs))) == 1
        X, chains = KineticSamplers.ring_positions(ring)
        @test chains == K && X == reshape(stack((ends[3], ends[2]); dims = 2), d, :)
        kernel = KineticSamplers.restart!!(kernel, steps, ring, state, target, (:inverse_mass,))
        @test only(steps.caps).step_size_cap ≈ 1.2 * sqrt(d) * minimum(scales) rtol = 1.0e-6
    end

    @testset "a recorder's array can be the kernel's inverse mass or another" begin
        ℓ = EnzymeTarget(gaussian_logp([1.0, 2.0]), 2)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        K, n = 3, 4
        mass = Reactant.to_rarray([1.0, 2.0])
        kernel = KineticSamplers.KineticKernel(
            KineticSamplers.MCLMC(), KineticSamplers.IsokineticParams(0.1, 0.5, mass)
        )
        rngs = Xoshiro.(1:K)
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(4), 2, K))
        other = Reactant.to_rarray([100.0, 200.0])
        for (center, value) in ((mass, [1.0, 2.0]), (other, [100.0, 200.0]), (mass, [1.0, 2.0]))
            record = (;
                moments = KineticSamplers.RecordMoments(; center),
                positions = KineticSamplers.RecordPositions(),
            )
            (; moments, positions) = KineticSamplers.run!(rngs, target, kernel, state, n; record)
            @test Array(moments.sums) ≈ dropdims(sum(Array(positions) .- value; dims = 2); dims = 2)
            @test Array(center) == value
        end
    end

    @testset "a compiled warmup holds one device copy of the inverse mass: $name" for (name, mass, inverse_mass) in
        (
            ("host fit", KineticSamplers.LowRankMassAdaptation(; max_wide = 2, min_draws = 4), full_rank(6)),
            ("device fit", DeviceVariance(), ones(6)),
        )
        d, K = 6, 2
        scales = collect(range(0.5, 2.0; length = d))
        target = KineticSamplers.Target(EnzymeTarget(gaussian_logp(scales), d); backend = AutoReactant())
        alg = KineticSamplers.MCLMC()
        adaptation = KineticSamplers.Adaptation(
            4000; block = 20, inverse_mass = mass,
            trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all)
        )
        rngs = Xoshiro.(1:K)
        kernel = with_inverse_mass(alg, d, inverse_mass)
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(1), d, K))
        adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
        compiled = Set(keys(target.programs))
        shares(x) = all(map(===, KineticSamplers.leaves(x), KineticSamplers.leaves(adapter.kernel.params.inverse_mass)))
        shared = Bool[]
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, target)
            push!(shared, shares(kernel.params.inverse_mass))
            if isnothing(saved) && adapter.total_steps == 1200
                saved = (copy.(rngs), map(KineticSamplers.to_host, (state, adapter))...)
            end
        end
        @test all(shared)
        @test Set(keys(target.programs)) == compiled
        @test holds_device(adapter.tuners.inverse_mass.fit) == (mass isa DeviceVariance)
        history = KineticSamplers.warmup_history(adapter)

        saved_rngs, saved_state, saved_adapter = saved
        @test !holds_device(saved_adapter)
        resumed = KineticSamplers.to_backend(target, saved_adapter)
        resumed_state = KineticSamplers.to_backend(target, saved_state)
        KineticSamplers.warmup!(saved_rngs, resumed, resumed_state, target)
        @test Set(keys(target.programs)) == compiled
        @test isequal(KineticSamplers.warmup_history(resumed), history)
    end

    @testset "compiled warmup blocks reuse the state's memory: $name" for (name, rules) in (
            ("no window", (; trajectory_length = nothing)),
            ("windows", (; trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all))),
        )
        d, K, n = 6, 2, 20
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        adaptation = KineticSamplers.Adaptation(4000; block = n, rules...)
        Θ = randn(Xoshiro(1), d, K)
        rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        state = KineticSamplers.init(rngs, target, with_inverse_mass(alg, d, full_rank(d)), Θ)
        adapter = KineticSamplers.init_adaptation(rngs, target, with_inverse_mass(alg, d, full_rank(d)), adaptation, state)
        chain_leaves = KineticSamplers.leaves(state)
        warmup_trace = adapter.trace
        kernel = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, target)
        end
        @test all(map(===, KineticSamplers.leaves(state), chain_leaves))
        @test adapter.trace === warmup_trace
        @test kernel.params.step_size isa ConcreteRNumber
        @test program_kinds(target) == [:block, :curvature, :restart, :start]
        fits = KineticSamplers.warmup_history(adapter).fits
        @test isnothing(rules.trajectory_length) ? !haskey(fits, :trajectory_length) :
            length(fits.trajectory_length) == 1
    end

    @testset "the kernel of a warmup runs in a compiled step!" begin
        d, K, m = 6, 2, 5
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        alg = KineticSamplers.MCLMC()
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        Θ = randn(Xoshiro(1), d, K)
        state = KineticSamplers.init(Xoshiro.(1:K), target, with_inverse_mass(alg, d, full_rank(d)), Θ)
        adapter = KineticSamplers.init_adaptation(
            Xoshiro.(1:K), target, with_inverse_mass(alg, d, full_rank(d)),
            KineticSamplers.Adaptation(4000; block = 20), state
        )
        kernel = KineticSamplers.warmup!(Xoshiro.(1:K), adapter, state, target)
        @test kernel.params.inverse_mass isa LowRankInverseMass
        bounds = KineticSamplers.draws_per_step(alg)
        sources() = [
            ScriptedDraws(
                randn(Xoshiro(20k), d, m * bounds[1]), rand(Xoshiro(30k), Bool, m * bounds[2] + 1),
                rand(Xoshiro(40k), m * bounds[3] + 1)
            ) for k in 1:K
        ]
        function steps!(sources, state, kernel)
            @trace track_numbers = false for _ in 1:m
                KineticSamplers.step!(sources, state, ℓ, kernel)
            end
            return nothing
        end
        host_kernel = KineticSamplers.to_host(kernel)
        expected = KineticSamplers.init(Xoshiro.(1:K), ℓ, host_kernel, Θ)
        host_sources = sources()
        for _ in 1:m
            KineticSamplers.step!(host_sources, expected, ℓ, host_kernel)
        end
        fresh = traced(KineticSamplers.init(Xoshiro.(1:K), ℓ, host_kernel, Θ))
        args = (Reactant.to_rarray(sources()), fresh, kernel)
        (@compile steps!(args...))(args...)
        @test Array(fresh.θ) ≈ expected.θ rtol = 1.0e-9
        @test Array(fresh.logp) ≈ expected.logp rtol = 1.0e-9
    end

    @testset "init_adaptation compiles the programs of the warmup: coordinates = $coordinates" for coordinates in (3, :all)
        d, K, n = 6, 2, 20
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        alg = KineticSamplers.MCLMC()
        stiff = KineticSamplers.StiffDirections(; directions = 2, block = 4)
        adaptation = KineticSamplers.Adaptation(
            4000; block = n, inverse_mass = KineticSamplers.LowRankMassAdaptation(; stiff),
            trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates)
        )
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        rngs = [Xoshiro(k) for k in 1:K]
        kernel = with_inverse_mass(alg, d, full_rank(d))
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(1), d, K))
        adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
        compiled = Set(keys(target.programs))
        @test program_kinds(target) == [:block, :curvature, :hvp, :restart, :start]
        KineticSamplers.warmup!(rngs, adapter, state, target)
        @test Set(keys(target.programs)) == compiled
    end

    @testset "Adaptation compiles its block programs at init: $name" for (name, alg, N, K, adaptation, blocks, low_rank) in [
            ("WALNUTS", KineticSamplers.WALNUTS(), 600, 2, KineticSamplers.Adaptation(600), 1, true),
            ("MCLMC", KineticSamplers.MCLMC(), 2000, 2, KineticSamplers.Adaptation(2000), 1, true),
            ("MAMS", KineticSamplers.MAMS(), 1000, 2, KineticSamplers.Adaptation(1000), 1, true),
            (
                "an override with its own cap", KineticSamplers.MCLMC(), 1000, 2, KineticSamplers.Adaptation(
                    [
                        KineticSamplers.Segment(500, :step_size, :inverse_mass),
                        KineticSamplers.Segment(
                            500, :step_size; step_size = KineticSamplers.StepSize(; limit = KineticSamplers.CurvatureCap(; iterations = 8))
                        ),
                    ]; block = 10
                ), 1, true,
            ),
            (
                "walnutpie", KineticSamplers.WALNUTS(), 100, 1, KineticSamplers.Adaptation(
                    [
                        KineticSamplers.Segment(80, :step_size, :min_micro_steps, :inverse_mass; every = 1, restart = false),
                        KineticSamplers.Segment(20, :step_size, :min_micro_steps),
                    ]; block = 1,
                    step_size = KineticSamplers.StepSize(KineticSamplers.walnutpie_step_size_rule()),
                    inverse_mass = KineticSamplers.DiagonalMassAdaptation(),
                    min_micro_steps = KineticSamplers.MicroSteps(),
                ), 1, false,
            ),
        ]
        d = 6
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        rngs = [Xoshiro(k) for k in 1:K]
        inverse_mass = low_rank ? KineticSamplers.LowRankInverseMass(ones(d); rank = d) : ones(d)
        kernel = KineticSamplers.with_params(KineticSamplers.KineticKernel(alg, start_params(alg, d)), (; inverse_mass))
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(1), d, K))
        adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
        compiled = Set(keys(target.programs))
        @test count(key -> first(key) === :block, compiled) == blocks
        warmed = KineticSamplers.warmup!(rngs, adapter, state, target)
        @test Set(keys(target.programs)) == compiled
        @test isfinite(KineticSamplers.host_leaf(warmed.params.step_size))
    end

    @testset "recorders in a compiled warmup" begin
        d, K, n = 6, 2, 20
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        alg = KineticSamplers.MCLMC()
        adaptation = KineticSamplers.Adaptation(4000; block = n)
        Θ = randn(Xoshiro(1), d, K)
        record = (;
            positions = KineticSamplers.RecordPositions(; storage = KineticSamplers.Host()),
            moments = KineticSamplers.RecordMoments(), maximum = MaxLogp(),
        )
        function warm(record)
            target = KineticSamplers.Target(ℓ; backend = AutoReactant())
            rngs = [Xoshiro(k) for k in 1:K]
            kernel = with_inverse_mass(alg, d, full_rank(d))
            state = KineticSamplers.init(rngs, target, kernel, Θ)
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; record)
            compiled = Set(keys(target.programs))
            KineticSamplers.warmup!(rngs, adapter, state, target)
            @test Set(keys(target.programs)) == compiled
            return state, adapter
        end
        state, adapter = warm((;))
        recorded_state, recorded_adapter = warm(record)
        @test same_state(recorded_state, state)
        @test same_adapter(recorded_adapter, adapter)
        recorded = KineticSamplers.recorded(recorded_adapter)
        @test length(recorded) == length(recorded_adapter.segments)
        for r in recorded
            @test r.positions isa Array
            P = r.positions
            @test Array(r.moments.sums) ≈ dropdims(sum(P; dims = 2); dims = 2)
            @test all(isfinite, Array(r.maximum))
        end
        @test last(recorded).positions[:, end, :] ≈ Array(recorded_state.θ)
        host = KineticSamplers.to_host(recorded_adapter)
        @test !holds_device(host)
        @test map(r -> map(Array ∘ first ∘ KineticSamplers.leaves, r), KineticSamplers.recorded(host)) ==
            map(r -> map(Array ∘ first ∘ KineticSamplers.leaves, r), recorded)
    end

    @testset "a mass rule of the user's in a compiled warmup" begin
        d, K, n = 6, 2, 20
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        rule = DiagonalFromMoments()
        adaptation = KineticSamplers.Adaptation(4000; block = n, inverse_mass = rule)
        rngs = [Xoshiro(k) for k in 1:K]
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        kernel = KineticSamplers.KineticKernel(alg, start_params(alg, d))
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(1), d, K))
        adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
        compiled = Set(keys(target.programs))
        kernel = KineticSamplers.warmup!(rngs, adapter, state, target)
        @test Set(keys(target.programs)) == compiled
        fitting = [run.segment for run in adapter.segments if :inverse_mass in run.segment.fields]
        @test !isempty(fitting)
        @test all(rule.agree)
        @test rule.steps == reduce(vcat, [collect(every:every:s.steps) for s in fitting for every in (something(s.every, s.steps),)])
        @test all(0.5 .< Array(kernel.params.inverse_mass) ./ scales .^ 2 .< 2)
        @test !holds_device(KineticSamplers.to_host(adapter))
    end

    @testset "a trajectory rule of the user's in a compiled warmup" begin
        d, K, n = 6, 2, 20
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        rule = SpreadTrajectory()
        schedule = [
            KineticSamplers.refit_stage(4000; block = n);
            KineticSamplers.trajectory_windows(200; iterations = 2)
        ]
        adaptation = KineticSamplers.Adaptation(schedule; block = n, trajectory_length = rule)
        rngs = [Xoshiro(k) for k in 1:K]
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        kernel = with_inverse_mass(alg, d, full_rank(d))
        state = KineticSamplers.init(rngs, target, kernel, randn(Xoshiro(1), d, K))
        adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
        compiled = Set(keys(target.programs))
        # Halfway through the first window.
        checkpoint = sum(run -> run.segment.steps, adapter.segments) - 300
        saved = nothing
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, target)
            adapter.total_steps == checkpoint &&
                (saved = (copy.(rngs), KineticSamplers.to_host(state), KineticSamplers.to_host(adapter)))
        end
        @test Set(keys(target.programs)) == compiled
        history = KineticSamplers.warmup_history(adapter)
        reported = history.fits.trajectory_length
        @test length(reported) == length(rule.fits) == 2
        @test all(f -> f.agree && all(==(f.counted), f.steps), rule.fits)
        @test KineticSamplers.to_host(kernel.params).trajectory_length ≈ sqrt(sum(last(reported).variances))
        @test !holds_device(KineticSamplers.to_host(adapter))
        # A checkpoint inside a window holds the rule's device sums and resumes.
        saved_rngs, saved_state, saved_adapter = saved
        @test !holds_device(saved_adapter)
        resumed_target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        resumed = KineticSamplers.to_backend(resumed_target, saved_adapter)
        resumed_state = KineticSamplers.to_backend(resumed_target, saved_state)
        KineticSamplers.warmup!(copy.(saved_rngs), resumed, resumed_state, resumed_target)
        @test isequal(KineticSamplers.warmup_history(resumed), history)
        @test Array(resumed_state.θ) == Array(state.θ)
    end

    @testset "a warmup with a compiled target and batch means over every coordinate" begin
        d, K, n = 6, 2, 20
        scales = collect(range(0.5, 2.0; length = d))
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        refits = KineticSamplers.refit_stage(4000; block = n)
        adaptation = KineticSamplers.Adaptation(
            [refits; KineticSamplers.trajectory_windows(200; iterations = 2)]; block = n,
            trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = :all, quantile = 1, factor = 1)
        )
        Θ = randn(Xoshiro(1), d, K)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        warm() = compiled_warmup([Xoshiro(k) for k in 1:K], target, adaptation, alg, Θ)
        chains, params, history, _ = warm()
        @test program_kinds(target) == [:block, :curvature, :restart, :start]
        windows = history.fits.trajectory_length
        @test length(windows) == 2
        for w in windows
            @test length(w.coordinates) == d && all(isfinite, w.coordinates)
            @test all(isfinite, w.projections) && all(>(0), w.errors.coordinates)
        end
        @test isfinite(params.trajectory_length) && params.trajectory_length > 0
        @test params.trajectory_length == last(windows).estimate
        # Equal host generators give equal warmups.
        _, again_params, again_history, _ = warm()
        @test KineticSamplers.leaves(again_params) == KineticSamplers.leaves(params)
        @test isequal(again_history, history)
        # A saved state and adapter resume on a fresh target, with host and device generators.
        function warm_saving(rngs, blocks)
            kernel = with_inverse_mass(alg, d, full_rank(d))
            state = KineticSamplers.init(rngs, target, kernel, Θ)
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state)
            saved = Dict{Int, Vector{UInt8}}()
            while !KineticSamplers.warmup_done(adapter)
                kernel = KineticSamplers.step_warmup!(rngs, adapter, state, target)
                block = KineticSamplers.getstats(adapter).block
                block in blocks || continue
                host = (KineticSamplers.to_host(state), KineticSamplers.to_host(adapter))
                @test !holds_device(host)
                io = IOBuffer()
                serialize(io, (host, map(KineticSamplers.saved_generator, rngs)))
                saved[block] = take!(io)
            end
            return state, adapter, saved
        end
        function resumed(bytes, rngs)
            (state, adapter), generators = deserialize(IOBuffer(bytes))
            foreach(KineticSamplers.restore_generator!, rngs, generators)
            fresh = KineticSamplers.Target(ℓ; backend = AutoReactant())
            state = KineticSamplers.to_backend(fresh, state)
            adapter = KineticSamplers.to_backend(fresh, adapter)
            KineticSamplers.warmup!(rngs, adapter, state, fresh)
            return state, adapter
        end
        function resumes(bytes, rngs, expected, expected_adapter)
            state, adapter = resumed(bytes, rngs)
            return same_state(state, expected) && same_adapter(adapter, expected_adapter)
        end
        # A block inside the second segment of the refit stage, and one inside the windows.
        in_refits = first(refits).steps ÷ n + 1
        in_window = sum(segment -> segment.steps, refits) ÷ n + 3
        expected_rngs = [Xoshiro(k) for k in 1:K]
        expected, expected_adapter, saved = warm_saving(expected_rngs, (in_refits, in_window))
        @test Array(KineticSamplers.getparams(expected)) == Array(chains.θ)
        @test isequal(KineticSamplers.warmup_history(expected_adapter), history)
        for block in (in_refits, in_window)
            resumed_rngs = [Xoshiro(0) for _ in 1:K]
            @test resumes(saved[block], resumed_rngs, expected, expected_adapter)
            @test resumed_rngs == expected_rngs
        end
        device_seeds() = [ReactantRNG(Reactant.to_rarray(UInt64[k, 5k])) for k in 1:K]
        device_rngs = device_seeds()
        expected, expected_adapter, saved = warm_saving(device_rngs, (in_window,))
        @test holds_device((; held = Any[1, (Reactant.to_rarray([1.0]),)]))
        resumed_rngs = device_seeds()
        @test resumes(saved[in_window], resumed_rngs, expected, expected_adapter)
        @test map(rng -> Array(rng.seed), resumed_rngs) == map(rng -> Array(rng.seed), device_rngs)
        # A compiled block records the centered moments of a run's positions.
        seeds() = [ReactantRNG(Reactant.to_rarray(UInt64[k, 3k])) for k in 1:K]
        start() = KineticSamplers.init_state([Xoshiro(k) for k in 1:K], target, alg, Θ)
        _, plain = advanced(seeds(), target, alg, params, start(), n)
        J = KineticSamplers.monitored_count(params.inverse_mass)
        center = collect(range(-1.0, 1.0; length = J))
        recorder = KineticSamplers.MonitoredMoments(center, params.inverse_mass, KineticSamplers.Device())
        _, moments = advanced(seeds(), target, alg, params, start(), n; record = (; recorder))
        positions = Array(plain.positions)
        Y = stack(
            k -> KineticSamplers.monitored_coordinates(params.inverse_mass, positions[:, :, k]),
            1:K
        ) .- center
        @test Array(moments.sums) ≈ dropdims(sum(Y; dims = 2); dims = 2)
        @test Array(moments.square_sums) ≈ dropdims(sum(abs2, Y; dims = 2); dims = 2)
    end

    @testset "warmups written as loops compile one block: $name, $shape" for
        (name, warm!) in (("windowed", WarmupLoops.windowed_warmup!), ("low rank", WarmupLoops.low_rank_warmup!)),
            (shape, Σ) in pairs(loop_covariances(5))

        d, K = size(Σ, 1), 4
        ℓ = EnzymeTarget(TestLogp(:correlated; A = inv(Matrix(Σ))), d)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        rngs = Xoshiro.(1:K)
        inverse_mass = name == "windowed" ? ones(d) : LowRankInverseMass(ones(d); rank = d)
        start = KineticSamplers.KineticKernel(WALNUTS(), WalnutsParams(0.5, inverse_mass))
        state = KineticSamplers.init(rngs, target, start, randn(Xoshiro(0), d, K))
        kernel = warm!(rngs, target, start, state; block = 5)
        @test sort(collect(first.(keys(target.programs)))) == [:block, :start]
        (; positions, stats) = KineticSamplers.run!(rngs, target, kernel, state, 2000)
        @test mean(Array(stats.accept_stat)) ≈ 0.8 atol = 0.08
        @test all(x -> 0.7 < x < 1.4, vec(var(Array(positions); dims = (2, 3))) ./ diag(Σ))
    end

    @testset "a new min_micro_steps reuses the block program" begin
        d, K, n = 5, 2, 10
        ℓ = EnzymeTarget(gaussian_logp(collect(range(0.5, 2.0; length = d))), d)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        rngs = Xoshiro.(1:K)
        start = KineticSamplers.KineticKernel(WALNUTS(), WalnutsParams(0.5, ones(d)))
        state = KineticSamplers.init(rngs, target, start, randn(Xoshiro(0), d, K))
        record = (; stats = KineticSamplers.RecordStats())
        kernel, micro = KineticSamplers.tuner(
            KineticSamplers.MicroSteps(; macro_steps_target = 1), :min_micro_steps, start, state, target
        )
        (; stats) = KineticSamplers.run!(rngs, target, kernel, state, n; record)
        kernel = KineticSamplers.tune!!(kernel, micro, stats)
        @test kernel.params.min_micro_steps > 1
        grads = map((1, 3, kernel.params.min_micro_steps)) do m
            micro_kernel = KineticSamplers.with_params(kernel, (; min_micro_steps = m))
            mean(Array(KineticSamplers.run!(rngs, target, micro_kernel, state, n; record).stats.num_grads))
        end
        @test grads[1] < grads[2]
        @test count(key -> first(key) === :block, keys(target.programs)) == 1
    end

    @testset "retuning after a compiled run" begin
        Σ = loop_covariances(5).correlated
        d, K = size(Σ, 1), 4
        ℓ = EnzymeTarget(TestLogp(:correlated; A = inv(Matrix(Σ))), d)
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        (; params) = retuned_kernel(KineticSamplers.MCLMC(), target, Σ, K; n = 10_000)
        ratios = eigvals(Symmetric(Matrix(Σ)), Symmetric(dense_inverse_mass(KineticSamplers.to_host(params).inverse_mass)))
        @test all(x -> 0.4 < x < 2.5, ratios)
    end

    @testset "compiled bias check" begin
        d, K, n = 6, 2, 20
        scales = [0.05; ones(d - 1)]
        ℓ = EnzymeTarget(gaussian_logp(scales), d)
        alg = KineticSamplers.MCLMC()
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        inverse_mass = LowRankInverseMass(
            fill(0.8, d), Matrix(qr(randn(Xoshiro(2), d, 2)).Q), [3.0, 0.5]
        )
        params = KineticSamplers.IsokineticParams(0.4, 2.0, inverse_mass)
        Θ = randn(Xoshiro(1), d, K) .* scales
        seeds() = [ReactantRNG(Reactant.to_rarray(UInt64[k, 3k])) for k in 1:K]
        start() = KineticSamplers.init_state([Xoshiro(k) for k in 1:K], target, alg, Θ)
        # A block's moments are those of its positions.
        _, plain = advanced(seeds(), target, alg, params, start(), n)
        recorder = KineticSamplers.MonitoredMoments(nothing, inverse_mass, KineticSamplers.Device())
        _, moments = advanced(seeds(), target, alg, params, start(), n; record = (; recorder))
        positions = Array(plain.positions)
        Y = stack(k -> KineticSamplers.monitored_coordinates(inverse_mass, positions[:, :, k]), 1:K)
        @test Array(moments.sums) ≈ dropdims(sum(Y; dims = 2); dims = 2)
        @test Array(moments.square_sums) ≈ dropdims(sum(abs2, Y; dims = 2); dims = 2)
        # The coupled runs take the step size and the substeps as traced numbers: one block
        # program serves every round. At h = 0.4 the stiff coordinate's variance bias is a clear
        # excess in runs of 800 steps.
        kernel = KineticSamplers.KineticKernel(alg, params)
        state = KineticSamplers.init([Xoshiro(k) for k in 1:K], target, kernel, Θ)
        programs = length(target.programs)
        checked, rounds = KineticSamplers.tune_step_size(
            seeds(), target, kernel, state,
            KineticSamplers.BiasCheck(; steps = 800, batch = 50, max_mean_bias = 0.05, max_variance_bias = 0.03)
        )
        tuned = checked.params
        @test length(rounds) > 1
        @test first(rounds).rejected
        @test KineticSamplers.host_leaf(tuned.step_size) == last(rounds).step_size < 0.4 && last(rounds).accepted
        @test tuned.step_size isa ConcreteRNumber
        @test KineticSamplers.getparams(state) isa Reactant.ConcreteRArray
        @test length(target.programs) == programs + 1
    end
end
