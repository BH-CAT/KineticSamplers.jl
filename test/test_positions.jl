using RecursiveArrayTools: ArrayPartition, NamedArrayPartition
using Reactant: Reactant
using ADTypes: AutoReactant

Reactant.set_default_backend("cpu")

# A Gaussian whose position is an array like `σ`, such as a partition of arrays.
struct PartitionGaussian{S}
    σ::S
end
LogDensityProblems.dimension(g::PartitionGaussian) = length(g.σ)
LogDensityProblems.capabilities(::Type{<:PartitionGaussian}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(g::PartitionGaussian, θ) = -sum(abs2, θ ./ g.σ) / 2
LogDensityProblems.logdensity_and_gradient(g::PartitionGaussian, θ) =
    (LogDensityProblems.logdensity(g, θ), -θ ./ g.σ .^ 2)

# The positions in the columns of `v` (and further trailing dimensions) as a vector `a` of 3 and
# a `2 × 4` matrix `b`, and back.
partition_arrays(v) =
    (v[1:3, axes(v)[2:end]...], reshape(v[4:11, axes(v)[2:end]...], 2, 4, size(v)[2:end]...))
partitioned(v) = ((a, b) = partition_arrays(v); NamedArrayPartition(; a, b))
flat(x::NamedArrayPartition) = vcat(reshape(x.a, 3, :), reshape(x.b, 8, :))

plain_partition(v) = ArrayPartition(partition_arrays(v)...)
function nested_partition(v)
    a, b = partition_arrays(v)
    rest = axes(b)[3:end]
    return ArrayPartition(a, ArrayPartition(b[:, 1:2, rest...], b[:, 3:4, rest...]))
end

# The positions in the columns of `v` as 12 arrays of size `2 × 3`.
many_arrays(v) = NamedArrayPartition(;
    (Symbol(:p, i) => reshape(v[(6i - 5):(6i), axes(v)[2:end]...], 2, 3, size(v)[2:end]...) for i in 1:12)...
)

function scripted_draws(alg, d, steps, seed)
    num_normals, num_directions, num_uniforms = KineticSamplers.draws_per_step(alg) .* steps
    return ScriptedDraws(
        randn(Xoshiro(seed), d, num_normals), rand(Xoshiro(seed + 1), Bool, max(num_directions, 1)),
        rand(Xoshiro(seed + 2), max(num_uniforms, 1))
    )
end
arranged(layout, s::ScriptedDraws) = ScriptedDraws(layout(s.normals), s.directions, s.uniforms, s.used)
partitioned(s::ScriptedDraws) = arranged(partitioned, s)

@testset "positions made of several arrays" begin
    KineticKernel = KineticSamplers.KineticKernel
    d, K, n = 11, 3, 15
    σ = collect(range(0.5, 2.0; length = d))
    ℓflat, ℓ = PartitionGaussian(σ), PartitionGaussian(partitioned(σ))
    Θ = randn(Xoshiro(1), d, K)
    isokinetic(m) = KineticSamplers.IsokineticParams(0.4, 1.5, m)
    samplers = [
        ("WALNUTS", WALNUTS(), m -> WalnutsParams(0.4, m)),
        ("MCLMC", KineticSamplers.MCLMC(), isokinetic),
        ("MAMS", KineticSamplers.MAMS(; thin = 2), isokinetic),
    ]
    layouts = [
        ("NamedArrayPartition", partitioned), ("ArrayPartition", plain_partition),
        ("nested ArrayPartition", nested_partition),
    ]

    @testset "one chain follows the flat vector: $name, $what" for (name, alg, params) in samplers,
            (what, layout) in layouts
        kflat, kernel = KineticKernel(alg, params(ones(d))), KineticKernel(alg, params(layout(ones(d))))
        ℓl = PartitionGaussian(layout(σ))
        state_flat = KineticSamplers.init(scripted_draws(alg, d, 1, 10), ℓflat, kflat, Θ[:, 1])
        state = KineticSamplers.init(arranged(layout, scripted_draws(alg, d, 1, 10)), ℓl, kernel, layout(Θ[:, 1]))
        @test typeof(state.θ) == typeof(layout(Θ[:, 1]))
        draws_flat, draws = scripted_draws(alg, d, n, 20), arranged(layout, scripted_draws(alg, d, n, 20))
        for _ in 1:n
            KineticSamplers.step!(draws_flat, state_flat, ℓflat, kflat)
            KineticSamplers.step!(draws, state, ℓl, kernel)
        end
        @test collect(state.θ) ≈ state_flat.θ
        @test state.logp[] ≈ state_flat.logp[]
        @test draws.used == draws_flat.used
    end

    @testset "a position of 12 arrays steps as a vector does: $name" for (name, alg, params) in samplers
        d12 = 72
        ℓflat12 = PartitionGaussian(collect(range(0.5, 2.0; length = d12)))
        ℓ12 = PartitionGaussian(many_arrays(ℓflat12.σ))
        kflat, kernel = KineticKernel(alg, params(ones(d12))), KineticKernel(alg, params(many_arrays(ones(d12))))
        θ = randn(Xoshiro(4), d12)
        steps = 30
        state_flat = KineticSamplers.init(scripted_draws(alg, d12, 1, 50), ℓflat12, kflat, θ)
        state = KineticSamplers.init(arranged(many_arrays, scripted_draws(alg, d12, 1, 50)), ℓ12, kernel, many_arrays(θ))
        draws_flat = scripted_draws(alg, d12, steps, 60)
        draws = arranged(many_arrays, scripted_draws(alg, d12, steps, 60))
        flat_allocations, allocations = Int[], Int[]
        for i in 1:steps
            push!(flat_allocations, @allocations KineticSamplers.step!(draws_flat, state_flat, ℓflat12, kflat))
            push!(allocations, @allocations KineticSamplers.step!(draws, state, ℓ12, kernel))
        end
        @test collect(state.θ) ≈ state_flat.θ
        # At most one allocation per array for each allocation of the vector's step.
        @test all(allocations[11:end] .<= 12 .* flat_allocations[11:end])
        @inferred KineticSamplers.step!(Xoshiro(1), state, ℓ12, kernel)
    end

    # MAMS chains share their numbers of steps, unlike the separate chains they are compared with.
    langevin = ("Langevin MAMS", KineticSamplers.MAMS(; thin = 2, refresh = KineticSamplers.LangevinRefresh()), isokinetic)
    @testset "chains stack within each array: $name" for (name, alg, params) in [samplers[1:2]; [langevin]]
        kernel = KineticKernel(alg, params(partitioned(ones(d))))
        rngs = [Xoshiro(k) for k in 1:K]
        mismatched = NamedArrayPartition(; a = randn(3, K), b = randn(2, 4, K + 2))
        @test_throws "the arrays of the positions hold (3, 5) chains" KineticSamplers.init(rngs, ℓ, kernel, mismatched)
        chains = KineticSamplers.init(rngs, ℓ, kernel, partitioned(Θ))
        @inferred KineticSamplers.step!([Xoshiro(k) for k in 1:K], chains, ℓ, kernel)
        chains = KineticSamplers.init([Xoshiro(k) for k in 1:K], ℓ, kernel, partitioned(Θ))
        @test chains.θ isa NamedArrayPartition && size(chains.θ.b) == (2, 4, K) && size(chains.logp) == (K,)
        trace = KineticSamplers.run!([Xoshiro(10 + k) for k in 1:K], ℓ, kernel, chains, n)
        @test trace.positions isa NamedArrayPartition && size(trace.positions.b) == (2, 4, n, K)
        @test size(trace.stats.logp) == (n, K)
        for k in 1:K
            state = KineticSamplers.init(Xoshiro(k), ℓ, kernel, partitioned(Θ[:, k]))
            expected = KineticSamplers.run!(Xoshiro(10 + k), ℓ, kernel, state, n)
            @test trace.positions.a[:, :, k] == expected.positions.a
            @test trace.positions.b[:, :, :, k] == expected.positions.b
            @test trace.stats.logp[:, k] == expected.stats.logp
            @test KineticSamplers.unstack_chain(chains, k).θ == state.θ
        end
        moved = partitioned(randn(Xoshiro(2), d, K))
        KineticSamplers.setparams!!(ℓ, chains, moved)
        @test chains.θ == moved
        @test chains.logp ≈ [LogDensityProblems.logdensity(ℓflat, flat(moved)[:, k]) for k in 1:K]
        @test_throws DimensionMismatch KineticSamplers.setparams!!(ℓ, chains, partitioned(Θ[:, 1:2]))
        KineticSamplers.restart_chains!([Xoshiro(20 + k) for k in 1:K], ℓ, alg, chains, [2, 2, 1])
        @test chains.θ.b[:, :, 1] == moved.b[:, :, 2] && chains.θ.a[:, 3] == moved.a[:, 1]
    end

    # Warmups with a diagonal inverse mass: the rules of the inverse mass and of the trajectory.
    warmups = [
        ("WALNUTS, VarianceMass", samplers[1], KineticSamplers.VarianceMass(), (;)),
        ("WALNUTS, DiagonalMassAdaptation", samplers[1], KineticSamplers.DiagonalMassAdaptation(), (;)),
        (
            "MCLMC, AutocorrelationTrajectory", samplers[2], KineticSamplers.VarianceMass(),
            (; trajectory_length = KineticSamplers.AutocorrelationTrajectory()),
        ),
        (
            "MCLMC, VarianceTrajectory", samplers[2], KineticSamplers.DiagonalMassAdaptation(),
            (; trajectory_length = KineticSamplers.VarianceTrajectory()),
        ),
    ]
    diagonal_warmup(steps, block, inverse_mass, rules) = KineticSamplers.Adaptation(
        steps; block, inverse_mass, step_size = KineticSamplers.StepSize(), rules...
    )
    function warmed(rngs, target, kernel, adaptation, Θ)
        state = KineticSamplers.init(rngs, target, kernel, Θ)
        adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; check = false)
        kernel = KineticSamplers.warmup!(rngs, adapter, state, target)
        return state, kernel, adapter
    end
    rows(x) = reduce(vcat, map(vec, KineticSamplers.leaves(KineticSamplers.to_host(x))))

    @testset "a warmup follows that of the flat vector: $name, $what" for (name, (_, alg, params), mass, rules) in warmups,
            (what, layout) in layouts
        adaptation = diagonal_warmup(400, 10, mass, rules)
        scripts() = [scripted_draws(alg, d, 501, 70 + 3k) for k in 1:K]
        flat_state, flat_kernel, flat_adapter = warmed(
            scripts(), ℓflat, KineticKernel(alg, params(ones(d))), adaptation, Θ
        )
        state, kernel, adapter = warmed(
            map(s -> arranged(layout, s), scripts()), PartitionGaussian(layout(σ)),
            KineticKernel(alg, params(layout(ones(d)))), adaptation, layout(Θ)
        )
        @test typeof(kernel.params.inverse_mass) == typeof(layout(ones(d)))
        @test rows(kernel.params.inverse_mass) ≈ flat_kernel.params.inverse_mass rtol = 1.0e-6
        @test !(flat_kernel.params.inverse_mass ≈ ones(d))
        @test kernel.params.step_size ≈ flat_kernel.params.step_size rtol = 1.0e-6
        @test state.logp ≈ flat_state.logp rtol = 1.0e-6
        if haskey(rules, :trajectory_length)
            @test kernel.params.trajectory_length ≈ flat_kernel.params.trajectory_length rtol = 1.0e-6
            fit, flat_fit = (only(KineticSamplers.warmup_history(a).fits.trajectory_length) for a in (adapter, flat_adapter))
            haskey(fit, :coordinates) && @test rows(fit.coordinates) ≈ flat_fit.coordinates rtol = 1.0e-6
        end
    end

    @testset "rules that need positions of one array" begin
        mclmc = KineticKernel(KineticSamplers.MCLMC(), isokinetic(partitioned(ones(d))))
        state = KineticSamplers.init([Xoshiro(k) for k in 1:K], ℓ, mclmc, partitioned(Θ))
        for (rule, field, what) in (
                (KineticSamplers.LowRankMassAdaptation(), :inverse_mass, "LowRankMassAdaptation"),
                (KineticSamplers.StepSize(; limit = KineticSamplers.CurvatureCap()), :step_size, "the curvature cap"),
                (
                    KineticSamplers.AutocorrelationTrajectory(; coordinates = 5), :trajectory_length,
                    "AutocorrelationTrajectory with a number of coordinates",
                ),
            )
            @test_throws "$what needs positions that are one array, got a NamedArrayPartition" KineticSamplers.tuner(
                rule, field, mclmc, state, ℓ
            )
        end
    end

    @testset "a compiled fit gives the host's: $(nameof(typeof(rule))), $T" for rule in (
                KineticSamplers.VarianceMass(), KineticSamplers.DiagonalMassAdaptation(),
            ), T in (Float64, Float32)
        kernel = KineticKernel(KineticSamplers.MCLMC(), KineticSamplers.IsokineticParams(T(0.4), T(1.5), partitioned(ones(T, d))))
        ℓT = PartitionGaussian(partitioned(T.(σ)))
        rngs = [Xoshiro(k) for k in 1:K]
        state = KineticSamplers.init(rngs, ℓT, kernel, partitioned(T.(Θ)))
        kernel, masses = KineticSamplers.tuner(rule, :inverse_mass, kernel, state, ℓT)
        held = KineticSamplers.recording(masses, kernel, state)
        KineticSamplers.run!(rngs, ℓT, kernel, state, 1; record = (;), recording = held)
        target = KineticSamplers.Target(ℓT; backend = AutoReactant())
        for steps in (1, 49)
            steps == 1 || (held = KineticSamplers.recording(masses, kernel, state))
            KineticSamplers.run!(rngs, ℓT, kernel, state, steps; record = (;), recording = held)
            recorded = KineticSamplers.recorded(held)
            previous = partitioned(collect(T, 1:d))
            fit = KineticSamplers.fit_inverse_mass!!(rule, ℓT, recorded, previous)
            device = KineticSamplers.map_arrays(Reactant.to_rarray, recorded)
            compiled = KineticSamplers.fit_inverse_mass!!(rule, target, device, previous)
            @test eltype(fit.a) == eltype(Array(compiled.a)) == T
            @test rows(compiled) ≈ rows(fit) rtol = 100 * eps(T)
            @test rows(previous) == 1:d
        end
        @test count(key -> first(key) === :fit, keys(target.programs)) == 1
    end
end
