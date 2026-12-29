using RecursiveArrayTools: ArrayPartition, NamedArrayPartition
using Reactant: Reactant, @compile, @code_xla, @jit, @trace, Sharding
using ADTypes: AutoReactant
using LinearAlgebra: eigmax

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

# A Gaussian on a position like `σ` with precision `D⁻² - c u uᵀ`, `D = Diagonal(σ)`: the
# direction `u` has a much larger variance than the rest.
struct CorrelatedGaussian{S, T}
    σ::S
    u::S
    c::T
end
function CorrelatedGaussian(σ)
    u = σ ./ sqrt(sum(abs2, σ))
    return CorrelatedGaussian(σ, u, 0.9 / sum(abs2, u .* σ))
end
LogDensityProblems.dimension(g::CorrelatedGaussian) = length(g.σ)
LogDensityProblems.capabilities(::Type{<:CorrelatedGaussian}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(g::CorrelatedGaussian, θ) = (g.c * sum(g.u .* θ)^2 - sum(abs2, θ ./ g.σ)) / 2
LogDensityProblems.logdensity_and_gradient(g::CorrelatedGaussian, θ) =
    (LogDensityProblems.logdensity(g, θ), (g.c * sum(g.u .* θ)) .* g.u .- θ ./ g.σ .^ 2)
correlated_covariance(g::CorrelatedGaussian) =
    (u = collect(g.u); inv(Diagonal(1 ./ collect(g.σ) .^ 2) - g.c * u * u'))

# `CorrelatedGaussian` with the quartic term `-sum(θ .^ 4) / 12`, so that the Hessian depends on
# the position, and its own Hessian-vector product.
struct QuarticGaussian{G}
    gaussian::G
end
LogDensityProblems.dimension(q::QuarticGaussian) = LogDensityProblems.dimension(q.gaussian)
LogDensityProblems.capabilities(::Type{<:QuarticGaussian}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(q::QuarticGaussian, θ) = LogDensityProblems.logdensity(q.gaussian, θ) - sum(θ .^ 4) / 12
function LogDensityProblems.logdensity_and_gradient(q::QuarticGaussian, θ)
    _, grad = LogDensityProblems.logdensity_and_gradient(q.gaussian, θ)
    return LogDensityProblems.logdensity(q, θ), grad .- θ .^ 3 ./ 3
end
struct QuarticGaussianProducts{Q}
    quartic::Q
end
LogDensityProblems.dimension(q::QuarticGaussianProducts) = LogDensityProblems.dimension(q.quartic)
LogDensityProblems.capabilities(::Type{<:QuarticGaussianProducts}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(q::QuarticGaussianProducts, θ) = LogDensityProblems.logdensity(q.quartic, θ)
LogDensityProblems.logdensity_and_gradient(q::QuarticGaussianProducts, θ) =
    LogDensityProblems.logdensity_and_gradient(q.quartic, θ)
KineticSamplers.has_hessian_vector_product(::Type{<:QuarticGaussianProducts}) = true
function KineticSamplers.logdensity_and_hessian_vector_product(q::QuarticGaussianProducts, θ, v)
    g = q.quartic.gaussian
    return LogDensityProblems.logdensity(q, θ), (g.c * sum(g.u .* v)) .* g.u .- v ./ g.σ .^ 2 .- θ .^ 2 .* v
end
negative_hessian(q::QuarticGaussian, θ) =
    (g = q.gaussian; u = collect(g.u); Diagonal(1 ./ collect(g.σ) .^ 2 .+ θ .^ 2) - g.c * u * u')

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
Base.copy(s::ScriptedDraws) = ScriptedDraws(s.normals, s.directions, s.uniforms, copy(s.used))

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
        ("MAMS", KineticSamplers.MAMS(; thin = 2, shared_steps = false), isokinetic),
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

    @testset "allocations do not grow with the length of the arrays: $name, d = $dim" for (name, alg, params) in samplers,
            dim in (400, 40_000)

        # Elementwise access to a partition allocates only when its arrays have different types.
        x = NamedArrayPartition(; a = ones(dim ÷ 2), b = ones(2, dim ÷ 4))
        gaussian = PartitionGaussian(x)
        kernel = KineticKernel(alg, params(x))
        rng = Xoshiro(1)
        state = KineticSamplers.init(rng, gaussian, kernel, x)
        KineticSamplers.step!(rng, state, gaussian, kernel)
        step = @timed KineticSamplers.step!(rng, state, gaussian, kernel)
        @test Base.gc_alloc_count(step.gcstats) < 1000 * step.value.num_grads
    end

    @testset "chains stack within each array: $name" for (name, alg, params) in samplers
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

    @testset "compiled chains follow the host: $name" for (name, alg, params) in samplers
        kernel = KineticKernel(alg, params(partitioned(ones(d))))
        sources() = [partitioned(scripted_draws(alg, d, n + 1, 30 + 3k)) for k in 1:K]
        host_sources = sources()
        host = KineticSamplers.init(host_sources, ℓ, kernel, partitioned(Θ))
        for _ in 1:n
            KineticSamplers.step!(host_sources, host, ℓ, kernel)
        end
        function steps!(sources, state, params)
            traced_kernel = KineticKernel(alg, params)
            @trace track_numbers = false for _ in 1:n
                KineticSamplers.step!(sources, state, ℓ, traced_kernel)
            end
            return state
        end
        device_sources = sources()
        start = KineticSamplers.init(device_sources, ℓ, kernel, partitioned(Θ))
        devices = Reactant.addressable_devices()
        placements = Pair{String, Function}["on one device" => a -> Reactant.to_rarray(a)]
        if length(devices) >= 2
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split = Sharding.NamedSharding(mesh, (nothing, :x, nothing))
            push!(placements, "b split" => a -> ndims(a) == 3 ? Reactant.to_rarray(a; sharding = split) : Reactant.to_rarray(a))
        else
            @warn "Not enough addressable devices to test split positions"
        end
        @testset "$where" for (where, place) in placements
            args = (Reactant.to_rarray(device_sources), KineticSamplers.map_arrays(place, start), Reactant.to_rarray(kernel.params))
            result = (@compile steps!(args...))(args...)
            @test Array(result.θ.a) ≈ host.θ.a
            @test Array(result.θ.b) ≈ host.θ.b
            @test Array(result.logp) ≈ host.logp
            if where == "b split"
                @test result.θ.b.sharding.sharding.partition_spec == args[2].θ.b.sharding.sharding.partition_spec
                @test !occursin("all-gather", string(@code_xla steps!(args...)))
            end
        end
    end

    @testset "a compiled init places the state like the position: $name" for (name, alg, params) in samplers[1:2]
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            place(x, s) = Reactant.to_rarray(x; sharding = s)
            # The split array comes first.
            b_first(x) = NamedArrayPartition(; x.b, x.a)
            ℓb = PartitionGaussian(b_first(partitioned(σ)))
            Θb = b_first(partitioned(randn(Xoshiro(3), d, K)))
            rΘ = NamedArrayPartition(; b = place(Θb.b, split(nothing, :x, nothing)), a = place(Θb.a, split(nothing, nothing)))
            m = NamedArrayPartition(; b = place(ones(2, 4), split(nothing, :x)), a = place(ones(3), split(nothing)))
            kernel = KineticKernel(alg, params(m))
            rngs = [Reactant.ReactantRNG(Reactant.to_rarray(rand(Xoshiro(k), UInt64, 2))) for k in 1:K]
            target = KineticSamplers.Target(ℓb; backend = AutoReactant())
            state = KineticSamplers.init(rngs, target, kernel, rΘ)
            slices(x) = map(a -> a.sharding.device_to_array_slices, (x.b, x.a))
            @test slices(state.θ) == slices(rΘ)
            @test slices(state.grad) == slices(rΘ)
            @test Array(state.θ.a) == Θb.a && Array(state.θ.b) == Θb.b
            if hasproperty(state, :u)
                @test slices(state.u) == slices(rΘ)
                @test sum(abs2, Array(state.u.a)[:, 1]) + sum(abs2, Array(state.u.b)[:, :, 1]) ≈ 1
            end

            record = (; positions = KineticSamplers.RecordPositions(), stats = KineticSamplers.RecordStats())
            buffers = KineticSamplers.init_buffers(record, state, alg, n)
            @test buffers.positions.b.sharding.device_to_array_slices == [(1:2, 1:2, 1:n, 1:K), (1:2, 3:4, 1:n, 1:K)]
            trace = KineticSamplers.run!(rngs, target, kernel, state, n; record)
            @test size(trace.positions.b) == (2, 4, n, K) && size(trace.stats.logp) == (n, K)
            @test all(isfinite, Array(trace.stats.logp))

            replicated = NamedArrayPartition(; b = place(Θb.b, split(nothing, nothing, nothing)), a = place(Θb.a, split(nothing, nothing)))
            other = KineticSamplers.init(rngs, target, kernel, replicated)
            @test slices(other.θ) == slices(replicated)
            @test count(key -> first(key) === :start, keys(target.programs)) == 2
            @test Array(other.θ.b) == Θb.b
        end
    end

    @testset "compiled Langevin MAMS draws noise for each array" begin
        alg = KineticSamplers.MAMS(; thin = 2, refresh = KineticSamplers.LangevinRefresh())
        kernel = KineticKernel(alg, isokinetic(partitioned(ones(d))))
        target = KineticSamplers.Target(ℓ; backend = AutoReactant())
        rngs = [Reactant.ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
        state = KineticSamplers.init(rngs, target, kernel, KineticSamplers.map_arrays(Reactant.to_rarray, partitioned(Θ)))
        trace = KineticSamplers.run!(rngs, target, kernel, state, n)
        @test size(trace.positions.b) == (2, 4, n, K)
        @test all(isfinite, Array(trace.stats.logp))
        @test Array(state.θ.b) != partitioned(Θ).b
    end

    mams = ("MAMS", KineticSamplers.MAMS(), isokinetic)
    langevin = ("MAMS, Langevin", KineticSamplers.MAMS(; refresh = KineticSamplers.LangevinRefresh()), isokinetic)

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
        (
            "MAMS, AutocorrelationTrajectory", mams, KineticSamplers.VarianceMass(),
            (; trajectory_length = KineticSamplers.AutocorrelationTrajectory(; coordinates = 5)),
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

    @testset "a window records the same rows of every layout: $what" for (what, layout) in layouts, picked in ([2, 3, 4, 9], [5, 11])
        kernel = KineticKernel(KineticSamplers.MCLMC(), isokinetic(layout(ones(d))))
        state = KineticSamplers.init([Xoshiro(k) for k in 1:K], PartitionGaussian(layout(σ)), kernel, layout(Θ))
        window = KineticSamplers.WindowCoordinates(
            KineticSamplers.rows_by_array(state.θ, picked), kernel.params.inverse_mass, KineticSamplers.Device()
        )
        buffer = KineticSamplers.init_buffer(window, state, nothing, 2)
        KineticSamplers.record!(window, buffer, 2, state, nothing)
        @test size(buffer.coordinates) == (length(picked), 2, K) && size(buffer.projections) == (0, 2, K)
        @test buffer.coordinates[:, 2, :] == Θ[picked, :]
    end

    @testset "a compiled window records rows of split arrays without gathering them" begin
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            place(x, dims...) = Reactant.to_rarray(x; sharding = split(dims...))
            # The split array comes first, and no row is in the second array.
            (; a, b) = partitioned(Θ)
            θ = NamedArrayPartition(; b = place(b, nothing, :x, nothing), a = place(a, nothing, nothing))
            state = (; θ, logp = place(zeros(K), nothing))
            window = KineticSamplers.WindowCoordinates(
                KineticSamplers.rows_by_array(θ, [2, 5, 8]), ones(d), KineticSamplers.Device()
            )
            settings = KineticSamplers.settings_skeleton(window)
            record!(state, buffer, arrays) = (
                KineticSamplers.record!(KineticSamplers.with_settings(settings, arrays), buffer, 2, state, nothing);
                nothing
            )
            arrays = map(Reactant.to_rarray, KineticSamplers.settings_arrays(window))
            buffer = KineticSamplers.init_buffer(window, state, nothing, 2)
            args = (state, buffer, arrays)
            (@compile record!(args...))(args...)
            @test Array(buffer.coordinates)[:, 2, :] == reshape(b, 8, K)[[2, 5, 8], :]
            @test !occursin("all-gather", string(@code_xla record!(args...)))
        end
    end

    # A low-rank inverse mass of rank 2 for the flat vector and its arrangement by `layout`.
    vecs = Matrix(qr(randn(Xoshiro(5), d, 2)).Q)
    low_rank(layout, stds = collect(range(0.8, 1.3; length = d))) =
        LowRankInverseMass(layout(stds), layout(vecs), [4.0, 0.3])
    joined_rows(m) = (h = KineticSamplers.to_host(m); LowRankInverseMass(collect(h.stds), KineticSamplers.joined_rows(h.vecs), h.vals))
    dense(m) = (j = joined_rows(m); D = Diagonal(j.stds); D * (I + j.vecs * Diagonal(j.vals .- 1) * j.vecs') * D)

    @testset "a low-rank inverse mass steps as on the flat vector: $name, $what" for (name, alg, params) in samplers,
            (what, layout) in layouts
        kflat, kernel = KineticKernel(alg, params(low_rank(identity))), KineticKernel(alg, params(low_rank(layout)))
        ℓl = PartitionGaussian(layout(σ))
        state_flat = KineticSamplers.init(scripted_draws(alg, d, 1, 10), ℓflat, kflat, Θ[:, 1])
        state = KineticSamplers.init(arranged(layout, scripted_draws(alg, d, 1, 10)), ℓl, kernel, layout(Θ[:, 1]))
        draws_flat, draws = scripted_draws(alg, d, n, 20), arranged(layout, scripted_draws(alg, d, n, 20))
        for _ in 1:n
            KineticSamplers.step!(draws_flat, state_flat, ℓflat, kflat)
            KineticSamplers.step!(draws, state, ℓl, kernel)
        end
        @test collect(state.θ) ≈ state_flat.θ
        @test state.logp[] ≈ state_flat.logp[]
        @test collect(KineticSamplers.mass_diagonal(kernel.params.inverse_mass)) ≈
            KineticSamplers.mass_diagonal(kflat.params.inverse_mass)
    end

    @testset "the directions of a low-rank inverse mass match the position" begin
        @test_throws "the rows of vecs must match stds" LowRankInverseMass(partitioned(ones(d)), vecs, [4.0, 0.3])
        @test_throws "the columns of vecs must match vals" LowRankInverseMass(partitioned(ones(d)), partitioned(vecs), ones(3))
        start = LowRankInverseMass(partitioned(fill(4.0, d)); rank = 3, vecs_eltype = Float32)
        @test start.vecs isa NamedArrayPartition && size(start.vecs.b) == (2, 4, 3) && eltype(start.vecs) == Float32
        @test collect(start.stds) == fill(2.0, d) && start.vals == ones(3)

        for (_, layout) in layouts
            m = low_rank(layout)
            @test KineticSamplers.joined_rows(m.vecs) == vecs
            back = KineticSamplers.split_rows(vecs, m.stds)
            @test typeof(back) == typeof(m.vecs) && KineticSamplers.leaves(back) == KineticSamplers.leaves(m.vecs)
        end

        # As many entries in all as a position of `ℓ`, in arrays of other sizes.
        other = LowRankInverseMass(NamedArrayPartition(; a = ones(5), b = ones(2, 3)); rank = 2)
        kernel = KineticKernel(WALNUTS(), WalnutsParams(0.4, other))
        rngs = [Xoshiro(k) for k in 1:K]
        state = KineticSamplers.init(rngs, ℓ, KineticKernel(WALNUTS(), WalnutsParams(0.4, partitioned(ones(d)))), partitioned(Θ))
        @test_throws "the inverse mass has arrays of sizes ((5,), (2, 3)), but one chain's position has ((3,), (2, 4))" KineticSamplers.run!(
            rngs, ℓ, kernel, state, 2
        )
    end

    @testset "columns are read across blocks and arrays" begin
        draws = randn(Xoshiro(6), d, 12, K)
        selected = [2, 3, 7, 12]
        host = KineticSamplers.Target(nothing)
        for (_, layout) in [("vector", identity); layouts], chains in (1:K, 1)
            recorded(steps) = layout(draws[:, steps, chains])
            like = layout(ones(d))
            for x in (KineticSamplers.KeptSteps(map(recorded, [1:4, 5:8, 9:12])), KineticSamplers.kept_steps(recorded(1:12)))
                picks = KineticSamplers.chain_columns(x, like, selected)
                buffer = KineticSamplers.column_buffer(x, like, length(picks))
                columns = KineticSamplers.with_columns(c -> KineticSamplers.joined_rows(c.x), host, (; x = buffer), (; x), picks, like)
                @test columns == reshape(permutedims(draws[:, selected, first(chains):last(chains)], (1, 3, 2)), d, :)
            end
        end
    end

    @testset "a low-rank warmup follows that of the flat vector: $name, $what" for (name, (_, alg, params), rules) in [
                ("WALNUTS", samplers[1], (;)),
                ("MCLMC, AutocorrelationTrajectory", samplers[2], (; trajectory_length = KineticSamplers.AutocorrelationTrajectory())),
                ("MAMS, AutocorrelationTrajectory", mams, (; trajectory_length = KineticSamplers.AutocorrelationTrajectory())),
            ], (what, layout) in layouts
        adaptation = KineticSamplers.Adaptation(
            400; block = 10, inverse_mass = KineticSamplers.LowRankMassAdaptation(),
            step_size = KineticSamplers.StepSize(), rules...
        )
        start(layout) = LowRankInverseMass(layout(ones(d)); rank = 4)
        scripts() = [scripted_draws(alg, d, 501, 70 + 3k) for k in 1:K]
        flat_state, flat_kernel, flat_adapter = warmed(
            scripts(), CorrelatedGaussian(σ), KineticKernel(alg, params(start(identity))), adaptation, Θ
        )
        state, kernel, adapter = warmed(
            map(s -> arranged(layout, s), scripts()), CorrelatedGaussian(layout(σ)),
            KineticKernel(alg, params(start(layout))), adaptation, layout(Θ)
        )
        m = kernel.params.inverse_mass
        @test typeof(m.stds) == typeof(layout(ones(d))) && typeof(m.vecs) == typeof(layout(ones(d, 4)))
        @test dense(m) ≈ dense(flat_kernel.params.inverse_mass) rtol = 1.0e-6
        @test !(flat_kernel.params.inverse_mass.vals ≈ ones(4))
        @test kernel.params.step_size ≈ flat_kernel.params.step_size rtol = 1.0e-6
        @test state.logp ≈ flat_state.logp rtol = 1.0e-6
        if haskey(rules, :trajectory_length)
            @test kernel.params.trajectory_length ≈ flat_kernel.params.trajectory_length rtol = 1.0e-6
            fit, flat_fit = (only(KineticSamplers.warmup_history(a).fits.trajectory_length) for a in (adapter, flat_adapter))
            @test rows(fit.coordinates) ≈ flat_fit.coordinates rtol = 1.0e-6
            @test fit.projections ≈ flat_fit.projections rtol = 1.0e-6
        end
    end

    quartic(layout) = QuarticGaussian(CorrelatedGaussian(layout(σ)))
    mclmc = KineticSamplers.MCLMC()
    factor(m) = stack(i -> KineticSamplers.unwhitened(m, Float64.(1:d .== i)), 1:d)
    whitened_curvature(m, x) =
        eigmax(Symmetric(factor(joined_rows(m))' * negative_hessian(quartic(identity), x) * factor(joined_rows(m))))

    @testset "curvatures match the dense Hessian: $what" for (what, layout) in [("vector", identity); layouts]
        m = low_rank(layout)
        starts, X = randn(Xoshiro(7), d, K), randn(Xoshiro(8), d, K)
        coefficients(layout, m) = KineticSamplers.lanczos_coefficients(
            KineticSamplers.whitened_hessian_products(QuarticGaussianProducts(quartic(layout)), m, layout(X)),
            layout(starts), 4
        )
        for (x, expected) in zip(coefficients(layout, m), coefficients(identity, low_rank(identity)))
            @test x ≈ expected
        end
        ring = randn(Xoshiro(9), d, 3, K)
        for (ℓq, rtol) in ((quartic(layout), 1.0e-6), (QuarticGaussianProducts(quartic(layout)), 1.0e-9))
            λ, products = KineticSamplers.largest_curvatures(ℓq, m, layout(ring); iterations = d, slots = 2:3)
            @test λ ≈ vec([whitened_curvature(m, ring[:, slot, k]) for k in 1:K, slot in 2:3]) rtol = rtol
            @test products == d * 2K
            λ, _ = KineticSamplers.largest_curvatures(ℓq, m, layout(ring[:, :, 1]); iterations = d)
            @test λ ≈ [whitened_curvature(m, ring[:, slot, 1]) for slot in 1:3] rtol = rtol
        end
    end

    hessian_settings = (; draws = 2, directions = 2, block = 5, iterations = 4)
    capped(hessian) = KineticSamplers.Adaptation(
        400; block = 10, inverse_mass = KineticSamplers.LowRankMassAdaptation(; hessian),
        step_size = KineticSamplers.StepSize(; limit = KineticSamplers.CurvatureCap()),
        trajectory_length = KineticSamplers.AutocorrelationTrajectory()
    )

    @testset "a warmup with a curvature cap and stiff directions follows that of the flat vector: $what, $products" for (what, layout) in layouts,
            products in ("the target's", "the user's")
        scripts() = [scripted_draws(mclmc, d, 501, 70 + 3k) for k in 1:K]
        function warm(layout)
            ℓq = QuarticGaussianProducts(quartic(layout))
            function hvp(θ, V)
                @test typeof(θ) == typeof(layout(ones(d)))
                return KineticSamplers.negative_hessian_products(KineticSamplers.Target(ℓq))(θ, V)
            end
            hessian = products == "the user's" ? KineticSamplers.HessianConditioning(hvp; hessian_settings...) :
                KineticSamplers.HessianConditioning(; hessian_settings...)
            kernel = KineticKernel(mclmc, isokinetic(LowRankInverseMass(layout(ones(d)); rank = 5)))
            return warmed(map(s -> arranged(layout, s), scripts()), ℓq, kernel, capped(hessian), layout(Θ))
        end
        flat_state, flat_kernel, flat_adapter = warm(identity)
        state, kernel, adapter = warm(layout)
        cap, flat_cap = (last(KineticSamplers.warmup_history(a).fits.step_size) for a in (adapter, flat_adapter))
        @test cap.curvatures ≈ flat_cap.curvatures rtol = 1.0e-5
        @test cap.step_size_cap ≈ flat_cap.step_size_cap rtol = 1.0e-5
        @test adapter.tuners.inverse_mass.fit.hessian.curvatures ≈ flat_adapter.tuners.inverse_mass.fit.hessian.curvatures rtol = 1.0e-5
        @test dense(kernel.params.inverse_mass) ≈ dense(flat_kernel.params.inverse_mass) rtol = 1.0e-5
        @test kernel.params.step_size ≈ flat_kernel.params.step_size rtol = 1.0e-5
        @test state.logp ≈ flat_state.logp rtol = 1.0e-4
    end

    @testset "the bias check follows that of the flat vector: $mass, $what" for mass in ("diagonal", "low rank"),
            (what, layout) in layouts
        check = KineticSamplers.BiasCheck(; steps = 200, batch = 20, focus = [2, 7])
        function measured(layout)
            m = mass == "diagonal" ? layout(σ .^ 2) : low_rank(layout)
            kernel = KineticKernel(mclmc, isokinetic(m))
            ℓl = PartitionGaussian(layout(σ))
            sources = [arranged(layout, scripted_draws(mclmc, d, 501, 90 + 3k)) for k in 1:K]
            state = KineticSamplers.init(sources, ℓl, kernel, layout(Θ))
            return KineticSamplers.measure_bias(sources, ℓl, kernel, state, check)
        end
        estimate, expected = measured(layout), measured(identity)
        @test estimate.ratio ≈ expected.ratio rtol = 1.0e-6
        @test estimate.excess ≈ expected.excess rtol = 1.0e-6
        for name in (:worst_mean, :worst_variance)
            @test estimate[name].monitored == expected[name].monitored
            @test estimate[name].bias ≈ expected[name].bias rtol = 1.0e-6
            @test estimate[name].tolerance == expected[name].tolerance
        end
    end

    @testset "one chain fits a low-rank inverse mass: $name, $what" for (name, (_, alg, params), rules) in [
                ("WALNUTS", samplers[1], (;)),
                ("MCLMC, AutocorrelationTrajectory", samplers[2], (; trajectory_length = KineticSamplers.AutocorrelationTrajectory())),
            ], (what, layout) in [("vector", identity); layouts]
        truth = diag(correlated_covariance(CorrelatedGaussian(σ)))
        ℓl, rng = CorrelatedGaussian(layout(σ)), Xoshiro(3)
        mass = KineticSamplers.LowRankMassAdaptation()
        adaptation = KineticSamplers.Adaptation(
            2000; block = 10, inverse_mass = mass, step_size = KineticSamplers.StepSize(), rules...
        )
        start = KineticKernel(alg, params(LowRankInverseMass(layout(ones(d)); rank = 4)))
        state, kernel, _ = warmed(rng, ℓl, start, adaptation, layout(Θ[:, 1]))
        m = kernel.params.inverse_mass
        @test typeof(m.stds) == typeof(layout(ones(d))) && !(m.vals ≈ ones(4))
        @test diag(dense(m)) ≈ truth rtol = 0.5

        refit = KineticSamplers.LowRankMassAdaptation(; record_every = 10, discard = 0)
        record = KineticSamplers.recorders(refit, alg, kernel.params, state.θ)
        out = KineticSamplers.run!(rng, ℓl, kernel, state, 2000; record, block = 10)
        fit = KineticSamplers.fit_inverse_mass!!(refit, ℓl, out, KineticSamplers.init_inverse_mass(refit, ℓl, start.params.inverse_mass))
        @test diag(dense(KineticSamplers.fitted_mass(fit))) ≈ truth rtol = 0.5
        # Fewer draws than coordinates, which are not chains.
        few = KineticSamplers.LowRankMassAdaptation(; min_draws = 4, max_fit_draws = d - 1)
        @test keys(KineticSamplers.recorders(few, alg, kernel.params, state.θ)) == (:draws, :grads)
        @test_throws "fewer than one per chain for $d chains" KineticSamplers.recorders(
            few, alg, kernel.params, layout(ones(d, d))
        )
    end

    @testset "compiled chains with a low-rank inverse mass follow the host: $name" for (name, alg, params) in samplers[1:2]
        kernel = KineticKernel(alg, params(low_rank(partitioned)))
        sources() = [partitioned(scripted_draws(alg, d, n + 1, 30 + 3k)) for k in 1:K]
        host_sources = sources()
        host = KineticSamplers.init(host_sources, ℓ, kernel, partitioned(Θ))
        for _ in 1:n
            KineticSamplers.step!(host_sources, host, ℓ, kernel)
        end
        function steps!(sources, state, params)
            traced_kernel = KineticKernel(alg, params)
            @trace track_numbers = false for _ in 1:n
                KineticSamplers.step!(sources, state, ℓ, traced_kernel)
            end
            return state
        end
        device_sources = sources()
        start = KineticSamplers.init(device_sources, ℓ, kernel, partitioned(Θ))
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            place(a) = ndims(a) >= 3 ? Reactant.to_rarray(a; sharding = Sharding.NamedSharding(mesh, (nothing, :x, nothing))) :
                Reactant.to_rarray(a)
            placed = KineticSamplers.map_arrays(place, start)
            target = KineticSamplers.Target(ℓ; backend = AutoReactant())
            params_on = KineticSamplers.arrays_on(target.backend, kernel.params, KineticSamplers.one_position(placed))
            @test params_on.inverse_mass.vecs.b.sharding.device_to_array_slices == [(1:2, 1:2, 1:2), (1:2, 3:4, 1:2)]
            args = (Reactant.to_rarray(device_sources), placed, params_on)
            result = (@compile steps!(args...))(args...)
            @test Array(result.θ.a) ≈ host.θ.a
            @test Array(result.θ.b) ≈ host.θ.b
            @test Array(result.logp) ≈ host.logp
            @test !occursin("all-gather", string(@code_xla steps!(args...)))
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

    layouts(x) = map(a -> a.sharding.device_to_array_slices, filter(a -> !(a isa Number), KineticSamplers.leaves(x)))

    # Runs the warmup to its end, returning the kernel and checkpoints from inside its third segment
    # and from before its last block.
    function saving_warmup!(rngs, adapter, state, target)
        ends = cumsum([run.segment.steps for run in adapter.segments])
        stops = (ends[2] + adapter.block, last(ends) - adapter.block)
        saved = []
        while !KineticSamplers.warmup_done(adapter)
            kernel = KineticSamplers.step_warmup!(rngs, adapter, state, target)
            adapter.total_steps in stops && push!(
                saved, (map(KineticSamplers.saved_generator, rngs), map(KineticSamplers.to_host, (state, adapter))...)
            )
            KineticSamplers.warmup_done(adapter) && return kernel, saved
        end
    end

    # Warmups resumed from `saved` on the split positions `rΘ` end as the one that reached `state`
    # and `adapter`, in the same layouts, and compile nothing.
    function test_resumes(saved, target, rΘ, state, adapter)
        programs = Set(keys(target.programs))
        @test length(saved) == 2
        for (generators, host_state, host_adapter) in saved
            rngs = map(KineticSamplers.restored_generator, generators)
            resumed_state = KineticSamplers.to_backend(target, host_state, rΘ)
            @test layouts(resumed_state) == layouts(state)
            resumed = KineticSamplers.to_backend(target, host_adapter, resumed_state)
            @test layouts(resumed.kernel.params.inverse_mass) == layouts(adapter.kernel.params.inverse_mass)
            KineticSamplers.warmup!(rngs, resumed, resumed_state, target)
            @test Set(keys(target.programs)) == programs
            @test layouts(resumed.kernel.params.inverse_mass) == layouts(adapter.kernel.params.inverse_mass)
            @test same_state(resumed_state, state) && same_adapter(resumed, adapter)
        end
        return nothing
    end

    @testset "a compiled warmup keeps the layout of a split position: $name" for (name, (_, alg, params), mass, rules) in
        [warmups[2:3]; ("MAMS, Langevin", langevin, last(warmups)[3:4]...)]
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            rΘ = partitioned(Θ)
            rΘ = NamedArrayPartition(;
                a = Reactant.to_rarray(rΘ.a; sharding = split(nothing, nothing)),
                b = Reactant.to_rarray(rΘ.b; sharding = split(nothing, :x, nothing))
            )
            target = KineticSamplers.Target(ℓ; backend = AutoReactant())
            rngs = [Reactant.ReactantRNG(Reactant.to_rarray(rand(Xoshiro(k), UInt64, 2))) for k in 1:K]
            # The starting inverse mass is on the host.
            kernel = KineticKernel(alg, params(partitioned(ones(d))))
            state = KineticSamplers.init(rngs, target, kernel, rΘ)
            adapter = KineticSamplers.init_adaptation(
                rngs, target, kernel, diagonal_warmup(1000, 50, mass, rules), state;
                check = false, record = (; user = KineticSamplers.RecordMoments())
            )
            halves(x) = x.b.sharding.device_to_array_slices
            split_mass = [(1:2, 1:2), (1:2, 3:4)]
            @test halves(adapter.kernel.params.inverse_mass) == split_mass
            programs = Set(keys(target.programs))
            kernel, saved = saving_warmup!(rngs, adapter, state, target)
            @test Set(keys(target.programs)) == programs
            test_resumes(saved, target, rΘ, state, adapter)
            @test halves(kernel.params.inverse_mass) == split_mass
            @test halves(state.θ) == halves(state.grad) == halves(rΘ)
            moments = KineticSamplers.recording(adapter.tuners.inverse_mass, kernel, state)
            KineticSamplers.start_recording!(moments, target.backend, alg, state, 50)
            for x in values(moments.buffers.moments)
                x isa NamedArrayPartition && @test halves(x) == halves(rΘ)
            end
            # `DiagonalMassAdaptation` fits `sqrt(var θ / var ∇log p)`, also `σ²` for a Gaussian.
            @test rows(kernel.params.inverse_mass) ≈ σ .^ 2 rtol = 0.5
            @test all(isfinite, Array(state.logp))
        end
    end

    @testset "a compiled low-rank warmup keeps the layout of a split position: $name" for (name, alg, params, rules) in [
                ("WALNUTS", samplers[1][2:3]..., (;)),
                ("MCLMC", samplers[2][2:3]..., (; trajectory_length = KineticSamplers.AutocorrelationTrajectory())),
                ("MAMS", mams[2:3]..., (; trajectory_length = KineticSamplers.AutocorrelationTrajectory())),
            ]
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            rΘ = partitioned(Θ)
            rΘ = NamedArrayPartition(;
                a = Reactant.to_rarray(rΘ.a; sharding = split(nothing, nothing)),
                b = Reactant.to_rarray(rΘ.b; sharding = split(nothing, :x, nothing))
            )
            target = KineticSamplers.Target(CorrelatedGaussian(partitioned(σ)); backend = AutoReactant())
            rngs = [Reactant.ReactantRNG(Reactant.to_rarray(rand(Xoshiro(k), UInt64, 2))) for k in 1:K]
            kernel = KineticKernel(alg, params(LowRankInverseMass(partitioned(ones(d)); rank = 4)))
            state = KineticSamplers.init(rngs, target, kernel, rΘ)
            adaptation = KineticSamplers.Adaptation(
                1000; block = 50, inverse_mass = KineticSamplers.LowRankMassAdaptation(),
                step_size = KineticSamplers.StepSize(), rules...
            )
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; check = false)
            halves(x) = x.b.sharding.device_to_array_slices
            split_stds, split_vecs = [(1:2, 1:2), (1:2, 3:4)], [(1:2, 1:2, 1:4), (1:2, 3:4, 1:4)]
            programs = Set(keys(target.programs))
            kernel, saved = saving_warmup!(rngs, adapter, state, target)
            @test Set(keys(target.programs)) == programs
            test_resumes(saved, target, rΘ, state, adapter)
            m = kernel.params.inverse_mass
            @test halves(m.stds) == split_stds && halves(m.vecs) == split_vecs
            @test halves(state.θ) == halves(state.grad) == halves(rΘ)
            @test !(Array(m.vals) ≈ ones(4))
            @test diag(dense(m)) ≈ diag(correlated_covariance(CorrelatedGaussian(σ))) rtol = 0.5
            @test all(isfinite, Array(state.logp))
        end
    end

    @testset "a compiled warmup with a curvature cap and stiff directions keeps the layout of a split position" begin
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            rΘ = partitioned(Θ)
            rΘ = NamedArrayPartition(;
                a = Reactant.to_rarray(rΘ.a; sharding = split(nothing, nothing)),
                b = Reactant.to_rarray(rΘ.b; sharding = split(nothing, :x, nothing))
            )
            target = KineticSamplers.Target(quartic(partitioned); backend = AutoReactant())
            rngs = [Reactant.ReactantRNG(Reactant.to_rarray(rand(Xoshiro(k), UInt64, 2))) for k in 1:K]
            kernel = KineticKernel(mclmc, isokinetic(LowRankInverseMass(partitioned(ones(d)); rank = 5)))
            state = KineticSamplers.init(rngs, target, kernel, rΘ)
            adaptation = capped(KineticSamplers.HessianConditioning(; hessian_settings...))
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; check = false)
            programs = Set(keys(target.programs))
            @test issubset((:curvature, :fit), first.(programs))
            kernel, saved = saving_warmup!(rngs, adapter, state, target)
            @test Set(keys(target.programs)) == programs
            test_resumes(saved, target, rΘ, state, adapter)
            m = kernel.params.inverse_mass
            halves(x) = x.b.sharding.device_to_array_slices
            @test halves(m.stds) == [(1:2, 1:2), (1:2, 3:4)] && halves(m.vecs) == [(1:2, 1:2, 1:5), (1:2, 3:4, 1:5)]
            @test halves(state.θ) == halves(rΘ)

            held = KineticSamplers.recording(adapter.tuners.step_size, kernel, state)
            KineticSamplers.run!(rngs, target, kernel, state, 100; record = (;), block = 50, recording = held)
            ring = held.buffers.ends.positions
            slots = size(ring.a, 2)
            @test halves(ring) == [(1:2, 1:2, 1:slots, 1:K), (1:2, 3:4, 1:slots, 1:K)]
            λ, _ = KineticSamplers.largest_curvatures(target, m, ring; slots = 1:2)
            X = reshape(vcat(Array(ring.a), reshape(Array(ring.b), 8, slots, K)), d, slots, K)
            @test λ ≈ vec([whitened_curvature(m, X[:, slot, k]) for k in 1:K, slot in 1:2]) rtol = 1.0e-6
            hlo = map(p -> string(Reactant.XLA.get_hlo_modules(p.exec)), [p for (key, p) in target.programs if first(key) in (:curvature, :fit)])
            @test length(hlo) > 2 && !any(contains("all-gather"), hlo)

            θ, V = partitioned(Θ[:, 1]), partitioned(vecs)
            products = @jit KineticSamplers.negative_hessian_products(target)(Reactant.to_rarray(θ), Reactant.to_rarray(V))
            @test flat(KineticSamplers.to_host(products)) ≈ negative_hessian(quartic(identity), Θ[:, 1]) * vecs

            programs = Set(keys(target.programs))
            checked, rounds = KineticSamplers.tune_step_size(
                rngs, target, kernel, state, KineticSamplers.BiasCheck(; steps = 100, batch = 50); max_rounds = 1
            )
            @test isfinite(only(rounds).ratio)
            @test halves(state.θ) == halves(rΘ)
            @test halves(checked.params.inverse_mass.stds) == halves(m.stds)
            @test halves(checked.params.inverse_mass.vecs) == halves(m.vecs)
            hlo = [string(Reactant.XLA.get_hlo_modules(p.exec)) for (key, p) in target.programs if !(key in programs)]
            @test length(hlo) == 4 && !any(contains("all-gather"), hlo)
        end
    end

    @testset "a compiled warmup fits a low-rank inverse mass on the devices of a split position: $(nameof(typeof(storage)))" for storage in
            (KineticSamplers.Host(), KineticSamplers.Device())
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            rΘ = partitioned(Θ)
            rΘ = NamedArrayPartition(;
                a = Reactant.to_rarray(rΘ.a; sharding = split(nothing, nothing)),
                b = Reactant.to_rarray(rΘ.b; sharding = split(nothing, :x, nothing))
            )
            target = KineticSamplers.Target(quartic(partitioned); backend = AutoReactant())
            rngs = [Reactant.ReactantRNG(Reactant.to_rarray(rand(Xoshiro(k), UInt64, 2))) for k in 1:K]
            kernel = KineticKernel(mclmc, isokinetic(LowRankInverseMass(partitioned(ones(d)); rank = 4)))
            state = KineticSamplers.init(rngs, target, kernel, rΘ)
            # Fewer than d / 2 draws, so the fit works in their span.
            mass = KineticSamplers.LowRankMassAdaptation(; max_fit_draws = 5, min_draws = 4, store_eltype = Float32, storage)
            @test !KineticSamplers.full_space(mass, d)
            adaptation = KineticSamplers.Adaptation(
                1000; block = 50, inverse_mass = mass, step_size = KineticSamplers.StepSize(), trajectory_length = nothing
            )
            adapter = KineticSamplers.init_adaptation(rngs, target, kernel, adaptation, state; check = false)
            programs = Set(keys(target.programs))
            # Records on the host are copied there.
            @test any(key -> key[2] === KineticSamplers.copy_columns!, programs) == (storage isa KineticSamplers.Device)
            halves(x) = x.b.sharding.device_to_array_slices
            while adapter.segment < 3 || adapter.steps == 0
                KineticSamplers.step_warmup!(rngs, adapter, state, target)
            end
            kept = adapter.held[:inverse_mass].blocks.draws
            @test all(x -> KineticSamplers.on_devices(x) == (storage isa KineticSamplers.Device), kept)
            storage isa KineticSamplers.Device && @test all(x -> map(s -> s[1:2], halves(x)) == [(1:2, 1:2), (1:2, 3:4)], kept)
            host_state, host_adapter = map(KineticSamplers.to_host, (state, adapter))
            restored = KineticSamplers.to_backend(target, host_adapter, KineticSamplers.to_backend(target, host_state, rΘ))
            storage isa KineticSamplers.Device && @test map(layouts, restored.held[:inverse_mass].blocks.draws) == map(layouts, kept)
            @test_throws "to lay it out like" KineticSamplers.to_backend(target, host_state, KineticSamplers.one_position(state))
            kernel = KineticSamplers.warmup!(rngs, adapter, state, target)
            @test Set(keys(target.programs)) == programs
            m = kernel.params.inverse_mass
            @test halves(m.stds) == [(1:2, 1:2), (1:2, 3:4)] && halves(m.vecs) == [(1:2, 1:2, 1:4), (1:2, 3:4, 1:4)]
            @test all(x -> isfinite(x) && x > 0, Array(m.stds.b)) && Array(m.stds.b) != ones(2, 4)
            hlo = [string(Reactant.XLA.get_hlo_modules(p.exec)) for (key, p) in target.programs if first(key) == :fit]
            @test !isempty(hlo) && !any(contains("all-gather"), hlo)
        end
    end

    @testset "a compiled run of one chain on a split position refits the low-rank inverse mass" begin
        devices = Reactant.addressable_devices()
        if length(devices) < 2
            @warn "Not enough addressable devices to test split positions"
        else
            mesh = Sharding.Mesh(reshape(devices[1:2], 2), (:x,))
            split(dims...) = Sharding.NamedSharding(mesh, dims)
            θ = partitioned(Θ[:, 1])
            rθ = NamedArrayPartition(;
                a = Reactant.to_rarray(θ.a; sharding = split(nothing)),
                b = Reactant.to_rarray(θ.b; sharding = split(nothing, :x))
            )
            target = KineticSamplers.Target(CorrelatedGaussian(partitioned(σ)); backend = AutoReactant())
            (_, alg, params) = samplers[2]
            kernel = KineticKernel(alg, params(LowRankInverseMass(partitioned(ones(d)); rank = 4)))
            rng = Xoshiro(1)
            state = KineticSamplers.init(rng, target, kernel, rθ)
            @test layouts(KineticSamplers.to_backend(target, KineticSamplers.to_host(state), rθ)) == layouts(state)
            mass = KineticSamplers.LowRankMassAdaptation(; record_every = 50, discard = 0)
            record = KineticSamplers.recorders(mass, alg, kernel.params, θ)
            out = KineticSamplers.run!(rng, target, kernel, state, 20_000; record, block = 50)
            @test size(only(out.draws.blocks).b) == (2, 4, 400)
            fit = KineticSamplers.fit_inverse_mass!!(
                mass, nothing, out, KineticSamplers.init_inverse_mass(mass, nothing, kernel.params.inverse_mass)
            )
            m = KineticSamplers.fitted_mass(fit)
            @test diag(dense(m)) ≈ diag(correlated_covariance(CorrelatedGaussian(σ))) rtol = 0.5
        end
    end
end
