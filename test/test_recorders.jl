"""
    test_recorder(recorder, rngs, ℓ, kernel, state, n; block)

Tests that `recorder` follows the recorder protocol in `n` steps of `kernel` from `state`: a run
in blocks of `block` records what one block records; a second run with the same recorder
records the same into new memory, leaving the first results unchanged; and, with a log density
`ℓ` (not a `Target`), `record!` returns `nothing`.
"""
function test_recorder(recorder, rngs, ℓ, kernel, state, n; block)
    fresh(r) = r isa AbstractVector ? copy.(r) : copy(r)
    record = (; recorder)
    run(; kwargs...) = KineticSamplers.run!(fresh(rngs), ℓ, kernel, copy(state), n; record, kwargs...).recorder
    values(x) = map(Array, KineticSamplers.leaves(x))
    whole = run()
    kept = values(whole)
    @test isequal(values(run(; block)), kept)
    again = run()
    @test isequal(values(again), kept)
    @test all(((a, b),) -> a !== b, zip(KineticSamplers.leaves(again), KineticSamplers.leaves(whole)))
    @test isequal(values(whole), kept)
    if !(ℓ isa KineticSamplers.Target)
        stepped = copy(state)
        info = KineticSamplers.step!(fresh(rngs), stepped, ℓ, kernel)
        buffer = KineticSamplers.init_buffer(recorder, stepped, info, n)
        @test KineticSamplers.record!(recorder, buffer, 1, stepped, info) === nothing
    end
    return nothing
end

# The running maximum of the chains' log densities.
struct MaxLogp end

KineticSamplers.init_buffer(::MaxLogp, state, info, capacity) =
    fill!(similar(state.logp), -Inf)

function KineticSamplers.record!(::MaxLogp, buffer, i, state, info)
    buffer .= max.(buffer, state.logp)
    return nothing
end

@testset "recorders" begin
    KineticKernel = KineticSamplers.KineticKernel
    RecordPositions, RecordGradients, RecordStats, RecordMoments, Host =
        KineticSamplers.RecordPositions, KineticSamplers.RecordGradients,
        KineticSamplers.RecordStats, KineticSamplers.RecordMoments, KineticSamplers.Host
    d, K, n = 4, 3, 20
    A = randn(Xoshiro(2), d, d)
    ℓ = CorrelatedGaussian(zeros(d), A * A' / d + 0.1I)
    Θ = randn(Xoshiro(1), d, K)
    kernel = KineticKernel(MCLMC(), IsokineticParams(0.4, 1.5, ones(d)))
    chains() = KineticSamplers.init([Xoshiro(k) for k in 1:K], ℓ, kernel, Θ)
    chain() = KineticSamplers.init(Xoshiro(1), ℓ, kernel, Θ[:, 1])
    rngs() = [Xoshiro(10 + k) for k in 1:K]
    run(rngs, state; kwargs...) = KineticSamplers.run!(rngs, ℓ, kernel, state, n; kwargs...)

    @testset "the built-in recorders follow the protocol: $name" for (name, recorder) in [
            ("positions", RecordPositions()),
            ("thinned gradients on the host", RecordGradients(; thin = 2, storage = Host())),
            ("thinned positions on the host", RecordPositions(; thin = 2, storage = Host())),
            ("stats", RecordStats()), ("thinned stats on the host", RecordStats(; thin = 5, storage = Host())),
            ("moments", RecordMoments()), ("centered moments", RecordMoments(; center = ones(d))),
            ("running maximum", MaxLogp()),
        ]
        test_recorder(recorder, rngs(), ℓ, kernel, chains(), n; block = 10)
        test_recorder(recorder, Xoshiro(3), ℓ, kernel, chain(), n; block = 10)
    end

    @testset "thinning, storage and moments agree with the positions and stats" begin
        for (state, r) in ((chains(), rngs), (chain(), () -> Xoshiro(3)))
            full = run(r(), copy(state))
            P, stats = full.positions, full.stats
            steps(x, j) = selectdim(x, ndims(state.θ) == 1 ? ndims(x) : ndims(x) - 1, j)
            record = (;
                thinned = RecordPositions(; thin = 4), hosted = RecordPositions(; storage = Host()),
                stats = RecordStats(; thin = 5, storage = Host()), moments = RecordMoments(),
                centered = RecordMoments(; center = ones(d)), maximum = MaxLogp(),
            )
            recorded = run(r(), copy(state); record, block = 10)
            @test recorded.thinned == steps(P, 4:4:n)
            @test recorded.hosted == P
            @test recorded.stats.logp == steps(stats.logp, 5:5:n)
            @test recorded.stats.energy_error == steps(stats.energy_error, 5:5:n)
            step_sum(x) = dropdims(sum(x; dims = 2); dims = 2)
            @test recorded.moments.sums ≈ step_sum(P)
            @test recorded.moments.square_sums ≈ step_sum(P .^ 2)
            @test recorded.centered.sums ≈ step_sum(P .- ones(d))
            @test recorded.maximum == dropdims(maximum(stats.logp; dims = 1); dims = 1)
            gradients = run(r(), copy(state); record = (; grads = RecordGradients(; thin = 4)), block = 10)
            @test gradients.grads ≈ mapslices(
                θ -> last(KineticSamplers.logdensity_and_gradient(ℓ, θ)), steps(P, 4:4:n); dims = 1
            )
        end
    end

    @testset "init_buffers and record! in a loop of step! record as run! does" begin
        record = (;
            positions = RecordPositions(; thin = 2), stats = RecordStats(; storage = Host()),
            moments = RecordMoments(), maximum = MaxLogp(),
        )
        for (state, r) in ((chains(), rngs), (chain(), () -> Xoshiro(3)))
            expected = run(r(), copy(state); record)
            stepped, generators = copy(state), r()
            buffers = KineticSamplers.init_buffers(record, stepped, kernel.alg, n)
            @test keys(buffers) == keys(record)
            for i in 1:n
                info = KineticSamplers.step!(generators, stepped, ℓ, kernel)
                @test KineticSamplers.record!(record, buffers, i, stepped, info) === nothing
            end
            @test KineticSamplers.leaves(buffers) == KineticSamplers.leaves(expected)
        end
    end

    @testset "a Recording holds what one run! records: $name" for (name, starts) in
        (("one chain", randn(Xoshiro(2), 2)), ("several chains", randn(Xoshiro(2), 2, 3)))
        target = DiagonalGaussian([1.0, 2.0])
        mclmc = KineticSamplers.KineticKernel(MCLMC(), KineticSamplers.IsokineticParams(0.1, 0.5, ones(2)))
        make() = (;
            draws = KineticSamplers.RecordPositions(; thin = 5, storage = KineticSamplers.Host()),
            stats = KineticSamplers.RecordStats(; storage = KineticSamplers.Host()),
            moments = KineticSamplers.RecordMoments(; center = [0.5, -0.5]),
        )
        fresh() = starts isa AbstractVector ? Xoshiro(1) : Xoshiro.(1:3)
        generators = fresh()
        running = KineticSamplers.init(generators, target, mclmc, starts)
        whole = KineticSamplers.run!(generators, target, mclmc, running, 40; record = make(), block = 10)
        generators = fresh()
        running = KineticSamplers.init(generators, target, mclmc, starts)
        recording = KineticSamplers.Recording(make())
        @test_throws "no run! has recorded into the recording" KineticSamplers.recorded(recording)
        KineticSamplers.run!(generators, target, mclmc, running, 10; record = (;), recording)
        first_block = KineticSamplers.recorded(recording)
        sums = copy(first_block.moments.sums)
        KineticSamplers.run!(generators, target, mclmc, running, 20; record = (;), recording, block = 10)
        KineticSamplers.run!(generators, target, mclmc, running, 10; record = (;), recording)
        result = KineticSamplers.recorded(recording)
        @test keys(result) == keys(whole)
        @test all(splat(==), zip(KineticSamplers.leaves(result), KineticSamplers.leaves(whole)))
        @test all(==(40), result.moments.steps)
        # Later calls do not write into results already read.
        @test first_block.moments.sums == sums != result.moments.sums
        @test_throws "the recording holds blocks of 10 steps, got 5" KineticSamplers.run!(
            generators, target, mclmc, running, 5; recording
        )
        @test_throws "the recorder draws has Device() storage" KineticSamplers.run!(
            generators, target, mclmc, running, 10;
            recording = KineticSamplers.Recording((; draws = KineticSamplers.RecordPositions()))
        )
    end

    @testset "run! records into each of a tuple of recordings" begin
        target = DiagonalGaussian([1.0, 2.0])
        mclmc = KineticSamplers.KineticKernel(MCLMC(), KineticSamplers.IsokineticParams(0.1, 0.5, ones(2)))
        record = (;
            draws = RecordPositions(; storage = Host()), moments = KineticSamplers.RecordMoments(),
        )
        generators = Xoshiro.(1:3)
        running = KineticSamplers.init(generators, target, mclmc, randn(Xoshiro(2), 2, 3))
        both = KineticSamplers.Recording(record), KineticSamplers.Recording((; stats = RecordStats(; storage = Host())))
        whole = KineticSamplers.run!(
            generators, target, mclmc, running, 20; record = (; record..., stats = RecordStats()),
            block = 10, recording = both
        )
        draws_moments, stats = map(KineticSamplers.recorded, both)
        @test draws_moments.draws == whole.draws && draws_moments.moments == whole.moments
        @test stats.stats == whole.stats
        @test_throws "a recording appears more than once in recording" KineticSamplers.run!(
            generators, target, mclmc, running, 10; recording = (first(both), first(both))
        )
    end

    @testset "Host(; discard) keeps the newer blocks" begin
        @test_throws "discard must be in [0, 1), got 1" Host(; discard = 1)
        target = DiagonalGaussian([1.0, 2.0])
        mclmc = KineticSamplers.KineticKernel(MCLMC(), KineticSamplers.IsokineticParams(0.1, 0.5, ones(2)))
        storage = Host(; discard = 0.5)
        record = (; newer = RecordPositions(; thin = 2, storage), stats = RecordStats(; storage))
        generators = Xoshiro.(1:3)
        running = KineticSamplers.init(generators, target, mclmc, randn(Xoshiro(2), 2, 3))
        recording = KineticSamplers.Recording(record)
        blocks = map(1:7) do m
            out = KineticSamplers.run!(generators, target, mclmc, running, 10; recording)
            @test all(==(m - m ÷ 2) ∘ length, recording.blocks)
            out
        end
        (; newer, stats) = KineticSamplers.recorded(recording)
        # Blocks 1 to 3 of the 7 are gone.
        positions = cat((out.positions for out in blocks)...; dims = 2)
        @test newer == positions[:, 32:2:70, :]
        @test stats.logp == vcat((out.stats.logp for out in blocks[4:7])...)
        generators = Xoshiro.(1:3)
        running = KineticSamplers.init(generators, target, mclmc, randn(Xoshiro(2), 2, 3))
        whole = KineticSamplers.run!(generators, target, mclmc, running, 70; record, block = 10)
        @test whole.newer == newer && whole.stats == stats
    end

    @testset "UnmovedChains flags the chains a block leaves where they started" begin
        narrow = DiagonalGaussian([1.0e-6, 1.0e-6])
        # Steps from the mode are far longer than its width, so every proposal is rejected.
        starts = [1.0e3 0.0 -1.0e3; 1.0e3 0.0 1.0e3]
        mams = KineticSamplers.KineticKernel(
            KineticSamplers.MAMS(), KineticSamplers.IsokineticParams(0.1, 0.5, ones(2))
        )
        generators = Xoshiro.(1:3)
        moving = KineticSamplers.init(generators, narrow, mams, starts)
        flags = (; unmoved = KineticSamplers.UnmovedChains())
        for _ in 1:2
            start = copy(moving.θ)
            (; unmoved) = KineticSamplers.run!(generators, narrow, mams, moving, 10; record = flags)
            @test vec(all(moving.θ .== start; dims = 1)) == [false, true, false]
            @test unmoved.unmoved == [false, true, false]
        end
    end

    @testset "steps, blocks and thinning must divide" begin
        @test_throws "the steps 20 are not a multiple of the block 6" run(rngs(), chains(); block = 6)
        @test_throws "the steps 20 are not a multiple of the thinning 3" run(
            rngs(), chains(); record = (; positions = RecordPositions(; thin = 3))
        )
        @test_throws "the steps 10 are not a multiple of the thinning 4" run(
            rngs(), chains(); record = (; positions = RecordPositions(; thin = 4, storage = Host())), block = 10
        )
        @test_throws "the thinning must be positive" RecordPositions(; thin = 0)
        @test_throws "the thinning must be positive" RecordGradients(; thin = 0)
    end

    @testset "Host() storage needs a steps dimension" begin
        @test_throws "needs a steps dimension in each array" run(
            rngs(), chains(); record = (; moments = RecordMoments(; storage = Host())), block = 10
        )
        moments = run(rngs(), chains(); record = (; moments = RecordMoments(; storage = Host())))
        @test moments.moments.sums ≈ dropdims(sum(run(rngs(), chains()).positions; dims = 2); dims = 2)
    end
end
