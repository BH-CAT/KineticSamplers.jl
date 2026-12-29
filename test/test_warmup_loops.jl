using Markdown: Markdown

# The Julia code blocks of the documentation page `page`, or of its section `section`.
function julia_blocks(page, section = nothing)
    content = Markdown.parse_file(joinpath(pkgdir(KineticSamplers), "docs", "src", page)).content
    if !isnothing(section)
        isheader(x) = x isa Markdown.Header
        start = findfirst(x -> isheader(x) && x.text == [section], content)
        stop = something(findnext(isheader, content, start + 1), lastindex(content) + 1)
        content = content[start:(stop - 1)]
    end
    blocks = [x.code for x in content if x isa Markdown.Code && x.language == "julia"]
    isempty(blocks) && error("no Julia code in $page")
    return blocks
end

run_blocks(m, blocks) = foreach(code -> Base.include_string(m, code), blocks)

# "Writing a warmup", run from its first block to its last on this target and start.
module WarmupLoops end
Core.eval(WarmupLoops, :(ℓ = $(DiagonalGaussian([0.1, 1.0, 10.0])); Θ = $(randn(Xoshiro(0), 3, 4))))
run_blocks(WarmupLoops, julia_blocks("warmups.md"))

"""
    retuned_kernel(alg, target, Σ, K; n, block = 50)

The kernel that the code of "Retuning after a run" gives for `K` chains of `alg` started from
`target`, a Gaussian of covariance `Σ`, at the inverse mass `Diagonal(Σ)`.
"""
function retuned_kernel(alg, target, Σ, K; n, block = 50)
    d = size(Σ, 1)
    rngs = Xoshiro.(1:K)
    inverse_mass = LowRankInverseMass(sqrt.(diag(Σ)), zeros(d, d), ones(d))
    kernel = KineticSamplers.KineticKernel(
        alg, KineticSamplers.IsokineticParams(0.5, sqrt(d), inverse_mass)
    )
    state = KineticSamplers.init(rngs, target, kernel, sqrt(Σ) * randn(Xoshiro(0), d, K))
    for (name, value) in pairs((; target, rngs, kernel, state, n, block))
        Core.eval(Retuning, :($name = $value))
    end
    run_blocks(Retuning, julia_blocks("adaptation.md", "Retuning after a run"))
    return @invokelatest Retuning.kernel
end

module Retuning end

# The covariances of the Gaussians the loops are tuned on: independent coordinates, and one
# direction across them of larger variance.
function loop_covariances(d)
    scales = exp.(range(log(0.1), log(10.0); length = d))
    u = normalize(randn(Xoshiro(7), d)) .* scales
    return (; diagonal = Diagonal(scales .^ 2), correlated = Symmetric(Diagonal(scales .^ 2) + 20 * u * u'))
end

@testset "warmups written as loops" begin
    @testset "Stan's schedule" begin
        steps(schedule) = map(segment -> segment.steps, schedule)
        @test steps(WarmupLoops.stan(1000)) == [75, 25, 50, 100, 200, 500, 50]
        @test steps(WarmupLoops.stan(100)) == [15, 75, 10]
        @test steps(WarmupLoops.stan(1000; block = 5)) == [75, 25, 50, 100, 200, 500, 50]
    end
    @testset "the page's example" begin
        @test size(WarmupLoops.trace.positions) == (3, 1000, 4)
        @test all(x -> 0.85 < x < 1.15, vec(std(WarmupLoops.trace.positions; dims = (2, 3))) ./ [0.1, 1.0, 10.0])
    end

    @testset "the $name loop tunes $(nameof(typeof(alg))) on a $shape Gaussian" for
        (name, warm!) in (("windowed", WarmupLoops.windowed_warmup!), ("low rank", WarmupLoops.low_rank_warmup!)),
            (alg, block) in ((WALNUTS(), 5), (KineticSamplers.MAMS(), 5), (KineticSamplers.MCLMC(), 50)),
            (shape, Σ) in pairs(loop_covariances(10))

        d, K = size(Σ, 1), 4
        ℓ = CorrelatedGaussian(zeros(d), Matrix(Σ))
        rngs = Xoshiro.(1:K)
        inverse_mass = name == "windowed" ? ones(d) : LowRankInverseMass(ones(d); rank = d)
        start = KineticSamplers.KineticKernel(alg, start_params(alg, d))
        start = KineticSamplers.with_params(start, (; inverse_mass))
        state = KineticSamplers.init(rngs, ℓ, start, randn(Xoshiro(0), d, K))
        kernel = warm!(rngs, ℓ, start, state; block)
        (; inverse_mass) = kernel.params
        ratios = name == "windowed" ? inverse_mass ./ diag(Σ) :
            eigvals(Symmetric(Matrix(Σ)), Symmetric(dense_inverse_mass(inverse_mass)))
        @test all(x -> 0.4 < x < 2.5, ratios)
        (; positions, stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, 400block)
        if alg isa KineticSamplers.MCLMC
            @test 1 / 3 < mean(abs2, stats.energy_error) / d / 2.6e-4 < 3
        else
            acceptance = alg isa WALNUTS ? stats.accept_stat : stats.accept_prob
            @test mean(acceptance) ≈ KineticSamplers.step_size_target(alg) atol = 0.08
        end
        @test all(x -> 0.7 < x < 1.4, vec(var(positions; dims = (2, 3))) ./ diag(Σ))
    end

    @testset "the MCLMC loop fits a trajectory length near the default warmup's on a $shape Gaussian" for
        (shape, Σ) in pairs(loop_covariances(10))

        d, K = size(Σ, 1), 4
        ℓ = CorrelatedGaussian(zeros(d), Matrix(Σ))
        start = KineticSamplers.KineticKernel(KineticSamplers.MCLMC(), start_params(KineticSamplers.MCLMC(), d))
        low_rank = KineticSamplers.with_params(start, (; inverse_mass = LowRankInverseMass(ones(d); rank = d)))
        chains() = (
            rngs = Xoshiro.(1:K);
            (rngs, KineticSamplers.init(rngs, ℓ, low_rank, randn(Xoshiro(0), d, K)))
        )
        rngs, state = chains()
        kernel = WarmupLoops.mclmc_warmup!(rngs, ℓ, low_rank, state; block = 50)
        pooled_rngs, pooled_state = chains()
        adapter = KineticSamplers.init_adaptation(
            pooled_rngs, ℓ, low_rank, KineticSamplers.Adaptation(10_000), pooled_state
        )
        pooled = KineticSamplers.warmup!(pooled_rngs, adapter, pooled_state, ℓ)
        @test 0.5 < kernel.params.trajectory_length / pooled.params.trajectory_length < 2
        (; positions, stats) = KineticSamplers.run!(rngs, ℓ, kernel, state, 20_000)
        @test 1 / 3 < mean(abs2, stats.energy_error) / d / 2.6e-4 < 3
        @test all(x -> 0.7 < x < 1.4, vec(var(positions; dims = (2, 3))) ./ diag(Σ))
    end

    @testset "the low-rank loop runs where its first fits have too few draws" begin
        Σ = loop_covariances(10).correlated
        ℓ = CorrelatedGaussian(zeros(10), Matrix(Σ))
        rngs = [Xoshiro(1)]
        start = KineticSamplers.KineticKernel(WALNUTS(), WalnutsParams(1.0, LowRankInverseMass(ones(10); rank = 10)))
        state = KineticSamplers.init(rngs, ℓ, start, randn(Xoshiro(0), 10, 1))
        (; params) = WarmupLoops.low_rank_warmup!(rngs, ℓ, start, state; block = 5)
        ratios = eigvals(Symmetric(Matrix(Σ)), Symmetric(dense_inverse_mass(params.inverse_mass)))
        @test all(x -> 0.2 < x < 5, ratios)
    end

    @testset "retuning after a run: $(nameof(typeof(alg)))" for (alg, n) in (
            (KineticSamplers.MCLMC(), 10_000), (KineticSamplers.MAMS(), 2000),
        )
        Σ = loop_covariances(10).correlated
        target = KineticSamplers.Target(CorrelatedGaussian(zeros(10), Matrix(Σ)))
        (; params) = retuned_kernel(alg, target, Σ, 4; n)
        ratios = eigvals(Symmetric(Matrix(Σ)), Symmetric(dense_inverse_mass(params.inverse_mass)))
        @test all(x -> 0.4 < x < 2.5, ratios)
        @test params.inverse_mass.vecs == (@invokelatest Retuning.fit).inverse_mass.vecs
        @test params.trajectory_length == @invokelatest Retuning.trajectory_length
        @test params.step_size != 0.5
    end
end
