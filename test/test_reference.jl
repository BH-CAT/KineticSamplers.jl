using MCMCDiagnosticTools: mcse
using Statistics: mean

const RW = ReferenceWalnuts

"""
The first micro-step count `m₀ 2ᵏ` (micro step size `h / 2ᵏ`) whose endpoint is within
`cfg.max_error` of the starting joint log density `logp`, with its end state, or `nothing`.
"""
function first_passing_count(target, inv_mass, h, cfg, θ, ρ, grad, logp)
    num_steps, step = cfg.min_micro_steps, h
    for _ in 1:cfg.max_step_halvings
        θ_end, ρ_end, grad_end, logp_pos =
            RW.leapfrog(target, inv_mass, step, num_steps, θ, ρ, grad)
        logp_end = logp_pos + RW.logp_momentum(ρ_end, inv_mass)
        abs(logp_end - logp) <= cfg.max_error &&
            return (; num_steps, θ = θ_end, ρ = ρ_end, grad = grad_end, logp = logp_end)
        num_steps *= 2
        step /= 2
    end
    return nothing
end

funnel_point(rng, d) = (v = 3 * randn(rng); vcat(v, exp(v / 2) .* randn(rng, d - 1)))

function run_chain(target, θ, step, cfg, num_draws; seed)
    rng = Xoshiro(seed)
    logp, grad = target(θ)
    inv_mass = ones(length(θ))
    num_grads = Ref(0)
    counted = x -> (num_grads[] += 1; target(x))
    num_macro_steps = Ref(0)
    count_macro_step = _ -> (num_macro_steps[] += 1; nothing)
    draws = similar(θ, num_draws, length(θ))
    for i in axes(draws, 1)
        result = RW.transition(rng, counted, inv_mass, step, cfg, θ, grad, logp, count_macro_step)
        θ, grad, logp = result.θ, result.grad, result.logp
        draws[i, :] = θ
    end
    return draws, num_grads[], num_macro_steps[]
end

@testset "reference WALNUTS" begin
    cfg = (;
        max_depth = 10, max_step_halvings = 5, min_micro_steps = 1, max_error = 0.5,
        uturn = :endpoint, min_depth = 0, step_selection = :deterministic,
    )

    @testset "macro step succeeds exactly when reversible, and inverts" begin
        d = 10
        inv_mass = ones(d)
        rng = Xoshiro(1)
        h = 0.6
        num_succeeded = num_irreversible = 0
        for _ in 1:500
            θ = funnel_point(rng, d)
            ρ = randn(rng, d)
            logp_pos, grad = Funnel(d)(θ)
            logp = logp_pos + RW.logp_momentum(ρ, inv_mass)
            span = RW.initial_span(θ, ρ, grad, logp_pos, logp)
            step = RW.macro_step(Funnel(d), inv_mass, h, true, cfg, span, _ -> nothing)

            forward = first_passing_count(Funnel(d), inv_mass, h, cfg, θ, ρ, grad, logp)
            if forward === nothing
                @test step === nothing
                continue
            end
            reverse = first_passing_count(
                Funnel(d), inv_mass, h, cfg, forward.θ, -forward.ρ,
                forward.grad, forward.logp
            )
            reversible = reverse !== nothing && reverse.num_steps == forward.num_steps
            @test (step !== nothing) == reversible
            reversible || (num_irreversible += 1; continue)
            num_succeeded += 1
            @test step.num_steps == forward.num_steps

            end_span = RW.initial_span(step.θ, step.ρ, step.grad, step.logp_pos, step.logp)
            back = RW.macro_step(Funnel(d), inv_mass, h, false, cfg, end_span, _ -> nothing)
            @test back.num_steps == step.num_steps
            @test back.θ ≈ θ rtol = 1.0e-8 atol = 1.0e-10
            @test back.ρ ≈ ρ rtol = 1.0e-8 atol = 1.0e-10
        end
        @test num_succeeded > 100
        @test num_irreversible > 10
    end

    @testset "large max_error takes one micro step per macro step" begin
        loose = merge(cfg, (; max_error = 1000.0))
        target = DiagonalGaussian(collect(range(1.0, 3.0; length = 10)))
        _, num_grads, num_macro_steps = run_chain(target, zeros(10), 0.3, loose, 200; seed = 2)
        @test num_grads == num_macro_steps
    end

    @testset "one transition from exact funnel draws keeps the funnel, h = $h" for h in (0.5, 1.0)
        d = 10
        inv_mass = ones(d)
        rng = Xoshiro(11)
        n = 100_000
        v = map(1:n) do _
            θ = funnel_point(rng, d)
            logp, grad = Funnel(d)(θ)
            RW.transition(rng, Funnel(d), inv_mass, h, cfg, θ, grad, logp, _ -> nothing).θ[begin]
        end
        @test abs(mean(v) / (3 / sqrt(n))) < 5
        @test abs((mean(abs2, v) - 9) / (9 * sqrt(2 / n))) < 5
    end

    @testset "moments: $name" for (name, target, θ0, step, num_draws) in (
            ("standard normal, d = 1", DiagonalGaussian(ones(1)), zeros(1), 0.8, 2000),
            ("standard normal, d = 10", DiagonalGaussian(ones(10)), zeros(10), 0.6, 2000),
            ("standard normal, d = 100", DiagonalGaussian(ones(100)), zeros(100), 0.4, 1000),
            (
                "Gaussian, condition number 1e4",
                DiagonalGaussian(exp10.(range(0, 2; length = 10))), zeros(10), 0.8, 2000,
            ),
            ("funnel, d = 10", Funnel(10), zeros(10), 0.2, 40000),
        )
        draws, _, _ = run_chain(target, θ0, step, cfg, num_draws; seed = 7)
        variances = target isa Funnel ? [9.0] : abs2.(target.scales)
        for j in eachindex(variances)
            x = draws[:, j]
            @test abs(mean(x) / mcse(x)) < 5
            @test abs((mean(abs2, x) - variances[j]) / mcse(abs2.(x))) < 5
        end
    end
end
