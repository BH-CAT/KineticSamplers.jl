"""
Step sizes from walnutpie's `adam.hpp` update, one per acceptance statistic in `alphas`.
"""
function walnutpie_adam_step_sizes(
        step_size, alphas; target_accept = 0.8, learning_rate = 0.05,
        β1 = 0.8, β2 = 0.9, ε = 1.0e-4, learning_rate_decay = 0.5
    )
    log_step_size, m, v, t, β1_power, β2_power = log(step_size), 0.0, 0.0, 0.0, 1.0, 1.0
    return map(alphas) do α
        t += 1
        β1_power *= β1
        β2_power *= β2
        gradient = target_accept - α
        m = β1 * m + (1 - β1) * gradient
        v = β2 * v + (1 - β2) * gradient * gradient
        m_hat = m / (1 - β1_power)
        v_hat = v / (1 - β2_power)
        log_step_size -= learning_rate / t^learning_rate_decay * m_hat / (sqrt(v_hat) + ε)
        exp(log_step_size)
    end
end

@testset "step-size adaptation" begin
    walnutpie_rule = Walnuts.walnutpie_step_size_rule()

    @testset "walnutpie's Adam" begin
        alphas = rand(Xoshiro(3), 500)
        adapter = StepSizeAdapter(0.7, walnutpie_rule)
        step_sizes = map(alphas) do α
            adapter = Walnuts.update(adapter, α)
            Walnuts.step_size(adapter)
        end
        @test step_sizes ≈ walnutpie_adam_step_sizes(0.7, alphas) rtol = 1.0e-12
        @test Walnuts.adapted_step_size(adapter) == Walnuts.step_size(adapter)

        initial = StepSizeAdapter(0.7, walnutpie_rule)
        Walnuts.update(initial, 0.1)
        @test Walnuts.step_size(initial) == 0.7
        @test first(first(initial.state)) == [0.0]

        @test Walnuts.step_size(Walnuts.update(StepSizeAdapter(0.5f0, walnutpie_rule), 0.3f0)) isa
            Float32
    end

    @testset "dual averaging" begin
        adapter = StepSizeAdapter(0.5, Walnuts.DualAveraging(); target_accept = 0.8)
        hbar, x, xbar, μ = 0.0, log(0.5), log(0.5), log(5.0)
        for (t, α) in enumerate([0.1, 0.9, 0.7, 1.0, 0.0, 0.85])
            adapter = Walnuts.update(adapter, α)
            hbar = (1 - 1 / (t + 10)) * hbar + (0.8 - α) / (t + 10)
            x = μ - sqrt(t) / 0.05 * hbar
            xbar = t^-0.75 * x + (1 - t^-0.75) * xbar
        end
        @test Walnuts.step_size(adapter) ≈ exp(x)
        @test Walnuts.adapted_step_size(adapter) ≈ exp(xbar)
        @test Walnuts.DualAveraging(; t0 = 5).t0 === 5.0
        adapter32 = StepSizeAdapter(0.5f0, Walnuts.DualAveraging())
        @test Walnuts.update(adapter32, 0.3).log_step_size isa Vector{Float32}
        for rule in (
                Walnuts.Decayed(Walnuts.DualAveraging()),
                Walnuts.Optimisers.OptimiserChain(
                    Walnuts.Optimisers.ClipGrad(), Walnuts.DualAveraging()
                ),
            )
            @test_throws "DualAveraging sets the log step size itself" StepSizeAdapter(0.5, rule)
            @test_throws "DualAveraging sets the log step size itself" WalnutsAdaptation(;
                step_size = rule
            )
        end
    end

    @testset "any Optimisers.jl rule" begin
        adapter = StepSizeAdapter(1.0, Walnuts.Optimisers.Descent(0.1); target_accept = 0.8)
        adapter = Walnuts.update(adapter, 0.3)
        @test Walnuts.step_size(adapter) ≈ exp(-0.1 * 0.5)
        decayed = Walnuts.Decayed(Walnuts.Optimisers.Descent(0.1); power = 1.0)
        adapter = StepSizeAdapter(1.0, decayed; target_accept = 0.8)
        adapter = Walnuts.update(Walnuts.update(adapter, 0.3), 0.3)
        @test Walnuts.step_size(adapter) ≈ exp(-0.1 * 0.5 * (1 + 1 / 2))
    end
end
