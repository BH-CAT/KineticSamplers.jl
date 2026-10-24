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

@testset "AdamStepSize" begin
    alphas = rand(Xoshiro(3), 500)
    adam = AdamStepSize(0.7)
    step_sizes = map(alphas) do α
        adam = Walnuts.update(adam, α)
        Walnuts.step_size(adam)
    end
    @test step_sizes ≈ walnutpie_adam_step_sizes(0.7, alphas) rtol = 1.0e-12

    initial = AdamStepSize(0.7)
    Walnuts.update(initial, 0.1)
    @test Walnuts.step_size(initial) == 0.7
    @test initial.state[1] == [0.0]

    @test Walnuts.step_size(Walnuts.update(AdamStepSize(0.5f0), 0.3f0)) isa Float32
end
