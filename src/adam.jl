"""
    AdamStepSize(step_size; target_accept=0.8, learning_rate=0.05, beta=(0.8, 0.9),
                 epsilon=1e-4, learning_rate_decay=0.5)

Step-size adaptation by Adam on the log step size. Each [`update`](@ref) with an acceptance
statistic `α` takes one Adam step with gradient `target_accept - α` and learning rate
`learning_rate / t^learning_rate_decay` at step `t`.
"""
struct AdamStepSize{V, S, R, T}
    log_step_size::V
    state::S
    rule::R
    t::T
    target_accept::T
    learning_rate::T
    learning_rate_decay::T
end

function AdamStepSize(
        step_size; target_accept = 0.8, learning_rate = 0.05, beta = (0.8, 0.9),
        epsilon = 1.0e-4, learning_rate_decay = 0.5
    )
    T = float(typeof(step_size))
    log_step_size = fill(log(T(step_size)), 1)
    rule = Optimisers.Adam(one(T), T.(beta), T(epsilon))
    return AdamStepSize(
        log_step_size, Optimisers.init(rule, log_step_size), rule, zero(T),
        T(target_accept), T(learning_rate), T(learning_rate_decay)
    )
end

step_size(adam::AdamStepSize) = exp(@allowscalar adam.log_step_size[begin])

"""
    update(adam::AdamStepSize, α)

Return the adaptation state after one Adam step with acceptance statistic `α`.
"""
function update(adam::AdamStepSize, α)
    t = adam.t + 1
    mt, vt, βt = adam.state
    gradient = fill(adam.target_accept - α, 1)
    state, Δ = Optimisers.apply!(adam.rule, (copy(mt), copy(vt), βt), adam.log_step_size, gradient)
    learning_rate = adam.learning_rate / t^adam.learning_rate_decay
    log_step_size = adam.log_step_size .- learning_rate .* Δ
    return AdamStepSize(
        log_step_size, state, adam.rule, t, adam.target_accept,
        adam.learning_rate, adam.learning_rate_decay
    )
end

function Base.copy(adam::AdamStepSize)
    mt, vt, βt = adam.state
    return AdamStepSize(
        copy(adam.log_step_size), (copy(mt), copy(vt), βt), adam.rule, adam.t,
        adam.target_accept, adam.learning_rate, adam.learning_rate_decay
    )
end
