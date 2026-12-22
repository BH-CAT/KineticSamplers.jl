"""
    KineticSamplers.tuner(rule, field::Symbol, kernel, state, target; steps = nothing) -> (kernel, tuner)

The tuner of `rule` for the params field `field` of `kernel`, for the chains of `state` under
the log density `target`, and `kernel` with `field` in the form that every later update keeps,
so that each block program compiles once. `steps` is the most steps any of the tuner's
recordings holds. A tuner writes only `field` (and, for a [`KineticSamplers.StepSize`](@ref) with
`trajectory_steps`, the trajectory length). It is arrays, numbers, and structs or tuples of them, so it converts with
[`KineticSamplers.to_host`](@ref) and serializes.

A tuner may define [`KineticSamplers.recording`](@ref), [`KineticSamplers.tune!!`](@ref),
[`KineticSamplers.fit!!`](@ref), [`KineticSamplers.restart!!`](@ref),
[`KineticSamplers.adapted`](@ref), [`KineticSamplers.restarts`](@ref) and
[`KineticSamplers.online`](@ref); each has a default that does nothing. A tuner with a
`restart!!` method needs a `restarts` method, or it is never restarted.
"""
function tuner end

"""
    KineticSamplers.recording(tuner) -> Union{Recording, Nothing}

The [`KineticSamplers.Recording`](@ref) that the blocks feeding `tuner` record into, or `nothing`
for a tuner that records nothing (the default).
"""
recording(tuner) = nothing

tune!!(kernel, tuner, stats) = kernel

"""
    KineticSamplers.fit!!(kernel, tuner, target) -> kernel

`kernel` with the tuner's field fitted to what its recording holds, of the type that
[`KineticSamplers.tuner`](@ref) gave the field. The default returns `kernel`.
"""
fit!!(kernel, tuner, target) = kernel

"""
    KineticSamplers.restart!!(kernel, tuner, state, target, changed; steps = nothing) -> kernel

Restarts `tuner` from the current value of its field in `kernel`, after the fields named in
`changed` (a tuple of symbols) changed; with `changed = ()` and `steps`, rebuilds its recording
from the chains of `state` to hold up to `steps` steps. The default returns `kernel`.
"""
restart!!(kernel, tuner, state, target, changed; steps = nothing) = kernel

"""
    KineticSamplers.adapted(kernel, tuner) -> kernel

`kernel` with the value `tuner` adapted written to every field it writes, the tuner left
restarted at that value. The default returns `kernel`.
"""
adapted(kernel, tuner) = kernel

"""
    KineticSamplers.restarts(tuner, changed) -> Bool

Whether `tuner` restarts (see [`KineticSamplers.restart!!`](@ref)) after the fields named in
`changed` changed, so that it needs online tuning again. The default is `false`.
"""
restarts(tuner, changed) = false

"""
    KineticSamplers.online(tuner) -> Bool

Whether [`KineticSamplers.tune!!`](@ref) updates `tuner` at the end of each block. The default
is `false`, for a tuner that only fits.
"""
online(tuner) = false

"""
    KineticSamplers.StepSize(rule = nothing; target = nothing, limit = nothing, trajectory_steps = nothing)

Tunes a step size, the params field it is given for, by `rule` after each block:
[`DualAveraging`](@ref), [`EnergyNewton`](@ref) or any Optimisers.jl rule, by default
`DualAveraging(; gamma = 0.5, shift = 0)` for an adjusted algorithm (see
[`KineticSamplers.metropolis_adjusted`](@ref)) and `EnergyNewton()` for an unadjusted one. The
rule steers [`KineticSamplers.step_size_statistic`](@ref) to `target`, by default
[`KineticSamplers.step_size_target`](@ref)`(alg)`. `limit` must be `nothing` or `false`.

With `trajectory_steps`, each step size `h` it writes comes with the trajectory length
`trajectory_steps * h`, so that a trajectory keeps that many integrator steps while the step
size moves.
"""
struct StepSize{R, T, L, S}
    rule::R
    target::T
    limit::L
    trajectory_steps::S
end

StepSize(rule = nothing; target = nothing, limit = nothing, trajectory_steps = nothing) =
    StepSize(rule, target, limit, trajectory_steps)

function tuner(rule::StepSize, field::Symbol, kernel::KineticKernel, state, target; steps = nothing)
    (; alg, params) = kernel
    isnothing(rule.limit) || rule.limit === false ||
        throw(ArgumentError("the limit of a StepSize must be nothing or false, got $(rule.limit)"))
    isnothing(rule.trajectory_steps) || hasproperty(params, :trajectory_length) || throw(
        ArgumentError("trajectory_steps needs a trajectory_length in the params of $(nameof(typeof(alg)))")
    )
    h = float(host_leaf(getproperty(params, field)))
    made = step_size_tuner(
        alg, isnothing(rule.rule) ? default_rule(alg) : rule.rule, h,
        isnothing(rule.target) ? step_size_target(alg) : rule.target, field,
        size(getparams(state), 1), rule.trajectory_steps
    )
    return write_step_size(kernel, made, h), made
end

function restart!!(kernel, tuner::StepSizeTuner, state, target, changed; steps = nothing)
    tuner.adapter = block_adapter(tuner.adapter.rule, host_leaf(getproperty(kernel.params, tuner.field)))
    return kernel
end

function adapted(kernel, tuner::StepSizeTuner)
    h = adapted_step_size(tuner.adapter)
    tuner.adapter = block_adapter(tuner.adapter.rule, h)
    return write_step_size(kernel, tuner, h)
end

restarts(tuner::StepSizeTuner, changed) = :inverse_mass in changed ||
    :trajectory_length in changed && metropolis_adjusted(tuner.alg)

online(::StepSizeTuner) = true

write_step_size(kernel, tuner::StepSizeTuner, h) = with_params(
    kernel, merge(NamedTuple{(tuner.field,)}((h,)), steps_trajectory(tuner.trajectory_steps, h))
)
steps_trajectory(::Nothing, h) = (;)
steps_trajectory(steps, h) = (; trajectory_length = steps * h)

"""
    KineticSamplers.MicroSteps(; macro_steps_target = 15, max = typemax(Int))

Tunes the micro steps per macro step of [`WALNUTS`](@ref), the params field it is given for
(`min_micro_steps`), after each block: the mean `trajectory_size` of the steps so far divided by
`macro_steps_target`, rounded half up, at least 1 and at most `max`. The mean runs over the whole
warmup; restarts leave it as it is.
"""
struct MicroSteps{T}
    macro_steps_target::T
    max::Int
    function MicroSteps{T}(macro_steps_target, max) where {T}
        isfinite(macro_steps_target) && macro_steps_target > 0 || throw(
            ArgumentError("macro_steps_target must be finite and positive, got $macro_steps_target")
        )
        max >= 1 || throw(ArgumentError("max must be at least 1, got $max"))
        return new{T}(macro_steps_target, max)
    end
end

MicroSteps(macro_steps_target, max) =
    MicroSteps{float(typeof(macro_steps_target))}(macro_steps_target, max)
MicroSteps(; macro_steps_target = 15, max = typemax(Int)) = MicroSteps(macro_steps_target, max)

mutable struct MicroStepsTuner{R}
    const rule::R
    const field::Symbol
    total::Int
    count::Int
end

function tuner(rule::MicroSteps, field::Symbol, kernel::KineticKernel, state, target; steps = nothing)
    hasproperty(info_prototype(kernel.alg, getparams(state)), :trajectory_size) || throw(
        ArgumentError("MicroSteps needs a trajectory_size in the info of $(nameof(typeof(kernel.alg)))")
    )
    value = Int(host_leaf(getproperty(kernel.params, field)))
    return with_params(kernel, NamedTuple{(field,)}((value,))), MicroStepsTuner(rule, field, 0, 0)
end

function tune!!(kernel::KineticKernel, tuner::MicroStepsTuner, stats)
    sizes = Array(stats.trajectory_size)
    tuner.total += sum(sizes)
    tuner.count += length(sizes)
    x = tuner.total / tuner.count / tuner.rule.macro_steps_target
    value = min(max(1, unsafe_trunc(Int, round_half_up(x))), tuner.rule.max)
    return with_params(kernel, NamedTuple{(tuner.field,)}((value,)))
end

online(::MicroStepsTuner) = true
