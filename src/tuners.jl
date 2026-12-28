"""
    KineticSamplers.tuner(rule, field::Symbol, kernel, state, target; steps = nothing) -> (kernel, tuner)

The tuner of `rule` for the params field `field` of `kernel`, for the chains of `state` under
the log density `target`, and `kernel` with `field` in the form that every later update keeps,
so that each block program compiles once. `steps` is the most steps any of the tuner's
recordings holds. A tuner writes only `field` (and, for a [`KineticSamplers.StepSize`](@ref) with
`trajectory_steps`, the trajectory length). It is arrays, numbers, and structs or tuples of them, so it converts with
[`KineticSamplers.to_host`](@ref) and serializes.

Every tuner defines [`KineticSamplers.online`](@ref). It may define
[`KineticSamplers.recording`](@ref), [`KineticSamplers.tune!!`](@ref),
[`KineticSamplers.fit!!`](@ref), [`KineticSamplers.restart!!`](@ref),
[`KineticSamplers.adapted`](@ref), [`KineticSamplers.restarts`](@ref),
[`KineticSamplers.report`](@ref) and [`KineticSamplers.fits`](@ref); each has a default that does
nothing. A tuner with a
`restart!!` method needs a `restarts` method, or it is never restarted.
"""
function tuner end

"""
    KineticSamplers.recording(tuner, kernel, state; steps = nothing, block = nothing) -> Union{Recording, Nothing}

A new [`KineticSamplers.Recording`](@ref) of what `tuner` reads, for the chains of `state` under
`kernel`, or `nothing` for a tuner that reads none (the default). The warmup makes, holds and
drops the recordings: an online tuner's when the tuner is made, kept while it tunes; a fitting
tuner's at the start of each segment that fits its field, over `steps` steps per chain in blocks
of `block`, dropped at the segment's end. The tuner may warn when such a recording cannot hold
what its fits need. The functions of the protocol that read a recording are given it.
"""
recording(tuner, kernel, state; steps = nothing, block = nothing) = nothing

tune!!(kernel, tuner, stats) = kernel

"""
    KineticSamplers.fit!!(kernel, tuner, recording, target) -> kernel

`kernel` with the tuner's field fitted to what `recording` holds, of the type that
[`KineticSamplers.tuner`](@ref) gave the field. The default returns `kernel`.
"""
fit!!(kernel, tuner, recording, target) = kernel

"""
    KineticSamplers.restart!!(kernel, tuner, recording, state, target, changed) -> kernel

Restarts `tuner` from the current value of its field in `kernel`, after the fields named in
`changed` (a tuple of symbols) changed; `recording` is the tuner's recording or `nothing`. The
default returns `kernel`.
"""
restart!!(kernel, tuner, recording, state, target, changed) = kernel

"""
    KineticSamplers.adapted(kernel, tuner, recording, target) -> kernel

`kernel` with the value `tuner` adapted written to every field it writes, the tuner left
restarted at that value; `recording` is the tuner's recording or `nothing`, and `target` the
log density of the chains. The default returns `kernel`.
"""
adapted(kernel, tuner, recording, target) = kernel

"""
    KineticSamplers.restarts(tuner, changed) -> Bool

Whether `tuner` restarts (see [`KineticSamplers.restart!!`](@ref)) after the fields named in
`changed` changed, so that it needs online tuning again. The default is `false`.
"""
restarts(tuner, changed) = false

"""
    KineticSamplers.online(tuner) -> Bool

Whether [`KineticSamplers.tune!!`](@ref) updates `tuner` at the end of each block of a segment
that adapts its field; otherwise the tuner records over the segment and
[`KineticSamplers.fit!!`](@ref) fits at its end. Every tuner defines it.
"""
function online end

"""
    KineticSamplers.StepSize(rule = nothing; target = nothing, limit = nothing, trajectory_steps = nothing)

Tunes a step size, the params field it is given for, by `rule` after each block:
[`DualAveraging`](@ref), [`EnergyNewton`](@ref) or any Optimisers.jl rule, by default
`DualAveraging(; gamma = 0.5, shift = 0)` for an adjusted algorithm (see
[`KineticSamplers.metropolis_adjusted`](@ref)) and `EnergyNewton()` for an unadjusted one. The
rule steers [`KineticSamplers.step_size_statistic`](@ref) to `target`, by default
[`KineticSamplers.step_size_target`](@ref)`(alg)`. `limit` is a
[`KineticSamplers.CurvatureCap`](@ref), or `nothing` for none; the tuner's
[`KineticSamplers.recording`](@ref) is then a ring of the cap's positions, which every block
feeding the tuner records.

With `trajectory_steps`, each step size `h` it writes comes with the trajectory length
`trajectory_steps * h`, so that a trajectory keeps that many integrator steps while the step
size moves. Options left `nothing` take the defaults above, never those of an algorithm's
default rule (see [`KineticSamplers.default_adaptation`](@ref)).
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
    (; limit) = rule
    limit isa Union{Nothing, CurvatureCap} || throw(
        ArgumentError("the limit of a StepSize must be a CurvatureCap or nothing, got $limit")
    )
    isnothing(limit) || check_curvature_cap(limit, alg)
    isnothing(rule.trajectory_steps) || hasproperty(params, :trajectory_length) || throw(
        ArgumentError("trajectory_steps needs a trajectory_length in the params of $(nameof(typeof(alg)))")
    )
    h = host_leaf(getproperty(params, field))
    h isa AbstractFloat || throw(ArgumentError("StepSize tunes a floating-point $field, got $h"))
    target = as_target(target)
    isnothing(limit) || isnothing(target.backend) || compile_curvature(
        target, arrays_on(target.backend, params.inverse_mass, one_position(state)),
        init_buffer(block_ends(limit, state_chains(state)), state, nothing, 1).positions, limit.iterations
    )
    made = step_size_tuner(
        alg, isnothing(rule.rule) ? default_rule(alg) : rule.rule, h,
        isnothing(rule.target) ? step_size_target(alg) : rule.target, field,
        state_dimension(state), rule.trajectory_steps, limit
    )
    return write_step_size(kernel, made, h), made
end

function check_curvature_cap(limit::CurvatureCap, alg)
    metropolis_adjusted(alg) && throw(
        ArgumentError("the curvature cap limits the step size of an unadjusted sampler, got $(nameof(typeof(alg)))")
    )
    isnothing(limit.max_mode_phase) && isnothing(limit.max_mode_bias) &&
        require_method("the curvature cap", alg, default_mode_phase, typeof(alg))
    mode_phase(limit, alg)
    return nothing
end

recording(tuner::StepSizeTuner, kernel, state; steps = nothing, block = nothing) =
    isnothing(tuner.limit) ? nothing : Recording((; ends = block_ends(tuner.limit, state_chains(state))))

# After the inverse mass changed, a capped tuner computes its cap again.
function restart!!(kernel, tuner::StepSizeTuner, ring, state, target, changed)
    h = host_leaf(getproperty(kernel.params, tuned_field(tuner)))
    tuner.adapter = block_adapter(tuner.adapter.rule, h)
    isnothing(tuner.limit) || :inverse_mass in changed && add_cap!(tuner, ring, kernel, target, h)
    isempty(tuner.caps) && return kernel
    cap_adapter!(tuner)
    return write_step_size(kernel, tuner, min(h, step_size_cap(tuner)))
end

function adapted(kernel, tuner::StepSizeTuner, ring, target)
    h = adapted_step_size(tuner.adapter)
    if !isnothing(tuner.limit) && isempty(tuner.caps)
        add_cap!(tuner, ring, kernel, target, h)
        isempty(tuner.caps) &&
            @warn "the step size has no curvature cap: no block has recorded the cap's positions"
    end
    h = min(h, step_size_cap(tuner))
    tuner.adapter = block_adapter(tuner.adapter.rule, h)
    return write_step_size(kernel, tuner, h)
end

function add_cap!(tuner::StepSizeTuner, ring, kernel, target, h)
    cap = curvature_cap(tuner.limit, tuner.alg, target, kernel.params.inverse_mass, ring, h)
    isnothing(cap) || push!(tuner.caps, cap)
    return tuner
end

restarts(tuner::StepSizeTuner, changed) = :inverse_mass in changed ||
    :trajectory_length in changed && metropolis_adjusted(tuner.alg)

online(::StepSizeTuner) = true

write_step_size(kernel, tuner::StepSizeTuner, h) = with_params(
    kernel, merge(NamedTuple{(tuned_field(tuner),)}((h,)), steps_trajectory(tuner.trajectory_steps, h))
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

mutable struct MicroStepsTuner{N, R}
    const rule::R
    total::Int
    count::Int
    MicroStepsTuner{N}(rule, total, count) where {N} = new{N, typeof(rule)}(rule, total, count)
end

tuned_field(::MicroStepsTuner{N}) where {N} = N

function tuner(rule::MicroSteps, field::Symbol, kernel::KineticKernel, state, target; steps = nothing)
    hasproperty(chains_info(kernel.alg, state), :trajectory_size) || throw(
        ArgumentError("MicroSteps needs a trajectory_size in the info of $(nameof(typeof(kernel.alg)))")
    )
    value = host_leaf(getproperty(kernel.params, field))
    value isa Int || throw(ArgumentError("MicroSteps tunes an Int $field, got $value"))
    return with_params(kernel, NamedTuple{(field,)}((value,))), MicroStepsTuner{field}(rule, 0, 0)
end

function tune!!(kernel::KineticKernel, tuner::MicroStepsTuner, stats)
    sizes = Array(stats.trajectory_size)
    tuner.total += sum(sizes)
    tuner.count += length(sizes)
    x = tuner.total / tuner.count / tuner.rule.macro_steps_target
    value = min(max(1, unsafe_trunc(Int, round_half_up(x))), tuner.rule.max)
    return with_params(kernel, NamedTuple{(tuned_field(tuner),)}((value,)))
end

online(::MicroStepsTuner) = true

"""
    KineticSamplers.report(kernel, tuner, stats) -> NamedTuple

What `tuner` reports for a block of a warmup by [`KineticSamplers.Adaptation`](@ref) with block
statistics `stats` (`nothing` before the first block), shown under its field in the rows of
[`KineticSamplers.warmup_history`](@ref) and [`KineticSamplers.getstats`](@ref). The default
reports nothing, `(;)`.
"""
report(kernel, tuner, stats) = (;)

"""
    KineticSamplers.fits(tuner) -> Union{AbstractVector, Nothing}

The records `tuner` keeps of its fits, collected by field into
[`KineticSamplers.warmup_history`](@ref)`(adapter).fits`; the default is `nothing`.
"""
fits(tuner) = nothing

function report(kernel, tuner::StepSizeTuner, stats)
    (; alg, dimension) = tuner
    statistic = isnothing(stats) ? NaN : step_size_statistic(alg, stats, dimension)
    return (; value = getproperty(kernel.params, tuned_field(tuner)), named_statistic(adjustment(alg), statistic)...)
end
report(kernel, tuner::MicroStepsTuner, stats) = (; value = getproperty(kernel.params, tuned_field(tuner)))

fits(tuner::StepSizeTuner) = tuner.caps

to_host(tuner::StepSizeTuner) = deepcopy(tuner)
to_backend(target::Target, tuner::StepSizeTuner) = to_host(tuner)

to_host(tuner::MicroStepsTuner) = MicroStepsTuner{tuned_field(tuner)}(tuner.rule, tuner.total, tuner.count)
to_backend(target::Target, tuner::MicroStepsTuner) = to_host(tuner)

named_statistic(::Adjusted, statistic) = (; acceptance = statistic)
named_statistic(::Unadjusted, statistic) = (; energy_variance = statistic)
