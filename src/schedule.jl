const DEFAULT_REFITS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)

"""
    KineticSamplers.Segment(steps, fields::Symbol...; every = nothing, restart = true, rules...)

A part of a warmup's schedule, of `steps` steps per chain, that adapts the params fields
`fields`. A field whose tuner updates online (see [`KineticSamplers.online`](@ref)) updates at
each block end; the tuners of the others record over the segment and fit at its end, in the
order listed. Of the built-in rules, [`KineticSamplers.StepSize`](@ref) and
[`KineticSamplers.MicroSteps`](@ref) update online, and the mass and trajectory rules fit.

| Keyword | Controls |
|:--- |:--- |
| `every` | the fitted fields also fit every `every` steps within the segment, which `every` divides |
| `restart` | whether the fits every `every` steps restart the tuners that depend on the fitted fields and refresh the chains |
| `rules...` | rules, keyed by field, replacing the adaptation's for this segment only |

The recordings of the fitted fields start empty at the segment's start and grow over it. The
fit at the segment's end always restarts the tuners that depend on the fitted fields and
refreshes the chains, so with `restart = false` a tuner can lag the fitted fields only within the
segment. Init warns when a fit restarts a tuner whose field the blocks after it do not adapt: the
rest of the segment, the next segment, or none at the warmup's end.
"""
struct Segment{F <: Tuple{Vararg{Symbol}}, R <: NamedTuple}
    steps::Int
    fields::F
    every::Union{Int, Nothing}
    restart::Bool
    rules::R
    function Segment{F, R}(steps, fields, every, restart, rules) where {F, R}
        steps >= 1 || throw(ArgumentError("a segment has at least one step, got $steps"))
        allunique(fields) || throw(ArgumentError("a segment names a field more than once: $fields"))
        isnothing(every) || every >= 1 && steps % every == 0 || throw(
            ArgumentError("every must be a positive divisor of the segment's $steps steps, got $every")
        )
        restart || !isnothing(every) && every < steps || throw(
            ArgumentError("restart = false applies to the fits every `every` steps, so it needs an every less than the segment's $steps steps, got $every")
        )
        return new{F, R}(steps, fields, every, restart, rules)
    end
end

function Segment(steps, fields::Symbol...; every = nothing, restart::Bool = true, rules...)
    named = NamedTuple(rules)
    return Segment{typeof(fields), typeof(named)}(steps, fields, every, restart, named)
end

# The fields of `segment` whose tuners in `tuners` update online, and those they fit, in order.
adapted_fields(segment::Segment, tuners) = (;
    tune = filter(name -> online(tuners[name]), segment.fields),
    fit = filter(name -> !online(tuners[name]), segment.fields),
)

# `steps` rounded to whole blocks of `block` steps, at least one.
whole_blocks(steps, block) = block * max(1, round(Int, steps / block))

"""
    KineticSamplers.refit_stage(num_warmup; refits = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
                                block = 1, fields = (:step_size,), rules...)

The segments of a warmup of `num_warmup` steps per chain that fits the inverse mass at the
fractions `refits` of it: a first [`KineticSamplers.Segment`](@ref) to half the first refit,
segments that also adapt the inverse mass, whose fits fall at the refits (one segment, with
`every`, for each run of equally spaced refits), and a last segment to `num_warmup`. Every
segment adapts `fields`, and gets the `rules`. The lengths are whole blocks of `block` steps, and
their sum is `num_warmup` to the nearest block, at least one: a warmup with fewer blocks than
the refits need has fewer refits.
"""
function refit_stage(num_warmup; refits = DEFAULT_REFITS, block = 1, fields = (:step_size,), rules...)
    num_warmup >= 1 || throw(ArgumentError("a warmup has at least one step, got $num_warmup"))
    !isempty(refits) && 0 < first(refits) && last(refits) < 1 && all(>(0), diff(collect(refits))) ||
        throw(ArgumentError("refits must be one or more increasing fractions in (0, 1), got $refits"))
    blocks = max(1, round(Int, num_warmup / block))
    blocks_to(fraction) = min(round(Int, fraction * blocks), blocks - 1)
    ends = [first(refits) / 2; collect(refits)]
    gaps = diff(ends)
    done = blocks_to(first(ends))
    schedule = Segment[]
    done > 0 && push!(schedule, Segment(done * block, fields...; rules...))
    i = firstindex(gaps)
    while i <= lastindex(gaps)
        j = something(findnext(!isapprox(gaps[i]), gaps, i), lastindex(gaps) + 1)
        span = blocks_to(ends[j]) - done
        fits = min(j - i, span)
        if fits > 0
            spacing = span ÷ fits
            every = fits > 1 ? spacing * block : nothing
            push!(schedule, Segment(fits * spacing * block, fields..., :inverse_mass; every, rules...))
            done += fits * spacing
        end
        i = j
    end
    push!(schedule, Segment((blocks - done) * block, fields...; rules...))
    return schedule
end

"""
    KineticSamplers.trajectory_windows(steps; iterations = 1, rules...)

`iterations` trajectory windows of `steps` steps each, as one
[`KineticSamplers.Segment`](@ref) that adapts the trajectory length and fits every `steps` steps. The windows share one
recording, so each fit uses every window so far, and each window runs at the trajectory length
the one before gave.
"""
trajectory_windows(steps; iterations = 1, rules...) =
    [Segment(iterations * steps, :trajectory_length; every = steps, rules...)]

"""
    KineticSamplers.default_adaptation(alg, num_warmup, block) -> (; schedule, rules)

The schedule and the rules, keyed by params field, of the default warmup of `alg` for about
`num_warmup` steps per chain, in whole blocks of `block` steps. Without a method, the schedule is
one [`KineticSamplers.Segment`](@ref) and there are no rules. With `N = num_warmup`:

- `WALNUTS`: [`KineticSamplers.refit_stage`](@ref)`(N)`, with `StepSize()` and a
  low-rank inverse mass.
- `MCLMC`: the refit stage, then [`KineticSamplers.trajectory_windows`](@ref)`(0.15N)`, with
  `StepSize(; limit = CurvatureCap())`, a low-rank inverse mass and
  `AutocorrelationTrajectory()`.
- `MAMS`: the refit stage, with the trajectory length 10 times the step size, then
  `trajectory_windows(0.15N)` and a segment of `0.1N` steps that adapts the step size, with `StepSize()`, a low-rank inverse
  mass and `AutocorrelationTrajectory()`.
"""
default_adaptation(alg, num_warmup, block) =
    (; schedule = [Segment(whole_blocks(num_warmup, block))], rules = (;))

# Throws unless `schedule` has segments, all in whole blocks of `block` steps.
function check_schedule(schedule, block)
    isempty(schedule) && throw(ArgumentError("the schedule has no segments"))
    for (i, segment) in pairs(schedule)
        (; steps, every) = segment
        steps % block == 0 || throw(
            ArgumentError("segment $i has $steps steps, not a multiple of the block of $block steps")
        )
        isnothing(every) || every % block == 0 || throw(
            ArgumentError("segment $i fits every $every steps, not a multiple of the block of $block steps")
        )
    end
    return nothing
end

# Throws unless every rule of `rules` is for a field of the params of `kernel`, and every field a
# segment of `schedule` adapts or overrides has a rule.
function check_schedule_rules(schedule, rules, kernel)
    (; alg, params) = kernel
    for name in keys(rules)
        hasproperty(params, name) || throw(
            ArgumentError(
                "there is a rule for $name, but the params of $(nameof(typeof(alg))) have only " *
                    "$(join(propertynames(params), ", "))"
            )
        )
    end
    for (i, segment) in pairs(schedule)
        named = (adapts = segment.fields, overrides = keys(segment.rules))
        for (what, names) in pairs(named), name in names
            haskey(rules, name) || throw(ArgumentError("segment $i $what $name, which has no rule"))
        end
    end
    return nothing
end

# The fields of `rules` that no segment adapts.
unused_fields(schedule, rules) = filter(name -> !any(segment -> name in segment.fields, schedule), keys(rules))

# Warns for each tuner that a fit of a segment restarts when the blocks
# after the fit do not adapt its field: they run it tuned for an earlier kernel. `active` holds,
# for each segment, the tuners it runs, by field.
function warn_stale(schedule, active)
    for (i, segment, tuners) in zip(eachindex(schedule), schedule, active)
        (; fit) = adapted_fields(segment, tuners)
        isempty(fit) && continue
        fitted = join(fit, ", ")
        for name in keys(tuners)
            restarts(tuners[name], fit) || continue
            if segment.restart && !isnothing(segment.every) && segment.every < segment.steps && !(name in segment.fields)
                @warn "the fits of $fitted every $(segment.every) steps in segment $i restart the " *
                    "tuner of $name, which segment $i does not adapt, so its later blocks run " *
                    "with $name tuned for an earlier kernel"
            elseif i == lastindex(schedule)
                @warn "the fit of $fitted in segment $i restarts the tuner of $name, so the " *
                    "warmup ends with $name tuned for an earlier kernel"
            elseif !(name in schedule[i + 1].fields)
                @warn "the fit of $fitted in segment $i restarts the tuner of $name, which " *
                    "segment $(i + 1) does not adapt, so it runs with $name tuned for an earlier kernel"
            end
        end
    end
    return nothing
end

