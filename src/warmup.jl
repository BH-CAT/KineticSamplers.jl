"""
    KineticSamplers.Adaptation(schedule::AbstractVector; block = nothing, warmup_alg = nothing, rules...)
    KineticSamplers.Adaptation(num_warmup::Integer; block = nothing, warmup_alg = nothing, rules...)

A warmup of any number of chains that runs the [`KineticSamplers.Segment`](@ref)s of `schedule`
in turn, in blocks of `block` steps per chain. Pass it to
[`KineticSamplers.init_adaptation`](@ref).

`rules` are keyed by the params field they tune, e.g. `step_size = StepSize()`,
`inverse_mass = VarianceMass()` or `trajectory_length = AutocorrelationTrajectory()`; `field =
nothing` removes the algorithm's default rule for `field`. The defaults come from
[`KineticSamplers.default_adaptation`](@ref)`(alg, N, block)`, with `N = num_warmup` or the
schedule's total steps, and so does the schedule of `Adaptation(num_warmup)`; with
`Adaptation(num_warmup)`, `field = nothing` also removes `field` from the default schedule's
segments. A rule given here replaces the default one whole, in the default schedule's segments
too. A rule given here that no segment adapts throws; an unused default rule is dropped.

`block` must divide every segment's length and `every`. By default it is about
`num_warmup / 300`, within the algorithm's block range; with a schedule, the largest divisor of
the segments' lengths and `every`s that does not exceed that.

The blocks run `warmup_alg`, by default the kernel's algorithm, which must have its type.
"""
struct Adaptation{S, W, R <: NamedTuple}
    schedule::S
    block::Union{Int, Nothing}
    warmup_alg::W
    rules::R
end

function Adaptation(schedule::AbstractVector; block = nothing, warmup_alg = nothing, rules...)
    check_block(block)
    return Adaptation(collect(Segment, schedule), block, warmup_alg, NamedTuple(rules))
end

function Adaptation(num_warmup::Integer; block = nothing, warmup_alg = nothing, rules...)
    num_warmup >= 1 || throw(ArgumentError("a warmup has at least one step, got $num_warmup"))
    check_block(block)
    return Adaptation(Int(num_warmup), block, warmup_alg, NamedTuple(rules))
end

check_block(block) = isnothing(block) || block >= 1 ||
    throw(ArgumentError("block must be at least 1, got $block"))

default_block(alg, num_warmup) =
    clamp(round(Int, num_warmup / BLOCKS_PER_WARMUP), block_range(alg)...)

# The schedule, block and default rules of `adaptation` for `alg`.
function resolved(adaptation::Adaptation{Int}, alg)
    N = adaptation.schedule
    block = something(adaptation.block, default_block(alg, N))
    (; schedule, rules) = default_adaptation(alg, N, block)
    given = keys(adaptation.rules)
    schedule = [without_rules(s, given) for s in schedule]
    removed = filter(name -> isnothing(adaptation.rules[name]), given)
    isempty(removed) || (schedule = filter(!isnothing, [without_fields(s, removed) for s in schedule]))
    return schedule, block, rules
end

# `segment` without its rules for the fields `names`.
without_rules(segment::Segment, names) =
    Segment(segment.steps, segment.fields...; segment.every, segment.restart, without(segment.rules, names)...)

# `segment` without the fields `names`, or `nothing` if it then adapts nothing.
function without_fields(segment::Segment, names)
    fields = filter(!in(names), segment.fields)
    isempty(fields) && return nothing
    return Segment(segment.steps, fields...; segment.every, segment.restart, without(segment.rules, names)...)
end

function resolved(adaptation::Adaptation, alg)
    (; schedule) = adaptation
    isempty(schedule) && throw(ArgumentError("the schedule has no segments"))
    N = sum(segment -> segment.steps, schedule)
    block = something(adaptation.block, derived_block(schedule, alg, N))
    return schedule, block, default_adaptation(alg, N, block).rules
end

function derived_block(schedule, alg, num_warmup)
    lengths = (n for segment in schedule for n in (segment.steps, something(segment.every, segment.steps)))
    common = reduce(gcd, lengths)
    block = findlast(b -> common % b == 0, 1:min(common, default_block(alg, num_warmup)))
    shortest = first(block_range(alg))
    block < shortest && @warn "the segments' lengths and every have no common divisor of at " *
        "least $shortest steps, the shortest block for $(nameof(typeof(alg))), so the warmup " *
        "runs blocks of $block steps: give them a larger common divisor, or pass block"
    return block
end

# The rules `given` merged over `defaults`, those given `nothing` removed.
function adaptation_rules(given, defaults)
    merged = merge(defaults, given)
    kept = filter(name -> !isnothing(merged[name]), keys(merged))
    return NamedTuple{kept}(map(name -> merged[name], kept))
end

without(rules, names) = NamedTuple{filter(!in(names), keys(rules))}(rules)

# The most steps of a segment that adapts `name` with the adaptation's rule.
function longest_fit(schedule, name)
    steps = maximum(
        (segment.steps for segment in schedule if name in segment.fields && !haskey(segment.rules, name));
        init = 0
    )
    return steps == 0 ? nothing : steps
end

# A segment of the schedule as it runs, the tuners of its own rules, made afresh at its start,
# and their recordings while it runs. Its type holds the fields its tuners update online (`T`),
# those they fit (`F`), and those whose tuners can stop tuning at its end (`E`: `T` and its own
# rules), so that their tuners are found without dispatch.
mutable struct SegmentRun{T, F, E, S <: Segment, O <: NamedTuple}
    const segment::S
    overrides::O
    const held::Dict{Symbol, Recording}
    SegmentRun{T, F}(segment, overrides, held = Dict{Symbol, Recording}()) where {T, F} =
        new{T, F, Tuple(unique((T..., keys(overrides)...))), typeof(segment), typeof(overrides)}(segment, overrides, held)
end

tune_fields(::SegmentRun{T}) where {T} = T
fit_fields(::SegmentRun{T, F}) where {T, F} = F
stopping_fields(::SegmentRun{T, F, E}) where {T, F, E} = E

# `kernel` passed through `f(kernel, name, tuners[name])` for each of `names`, in order.
fold_tuners(f, kernel, tuners, ::Val{()}) = kernel
fold_tuners(f, kernel, tuners, ::Val{names}) where {names} =
    fold_tuners(f, f(kernel, first(names), tuners[first(names)]), tuners, Val(Base.tail(names)))

"""
    AdaptationState

The adapter of a warmup by [`KineticSamplers.Adaptation`](@ref), which
[`KineticSamplers.init_adaptation`](@ref) returns. It holds no chains.
"""
mutable struct AdaptationState{A, G, H, R, T, S <: Tuple, K, B, C, P, W, N} <: AbstractKineticAdapter
    const adaptation::A
    const alg::G
    const kernel_alg::H
    const rules::R
    const tuners::T
    const segments::S
    kernel::K
    const block::Int
    const dimension::Int
    # The current segment, the steps per chain done in it, and the blocks and steps per chain of
    # the warmup so far.
    segment::Int
    steps::Int
    blocks::Int
    total_steps::Int
    const trace::B
    const record::C
    const recordings::Vector{Recording}
    # The recordings of the adaptation's tuners: an online tuner's over the warmup, a fitting
    # tuner's over a segment that fits its field.
    const held::Dict{Symbol, Recording}
    # The fields with a recording slot in every block, an unstarted recording of each, and the
    # scratch recordings made from those for blocks that do not adapt the field.
    const slots::Vector{Symbol}
    const templates::Dict{Symbol, Recording}
    const scratch::Dict{Symbol, Recording}
    # The host copies of the block statistics of the current segment.
    const stats::Vector{P}
    const history::Vector{W}
    const signature::N
    const check::Bool
end

"""
    KineticSamplers.init_adaptation(rngs, target, kernel::KineticKernel, adaptation::Adaptation,
                                    state; check = true, record = (;))

The adapter of the warmup of `adaptation` for the `K` chains of `state`, one per generator in
`rngs`, starting from `kernel.params`. It makes the tuners of the rules and checks the schedule
against them, throwing for a configuration that cannot run and warning for one that leaves a
tuner tuned for an earlier kernel (see [`KineticSamplers.Segment`](@ref)). With `check`, every update
of the params must keep each field's type and size, and the block that ends the warmup calls
[`KineticSamplers.warmup_check`](@ref).

`record` is a named tuple of recorders (see [`KineticSamplers.run!`](@ref)) that record every
step of the warmup blocks, read by segment with [`KineticSamplers.recorded`](@ref). With a
Reactant target, it also compiles the block programs of every segment.
"""
function init_adaptation(
        rngs, ℓ, kernel::KineticKernel, adaptation::Adaptation, state; check = true, record = (;)
    )
    target = as_target(ℓ)
    (; backend) = target
    alg = something(adaptation.warmup_alg, kernel.alg)
    typeof(alg) == typeof(kernel.alg) || throw(
        ArgumentError("the warmup_alg $alg does not have the type of the kernel's algorithm $(kernel.alg)")
    )
    schedule, block, defaults = resolved(adaptation, alg)
    check_schedule(schedule, block)
    given = adaptation.rules
    rules = adaptation_rules(given, defaults)
    check_schedule_rules(schedule, rules, kernel)
    unused = unused_fields(schedule, rules)
    for name in unused
        haskey(given, name) && throw(
            ArgumentError("no segment adapts $name, which has a rule: list it in a segment's fields")
        )
    end
    rules = without(rules, unused)
    made, tuners, runs = all_tuners(rules, schedule, KineticKernel(alg, kernel.params), state, target)
    slots, templates = recording_slots(tuners, runs, made, state)
    held = Dict{Symbol, Recording}()
    for name in keys(tuners)
        online(tuners[name]) || continue
        r = recording(tuners[name], made, state)
        isnothing(r) || (held[name] = r)
    end
    active = [merge(tuners, run.overrides) for run in runs]
    warn_stale(schedule, active)
    made = KineticKernel(alg, arrays_on(backend, made.params, one_position(state)))
    info = chains_info(alg, state)
    record = settings_on(backend, record, state)
    recording_dimensions(record, state, info, block)
    trace = init_buffer(BLOCK_STATS, state, info, block)
    row = history_row(made, tuners, 1, 0, 0, nothing)
    adapter = AdaptationState(
        adaptation, alg, kernel.alg, rules, tuners, runs, made, block, state_dimension(state), 1, 0, 0, 0,
        trace, record, Recording[], held,
        slots, templates, Dict{Symbol, Recording}(), typeof(to_host(trace))[], typeof(row)[], params_signature(made.params), check
    )
    compile_warmup(rngs, target, adapter, state)
    return adapter
end

# The kernel with the tuners of `rules` made in order, the tuners, and the segments with their
# override tuners.
function all_tuners(rules, schedule, kernel, state, target)
    tuners = (;)
    for name in keys(rules)
        kernel, made = tuner(rules[name], name, kernel, state, target; steps = longest_fit(schedule, name))
        tuners = merge(tuners, NamedTuple{(name,)}((made,)))
    end
    runs = map(eachindex(schedule)) do i
        overrides = override_tuners(schedule[i], i, kernel, state, target)
        (; tune, fit) = adapted_fields(schedule[i], merge(tuners, overrides))
        SegmentRun{tune, fit}(schedule[i], overrides)
    end
    return kernel, tuners, Tuple(runs)
end

function override_tuners(segment::Segment, i, kernel, state, target)
    tuners = (;)
    for name in keys(segment.rules)
        made_kernel, made = override_tuner(segment, name, kernel, state, target)
        before, after = (value_signature(getproperty(k.params, name)) for k in (kernel, made_kernel))
        before == after || throw(
            ArgumentError(
                "the rule for $name in segment $i gives $name the form $after, but the " *
                    "adaptation's rule gives it $before: every block of the warmup runs one program"
            )
        )
        tuners = merge(tuners, NamedTuple{(name,)}((made,)))
    end
    return tuners
end

override_tuner(segment::Segment, name, kernel, state, target) =
    tuner(segment.rules[name], name, kernel, state, target; steps = segment.steps)

active_tuners(adapter::AdaptationState, run::SegmentRun) = merge(adapter.tuners, run.overrides)

# The type and size of each field of `params`, as the block program sees them.
params_signature(params) =
    NamedTuple{propertynames(params)}(map(name -> value_signature(getproperty(params, name)), propertynames(params)))
value_signature(x::AbstractArray) = (eltype(x), size(x))
value_signature(x::Number) = typeof(x)
value_signature(x) = (nameof(typeof(x)), map(value_signature, leaves(x)))

function checked(adapter::AdaptationState, kernel, i, name, update)
    adapter.check || return kernel
    signature = params_signature(kernel.params)
    signature == adapter.signature && return kernel
    field = keys(signature)[findfirst(map(!=, values(signature), values(adapter.signature)))]
    (; rules) = adapter.segments[i].segment
    rule = haskey(rules, name) ? rules[name] : adapter.rules[name]
    throw(
        ArgumentError(
            "$update of the rule $(nameof(typeof(rule))) for $name in segment $i changed the " *
                "params field $field from $(adapter.signature[field]) to $(signature[field]): " *
                "a params field keeps its type and size over the warmup, or the block program " *
                "compiles again"
        )
    )
end

"""
    KineticSamplers.step_warmup!(rngs, adapter::AdaptationState, state, target) -> kernel

One block of the warmup of `adapter`, on the chains of `state` in place: the block of the
current segment runs, the segment's online tuners update, and its tuners fit at its `every`
points and at its end. Returns the kernel of the next block, on the backend of `target`; after
the block that ends the warmup, the kernel reached.
"""
function step_warmup!(rngs, adapter::AdaptationState, state, ℓ)
    warmup_done(adapter) && throw(ArgumentError("the warmup is done"))
    target = as_target(ℓ)
    rngs = backend_rngs(target.backend, rngs)
    i = adapter.segment
    step_segment!(adapter, adapter.segments[i], i, rngs, state, target)
    return KineticKernel(adapter.kernel_alg, to_backend(target.backend, adapter.kernel.params))
end

function step_segment!(adapter::AdaptationState, run::SegmentRun, i, rngs, state, target)
    adapter.steps == 0 && start_segment!(adapter, run, i, state, target)
    run_warmup_block!(adapter, run, rngs, target, state)
    tune_online!(adapter, run, i, adapter.trace)
    adapter.steps += adapter.block
    adapter.blocks += 1
    adapter.total_steps += adapter.block
    (; segment) = run
    if adapter.steps == segment.steps
        end_segment!(adapter, run, i, rngs, state, target)
    elseif !isnothing(segment.every) && adapter.steps % segment.every == 0
        fit_tuners!(adapter, run, i, active_tuners(adapter, run), rngs, state, target)
    end
    push!(adapter.history, history_row(adapter, i, adapter.trace))
    return adapter
end

"""
    KineticSamplers.warmup!(rngs, adapter::AdaptationState, state, target) -> kernel

[`KineticSamplers.step_warmup!`](@ref) until [`KineticSamplers.warmup_done`](@ref)`(adapter)`.
"""
function warmup!(rngs, adapter::AdaptationState, state, ℓ)
    kernel = nothing
    while !warmup_done(adapter)
        kernel = step_warmup!(rngs, adapter, state, ℓ)
    end
    return something(kernel, KineticKernel(adapter.kernel_alg, to_backend(as_target(ℓ).backend, adapter.kernel.params)))
end

"""
    KineticSamplers.warmup_done(adapter::AdaptationState)

Whether the warmup of `adapter` has run every segment, so that the caller stops calling
[`KineticSamplers.step_warmup!`](@ref).
"""
warmup_done(adapter::AdaptationState) = adapter.segment > length(adapter.segments)

# At a segment's start: its override tuners afresh from the current kernel, the recordings of
# those and of the tuners it fits, and the user's recording for it.
function start_segment!(adapter::AdaptationState, run::SegmentRun, i, state, target)
    (; segment) = run
    (; steps) = segment
    kernel = adapter.kernel
    overrides = (;)
    for name in keys(segment.rules)
        kernel, made = override_tuner(segment, name, kernel, state, target)
        kernel = checked(adapter, kernel, i, name, "the tuner")
        overrides = merge(overrides, NamedTuple{(name,)}((made,)))
        r = recording(made, kernel, state; steps, adapter.block)
        isnothing(r) || (run.held[name] = r)
    end
    run.overrides = overrides
    adapter.kernel = kernel
    for name in fit_fields(run)
        haskey(overrides, name) && continue
        r = recording(adapter.tuners[name], kernel, state; steps, adapter.block)
        isnothing(r) || (adapter.held[name] = r)
    end
    push!(adapter.recordings, Recording(adapter.record))
    empty!(adapter.stats)
    return adapter
end

# The fields that a segment adapts with a tuner that has a recording, in order, and an unstarted
# recording of each. Every block passes one recording per field, so that every block runs one
# program.
function recording_slots(tuners, runs, kernel, state)
    slots = Symbol[]
    templates = Dict{Symbol, Recording}()
    for run in runs, name in run.segment.fields
        r = recording(get(() -> tuners[name], run.overrides, name), kernel, state; run.segment.steps)
        isnothing(r) || haskey(templates, name) || (push!(slots, name); templates[name] = r)
    end
    return slots, templates
end

# The recording of the tuner of `name` in `run`, or `nothing`.
held_recording(adapter::AdaptationState, run::SegmentRun, name) =
    haskey(run.overrides, name) ? get(run.held, name, nothing) : held_recording(adapter, name)
held_recording(adapter::AdaptationState, name) = get(adapter.held, name, nothing)

# One recording per slot, the active tuner's for a field the segment adapts and otherwise a
# scratch recording of the same shape, and the recordings among them that keep their blocks.
function block_recordings(adapter::AdaptationState, run::SegmentRun)
    kept = Recording[]
    slots = map(adapter.slots) do name
        r = name in run.segment.fields ? held_recording(adapter, run, name) : nothing
        if isnothing(r) || any(k -> k === r, kept)
            return get!(() -> deepcopy(adapter.templates[name]), adapter.scratch, name)
        end
        push!(kept, r)
        return r
    end
    return Tuple(slots), kept
end

warmup_block_arguments(adapter::AdaptationState, slots, user) = (
    (;
        stats = BLOCK_STATS, slots = map(r -> r.recorders, slots),
        user = user.recorders,
    ),
    (;
        stats = adapter.trace, slots = map(r -> r.buffers, slots),
        user = user.buffers,
    ),
)

function run_warmup_block!(adapter::AdaptationState, run::SegmentRun, rngs, target, state)
    (; alg, block) = adapter
    slots, kept = block_recordings(adapter, run)
    user = adapter.recordings[adapter.segment]
    foreach(r -> start_recording!(r, target.backend, alg, state, block), (slots..., user))
    record, buffers = warmup_block_arguments(adapter, slots, user)
    run_block!(rngs, state, target, KineticKernel(alg, adapter.kernel.params), record, buffers, 0, block)
    foreach(keep_block!, kept)
    keep_block!(user)
    push!(adapter.stats, to_host(adapter.trace))
    return adapter
end

const BLOCK_STATS = RecordStats(1, Host())

function tune_online!(adapter::AdaptationState, run::SegmentRun, i, stats)
    adapter.kernel = fold_tuners(adapter.kernel, active_tuners(adapter, run), Val(tune_fields(run))) do kernel, name, t
        checked(adapter, tune!!(kernel, t, stats), i, name, "tune!!")
    end
    return adapter
end

# The fits of segment `i` by `tuners`, then, at the segment's end or with `restart`, the restarts
# of the tuners that depend on the fitted fields and the chains' refresh.
function fit_tuners!(adapter::AdaptationState, run::SegmentRun, i, tuners, rngs, state, target; ending = false)
    fit = fit_fields(run)
    old = adapter.kernel
    kernel = fold_tuners(old, tuners, Val(fit)) do kernel, name, t
        checked(adapter, fit!!(kernel, t, held_recording(adapter, run, name), target), i, name, "fit!!")
    end
    adapter.kernel = kernel
    (ending || run.segment.restart) && !isempty(fit) || return adapter
    restarted = ending ? adapter.tuners : tuners
    adapter.kernel = fold_tuners(kernel, restarted, Val(keys(restarted))) do kernel, name, t
        restarts(t, fit) || return kernel
        r = ending ? held_recording(adapter, name) : held_recording(adapter, run, name)
        checked(adapter, restart!!(kernel, t, r, state, target, fit), i, name, "restart!!")
    end
    ending || refresh!(adapter, rngs, state, target, old)
    return adapter
end

function refresh!(adapter::AdaptationState, rngs, state, target, old)
    same_value(old.params, adapter.kernel.params) && return state
    return refresh_chains!(
        rngs, state, target, KineticKernel(adapter.alg, old.params),
        KineticKernel(adapter.alg, adapter.kernel.params)
    )
end

# At the end of segment `i`: the adapted values of the tuners that stop tuning, the fits, the
# restarts they cause, the hand-off from the segment's override tuners to the adaptation's, and
# the chains' refresh.
function end_segment!(adapter::AdaptationState, run::SegmentRun, i, rngs, state, target)
    (; segment) = run
    tuners = active_tuners(adapter, run)
    last_segment = i == lastindex(adapter.segments)
    next_tuners = last_segment ? (;) : active_tuners(adapter, adapter.segments[i + 1])
    continuing = last_segment ? () : tune_fields(adapter.segments[i + 1])
    adapter.kernel = fold_tuners(adapter.kernel, tuners, Val(stopping_fields(run))) do kernel, name, t
        haskey(run.overrides, name) || !(name in continuing && next_tuners[name] === t) || return kernel
        checked(adapter, adapted(kernel, t, held_recording(adapter, run, name), target), i, name, "adapted")
    end
    old = adapter.kernel
    fit_tuners!(adapter, run, i, tuners, rngs, state, target; ending = true)
    handed = NamedTuple{keys(run.overrides)}(adapter.tuners)
    adapter.kernel = fold_tuners(adapter.kernel, handed, Val(keys(handed))) do kernel, name, t
        checked(adapter, restart!!(kernel, t, held_recording(adapter, name), state, target, (name,)), i, name, "restart!!")
    end
    isempty(fit_fields(run)) || refresh!(adapter, rngs, state, target, old)
    last_segment && adapter.check && warmup_check(adapter.alg, adapter.stats, adapter)
    foreach(name -> release_blocks!(held_recording(adapter, run, name)), fit_fields(run))
    empty!(run.held)
    foreach(name -> haskey(run.overrides, name) || delete!(adapter.held, name), fit_fields(run))
    last_segment && foreach(empty!, (adapter.held, adapter.templates, adapter.scratch))
    adapter.segment += 1
    adapter.steps = 0
    return adapter
end


"""
    KineticSamplers.refresh_chains!(rngs, state, target, old::KineticKernel, new::KineticKernel)

Called by the warmup of [`KineticSamplers.Adaptation`](@ref) after the fits at a segment's end,
or its fits every `every` steps with `restart = true`, changed the kernel from `old` to `new`, so
that the chains of `state` suit
`new`; `target` is the [`KineticSamplers.Target`](@ref). By default it restarts every chain from
its position. [`WALNUTS`](@ref), [`MCLMC`](@ref) and [`MAMS`](@ref) leave the chains as they
are.
"""
refresh_chains!(rngs, state, target, old, new) =
    restart_chains!(rngs, target, new.alg, state, collect(trailing_axis(getparams(state))))


same_value(a, b) = a === b || typeof(a) == typeof(b) && all(map(==, leaves(to_host(a)), leaves(to_host(b))))

"""
    KineticSamplers.warmup_check(alg, stats, adapter)

Called by the [`KineticSamplers.step_warmup!`](@ref) that ends a warmup by
[`KineticSamplers.Adaptation`](@ref) with `alg`, unless
[`KineticSamplers.init_adaptation`](@ref) was called with `check = false`, with `stats`, the
block statistics of the last segment (one per block, each as [`KineticSamplers.RecordStats`](@ref)
records them); it warns if the warmup reached parameters `alg` should not sample with. By default
it does nothing. For [`MCLMC`](@ref), [`MAMS`](@ref) and [`WALNUTS`](@ref) it warns if no chain
moved in the last block: every MCLMC step diverged, every MAMS proposal was rejected, or every
WALNUTS transition returned its start. For MCLMC it also warns if the last segment's blocks are
beyond the limits of [`check_energy`](@ref) for the target of its step-size rule.
"""
warmup_check(alg, stats, adapter) = nothing

# Warns if no step of the last block in `stats` moved a chain, `moved(block)` telling for each step
# of a block's statistics whether it did.
function warn_unmoved(stats, moved)
    isempty(stats) || any(moved(last(stats))) || @warn "no chain moved in the last block of the " *
        "warmup; check the log density and its gradient near the chains' positions"
    return nothing
end
# The tuners of the warmup's last segment, by field.
final_tuners(adapter::AdaptationState) = active_tuners(adapter, last(adapter.segments))


history_row(adapter::AdaptationState, i, stats) =
    history_row(adapter.kernel, adapter.tuners, i, adapter.blocks, adapter.total_steps, stats)

function history_row(kernel, tuners, i, blocks, steps, stats)
    reports = map(t -> report(kernel, t, stats), tuners)
    reported = filter(name -> !isempty(reports[name]), keys(reports))
    return (;
        segment = i, block = blocks, steps,
        tuned = NamedTuple{reported}(map(name -> reports[name], reported)),
    )
end

"""
    KineticSamplers.getstats(adapter::AdaptationState)

The row of the last block (see [`KineticSamplers.warmup_history`](@ref)), or before the first
block a row with block 0 and `NaN` statistics.
"""
getstats(adapter::AdaptationState) = isempty(adapter.history) ? history_row(adapter, 1, nothing) :
    last(adapter.history)

"""
    KineticSamplers.warmup_history(adapter::AdaptationState)

A column for each entry of the rows of the warmup's blocks so far: the `segment` of the block,
the `block` and `steps` per chain of the warmup at its end, and in `tuned`, by field, what its tuner reports: the
`value` after the block, and for a step size the
[`KineticSamplers.step_size_statistic`](@ref) of the block (`acceptance` or
`energy_variance`). `fits` holds, by field, what its tuners, the adaptation's and the segments'
own, keep of their fits: the curvature caps of a step size and the fits of a trajectory length
(`nothing` for a field whose tuners keep none).
"""
warmup_history(adapter::AdaptationState) = merge(
    history_columns(adapter.history),
    (; fits = NamedTuple{keys(adapter.tuners)}(map(name -> field_records(adapter, name), keys(adapter.tuners)))),
)

# The records of the fits of `name`'s tuners, the adaptation's and the segments' own.
function field_records(adapter::AdaptationState, name)
    tuners = [adapter.tuners[name]; [run.overrides[name] for run in adapter.segments if haskey(run.overrides, name)]]
    records = filter(!isnothing, map(fits, tuners))
    return isempty(records) ? nothing : reduce(vcat, map(copy, records))
end

function history_columns(rows)
    isempty(rows) && return (;)
    names = keys(first(rows))
    return NamedTuple{names}(map(name -> entry_columns([row[name] for row in rows]), names))
end
entry_columns(entries) = entries
entry_columns(entries::AbstractVector{<:NamedTuple}) = history_columns(entries)


"""
    KineticSamplers.recorded(adapter::AdaptationState)

What the `record` recorders of [`KineticSamplers.init_adaptation`](@ref) recorded, by segment:
a vector with an entry for each segment that has run, a named tuple with the keys of `record`.
The results are copies.
"""
recorded(adapter::AdaptationState) = [recorded(r) for r in adapter.recordings if r.steps > 0]

"""
    KineticSamplers.to_host(adapter)
    KineticSamplers.to_host(kernel::KineticKernel)

A host copy of the adapter of a warmup, or of a kernel, sharing no memory with it, that
serializes. To checkpoint a warmup, save the host copies of the adapter and the chains' state
with the generators (see [`KineticSamplers.saved_generator`](@ref)); continue with
[`KineticSamplers.to_backend`](@ref) of the state and the adapter.
"""
to_host(adapter::AdaptationState) = deepcopy(
    with_arrays(
        adapter; kernel = to_host, tuner = to_host, trace = to_host,
        recorders = record -> map_settings(to_host, record), recording = to_host
    )
)
to_host(kernel::KineticKernel) = KineticKernel(kernel.alg, to_host(kernel.params))

"""
    KineticSamplers.to_backend(target::Target, state, Θ)
    KineticSamplers.to_backend(target::Target, adapter, state)

The chains' `state` or the `adapter` of a warmup, from [`KineticSamplers.to_host`](@ref), on the
backend of `target`, sharing no memory with the copy it is made from, so that one checkpoint can
be resumed more than once. The state is laid out on the devices like the positions `Θ`, which
have the sizes of the state's and are placed as for [`KineticSamplers.init`](@ref); their values
are not used. The adapter is laid out like the restored `state`.
"""
function to_backend(target::Target, state::AbstractKineticState, Θ)
    sizes(x) = map(size, leaves(x))
    sizes(state.θ) == sizes(Θ) || throw(
        DimensionMismatch(
            "the state's positions have arrays of sizes $(sizes(state.θ)), but those to lay it " *
                "out like have $(sizes(Θ))"
        )
    )
    # Arrays that are not like the positions are replicated over the devices of `Θ`.
    replicated(a) = similar_axes(_ -> axes(a), first(leaves(Θ)), eltype(a))
    moved = map(fields(to_host(state))) do x
        position_on(target.backend, x, sizes(x) == sizes(Θ) ? Θ : map_arrays(replicated, x))
    end
    return constructor(typeof(state))(moved...)
end

function to_backend(target::Target, adapter::AdaptationState, state)
    (; backend) = target
    like, info = one_position(state), chains_info(adapter.alg, state)
    return with_arrays(
        to_host(adapter);
        kernel = kernel -> KineticKernel(kernel.alg, arrays_on(backend, kernel.params, like)),
        tuner = tuner -> arrays_on(backend, tuner, like),
        trace = x -> position_on(backend, x, init_buffer(BLOCK_STATS, state, info, adapter.block)),
        recorders = record -> settings_on(backend, record, state),
        recording = recording -> recording_on(backend, recording, state, info)
    )
end

# `adapter` with each part that holds arrays replaced by the function of its name applied to it.
function with_arrays(adapter::AdaptationState; kernel, tuner, trace, recorders, recording)
    recordings(held) = Dict{Symbol, Recording}(name => recording(r) for (name, r) in held)
    parts = (;
        kernel = kernel(adapter.kernel), tuners = map(tuner, adapter.tuners),
        segments = map(adapter.segments) do run
            SegmentRun{tune_fields(run), fit_fields(run)}(run.segment, map(tuner, run.overrides), recordings(run.held))
        end,
        trace = trace(adapter.trace), record = recorders(adapter.record),
        recordings = Recording[recording(r) for r in adapter.recordings],
        held = recordings(adapter.held), scratch = Dict{Symbol, Recording}(),
    )
    return AdaptationState(map(name -> get(() -> getfield(adapter, name), parts, name), fieldnames(AdaptationState))...)
end

# Compiles, without running them, the block programs of every segment of `adapter` and the
# restart of chains, and the programs of the fits.
# The Reactant extension adds the methods: each compiles the program that the matching run
# (`run_block!`, `restart_chains!`, `curvature_coefficients`) runs
# for these arguments.
function compile_block end
function compile_restart end
function compile_curvature end

function compile_warmup(rngs, target, adapter::AdaptationState, state)
    (; backend) = target
    isnothing(backend) && return nothing
    (; alg, block, kernel) = adapter
    for run in adapter.segments
        tuners = active_tuners(adapter, run)
        slots = Tuple(
            map(adapter.slots) do name
                r = name in run.segment.fields ? held_recording(adapter, run, name) : nothing
                isnothing(r) && name in run.segment.fields &&
                    (r = recording(tuners[name], kernel, state; run.segment.steps))
                isnothing(r) ? get!(() -> deepcopy(adapter.templates[name]), adapter.scratch, name) : r
            end
        )
        user = Recording(adapter.record)
        foreach(r -> start_recording!(r, backend, alg, state, block), (slots..., user))
        record, buffers = warmup_block_arguments(adapter, slots, user)
        compile_block(rngs, state, target, KineticKernel(alg, kernel.params), record, buffers, block)
        foreach(adapter.slots, slots) do name, r
            name in run.segment.fields && compile_fit(tuners[name], r, target)
        end
    end
    compile_restart(rngs, target, alg, state, collect(trailing_axis(getparams(state))))
    return nothing
end


const BLOCKS_PER_WARMUP = 300


"""
    block_range(alg)

The fewest and most steps of `alg` in a block of default length: `(1, 100)` by default.
"""
block_range(alg) = (1, 100)
block_range(::MCLMC) = (10, 1000)

"""
    KineticSamplers.saved_generator(rng)

A host copy of `rng` that serializes, `copy(rng)` by default and a [`SavedDeviceRNG`](@ref)
for a `Reactant.ReactantRNG`. See [`KineticSamplers.restore_generator!`](@ref) and
[`KineticSamplers.restored_generator`](@ref).
"""
saved_generator(rng) = copy(rng)

"""
    KineticSamplers.restore_generator!(rng, saved)

Sets `rng` to the generator `saved` from [`KineticSamplers.saved_generator`](@ref) and returns it.
"""
restore_generator!(rng, saved) = copy!(rng, saved)

"""
    KineticSamplers.restored_generator(saved)

A new generator from `saved` (see [`KineticSamplers.saved_generator`](@ref)).
"""
restored_generator(saved) = copy(saved)

"""
    SavedDeviceRNG(seed, algorithm)

The state of a generator on a device, held on the host: its seed and the name of its
algorithm. The Reactant extension saves a `Reactant.ReactantRNG` as one.
"""
struct SavedDeviceRNG
    seed::Vector{UInt64}
    algorithm::String
end
