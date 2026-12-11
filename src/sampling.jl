"""
    KineticSamplers.step!(rng, state, ℓ, kernel::KineticKernel)
    KineticSamplers.step!(rngs::AbstractVector, state, ℓ, kernel::KineticKernel)

One transition of `kernel` from `state` for the log density `ℓ`, written into the memory of
`state`. Returns the transition's `info`, whose fields are listed in the docstring of each
algorithm. With one generator `rng`, `state` is one chain, as [`KineticSamplers.init`](@ref)
returns it (its log density a 0-dimensional array); with a vector `rngs`, one generator per
chain, it is `K` chains whose arrays have a trailing chain dimension, and each field of `info`
holds the chains' values. A generator is an `AbstractRNG` or a `Reactant.ReactantRNG`.

Under Reactant, call it inside a function compiled with `Reactant.@compile` with `ℓ` the log
density itself, the chains stepping together in one batched program.

Both forms step each chain with [`KineticSamplers.step_single!`](@ref), which is what an
algorithm defines. An algorithm that steps all chains in one batched step of its own may also
define the method for `rngs::AbstractVector` and its kernel type.
"""
function step!(rng, state, ℓ, kernel::KineticKernel)
    ndims(state.θ) == 1 || throw(one_generator_for_chains(rng))
    return step_single!(rng, state, step_density(ℓ), kernel)
end

function step!(rngs::AbstractVector, state, ℓ, kernel::KineticKernel)
    check_generators(rngs, state)
    return step_chains!(rngs, state, step_density(ℓ), kernel)
end

# Throws where `step!` cannot run on these generators and positions: the Reactant extension adds
# the methods.
check_traceable(rngs, θ) = nothing

"""
    KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel)

One transition of `kernel` from the one chain `state` for the log density `ℓ`, written into the
memory of `state`; returns the transition's `info`. `state` is as
[`KineticSamplers.init`](@ref) returns it for one chain, its log density a 0-dimensional array,
and `rng` is the source of its random values. [`KineticSamplers.step!`](@ref) calls it for one
chain and for each of `K` chains, which on the host it steps one after another and under
Reactant batches into one program.

An algorithm with [`stepping_style`](@ref) `OnePieceStep()` (the default) defines the method

    KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel{<:MyAlg})

and one with `LoopedStep()` defines instead the five functions of the loop

    m = start_step(rng, ℓ, alg, params, state)
    while advancing(alg, m)
        m = advance_step(rng, ℓ, alg, params, m)
    end
    state′, info = finish_step(rng, alg, params, state, m)

that the generic method of `step_single!` runs, where `m` holds the step in progress, `state`
has its log density as a number, and the loop is left out when `may_advance(alg)` is false.
Each `advance_step` takes at most one integrator step, and `start_step`, `advance_step` and
`finish_step` have no loops or branches on traced values: the Reactant extension batches each
of them over chains and runs one loop for all chains, until none is advancing, so every pass
shares one batched gradient among the chains. A draw that only some calls take uses the masked
forms such as `draw_uniform(source, T, take)`.
"""
step_single!(rng, state, ℓ, kernel::KineticKernel) = step_in_place!(rng, state, ℓ, kernel)

# Steps the one chain `state` with the out-of-place `kernel_step` and writes the result into it.
function step_in_place!(rng, state, ℓ, kernel)
    next, info = kernel_step(rng, ℓ, kernel.alg, kernel.params, scalar_leaves(state))
    assign_leaves!(state, next)
    return info
end

check_generators(rngs, state) = length(rngs) == size(state.θ, 2) ||
    throw(DimensionMismatch("$(length(rngs)) generators for $(size(state.θ, 2)) chains"))

one_generator_for_chains(rng) = ArgumentError(
    "chains with a trailing chain dimension need a vector of generators, one per chain, got a $(typeof(rng))"
)

# `x` with its 0-dimensional array leaves as numbers.
scalar_leaves(x) = rebuild_from(x, map(scalar_leaf, leaves(x)))
scalar_leaf(x::AbstractArray{<:Any, 0}) = @allowscalar x[]
scalar_leaf(x) = x

# `x` with the values of `y`, leaf by leaf, written into its memory.
assign_leaves!(x, y) = foreach(assign_leaf!, leaves(x), leaves(y))
assign_leaf!(x::AbstractArray{<:Any, 0}, y::Number) = @allowscalar x[] = y
assign_leaf!(x::AbstractArray, y) = copyto!(x, y)

"""
    KineticSamplers.run(rng, ℓ, alg::AbstractKineticAlgorithm, params, state, n)

`n` transitions of `alg` from the one chain `state` (its log density a number) in one loop,
which is one compiled program under Reactant.

Returns `(state′, trace)`: `trace.positions` has one column per step, `trace.logp` holds the
log density at each of those positions, and the other fields of `trace` are vectors of the
`info` fields of [`KineticSamplers.step!`](@ref).
"""
function run(rng, ℓ, alg::AbstractKineticAlgorithm, params, state, n::Integer)
    ndims(state.θ) == 1 || throw(one_generator_for_chains(rng))
    trace = sampler_trace(alg, state.θ, n)
    stepped(s) = kernel_step(rng, ℓ, alg, params, s)
    state, _ = record_steps!(trace, stepped, copy(state), traced(0), n)
    return state, trace
end

# One transition of `alg` from the one chain `state`, whose log density is a number, as
# `(state′, info)`.
kernel_step(rng, ℓ, alg::AbstractKineticAlgorithm, params, state) =
    kernel_step(stepping_style(alg), rng, ℓ, alg, params, state)

"""
    KineticSamplers.start_step(rng, ℓ, alg, params, state)

For a `LoopedStep` algorithm, the step in progress at the start of a step from `state` (see
[`KineticSamplers.step!`](@ref)): a struct, tuple or named tuple of arrays and numbers.
"""
function start_step end

"""
    KineticSamplers.may_advance(alg)

Whether a step of the `LoopedStep` algorithm `alg` can take [`advance_step`](@ref)s; when
false, [`KineticSamplers.step!`](@ref) leaves out the loop.
"""
function may_advance end

"""
    KineticSamplers.advancing(alg, m)

Whether the step in progress `m` of `alg` takes another [`advance_step`](@ref); traced under
Reactant.
"""
function advancing end

"""
    KineticSamplers.advance_step(rng, ℓ, alg, params, m)

The step in progress `m` of `alg` after at most one more integrator step.
"""
function advance_step end

"""
    KineticSamplers.finish_step(rng, alg, params, state, m)

`(state′, info)` from the step in progress `m` of the step of `alg` from `state`.
"""
function finish_step end

function kernel_step(::LoopedStep, rng, ℓ, alg, params, state)
    m = start_step(rng, ℓ, alg, params, state)
    if may_advance(alg)
        # A traced loop writes its final values into the objects it starts from.
        m = within_compile() ? rebuild_from(m, map(copy, leaves(m))) : m
        @trace track_numbers = false while advancing(alg, m)
            m = advance_step(rng, ℓ, alg, params, m)
        end
    end
    return finish_step(rng, alg, params, state, m)
end

# `a` where `condition` holds and `b` elsewhere, leaf by leaf.
select_leaves(condition, a, b) =
    rebuild_from(b, map((x, y) -> select_leaf(condition, x, y), leaves(a), leaves(b)))

select_leaf(condition, x::AbstractArray, y) = select(condition, x, y)
select_leaf(condition, x, y) = ifelse(condition, x, y)

"""
The adaptation state a run advances: a copy of `astate`, or under Reactant `astate` itself,
whose buffers the compiled run updates in place so that Reactant reuses them for the result
instead of holding a second copy of the stored draws.
"""
working_copy(astate) = within_compile() ? astate : copy(astate)

sampler_trace(alg, θ, n) =
    (; positions = similar(θ, (axes(θ, 1), Base.OneTo(n))), step_trace(alg, θ, n)...)

"""
    KineticSamplers.info_vectors(alg, θ, indices)

A named tuple with one column per field of the `info` of a step of `alg`, for the steps
`indices`: `similar(θ, T, indices)` for a number of type `T`, `similar(θ, (axes(θ, 1), indices))`
for a vector with the axes of `θ`. [`KineticSamplers.RecordStats`](@ref) and the warmup's traces
record each step's `info` in such columns.
"""
function info_vectors end

# The trace of `n` steps without the positions.
function step_trace(alg, θ, n)
    indices = Base.OneTo(n)
    return (; logp = similar(θ, indices), info_vectors(alg, θ, indices)...)
end

function adaptation_trace(adapt, alg, θ, n)
    indices = Base.OneTo(n)
    return (;
        sampler_trace(alg, θ, n)..., step_size = similar(θ, indices),
        adaptation_vectors(adapt, θ, indices)...,
    )
end

"""
Steps `i + 1` to `stop` of `advance` (`state -> (state′, info)`) from `state`, recorded in
`trace`. Returns the last state and `stop`.
"""
function record_steps!(trace, advance, state, i, stop)
    @trace track_numbers = false while i < stop
        i += 1
        state, info = advance(state)
        trace_step!(trace, i, chain_state(state), info)
    end
    return state, i
end

# The chain's state in a state that holds it, such as an adaptation state.
chain_state(state) = state

function trace_step!(trace, i, state, info)
    trace.positions[:, i] = state.θ
    record_value!(trace.logp, i, state.logp)
    for name in keys(info)
        record_value!(getfield(trace, name), i, getfield(info, name))
    end
    return trace
end

record_value!(column::AbstractVector, i, x) = @allowscalar column[i] = x
record_value!(columns::AbstractMatrix, i, x) = columns[:, i] = x
