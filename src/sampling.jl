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
    ndims(state.logp) == 0 || throw(one_generator_for_chains(rng))
    density = step_density(ℓ)
    check_traceable(rng, first(leaves(state.θ)))
    return step_single!(rng, state, density, kernel)
end

function step!(rngs::AbstractVector, state, ℓ, kernel::KineticKernel)
    check_generators(rngs, state)
    density = step_density(ℓ)
    check_traceable(rngs, first(leaves(state.θ)))
    return step_chains!(rngs, state, density, kernel)
end

# Throws where `step!` cannot run with the generators `rngs` on the position array `θ`: the
# Reactant extension adds the methods.
check_traceable(rngs, θ) = nothing

"""
    KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel)

One transition of `kernel` from the one chain `state` for the log density `ℓ`, written into the
memory of `state`; returns the transition's `info`. `state` is as
[`KineticSamplers.init`](@ref) returns it for one chain, its log density a 0-dimensional array,
and `rng` is the source of its random values. [`KineticSamplers.step!`](@ref) calls it for one
chain and for each of `K` chains, which on the host it steps one after another and under
Reactant batches into one program.

An algorithm with [`stepping_style`](@ref) `WholeStep()` (the default) defines the method

    KineticSamplers.step_single!(rng, state, ℓ, kernel::KineticKernel{<:MyAlg})

and one with `SplitStep()` defines instead the five functions of the loop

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

check_generators(rngs, state) = length(rngs) == chain_count(state.θ) ||
    throw(DimensionMismatch("$(length(rngs)) generators for $(chain_count(state.θ)) chains"))

one_generator_for_chains(rng) = ArgumentError(
    "chains with a trailing chain dimension need a vector of generators, one per chain, got a $(typeof(rng))"
)

# `x` with its 0-dimensional array leaves as numbers.
scalar_leaves(x) = map_arrays(scalar_leaf, x)
scalar_leaf(x::AbstractArray{<:Any, 0}) = @allowscalar x[]
scalar_leaf(x) = x

# `x` with the values of `y`, leaf by leaf, written into its memory.
assign_leaves!(x, y) = foreach(assign_leaf!, leaves(x), leaves(y))
assign_leaf!(x::AbstractArray{<:Any, 0}, y::Number) = @allowscalar x[] = y
assign_leaf!(x::AbstractArray, y) = copyto!(x, y)

# One transition of `alg` from the one chain `state`, whose log density is a number, as
# `(state′, info)`.
kernel_step(rng, ℓ, alg::AbstractKineticAlgorithm, params, state) =
    kernel_step(stepping_style(alg), rng, ℓ, alg, params, state)

"""
    KineticSamplers.start_step(rng, ℓ, alg, params, state)

For a `SplitStep` algorithm, the step in progress at the start of a step from `state` (see
[`KineticSamplers.step!`](@ref)): a struct, tuple or named tuple of arrays and numbers.
"""
function start_step end

"""
    KineticSamplers.may_advance(alg)

Whether a step of the `SplitStep` algorithm `alg` can take [`advance_step`](@ref)s; when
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

function kernel_step(::SplitStep, rng, ℓ, alg, params, state)
    m = start_step(rng, ℓ, alg, params, state)
    if may_advance(alg)
        # A traced loop writes its final values into the objects it starts from.
        m = within_compile() ? map_arrays(copy, m) : m
        @trace track_numbers = false while advancing(alg, m)
            m = advance_step(rng, ℓ, alg, params, m)
        end
    end
    return finish_step(rng, alg, params, state, m)
end

# `a` where `condition` holds and `b` elsewhere, leaf by leaf.
select_leaves(condition, a, b) = map_arrays((y, x) -> select_leaf(condition, x, y), b, a)

select_leaf(condition, x::AbstractArray, y) = select(condition, x, y)
select_leaf(condition, x, y) = ifelse(condition, x, y)

"""
    KineticSamplers.info_prototype(alg, θ)

The `info` of a step of `alg` for one chain at the position `θ`, with placeholder values: the
fields that [`KineticSamplers.step_single!`](@ref) returns, in the same order, each a value of
the same type, such as `0` for an `Int` count, `zero(eltype(θ))` for a real number and
`similar(θ)` for a position like `θ`. Recorders, among them the warmup's, allocate
their columns from it, and [`KineticSamplers.RecordStats`](@ref) throws when a step's `info`
differs from it in its fields or their types. [`KineticSamplers.step!`](@ref) does not need it.
The fields depend on `alg` alone, not on the kernel's parameters, which the warmup replaces
while the columns persist.
"""
function info_prototype end

# The `info` of a step of the chains of `state`, with unspecified values: for `K` chains, each
# field with a trailing chain dimension in each of its arrays.
chains_info(alg, state) = chains_info(alg, state.θ, state.logp)
chains_info(alg, θ, ::AbstractArray{<:Any, 0}) = info_prototype(alg, θ)
function chains_info(alg, Θ, logp::AbstractVector)
    return map_arrays(x -> chains_field(x, logp), info_prototype(alg, one_position(Θ, logp)))
end

chains_field(x::Number, logp) = similar(logp, typeof(x))
chains_field(x, logp) = similar_axes(axs -> (axs..., axes(logp, 1)), x, eltype(x))

# The element type of a recorded value; the Reactant extension unwraps traced values.
value_eltype(x) = eltype(x)
