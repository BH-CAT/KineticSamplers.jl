"""
    KineticSamplers.Target(ℓ; backend=nothing)

The log density `ℓ` and the backend the samplers run it on. `ℓ` implements LogDensityProblems
with gradients (`capabilities`, `dimension` and `logdensity_and_gradient`) and, optionally,
[`KineticSamplers.logdensity_and_hessian_vector_product`](@ref). The backend is one of

- `nothing`: plain Julia on the host;
- `ADTypes.AutoReactant()`: programs that the samplers compile with Reactant, which must be
  loaded, and run on Reactant's default device. The log density must trace under Reactant.

The stepping functions of a [`KineticSampler`](@ref) ([`KineticSamplers.initialize`](@ref),
[`KineticSamplers.step`](@ref), [`KineticSamplers.step_warmup`](@ref)),
[`KineticSamplers.init_chains`](@ref), [`KineticSamplers.setparams!!`](@ref) and the
[`KineticSamplers.run`](@ref) of [`Chains`](@ref) take a target in place of `ℓ`; given `ℓ`
itself, they run it as `Target(ℓ)`. With Reactant they run outside `Reactant.@compile` and
compile each program the first time they need it and keep it in the target, keyed on the
algorithm, the block length and the types and shapes of the arrays, so later calls with values
of the same shapes reuse it. Host arrays and numbers passed to them (starting positions,
parameters, chains) move to the device on each call; those already on the device are used as
they are, so parameters moved once with `Reactant.to_rarray(params; track_numbers = Number)`
before repeated runs are not copied again. Each run returns a new chain state and trace on the
device, whose memory Reactant frees when Julia's garbage collector finalizes them. A generator
is either a `Reactant.ReactantRNG` whose seed is on the device, which advances there, or a host
`Random.AbstractRNG`, from which each call draws two `UInt64`s to seed a `ReactantRNG` for its
chain (see [`KineticSamplers.backend_rngs`](@ref)).
Equal host generators thus give equal draws. Inside a function the caller compiles,
[`KineticSamplers.step!`](@ref) and [`KineticSamplers.setparams!!`](@ref) take `ℓ` itself and
trace with the rest of the function.
"""
struct Target{L, B}
    ℓ::L
    backend::B
    programs::Dict{Any, Any}
    function Target{L, B}(ℓ, backend) where {L, B}
        check_backend(backend)
        return new{L, B}(ℓ, backend, Dict{Any, Any}())
    end
end

Target(ℓ; backend = nothing) = Target{typeof(ℓ), typeof(backend)}(ℓ, backend)

check_backend(::Nothing) = nothing

function check_backend(backend::AutoReactant)
    isnothing(Base.get_extension(@__MODULE__, :KineticSamplersReactantExt)) && throw(
        ArgumentError("the backend $backend needs Reactant: load it with `using Reactant`")
    )
    forward_mode(backend)
    return nothing
end

"""
    KineticSamplers.forward_mode(backend::ADTypes.AutoReactant)

The Enzyme mode of the forward-mode differentiation of the gradient in Hessian-vector products
with Reactant: the mode of the backend's `AutoEnzyme`, for example
`AutoReactant(; mode = AutoEnzyme(; mode = Enzyme.set_strong_zero(Enzyme.Forward)))`, or
`Enzyme.Forward` when it has none. A mode that is not a forward mode throws.
"""
function forward_mode end

check_backend(backend) = throw(
    ArgumentError("the backend must be nothing or ADTypes.AutoReactant(), got $backend")
)

"""
    KineticSamplers.backend_rngs(backend, rngs)

The generators `rngs`, one per chain, as `backend` draws from them: `rngs` itself on the host,
and with `ADTypes.AutoReactant()` a `Reactant.ReactantRNG` for each, the generator itself if it
is one with its seed on the device, and otherwise one seeded with `rand(rng, UInt64, 2)`.
"""
backend_rngs(::Nothing, rngs) = rngs

"""
    KineticSamplers.batch_chains(f, K, shared, stacked...)

`f(shared, args...)` for each of `K` chains as one batched program, inside a function compiled
with Reactant: `shared` is the same for every chain, and each of `stacked` holds the chains'
values with a trailing chain dimension, leaf by leaf (a vector holds one number per chain), as
does the result, whose leaves are the arrays and numbers `f` returns. A number leaf of `shared`
reaches `f` as a traced number.

`f` must not capture traced values: pass them in `shared` or `stacked`. It may capture values
that the compiled function holds as constants, such as the data of the log density it closes
over. Random draws inside `f` all come from one generator, so draw each chain's random numbers
beforehand from its own generator and pass them in `stacked`. A traced loop around the call,
such as a loop over steps, is allowed; the batched program cannot contain one of its own over a
condition that differs between chains.
"""
function batch_chains end

as_target(target::Target) = target
as_target(ℓ) = Target(ℓ)

log_density_state(target::Target, θ) = throw(
    ArgumentError(
        "only the stepping functions of a KineticSampler, KineticSamplers.init_chains " *
            "and the KineticSamplers.run of Chains take a KineticSamplers.Target; pass the " *
            "log density `target.ℓ` here"
    )
)

"""
    KineticSamplers.has_hessian_vector_product(T::Type)

Whether the log densities of type `T` (or of the type of a value, for convenience) support
[`KineticSamplers.logdensity_and_hessian_vector_product`](@ref). By default, those whose
`LogDensityProblems.capabilities` are at least `LogDensityOrder(2)`, which use the fallback
through the dense Hessian. A type that implements the product without the dense Hessian
defines a method returning `true`.
"""
function has_hessian_vector_product(T::Type)
    order = capabilities(T)
    return order isa LogDensityOrder && order >= LogDensityOrder(2)
end

has_hessian_vector_product(x) = has_hessian_vector_product(typeof(x))

"""
    KineticSamplers.logdensity_and_hessian_vector_product(ℓ, x, v)

The log density `ℓ` at `x` and the product of its Hessian at `x` with the vector `v`. The
fallback, for log densities whose `LogDensityProblems.capabilities` are at least
`LogDensityOrder(2)`, multiplies the dense Hessian of
`LogDensityProblems.logdensity_gradient_and_hessian` with `v`. A log density can define a
method to supply its own product, together with
[`KineticSamplers.has_hessian_vector_product`](@ref).
"""
function logdensity_and_hessian_vector_product(ℓ, x, v)
    order = capabilities(ℓ)
    order isa LogDensityOrder && order >= LogDensityOrder(2) || throw(
        ArgumentError(
            "the log density has no Hessian-vector product: its capabilities are $order, " *
                "and it defines no method of " *
                "KineticSamplers.logdensity_and_hessian_vector_product"
        )
    )
    logp, _, H = logdensity_gradient_and_hessian(ℓ, x)
    return logp, H * v
end

"""
    KineticSamplers.negative_hessian_products(backend, target::KineticSamplers.Target)

The function `(θ, V) ->` the Hessian of the negative log density of `target` at `θ` times each
column of the matrix `V`, with `θ`, `V` and the result on the host. On the host it takes
[`KineticSamplers.logdensity_and_hessian_vector_product`](@ref) one column at a time. With
Reactant it runs one compiled program per type and shape of `θ` and `V`, kept in the target, on
the products of the log density if it has them (see
[`KineticSamplers.has_hessian_vector_product`](@ref)), and otherwise on forward-mode
differentiation with Enzyme of its gradient, in the mode of
`KineticSamplers.forward_mode`.
"""
function negative_hessian_products(::Nothing, target)
    ℓ = target.ℓ
    has_hessian_vector_product(ℓ) || throw(
        ArgumentError(
            "the log density has no Hessian-vector product: it defines no method of " *
                "KineticSamplers.logdensity_and_hessian_vector_product and its capabilities " *
                "are $(capabilities(ℓ)); pass `hvp` to StiffDirections"
        )
    )
    product(θ, v) = last(logdensity_and_hessian_vector_product(ℓ, θ, v))
    return (θ, V) -> -stack(v -> product(θ, v), eachcol(V))
end

"""
    KineticSamplers.init_chains(rngs, target::KineticSamplers.Target, alg, Θ)

[`Chains`](@ref) started at the columns of `Θ` for the log density of `target`, on its backend
(see [`KineticSamplers.Target`](@ref)).
"""
init_chains(rngs, target::Target, alg, Θ) = start_chains(target.backend, rngs, target, alg, Θ)

start_chains(::Nothing, rngs, target, alg, Θ) = init_chains(rngs, target.ℓ, alg, Θ)

reposition_chains!(target::Target, chains::Chains, Θ) =
    reposition_backend_chains!(target.backend, target, chains, Θ)

reposition_backend_chains!(::Nothing, target, chains, Θ) =
    reposition_chains!(target.ℓ, chains, Θ)

restart_chains!(rngs, target::Target, alg, chains::Chains, Θ) =
    restart_backend_chains!(target.backend, rngs, target, alg, chains, Θ)

restart_backend_chains!(::Nothing, rngs, target, alg, chains, Θ) =
    restart_chains!(rngs, target.ℓ, alg, chains, Θ)

"""
    KineticSamplers.run(rngs, target::KineticSamplers.Target, alg, params, chains::Chains, n)

The [`KineticSamplers.run`](@ref) of `chains` for the log density of `target`, on its backend
(see [`KineticSamplers.Target`](@ref)).
"""
run(rngs::AbstractVector, target::Target, alg::AbstractKineticAlgorithm, params, chains::Chains, n::Integer) =
    run_chains(target.backend, rngs, target, alg, params, chains, n)

run_chains(::Nothing, rngs, target, alg, params, chains, n) =
    run(rngs, target.ℓ, alg, params, chains, n)

"""
    run_block(rngs, target::KineticSamplers.Target, alg, params, chains::Chains, trace, n, recorder)

The `run_recorded` of `chains` for the log density of `target`, on its backend, as
`(chains′, trace′)`. `trace` is `nothing` or the `trace′` of an earlier call with the same
`alg`, `n`, `recorder` and shapes. With Reactant the results are written into the memory of
`chains` and `trace`, which Reactant reuses for them: `chains′` and `trace′` are `chains` and
`trace` (or a new trace for `nothing`) holding the new values. `chains` and `trace` must not be
used afterward except as `chains′` and `trace′`.
"""
run_block(rngs, target::Target, alg, params, chains, trace, n, recorder) =
    run_block_chains(target.backend, rngs, target, alg, params, chains, trace, n, recorder)

run_block_chains(::Nothing, rngs, target, alg, params, chains, trace, n, recorder) =
    run_recorded(rngs, target.ℓ, alg, params, chains, n, recorder)

# An uninitialized trace of the type `run_block` returns for `n` steps of `chains` on `backend`.
block_trace(::Nothing, recorder, alg, chains, n, params) =
    chains_trace(recorder, alg, chains.state.θ, n, params)
