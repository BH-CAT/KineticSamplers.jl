"""
    KineticSamplers.Target(ℓ; backend=nothing)

The log density `ℓ` and the backend the samplers run it on. `ℓ` implements LogDensityProblems
with gradients (`capabilities`, `dimension` and `logdensity_and_gradient`) and, optionally,
[`KineticSamplers.logdensity_and_hessian_vector_product`](@ref). The backend is one of

- `nothing`: plain Julia on the host;
- `ADTypes.AutoReactant()`: programs that the samplers compile with Reactant, which must be
  loaded, and run on Reactant's default device. The log density must trace under Reactant.

The warmup functions ([`KineticSamplers.init_adaptation`](@ref),
[`KineticSamplers.step_warmup!`](@ref), [`KineticSamplers.warmup!`](@ref)),
[`KineticSamplers.init`](@ref), [`KineticSamplers.setparams!!`](@ref) and
[`KineticSamplers.run!`](@ref) take a target in
place of `ℓ`; given `ℓ` itself, they run it as `Target(ℓ)`. With Reactant they run outside
`Reactant.@compile` and compile each program the first time they need it and keep it in the
target, keyed on the algorithm, the block length and the types and shapes of the arrays, so
later calls with values of the same shapes reuse it. Host arrays and numbers passed to them
(starting positions, parameters) move to the device on each call; those already on the device
are used as they are, so parameters moved once with
`Reactant.to_rarray(params; track_numbers = Number)` before repeated runs are not copied again.
Chains and recorders' buffers stay on the device (see [`KineticSamplers.storage`](@ref)), and
the programs write into their memory. A generator is
either a `Reactant.ReactantRNG` whose seed is on the device, which advances there, or a host
`Random.AbstractRNG`, from which each call draws two `UInt64`s to seed a `ReactantRNG` for its
chain (see [`KineticSamplers.backend_rngs`](@ref)). Equal host generators thus give equal
draws. Inside a function the caller compiles, [`KineticSamplers.step!`](@ref) and
[`KineticSamplers.setparams!!`](@ref) take `ℓ` itself and trace with the rest of the function.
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
        "only the warmup functions, KineticSamplers.init, KineticSamplers.setparams!! and " *
            "KineticSamplers.run! take a KineticSamplers.Target; pass the log density " *
            "`target.ℓ` here"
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
    KineticSamplers.negative_hessian_products(target::KineticSamplers.Target, like)

The function `(θ, V) ->` the Hessian of the negative log density of `target` at the position `θ`
times each direction of `V`, a position whose arrays have a trailing dimension of the directions
(for a vector `θ`, the columns of a matrix), with `θ`, `V` and the result on the host. On the
host it takes [`KineticSamplers.logdensity_and_hessian_vector_product`](@ref) one direction at a
time. With Reactant it runs one compiled program per type, shape and layout of `θ` and `V`, kept
in the target, with both laid out on the devices as the position `like`, on the products of the
log density if it has them (see [`KineticSamplers.has_hessian_vector_product`](@ref)), and
otherwise on forward-mode differentiation with Enzyme of its gradient, in the mode of
`KineticSamplers.forward_mode`.
"""
function negative_hessian_products(target::Target{<:Any, Nothing}, like)
    ℓ = target.ℓ
    has_hessian_vector_product(ℓ) || throw(
        ArgumentError(
            "the log density has no Hessian-vector product: it defines no method of " *
                "KineticSamplers.logdensity_and_hessian_vector_product and its capabilities " *
                "are $(capabilities(ℓ)); pass `hvp` to StiffDirections"
        )
    )
    product(θ, v) = -last(logdensity_and_hessian_vector_product(ℓ, θ, v))
    return (θ, V) -> stack_chains(map(k -> product(θ, trailing_slice(V, k)), trailing_axis(V)))
end

init_state(rng, target::Target{<:Any, Nothing}, alg, Θ) = start_state(rng, target.ℓ, alg, Θ)

reposition!(target::Target{<:Any, Nothing}, state, Θ) = reposition!(target.ℓ, state, Θ)

restart_chains!(rngs, target::Target{<:Any, Nothing}, alg, state, sources) =
    restart_chains!(rngs, target.ℓ, alg, state, sources)

# The log density `step!` runs: a log density as it is, or that of a host target; the Reactant
# extension throws for its target.
step_density(ℓ) = ℓ
step_density(target::Target{<:Any, Nothing}) = target.ℓ
