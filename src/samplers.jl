"""
    KineticSamplers.AbstractKineticAlgorithm

The supertype of the algorithms: [`WALNUTS`](@ref) and the
[`KineticSamplers.AbstractIsokinetic`](@ref) algorithms [`MAMS`](@ref) and [`MCLMC`](@ref).
"""
abstract type AbstractKineticAlgorithm end

"""
    KineticSamplers.AbstractIsokinetic <: KineticSamplers.AbstractKineticAlgorithm

The supertype of the algorithms of the isokinetic dynamics with a fixed trajectory length,
[`MAMS`](@ref) and [`MCLMC`](@ref), whose parameters are [`IsokineticParams`](@ref).
"""
abstract type AbstractIsokinetic <: AbstractKineticAlgorithm end

"""
    KineticSamplers.metropolis_adjusted(alg)

Whether `alg` corrects its integration error with a Metropolis test, so that its step-size
adaptation targets an acceptance rate; otherwise it targets the variance of the energy error.

The adaptations read the `info` of a step accordingly: an adjusted sampler reports
`accept_prob` and `accepted`, an unadjusted one `energy_error` and `diverged`. [`WALNUTS`](@ref)
reports `accept_stat` instead and has its own methods for the adaptations that read it.
"""
metropolis_adjusted(::AbstractKineticAlgorithm) = true

# `metropolis_adjusted(alg)` as a type, for dispatch.
adjustment(alg) = metropolis_adjusted(alg) ? Adjusted() : Unadjusted()

struct Adjusted end
struct Unadjusted end

"""
    KineticSamplers.stepping_style(alg)

How `alg` defines [`KineticSamplers.step_single!`](@ref): `OnePieceStep()`, a method of
`step_single!` itself (the default), or `LoopedStep()`, the five functions of the loop that
`step_single!` runs (the [`KineticSamplers.AbstractIsokinetic`](@ref) samplers).
"""
stepping_style(::AbstractKineticAlgorithm) = OnePieceStep()
stepping_style(::AbstractIsokinetic) = LoopedStep()

"""
    KineticSamplers.OnePieceStep()

The [`stepping_style`](@ref) of a sampler that defines a method of
[`KineticSamplers.step_single!`](@ref).
"""
struct OnePieceStep end

"""
    KineticSamplers.LoopedStep()

The [`stepping_style`](@ref) of a sampler that defines the five functions of the loop in
[`KineticSamplers.step_single!`](@ref): [`start_step`](@ref), [`may_advance`](@ref), [`advancing`](@ref),
[`advance_step`](@ref) and [`finish_step`](@ref).
"""
struct LoopedStep end

# Throws unless a method of `f` may accept arguments of `types`, as `need` requires for `alg`.
function require_method(need, alg, f, types...)
    isempty(methods(f, Tuple{types...})) && throw(
        ArgumentError(
            "$need needs a method of KineticSamplers.$(nameof(f)) for $(nameof(typeof(alg)))"
        )
    )
    return nothing
end

"""
    KineticKernel(alg, params)

The Markov kernel of the algorithm `alg` with its parameters: [`WalnutsParams`](@ref) for
[`WALNUTS`](@ref), [`IsokineticParams`](@ref) for [`MAMS`](@ref) and [`MCLMC`](@ref).
[`KineticSamplers.step!`](@ref) takes one transition of it.
"""
struct KineticKernel{A <: AbstractKineticAlgorithm, T}
    alg::A
    params::T
end

# `kernel` with the parameters named in `changes` replaced, which may change their types.
with_params(kernel::KineticKernel, changes) =
    KineticKernel(kernel.alg, replace_fields(kernel.params, changes))

replace_fields(x::NamedTuple, changes) = merge(x, changes)
replace_fields(x::T, changes) where {T} =
    constructor(T)(map(name -> get(changes, name, getfield(x, name)), fieldnames(T))...)

"""
    KineticSamplers.kernel_params(alg, step_size, inverse_mass)

The kernel parameters of `alg` with step size `step_size` and inverse mass `inverse_mass`, which
a [`PooledAdaptation`](@ref) builds from the values it adapts. An algorithm defines a method to
be warmed up by it; its parameters must also have the fields `step_size` and `inverse_mass`,
which the warmup starts from. [`MAMS`](@ref) and [`MCLMC`](@ref), whose parameters also hold an
adapted trajectory length, are built by the adaptation itself.
"""
function kernel_params end
