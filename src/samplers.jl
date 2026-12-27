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
    KineticSamplers.AbstractKineticState

The supertype of the states of the algorithms, one chain or `K` chains: [`WalnutsState`](@ref)
and [`IsokineticState`](@ref). A state has the fields `θ`, `logp` and `grad`: the position, its
log density and the gradient of the log density.
"""
abstract type AbstractKineticState end

"""
    KineticSamplers.AbstractKineticAdapter

Supertype of the warmup adapters that [`KineticSamplers.init_adaptation`](@ref) returns, for
[`KineticSamplers.step_warmup!`](@ref), [`KineticSamplers.warmup_done`](@ref) and
[`KineticSamplers.getstats`](@ref).
"""
abstract type AbstractKineticAdapter end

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

How the Reactant extension batches a step of `K` chains of `alg`, and so which functions `alg`
defines. With `WholeStep()` (the default), `alg` defines a method of
[`KineticSamplers.step_single!`](@ref), and each chain's transition is batched as one piece. A
batched program cannot contain a loop over a condition that differs between chains, so an
algorithm whose step loops a number of times that varies from chain to chain is `SplitStep()`:
it defines the five functions of the loop that `step_single!` runs, the extension batches each
of them, and one loop over all chains runs until none is advancing. On the host the chains step
one after another and the style only selects the functions that run. The
[`KineticSamplers.AbstractIsokinetic`](@ref) samplers are `SplitStep()`.
"""
stepping_style(::AbstractKineticAlgorithm) = WholeStep()
stepping_style(::AbstractIsokinetic) = SplitStep()

"""
    KineticSamplers.WholeStep()

The [`stepping_style`](@ref) of a sampler that defines a method of
[`KineticSamplers.step_single!`](@ref), batched over chains as one piece.
"""
struct WholeStep end

"""
    KineticSamplers.SplitStep()

The [`stepping_style`](@ref) of a sampler that defines the five functions of the loop in
[`KineticSamplers.step_single!`](@ref): [`start_step`](@ref), [`may_advance`](@ref), [`advancing`](@ref),
[`advance_step`](@ref) and [`finish_step`](@ref), each batched over chains.
"""
struct SplitStep end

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

