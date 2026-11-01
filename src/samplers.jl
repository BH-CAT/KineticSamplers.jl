"""
    KineticSamplers.AbstractKineticSampler

The supertype of the samplers: [`WALNUTS`](@ref) and the
[`KineticSamplers.AbstractIsokinetic`](@ref) samplers [`MAMS`](@ref) and [`MCLMC`](@ref).
"""
abstract type AbstractKineticSampler end

"""
    KineticSamplers.AbstractIsokinetic <: KineticSamplers.AbstractKineticSampler

The supertype of the samplers of the isokinetic dynamics with a fixed trajectory length,
[`MAMS`](@ref) and [`MCLMC`](@ref), whose parameters are [`IsokineticParameters`](@ref).
"""
abstract type AbstractIsokinetic <: AbstractKineticSampler end

"""
    metropolis_adjusted(alg)

Whether `alg` corrects its integration error with a Metropolis test, so that its step-size
adaptation targets an acceptance rate; otherwise it targets the variance of the energy error.
"""
metropolis_adjusted(::AbstractKineticSampler) = true
