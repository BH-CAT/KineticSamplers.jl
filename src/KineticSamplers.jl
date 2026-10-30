module KineticSamplers

using ADTypes: AutoReactant
using GPUArraysCore: @allowscalar
using LinearAlgebra: LinearAlgebra, SymTridiagonal, dot, eigmax, norm, svd
using LogDensityProblems: LogDensityOrder, capabilities, dimension, logdensity_and_gradient,
    logdensity_gradient_and_hessian
using Optimisers: Optimisers
using Random: AbstractRNG, Xoshiro, default_rng, randn!
using ReactantCore: @trace, promote_to_traced, within_compile

include("draws.jl")
include("step_size.jl")
include("inverse_mass.jl")
include("kernel.jl")
include("isokinetic.jl")
include("sampling.jl")
include("chains.jl")
include("target.jl")
include("stiff_directions.jl")
include("low_rank_adaptation.jl")
include("history_adaptation.jl")
include("adaptation.jl")
include("host_adaptation.jl")
include("isokinetic_adaptation.jl")
include("curvature.jl")
include("pooled_adaptation.jl")

end
