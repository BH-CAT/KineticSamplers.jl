module Walnuts

using GPUArraysCore: @allowscalar
using Optimisers: Optimisers
using Random: AbstractRNG, randn!
using ReactantCore: within_compile

include("draws.jl")
include("adam.jl")

end
