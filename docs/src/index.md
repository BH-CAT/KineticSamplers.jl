```@meta
CurrentModule = KineticSamplers
```

# KineticSamplers

[KineticSamplers](https://github.com/BH-CAT/KineticSamplers.jl) provides samplers that move the
position together with a momentum or velocity: [`WALNUTS`](@ref), [`MCLMC`](@ref) and
[`MAMS`](@ref). Several chains run together, and a warmup tunes the step size, the inverse mass
and the trajectory length from all of them. The same code runs on ordinary arrays and compiles
with [Reactant](https://github.com/EnzymeAD/Reactant.jl).

## Installation

```julia-repl
pkg> add KineticSamplers
```

## Example

The target is a [LogDensityProblems](https://github.com/tpapp/LogDensityProblems.jl) object with
gradients. This example warms up four chains of `WALNUTS` for 1000 steps and records 1000 draws
of each:

```julia
using KineticSamplers
using KineticSamplers: Adaptation, KineticKernel, LowRankInverseMass, WALNUTS, WalnutsParams
using LogDensityProblems
using Random: Xoshiro

struct Gaussian
    scales::Vector{Float64}
end
LogDensityProblems.capabilities(::Type{Gaussian}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(ℓ::Gaussian) = length(ℓ.scales)
LogDensityProblems.logdensity(ℓ::Gaussian, θ) = -0.5 * sum(abs2, θ ./ ℓ.scales)
LogDensityProblems.logdensity_and_gradient(ℓ::Gaussian, θ) =
    (LogDensityProblems.logdensity(ℓ, θ), -θ ./ ℓ.scales .^ 2)

ℓ = Gaussian([0.1, 1.0, 10.0])
kernel = KineticKernel(WALNUTS(), WalnutsParams(0.5, LowRankInverseMass(ones(3); rank = 3)))
rngs = Xoshiro.(1:4)
state = KineticSamplers.init(rngs, ℓ, kernel, randn(3, 4))
adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, Adaptation(1000), state)
kernel = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
trace = KineticSamplers.run!(rngs, ℓ, kernel, state, 1000)
```

`trace.positions` holds the draws as an array of dimension × draw × chain, and `trace.stats` the
statistics of each transition. [The warmup](adaptation.md) describes what is tuned and the
options, and the [API](api.md) page lists the public functions and types.
