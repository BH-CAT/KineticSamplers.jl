# Walnuts

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://ptiede.github.io/Walnuts.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://ptiede.github.io/Walnuts.jl/dev/)
[![Build Status](https://github.com/ptiede/Walnuts.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/ptiede/Walnuts.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/ptiede/Walnuts.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/ptiede/Walnuts.jl)

The WALNUTS sampler (the within-orbit adaptive leapfrog no-U-turn sampler; Bou-Rabee,
Carpenter, Kleppe and Liu, [arXiv:2506.18746](https://arxiv.org/abs/2506.18746)) in plain
Julia, following [walnutpie](https://github.com/flatironinstitute/walnutpie). Each macro step
of the NUTS trajectory halves its leapfrog step size until the energy error is at most
`max_error`, and is kept only if that choice is reversible.

The same code runs on ordinary arrays and compiles with
[Reactant](https://github.com/EnzymeAD/Reactant.jl) into one XLA program per chunk of
transitions: all loops are written with `ReactantCore.@trace`, with fixed-size buffers.

## Usage

The target is a [LogDensityProblems](https://github.com/tpapp/LogDensityProblems.jl) object
with gradients. `WALNUTS` holds the settings that are fixed in a compiled loop;
`WalnutsAdaptation` tunes the step size, the diagonal inverse mass and the micro steps per
macro step, which `Walnuts.parameters` returns as `WalnutsParameters`.

```julia
using Walnuts
using Walnuts: WALNUTS, WalnutsAdaptation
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
alg = WALNUTS()                # max_error = 0.5, max_depth = 10, ...
adapt = WalnutsAdaptation()    # target_accept = 0.8, ...
rng = Xoshiro(1)

astate, _ = Walnuts.run(rng, adapt, alg, ℓ, Walnuts.init(adapt, ℓ, ones(3)), 500)
params = Walnuts.parameters(adapt, astate)
state, trace = Walnuts.run(rng, alg, ℓ, params, astate.state, 1000)
```

`trace.positions` has one column per draw; the other fields of `trace` hold the depth,
trajectory size, number of macro steps and gradients, mean acceptance statistic and leaf
failure of each transition. `Walnuts.step` takes a single transition or adaptation iteration.

Under Reactant, pass a `Reactant.ReactantRNG`, convert the parameters and states with
`Reactant.to_rarray(x; track_numbers=Number)`, and compile `Walnuts.run` with `@compile`.
The target's `logdensity_and_gradient` must be traceable, for example with the gradient from
`Enzyme.gradient(Reverse, Const(logp), θ)`; `test/test_reactant.jl` has complete examples.

## Tests

- `Pkg.test()` runs the plain-Julia tests (the iterative kernel against a recursive
  reference implementation, bitwise; statistical checks; warmup) and compares compiled
  Reactant chunks and warmup with the plain-Julia kernel on Reactant's CPU backend.
  Reactant reserves GPU memory when a GPU is visible, even with the CPU backend; set
  `CUDA_VISIBLE_DEVICES=` to avoid that.
- With `WALNUTPIE_INCLUDE` set to the `include` directory of a walnutpie checkout (and Eigen
  in `/usr/include/eigen3` or `EIGEN_INCLUDE`), the tests also compile a small C++ driver and
  compare transitions and warmup with walnutpie for the same random draws.
