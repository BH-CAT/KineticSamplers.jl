# KineticSamplers

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://bh-cat.github.io/KineticSamplers.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://bh-cat.github.io/KineticSamplers.jl/dev/)
[![Build Status](https://github.com/BH-CAT/KineticSamplers.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/BH-CAT/KineticSamplers.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/BH-CAT/KineticSamplers.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/BH-CAT/KineticSamplers.jl)

Kinetic samplers, which move the position together with a momentum or velocity, in plain Julia:

- `WALNUTS`, the within-orbit adaptive leapfrog no-U-turn sampler (Bou-Rabee, Carpenter,
  Kleppe and Liu, [arXiv:2506.18746](https://arxiv.org/abs/2506.18746)), following
  [walnutpie](https://github.com/flatironinstitute/walnutpie). Each macro step of the NUTS
  trajectory halves its leapfrog step size until the energy error is at most `max_error`, and
  is kept only if that choice is reversible.
- `MCLMC`, microcanonical Langevin Monte Carlo (Robnik, De Luca, Silverstein and Seljak 2023),
  without a Metropolis correction.
- `MAMS`, the Metropolis-adjusted microcanonical sampler (Robnik, Cohn-Gordon and Seljak 2025).

Several chains run together with shared parameters, and `Adaptation` tunes the step size, a
low-rank inverse mass and the trajectory length from all of them (see the documentation's "The
warmup" page).

The same code runs on ordinary arrays and compiles with
[Reactant](https://github.com/EnzymeAD/Reactant.jl) into one XLA program per block of
steps: all loops are written with `ReactantCore.@trace`, with fixed-size buffers.

## Installation

KineticSamplers is registered in Julia's General registry:

```julia-repl
pkg> add KineticSamplers
```

Versions before 1.0 are in the private [BHCATRegistry](https://github.com/BH-CAT/BHCATRegistry).

## Usage

The target is a [LogDensityProblems](https://github.com/tpapp/LogDensityProblems.jl) object
with gradients. A `KineticKernel` pairs an algorithm, which holds the settings that are fixed in
a compiled loop, with its parameters, here `WalnutsParams` (step size, inverse mass and micro
steps per macro step). `KineticSamplers.init` with one generator per chain starts one chain per
column of a matrix, and the warmup of `KineticSamplers.Adaptation` tunes one kernel for all of
them:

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

`trace.positions` is `d × n × K`; `trace.stats` holds the log density at each draw (`logp`) and
the depth, trajectory size, number of macro steps and gradients, mean acceptance statistic and
leaf failure of each transition. What `run!` records is set by `record`, a named tuple of
recorders, by default `(; positions = RecordPositions(), stats = RecordStats())`;
`RecordPositions(; thin = 10)` keeps every tenth position, `RecordMoments()` sums the positions
and their squares, and a recorder may keep its buffer on the host, block by block
(`storage = KineticSamplers.Host()`). `KineticSamplers.step!(rngs, state, ℓ, kernel)` takes one
transition of all chains in place.

The warmup runs a schedule of segments in blocks of steps of all chains, and
`Adaptation(num_warmup)` runs the algorithm's default one (see the documentation's "The warmup"
page). For WALNUTS it adapts the step size and fits the inverse mass at nine points of the
warmup. `KineticSamplers.warmup!` runs it to the end and returns the tuned kernel; a loop of
`KineticSamplers.step_warmup!` until `KineticSamplers.warmup_done(adapter)` runs it block by
block, with the caller's code in between. Between blocks, `KineticSamplers.getparams(state)`
returns the positions (`d × K`), `KineticSamplers.setparams!!(ℓ, state, Θ)` moves the chains to
new ones, and `KineticSamplers.getstats(adapter)` reports the segment, block and what each tuner
adapted. To checkpoint, serialize `KineticSamplers.to_host` of the state and the adapter.

`KineticSamplers.run!(rngs, ℓ, kernel, state, n; block)` runs `n` transitions in place, in
blocks of `block`; with a Reactant `KineticSamplers.Target` each block is a program compiled
once and kept in the target, and the warmup compiles its own programs the same way. On ordinary
arrays the chains take turns; under Reactant, with a vector of `ReactantRNG`s, each step of all
chains is one batched program, so log densities and products with the inverse mass are
evaluated for all chains at once. A WALNUTS or MAMS step's own loops run once per chain within
that program. `KineticSamplers.step!` also runs inside a function you compile yourself, writing
into the memory of `state`.

## Defaults and options

The defaults are the settings that did best on posteriordb posteriors with reference draws:

- `WALNUTS(; uturn = KineticSamplers.GeneralizedUTurn())`: Stan's U-turn criterion (summed
  momenta, also checked across each merge). `uturn = KineticSamplers.EndpointUTurn()` is
  walnutpie's end-to-end displacement. `min_depth` skips the criterion for subtrees up to that
  depth, and `step_selection = KineticSamplers.RandomizedSelection()` is
  the paper's WALNUTS-R2P, which picks the micro-step count at random between the smallest
  that passes and twice that, weights the orbit points accordingly, and so ends fewer orbits
  than walnutpie's reversibility check. `record_failures = true` adds to the trace the start
  of each failed macro step, which `KineticSamplers.replay_failure` repeats.
- `step_size = KineticSamplers.StepSize()`: dual averaging of the log step size, updated once
  per block, toward an acceptance statistic of 0.8 (a transition with a failed macro step
  counts as 0). `StepSize(rule)` takes any Optimisers.jl rule; walnutpie's is
  `KineticSamplers.walnutpie_step_size_rule()`, Adam with a `1/√t` learning-rate decay.
- `inverse_mass = KineticSamplers.LowRankMassAdaptation()`: a `LowRankInverseMass` (a diagonal
  scaling with a low-rank correction) from nutpie's estimator, fit from the positions and
  gradients the warmup records. `KineticSamplers.DiagonalMassAdaptation()` is walnutpie's
  diagonal estimate, `KineticSamplers.VarianceMass()` Stan's, and `inverse_mass = nothing`
  keeps the kernel's inverse mass.
Each is a keyword of `Adaptation`, e.g. `Adaptation(1000; inverse_mass = nothing)`. The micro
steps per macro step stay at the kernel's; to tune them as walnutpie does, list the field in
the schedule's segments with its rule:

```julia
using KineticSamplers: MicroSteps, refit_stage

schedule = refit_stage(1000; fields = (:step_size, :min_micro_steps))
Adaptation(schedule; min_micro_steps = MicroSteps())
```

The documentation's "Writing a warmup" page gives the warmups of walnutpie, nutpie, Stan and
BlackJAX as schedules.

Under Reactant, pass a `KineticSamplers.Target` with `backend = AutoReactant()`, with which
`run!` and the warmup compile their blocks themselves, and a `Reactant.ReactantRNG` per chain;
or convert the parameters and states with `Reactant.to_rarray(x; track_numbers=Number)` and
compile `KineticSamplers.step!` or `KineticSamplers.run!` with `@compile`. The target's
`logdensity_and_gradient` must be traceable, for example with the gradient from
`Enzyme.gradient(Reverse, Const(logp), θ)`; `test/test_reactant.jl` has complete examples.

## Releasing

Bump `version` in `Project.toml` and merge it. Then comment `/register` on any issue or pull
request to release the head of `main`. The Register workflow checks that the commenter has
write access, registers the version in BHCATRegistry, creates the `vX.Y.Z` release and
replies with the result.

## Tests

- `Pkg.test()` runs the plain-Julia tests (the iterative kernel against a recursive
  reference implementation, bitwise; a check that every orbit of the reference is rebuilt
  from each of its points; nutpie's low-rank estimator and windows; statistical checks;
  warmup) and compares compiled Reactant chunks and warmup with the plain-Julia kernel on
  Reactant's CPU backend.
  Reactant reserves GPU memory when a GPU is visible, even with the CPU backend; set
  `CUDA_VISIBLE_DEVICES=` to avoid that.
- With `WALNUTPIE_INCLUDE` set to the `include` directory of a walnutpie checkout (and Eigen
  in `/usr/include/eigen3` or `EIGEN_INCLUDE`), the tests also compile a small C++ driver and
  compare transitions with walnutpie for the same random draws.
