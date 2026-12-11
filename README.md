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

Several chains run together with shared parameters, and `PooledAdaptation` tunes the step
size, a low-rank inverse mass and the trajectory length from all of them (see the
documentation's "Pooled adaptation" page).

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
with gradients. `WALNUTS` holds the settings that are fixed in a compiled loop;
`WalnutsAdaptation` tunes the step size, the inverse mass and the micro steps per macro step,
which `KineticSamplers.parameters` returns as `WalnutsParams`.

```julia
using KineticSamplers
using KineticSamplers: WALNUTS, WalnutsAdaptation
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
alg = WALNUTS()                                # max_error = 0.5, max_depth = 10, ...
adapt = WalnutsAdaptation(1000)                 # target_accept = 0.8, ...
rng = Xoshiro(1)

warmed, params, _ = KineticSamplers.warmup(rng, ℓ, adapt, alg, ones(3))
kernel = KineticSamplers.KineticKernel(alg, params)
state = KineticSamplers.init(rng, ℓ, kernel, warmed.θ)
trace = KineticSamplers.run!(rng, ℓ, kernel, state, 1000)
```

`trace.positions` has one column per draw; `trace.stats` holds the log density at each
(`logp`) and the depth, trajectory size, number of macro steps and gradients, mean acceptance
statistic and leaf failure of each transition. `KineticSamplers.step!` takes a single
transition in place. What `run!` records is set by `record`, a named tuple of recorders, by
default `(; positions = RecordPositions(), stats = RecordStats())`; `RecordPositions(; thin = 10)`
keeps every tenth position, `RecordMoments()` sums the positions and their squares, and a
recorder may keep its buffer on the host, block by block (`storage = KineticSamplers.Host()`).

### Several chains

A `KineticKernel` pairs an algorithm with its parameters. `KineticSamplers.init` with one
generator per chain starts one chain per column of a matrix, and `KineticSamplers.step!` takes
one transition of all of them in place:

```julia
kernel = KineticSamplers.KineticKernel(alg, params)
rngs = Xoshiro.(1:4)
state = KineticSamplers.init(rngs, ℓ, kernel, randn(3, 4))
for i in 1:1000
    info = KineticSamplers.step!(rngs, state, ℓ, kernel)
end
```

A `PooledAdaptation` tunes one kernel for all chains, from the kernel's parameters, one block of
steps of all chains at a time (see the documentation's "Pooled adaptation" page).
`KineticSamplers.warmup!` runs it to the end and returns the tuned kernel; a loop of
`KineticSamplers.step_warmup!` until `KineticSamplers.warmup_done(adapter)` runs it block by
block, with the caller's code in between:

```julia
using KineticSamplers: KineticKernel, IsokineticParams, PooledAdaptation, MCLMC

kernel = KineticKernel(MCLMC(), IsokineticParams(sqrt(3) / 4, sqrt(3), ones(3)))
rngs = Xoshiro.(1:4)
state = KineticSamplers.init(rngs, ℓ, kernel, randn(3, 4))
adapter = KineticSamplers.init_adaptation(rngs, ℓ, kernel, PooledAdaptation(10_000), state)
kernel = KineticSamplers.warmup!(rngs, adapter, state, ℓ)
```

Between blocks, `KineticSamplers.getparams(state)` returns the positions (`d × K`),
`KineticSamplers.setparams!!(ℓ, state, Θ)` moves the chains to new ones, and
`KineticSamplers.getstats(adapter)` reports the phase, block and step size. To checkpoint,
serialize `KineticSamplers.to_host` of the state and the adapter. Under Reactant the warmup
compiles its own programs, and `KineticSamplers.step!` runs inside a function you compile
yourself, writing into the memory of `state`.

The arrays of `state` have a trailing chain dimension: `KineticSamplers.getparams(state)` is
`d × K`, and each field of `info` holds the chains' values. `KineticSamplers.run!(rngs, ℓ,
kernel, state, n; block)` runs `n` transitions in place, in blocks of `block`, and returns what
its recorders recorded, the positions as `d × n × K`; with a Reactant `KineticSamplers.Target`
each block is a program compiled once and kept in the target. On ordinary
arrays the chains take turns; under Reactant, with a vector of `ReactantRNG`s, each step of all
chains is one batched program, so log densities and products with the inverse mass are evaluated
for all chains at once. A WALNUTS or MAMS step's own loops run once per chain within that
program.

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
- `WalnutsAdaptation(num_warmup; opening = 75)`: the first 75 adaptation iterations relax the
  macro steps (no energy tolerance or reversibility check, only a bound `opening_logp_drop` on
  the drop in the joint log density), then the adaptation restarts. This moves chains started
  far from the posterior, where a fixed energy tolerance cannot be met.
- `step_size_rule = KineticSamplers.DualAveraging()`: the Optimisers.jl rule that adapts the
  log step size, here Stan's dual averaging, updated once per transition (a transition with a
  failed macro step counts as acceptance 0). Any Optimisers.jl rule works; walnutpie's is
  `KineticSamplers.walnutpie_step_size_rule()`, Adam with a `1/√t` learning-rate decay, updated
  once per macro step. `step_size_update` (`:macro_step` or `:transition`) overrides how often.
- `mass = KineticSamplers.LowRankMassAdaptation()`: a `LowRankInverseMass` (a diagonal scaling
  with a low-rank correction) from nutpie's windowed estimator, scheduled by the adaptation for
  the `num_warmup - opening` iterations after the opening; `max_rank`, `max_window` and
  `update_every` bound its cost in high dimensions.
  `KineticSamplers.HistoryMassAdaptation()` fits the same estimate at fixed
  iterations from the recent warmup history;
  `KineticSamplers.HostMassAdaptation(history)` keeps its store and fits on the host between
  compiled runs (see `KineticSamplers.refit!`), so the device holds only the inverse mass.
  `KineticSamplers.DiagonalMassAdaptation()` is walnutpie's diagonal estimate, and an inverse
  mass (a vector holding its diagonal, or a `LowRankInverseMass`) stays fixed. Both estimators
  skip draws that did not move from the start of their orbit, as nutpie does
  (`skip_unmoved = false` uses every draw, as walnutpie does).

walnutpie's sampler is `WALNUTS(; uturn = KineticSamplers.EndpointUTurn())` with `WalnutsAdaptation(num_warmup;
opening = 0, step_size_rule = KineticSamplers.walnutpie_step_size_rule(),
mass = KineticSamplers.DiagonalMassAdaptation(; skip_unmoved = false))`.

Under Reactant, pass a `Reactant.ReactantRNG`, convert the parameters and states with
`Reactant.to_rarray(x; track_numbers=Number)`, and compile `KineticSamplers.run!` with
`@compile`, or pass a `KineticSamplers.Target` with `backend = AutoReactant()`, with which
`run!` compiles its blocks itself. The target's `logdensity_and_gradient` must be traceable, for example with the
gradient from `Enzyme.gradient(Reverse, Const(logp), θ)`; `test/test_reactant.jl` has complete
examples. A compiled adaptation `KineticSamplers.run` reuses the buffers of the adaptation state
passed to it, so only the state it returns can be used afterward.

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
  compare transitions and warmup with walnutpie for the same random draws.
