```@meta
CurrentModule = KineticSamplers
```

# Writing a warmup

[`PooledAdaptation`](@ref) is the default warmup (see [Pooled adaptation](@ref)). To use another
schedule, write it as a loop over [`KineticSamplers.run!`](@ref). The two below run any algorithm
with a step size and an inverse mass, and adapt the step size after every `block` steps.

## A diagonal inverse mass from growing windows

As in Stan, each window but the first and last ends with a fit of the inverse mass from its
draws. `windows` counts blocks:

```julia
using ConstructionBase: setproperties
using KineticSamplers: Host, KineticKernel, RecordPositions, RecordStats, StepSizeTuner,
    adapted_step_size, getparams, run!, tune!
using Statistics: var

function windowed_warmup!(rngs, target, kernel, state; block, windows = [15, 5, 10, 20, 40, 100, 10])
    (; alg, params) = kernel
    record = (; stats = RecordStats(), draws = RecordPositions(; storage = Host()))
    Θ = Array(getparams(state))
    d, K = size(Θ)
    for (i, blocks) in enumerate(windows)
        tuner = StepSizeTuner(alg, params.step_size)
        draws = similar(Θ, d, blocks * block, K)
        for b in 1:blocks
            out = run!(rngs, target, KineticKernel(alg, params), state, block; record)
            params = setproperties(params; step_size = tune!(tuner, out.stats, state))
            draws[:, ((b - 1) * block + 1):(b * block), :] = out.draws
        end
        params = setproperties(params; step_size = adapted_step_size(tuner))
        if 1 < i < length(windows)
            params = setproperties(params; inverse_mass = vec(var(draws; dims = (2, 3))))
        end
    end
    return KineticKernel(alg, params)
end
```

## Frequent low-rank fits

As in nutpie, this fits a [`LowRankInverseMass`](@ref) often, after the blocks in `fits`, from the
draws and gradients of the newer half of the blocks so far:

```julia
using KineticSamplers: HistoryMassAdaptation, RecordGradients, fit_inverse_mass, fitted_mass,
    init_inverse_mass

function low_rank_warmup!(
        rngs, target, kernel, state; block, blocks = 200, fits = [10:2:60; 70:10:160],
        mass = HistoryMassAdaptation(; max_rank = 100, max_wide = 80),
    )
    (; alg, params) = kernel
    tuner = StepSizeTuner(alg, params.step_size)
    record = (;
        stats = RecordStats(), draws = RecordPositions(; storage = Host()),
        grads = RecordGradients(; storage = Host()),
    )
    Θ = Array(getparams(state))
    d, K = size(Θ)
    draws, grads = similar(Θ, d, blocks * block, K), similar(Θ, d, blocks * block, K)
    fit = init_inverse_mass(mass, params.inverse_mass, Θ[:, 1])
    for b in 1:blocks
        params = setproperties(params; inverse_mass = fitted_mass(fit))
        out = run!(rngs, target, KineticKernel(alg, params), state, block; record)
        params = setproperties(params; step_size = tune!(tuner, out.stats, state))
        steps = b * block
        draws[:, (steps - block + 1):steps, :] = out.draws
        grads[:, (steps - block + 1):steps, :] = out.grads
        if b in fits
            newer = (b ÷ 2 * block + 1):steps
            recorded = (; draws = view(draws, :, newer, :), grads = view(grads, :, newer, :), steps)
            fit = fit_inverse_mass(mass, target, recorded, fit)
        end
    end
    return KineticKernel(alg, setproperties(params; step_size = adapted_step_size(tuner)))
end
```

## Running a loop

`Θ` is `d × K`, one starting position per column, and `ℓ` a LogDensityProblems log density with
gradients:

```julia
using KineticSamplers: WALNUTS, WalnutsParams, init
using Random: Xoshiro

d, K = size(Θ)
kernel = KineticKernel(WALNUTS(), WalnutsParams(0.5, ones(d)))
rngs = Xoshiro.(1:K)
state = init(rngs, ℓ, kernel, Θ)
kernel = windowed_warmup!(rngs, ℓ, kernel, state; block = 5)
trace = run!(rngs, ℓ, kernel, state, 1000)
```

A step of [`MCLMC`](@ref) is one integrator step rather than a trajectory, so it needs longer
blocks:

```julia
using KineticSamplers: IsokineticParams, MCLMC

kernel = KineticKernel(MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), ones(d)))
state = init(rngs, ℓ, kernel, Θ)
kernel = low_rank_warmup!(rngs, ℓ, kernel, state; block = 50)
```

With Reactant, pass a [`Target`](@ref) with the `AutoReactant` backend in place of `ℓ`.

Unlike [`PooledAdaptation`](@ref), these loops do not restart stuck chains, fit the trajectory
length (see [Retuning after a run](@ref)) or limit the MCLMC step size by the curvature of the
target, and they keep every draw they fit from in host memory.
