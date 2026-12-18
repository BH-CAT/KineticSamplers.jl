```@meta
CurrentModule = KineticSamplers
```

# Writing a warmup

[`PooledAdaptation`](@ref) is the default warmup (see [Pooled adaptation](@ref)). To use another
schedule, write it as a loop over [`KineticSamplers.run!`](@ref). The two below run any algorithm
with a step size and an inverse mass, and adapt the step size after every `block` steps.

## A diagonal inverse mass from growing windows

As in Stan, each window but the first and last ends with a fit of the inverse mass, the variances of
its draws shrunk toward `1e-3`. The fit is a mass rule (see [Mass rules](@ref)): `recorders` names
what it needs, here sums that stay on the chains' backend, and `fit_inverse_mass!!` gets their
results.

```julia
using KineticSamplers: KineticSamplers, RecordMoments

struct VarianceMass end

KineticSamplers.recorders(::VarianceMass, alg) = (; moments = RecordMoments())

function KineticSamplers.fit_inverse_mass!!(::VarianceMass, target, recorded, previous)
    (; sums, square_sums, steps) = recorded.moments    # d × K, d × K and K
    n = sum(steps)
    means = sum(sums; dims = 2) ./ n
    variances = sum(square_sums; dims = 2) ./ n .- means .^ 2
    return ((n .* variances .+ 5.0e-3) ./ (n + 5))[:, 1]
end
```

A [`KineticSamplers.InverseMassTuner`](@ref) records what the rule needs over the blocks of a
window, and [`KineticSamplers.fit_inverse_mass!!`](@ref) fits it. `windows` counts blocks:

```julia
using KineticSamplers: InverseMassTuner, RecordStats, StepSizeTuner, adapted_step_size,
    fit_inverse_mass!!, run!, tune!!

function windowed_warmup!(
        rngs, target, kernel, state; block, windows = [15, 5, 10, 20, 40, 100, 10],
        mass = VarianceMass(),
    )
    record = (; stats = RecordStats())
    for (i, blocks) in enumerate(windows)
        steps = StepSizeTuner(kernel.alg, kernel.params.step_size)
        masses = InverseMassTuner(mass, kernel)
        for _ in 1:blocks
            (; stats) = run!(rngs, target, kernel, state, block; record, masses.recording)
            kernel = tune!!(kernel, steps, stats)
        end
        kernel = adapted_step_size(kernel, steps)
        if 1 < i < length(windows)
            kernel = fit_inverse_mass!!(kernel, masses, target)
        end
    end
    return kernel
end
```

## Frequent low-rank fits

As in nutpie, this fits a [`LowRankInverseMass`](@ref) often, after the blocks in `fits`, from the
draws and gradients at the ends of the newer half of the blocks so far. The rule's recorders ask
for that half, so the tuner frees the older blocks:

```julia
using KineticSamplers: HistoryMassAdaptation, init_inverse_mass

function low_rank_warmup!(
        rngs, target, kernel, state; block, blocks = 200, fits = [10:2:60; 70:10:160],
        mass = HistoryMassAdaptation(; max_rank = 100, max_wide = 80, record_every = block),
    )
    record = (; stats = RecordStats())
    steps = StepSizeTuner(kernel.alg, kernel.params.step_size)
    masses = InverseMassTuner(mass, kernel)
    kernel = init_inverse_mass(kernel, masses, target)
    for b in 1:blocks
        (; stats) = run!(rngs, target, kernel, state, block; record, masses.recording)
        kernel = tune!!(kernel, steps, stats)
        if b in fits
            kernel = fit_inverse_mass!!(kernel, masses, target)
        end
    end
    return adapted_step_size(kernel, steps)
end
```

Either loop takes any mass rule. While a rule has too few draws, the inverse mass stays as it is.

## Fitting the trajectory length

An [`MCLMC`](@ref) kernel also has a trajectory length. After the low-rank loop, a
[`KineticSamplers.TrajectoryTuner`](@ref) records a window of blocks at the adapted step size and
inverse mass, and [`KineticSamplers.fit_trajectory_length!!`](@ref) fits the trajectory length
from it by a trajectory rule (see [`AutocorrelationTrajectory`](@ref)):

```julia
using KineticSamplers: AutocorrelationTrajectory, TrajectoryTuner, fit_trajectory_length!!

function mclmc_warmup!(
        rngs, target, kernel, state; block, window_blocks = 30,
        trajectory = AutocorrelationTrajectory(),
    )
    kernel = low_rank_warmup!(rngs, target, kernel, state; block)
    lengths = TrajectoryTuner(trajectory, kernel, state)
    for _ in 1:window_blocks
        run!(rngs, target, kernel, state, block; record = (;), lengths.recording)
    end
    return fit_trajectory_length!!(kernel, lengths)
end
```

The step size of MCLMC does not depend on the trajectory length. That of [`MAMS`](@ref) does, so
a MAMS loop adapts the step size again after the fit.

`run!` also takes a tuple of recordings, `recording = (masses.recording, lengths.recording)`, to
feed two rules from the same blocks.

## Running a loop

`Θ` is `d × K`, one starting position per column, and `ℓ` a LogDensityProblems log density with
gradients:

```julia
using KineticSamplers: KineticKernel, WALNUTS, WalnutsParams, init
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
kernel = mclmc_warmup!(rngs, ℓ, kernel, state; block = 50)
```

With Reactant, pass a [`Target`](@ref) with the `AutoReactant` backend in place of `ℓ`.

Unlike [`PooledAdaptation`](@ref), these loops do not restart stuck chains or limit the MCLMC
step size by the curvature of the target. The low-rank loop holds the newer half of its records in
host memory, which grows with the warmup, while `PooledAdaptation` holds at most `mass.capacity`
draws.
