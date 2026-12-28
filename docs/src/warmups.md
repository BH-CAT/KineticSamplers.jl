```@meta
CurrentModule = KineticSamplers
```

# Writing a warmup

[`Adaptation`](@ref) runs a schedule of segments (see [The warmup](@ref)), and the last section
below writes the warmups of other samplers as schedules. A warmup outside its scope (see
[Adaptations](@ref)) is a loop over [`KineticSamplers.run!`](@ref) with the tuners. The two loops
below run any algorithm with a step size and an inverse mass, and adapt the step size after
every `block` steps.

## A diagonal inverse mass from growing windows

As in Stan, each window but the first and last ends with a fit of the inverse mass, the variances of
its draws shrunk toward `1e-3`. The fit is a mass rule (see [Mass rules](@ref)): `recorders` names
what it needs, here sums that stay on the chains' backend, and `fit_inverse_mass!!` gets their
results.

```julia
using KineticSamplers: KineticSamplers, RecordMoments

struct ShrunkVariance end

KineticSamplers.recorders(::ShrunkVariance, alg) = (; moments = RecordMoments())

function KineticSamplers.fit_inverse_mass!!(::ShrunkVariance, target, recorded, previous)
    (; sums, square_sums, steps) = recorded.moments    # d × K, d × K and K
    n = sum(steps)
    means = sum(sums; dims = 2) ./ n
    variances = sum(square_sums; dims = 2) ./ n .- means .^ 2
    return ((n .* variances .+ 5.0e-3) ./ (n + 5))[:, 1]
end
```

[`KineticSamplers.tuner`](@ref) makes a tuner of a rule for a params field. Each window gets a
new [`KineticSamplers.recording`](@ref) of what the mass rule needs, which
[`KineticSamplers.fit!!`](@ref) fits. The step-size tuner is updated after each block by
[`KineticSamplers.tune!!`](@ref), and [`KineticSamplers.adapted`](@ref) writes the step size to
sample with and restarts the tuner from it; it records nothing, so its recording is `nothing`.
`windows` counts blocks:

```julia
using KineticSamplers: RecordStats, StepSize, adapted, fit!!, recording, run!, tune!!, tuner

function windowed_warmup!(
        rngs, target, kernel, state; block, windows = [15, 5, 10, 20, 40, 100, 10],
        mass = ShrunkVariance(),
    )
    record = (; stats = RecordStats())
    kernel, steps = tuner(StepSize(), :step_size, kernel, state, target)
    kernel, masses = tuner(mass, :inverse_mass, kernel, state, target)
    for (i, blocks) in enumerate(windows)
        window = recording(masses, kernel, state)
        for _ in 1:blocks
            (; stats) = run!(rngs, target, kernel, state, block; record, recording = window)
            kernel = tune!!(kernel, steps, stats)
        end
        kernel = adapted(kernel, steps, nothing, target)
        if 1 < i < length(windows)
            kernel = fit!!(kernel, masses, window, target)
        end
    end
    return kernel
end
```

## Frequent low-rank fits

As in nutpie, this fits a [`LowRankInverseMass`](@ref) often, after the blocks in `fits`, from the
draws and gradients at the ends of the newer half of the blocks so far. The rule's recorders ask
for that half, so the tuner frees the older blocks. The kernel starts from a
`LowRankInverseMass(diagonal; rank)`, whose rank the fits keep:

```julia
using KineticSamplers: LowRankMassAdaptation

function low_rank_warmup!(
        rngs, target, kernel, state; block, blocks = 200, fits = [10:2:60; 70:10:160],
        mass = LowRankMassAdaptation(; record_every = block),
    )
    record = (; stats = RecordStats())
    kernel, steps = tuner(StepSize(), :step_size, kernel, state, target)
    kernel, masses = tuner(mass, :inverse_mass, kernel, state, target)
    held = recording(masses, kernel, state)
    for b in 1:blocks
        (; stats) = run!(rngs, target, kernel, state, block; record, recording = held)
        kernel = tune!!(kernel, steps, stats)
        if b in fits
            kernel = fit!!(kernel, masses, held, target)
        end
    end
    return adapted(kernel, steps, nothing, target)
end
```

Either loop takes any mass rule. While a rule has too few draws, the inverse mass stays as it is.

## Fitting the trajectory length

An [`MCLMC`](@ref) kernel also has a trajectory length. After the low-rank loop, the tuner of a
trajectory rule (see [`AutocorrelationTrajectory`](@ref)) records a window of blocks at the
adapted step size and inverse mass into its recording, and `fit!!` fits the trajectory length
from it:

```julia
using KineticSamplers: AutocorrelationTrajectory

function mclmc_warmup!(
        rngs, target, kernel, state; block, window_blocks = 30,
        trajectory = AutocorrelationTrajectory(),
    )
    kernel = low_rank_warmup!(rngs, target, kernel, state; block)
    kernel, lengths = tuner(trajectory, :trajectory_length, kernel, state, target)
    window = recording(lengths, kernel, state)
    for _ in 1:window_blocks
        run!(rngs, target, kernel, state, block; record = (;), recording = window)
    end
    return fit!!(kernel, lengths, window, target)
end
```

The step size of MCLMC does not depend on the trajectory length. That of [`MAMS`](@ref) does, so
a MAMS loop adapts the step size again after the fit.

`run!` also takes a tuple of recordings, such as
`recording = (recording(masses, kernel, state), recording(lengths, kernel, state))`, to feed two
rules from the same blocks.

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
using KineticSamplers: IsokineticParams, LowRankInverseMass, MCLMC

inverse_mass = LowRankInverseMass(ones(d); rank = d)
kernel = KineticKernel(MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), inverse_mass))
state = init(rngs, ℓ, kernel, Θ)
kernel = mclmc_warmup!(rngs, ℓ, kernel, state; block = 50)
```

With Reactant, pass a [`Target`](@ref) with the `AutoReactant` backend in place of `ℓ`.

Unlike an [`Adaptation`](@ref), these loops do not limit the MCLMC step size by the curvature of
the target. The low-rank loop keeps one step of every block, and holds
the newer half of them in host memory, which grows with the warmup; in an `Adaptation`, the
rule's spacing keeps about `⌈2 max_fit_draws / K⌉` steps per chain in each segment.

## Warmups in the style of other samplers

An [`Adaptation`](@ref) runs a schedule of segments, so the warmups of other samplers are
schedules with rules.

An `Adaptation` of a schedule runs it with the algorithm's default rules, replaced in the same
way. A segment can also run its own rule for a field in place of the adaptation's, for that
segment only, and hands the field back to the adaptation's tuner at its end:

```julia
using KineticSamplers: Adaptation, AutocorrelationTrajectory, CurvatureCap, Segment, StepSize,
    refit_stage, trajectory_windows

schedule = [
    refit_stage(20_000; block = 50);
    trajectory_windows(3000; iterations = 3);
    Segment(1000, :step_size; step_size = StepSize(; limit = CurvatureCap(), target = 1.0e-4))
]
Adaptation(schedule; trajectory_length = AutocorrelationTrajectory(; step = 0.5))
```

Below, `whole` rounds a length to whole blocks:

```julia
using KineticSamplers: Adaptation, Segment, DualAveraging,
    EnergyNewton, MAMS, MicroSteps, VarianceTrajectory, walnutpie_step_size_rule, init_adaptation, warmup!

whole(steps, block) = block * max(1, round(Int, steps / block))
```

**Stan.** An initial buffer of 75 steps, windows that start at 25 steps and double, the last
stretched to meet a terminal buffer of 50 steps, and below 150 steps a split of 15%, 75% and
10%, as Stan does. Each window ends with a fit of the regularized variances of its draws. Stan
runs one chain at `block = 1`; with several chains, a block of 5 gives Stan's schedule in whole
blocks.

```julia
function stan(N; block = 1)
    init, term, base = 75, 50, 25
    if init + term + base > N
        init, term = round(Int, 0.15N), round(Int, 0.1N)
        base = N - init - term
    end
    windows, start, size, stop = Int[], init, base, N - term
    while start < stop
        window = start + 3size > stop ? stop - start : size
        push!(windows, window)
        start += window
        size *= 2
    end
    return [
        Segment(whole(init, block), :step_size);
        [Segment(whole(w, block), :step_size, :inverse_mass) for w in windows];
        Segment(whole(term, block), :step_size)
    ]
end

stan_rules = (; inverse_mass = KineticSamplers.VarianceMass(), step_size = StepSize(DualAveraging()))
```

`stan(1000)` has segments of 75, 25, 50, 100, 200, 500 and 50 steps, the five windows
adapting the inverse mass with the step size. For [`MCLMC`](@ref), whose step is one integrator step, a
longer warmup and a trajectory window follow:
`[stan(10_000; block = 10); trajectory_windows(1500)]` with
`trajectory_length = AutocorrelationTrajectory()`.

**BlackJAX MCLMC** (`mclmc_find_L_and_step_size` with diagonal preconditioning and its ESS
stage; `N` is the number of sampling steps). The second segment fits the inverse mass and then
the trajectory length from the variances in the new preconditioned coordinates; the last fits
it again from autocorrelation times:

```julia
blackjax_mclmc(N; block = 10) = [
    Segment(whole(0.1N, block), :step_size),
    Segment(whole(0.1N, block), :step_size, :inverse_mass, :trajectory_length),
    Segment(whole(0.033N, block), :step_size),
    Segment(
        whole(0.1N, block), :trajectory_length;
        trajectory_length = AutocorrelationTrajectory(; factor = 0.4, quantile = :mean),
    ),
]

blackjax_mclmc_rules = (;
    inverse_mass = KineticSamplers.VarianceMass(), trajectory_length = VarianceTrajectory(),
    step_size = StepSize(EnergyNewton(); target = 5.0e-4),
)
```

**BlackJAX MAMS** (`adjusted_mclmc_find_L_and_step_size` defaults): the trajectory length is two
steps while the step size is tuned, and no trajectory rule runs:

```julia
blackjax_mams(N; block = 1) = [
    Segment(whole(0.1N, block), :step_size),
    Segment(whole(0.1N, block), :inverse_mass),
    Segment(whole(0.1N, block), :step_size),
]

blackjax_mams_rules = (;
    inverse_mass = KineticSamplers.VarianceMass(),
    step_size = StepSize(DualAveraging(); target = 0.9, trajectory_steps = 2),
)
```

**nutpie-like.** Frequent fits that only update the inverse mass, then a last stretch of step-size
tuning:

```julia
nutpie(N) = [Segment(N - 150, :step_size, :inverse_mass; every = 10, restart = false), Segment(150, :step_size)]
nutpie_rules = (; inverse_mass = KineticSamplers.DiagonalMassAdaptation())
```

**walnutpie.** One chain, a fit after every step, and the micro steps tuned as well; the last 100
steps tune the step size and micro steps for the final inverse mass:

```julia
walnutpie(N) = [
    Segment(N - 100, :step_size, :min_micro_steps, :inverse_mass; every = 1, restart = false),
    Segment(100, :step_size, :min_micro_steps),
]
walnutpie_rules = (;
    step_size = StepSize(walnutpie_step_size_rule()),
    inverse_mass = KineticSamplers.DiagonalMassAdaptation(), min_micro_steps = MicroSteps(),
)
```

Each runs as any other adaptation:

```julia
function adapted_kernel(alg, params, adaptation, Θ)
    rngs = Xoshiro.(axes(Θ, 2))
    kernel = KineticKernel(alg, params)
    state = init(rngs, ℓ, kernel, Θ)
    adapter = init_adaptation(rngs, ℓ, kernel, adaptation, state)
    return warmup!(rngs, adapter, state, ℓ)
end

d = size(Θ, 1)
walnuts, mclmc = WalnutsParams(0.5, ones(d)), IsokineticParams(sqrt(d) / 4, sqrt(d), ones(d))
adapted_kernel(WALNUTS(), walnuts, Adaptation(stan(1000); stan_rules...), Θ[:, 1:1])
adapted_kernel(MCLMC(), mclmc, Adaptation(blackjax_mclmc(2000); blackjax_mclmc_rules...), Θ[:, 1:1])
adapted_kernel(
    MAMS(), IsokineticParams(sqrt(d) / 5, sqrt(d), ones(d)),
    Adaptation(blackjax_mams(1000); block = 1, blackjax_mams_rules...), Θ[:, 1:1]
)
adapted_kernel(WALNUTS(), walnuts, Adaptation(nutpie(1000); block = 10, nutpie_rules...), Θ)
adapted_kernel(WALNUTS(), walnuts, Adaptation(walnutpie(500); block = 1, walnutpie_rules...), Θ[:, 1:1])
```
