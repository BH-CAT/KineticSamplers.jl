```@meta
CurrentModule = KineticSamplers
```

# The warmup

A warmup tunes a sampler before you keep draws. [`Adaptation`](@ref) sets the step size, the
inverse mass and, for [`MCLMC`](@ref) and [`MAMS`](@ref), the trajectory length. All chains run
together and share these values. The defaults are meant to work without changes; you choose the
algorithm and the length of the warmup.

## Running a warmup

`ℓ` is a LogDensityProblems log density with gradients, and `Θ` is a `d × K` matrix with the
starting position of one chain in each column:

```julia
using KineticSamplers: Adaptation, IsokineticParams, KineticKernel, LowRankInverseMass, MCLMC,
    init, init_adaptation, run!, warmup!
using Random: Xoshiro

d, K = size(Θ)
inverse_mass = LowRankInverseMass(ones(d); rank = min(d, 100))
kernel = KineticKernel(MCLMC(), IsokineticParams(sqrt(d) / 4, sqrt(d), inverse_mass))

rngs = [Xoshiro(k) for k in 1:K]
state = init(rngs, ℓ, kernel, Θ)
adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(75_000), state)
kernel = warmup!(rngs, adapter, state, ℓ)

draws = run!(rngs, ℓ, kernel, state, 10_000)
draws.positions    # d × 10_000 × K
```

The params given to the kernel are where the warmup starts. The rank of the
[`LowRankInverseMass`](@ref) is the largest number of directions the warmup can fit beyond a
diagonal scale, and it does not change.

`Adaptation(N)` counts steps per chain. A step of MCLMC is one integrator step, while a step of
MAMS or [`WALNUTS`](@ref) is a whole transition, so MCLMC needs many more of them. MCLMC and MAMS
run some further steps after the `N` to tune the trajectory length.

Start the chains near the mode found by an optimizer when the data constrain the posterior
tightly. Chains that start far out, as draws from the prior can, keep the step size small until
they arrive, which slows down all chains.

### With Reactant

Wrap the log density in a [`KineticSamplers.Target`](@ref), and use random number generators that
Reactant can run:

```julia
using ADTypes: AutoReactant
using KineticSamplers: Target
using Reactant: Reactant, ReactantRNG

target = Target(ℓ; backend = AutoReactant())
rngs = [ReactantRNG(Reactant.to_rarray(UInt64[k, 2k])) for k in 1:K]
state = init(rngs, target, kernel, Θ)
adapter = init_adaptation(rngs, target, kernel, Adaptation(75_000), state)
kernel = warmup!(rngs, adapter, state, target)
```

`init_adaptation` compiles everything the warmup needs, so it can take minutes for a large
model. Call these functions as they are, not inside `Reactant.@compile`. To put sampling steps in
a compiled program of your own, see [Compiling a sampling loop](@ref).

## Changing the defaults

| Algorithm | Tuned by default |
|:--------- |:---------------- |
| [`WALNUTS`](@ref) | step size, low-rank inverse mass |
| [`MCLMC`](@ref) | step size, limited by the curvature of the target; low-rank inverse mass; trajectory length |
| [`MAMS`](@ref) | step size, low-rank inverse mass, trajectory length |

A keyword of `Adaptation` replaces the rule for one of these, and `nothing` leaves that value as
it is in the kernel:

```julia
using KineticSamplers: LowRankMassAdaptation, StepSize, VarianceMass

Adaptation(10_000; inverse_mass = VarianceMass())             # a diagonal inverse mass
Adaptation(10_000; inverse_mass = nothing)                    # keep the kernel's inverse mass
Adaptation(1000; step_size = StepSize(; target = 0.9))        # WALNUTS or MAMS: another acceptance target
```

For MCLMC, `step_size = StepSize()` removes the curvature limit. This saves gradients but can bias the
draws along strongly curved directions.

With Reactant, the default inverse-mass rule copies its recorded steps to the host. If the device
has room for them, `inverse_mass = LowRankMassAdaptation(; storage = KineticSamplers.Device())`
keeps them there. Use it when the arrays of a position are split over several processes.

[Warmup API](@ref) lists the rules and their settings. To change the order and lengths of the
stages, or to use the warmups of Stan, BlackJAX, nutpie or walnutpie, see
[Writing a warmup](@ref).

## Checking the result

The end of the warmup warns if the chains stopped moving, if the energy errors of MCLMC are too
large, or if the window that set the trajectory length was too short for the slowest directions.
A longer warmup is the usual remedy for the last one.

[`KineticSamplers.warmup_history`](@ref)`(adapter)` holds what the warmup tuned and when. MCLMC
has no accept step, so its draws are biased if the step size is too large where the chains are.
Check the energy errors while sampling too:

```julia
KineticSamplers.warmup_history(adapter)
KineticSamplers.check_energy(draws.stats, d)    # MCLMC: throws if the errors are too large
```

The check averages over all coordinates, so it can miss a bias in a few of them.

## Working between blocks

The warmup runs in blocks of steps. [`KineticSamplers.step_warmup!`](@ref) runs one, so a loop
can report progress with [`KineticSamplers.getstats`](@ref), or move the chains with another
sampler that leaves the target invariant:

```julia
using KineticSamplers: getparams, getstats, setparams!!, step_warmup!, warmup_done

while !warmup_done(adapter)
    step_warmup!(rngs, adapter, state, ℓ)
    @info "warmup" getstats(adapter)
    Θ′ = my_move(copy(getparams(state)))    # d × K
    setparams!!(ℓ, state, Θ′)
end
kernel = warmup!(rngs, adapter, state, ℓ)    # the kernel of the finished warmup
```

## Recording the warmup

The draws of the warmup are not kept unless you ask for them with `record`:

```julia
using KineticSamplers: Host, RecordPositions, recorded

record = (; positions = RecordPositions(; storage = Host()))
adapter = init_adaptation(rngs, ℓ, kernel, Adaptation(75_000), state; record)
kernel = warmup!(rngs, adapter, state, ℓ)
recorded(adapter)[end].positions    # d × steps × K of the last stage
```

## Saving and resuming

Save the state, the adapter and the generators together. A resumed warmup gives the same result
as one that was not interrupted. `target` is a [`KineticSamplers.Target`](@ref), which is
`Target(ℓ)` without Reactant:

```julia
using KineticSamplers: restore_generator!, saved_generator, to_backend, to_host
using Serialization: deserialize, serialize

while !warmup_done(adapter)
    step_warmup!(rngs, adapter, state, target)
    getstats(adapter).block % 50 == 0 || continue
    saved = (to_host(state), to_host(adapter), map(saved_generator, rngs))
    # Write, then rename, so that "warmup.jls" is never partly written.
    serialize("warmup.jls.tmp", saved)
    mv("warmup.jls.tmp", "warmup.jls"; force = true)
end

# In a new process, with generators of the same types:
host_state, host_adapter, generators = deserialize("warmup.jls")
foreach(restore_generator!, rngs, generators)
state = to_backend(target, host_state, host_state.θ)
adapter = to_backend(target, host_adapter, state)
kernel = warmup!(rngs, adapter, state, target)
```

If the positions are split over several devices, pass positions placed as those given to `init`
in place of `host_state.θ`. The restored state is laid out like them, and the restored adapter
like the state.

[How the warmup works](@ref) describes the schedule and the rules in detail.
