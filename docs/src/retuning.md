```@meta
CurrentModule = KineticSamplers
```

# Retuning after a run

The fits of the warmup are functions that a run's own recorders can feed. This fits the inverse
mass and the trajectory length of an MCLMC or MAMS kernel again from a run of `n` steps in blocks
of `block`, whose draws remain valid draws of the kernel that made them:

```julia
using KineticSamplers: Adaptation, AutocorrelationTrajectory, IsokineticParams, KineticKernel,
    LowRankMassAdaptation, Segment, fit_inverse_mass!!, fit_trajectory_length, fitted_mass,
    getparams, init_adaptation, init_inverse_mass, recorders, run!, to_host, warmup!

(; alg) = kernel
params = to_host(kernel.params)
Θ = Array(getparams(state))
mass = LowRankMassAdaptation(; record_every = block, discard = 0)
trajectory = AutocorrelationTrajectory()
record = (; recorders(mass, alg, params, Θ)..., recorders(trajectory, alg, params, Θ)...)
out = run!(rngs, target, kernel, state, n; record, block)

fit = fit_inverse_mass!!(mass, target, out, init_inverse_mass(mass, target, params.inverse_mass))
(; trajectory_length) = fit_trajectory_length(trajectory, alg, out, params)
```

`target` is a [`KineticSamplers.Target`](@ref) or a log density. The rules' settings must be
those of the warmup where they set array sizes; the fit keeps the rank of the kernel's
[`LowRankInverseMass`](@ref). If the run has fewer than
`mass.min_draws` draws, `fit` holds the kernel's own inverse mass. The step size suits the old
inverse mass, so adapt it again at the new one, by a short warmup that adapts only the step size:

```julia
kernel = KineticKernel(
    alg, IsokineticParams(params; inverse_mass = fitted_mass(fit), trajectory_length)
)
adapt = Adaptation([Segment(5000, :step_size)]; block)
kernel = warmup!(rngs, init_adaptation(rngs, target, kernel, adapt, state), state, target)
```

For MCLMC this warmup also caps the step size by the curvature (see
[The curvature cap](@ref)). A [`KineticSamplers.StepSize`](@ref) tuner in a loop over `run!`
adapts the step size without the cap.
