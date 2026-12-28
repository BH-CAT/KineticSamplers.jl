# Warmup API

```@meta
CurrentModule = KineticSamplers
```

The warmup is described on the page [The warmup](@ref); the protocol for new rules and tuners
is on [Adding an algorithm](@ref).

## Driver

```@docs
Adaptation
```

## Schedule

```@docs
Segment
refit_stage
trajectory_windows
```

## Step size

```@docs
StepSize
DualAveraging
EnergyNewton
walnutpie_step_size_rule
CurvatureCap
CapRecord
MicroSteps
```

## Inverse mass

```@docs
LowRankMassAdaptation
HessianConditioning
DiagonalMassAdaptation
VarianceMass
```

## Trajectory length

```@docs
TrajectoryRule
AutocorrelationTrajectory
VarianceTrajectory
```
