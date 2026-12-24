# Warmup API

```@meta
CurrentModule = KineticSamplers
```

## Driver

```@docs
Adaptation
refresh_chains!
```

## Rules and the older warmups

```@docs
WalnutsAdaptation
IsokineticAdaptation
TrajectoryRule
FixedTrajectory
AutocorrelationTrajectory
VarianceTrajectory
TrajectoryTuner
PooledAdaptation
```

## Inverse mass

```@docs
DiagonalMassAdaptation
LowRankMassAdaptation
HistoryMassAdaptation
HostMassAdaptation
HostMassStore
InverseMassTuner
refit!
StiffDirections
```

## Step size

```@docs
StepSizeTuner
tune!!
adapted_step_size
DualAveraging
walnutpie_step_size_rule
EnergyNewton
```

## Tuners

```@docs
tuner
recording
fit!!
restart!!
adapted
restarts
online
report
fits
StepSize
CurvatureCap
MicroSteps
VarianceMass
```

## Schedule

```@docs
Segment
refit_stage
trajectory_windows
default_adaptation
```

