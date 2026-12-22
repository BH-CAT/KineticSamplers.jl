# API

```@meta
CurrentModule = KineticSamplers
```

## Algorithms

```@docs
AbstractKineticAlgorithm
AbstractIsokinetic
WALNUTS
UTurnCriterion
GeneralizedUTurn
EndpointUTurn
StepSelection
DeterministicSelection
RandomizedSelection
WalnutsDynamics
EuclideanDynamics
IsokineticDynamics
MAMS
MCLMC
IsokineticIntegrator
Leapfrog
McLachlan
BAOAB
MAMSRefresh
FullRefresh
LangevinRefresh
```

## Stepping

```@docs
step!
getparams
setparams!!
init_adaptation
step_warmup!
warmup!
warmup_done
warmup_check
getstats
warmup_history
recorded
to_host
to_backend
saved_generator
restore_generator!
restored_generator
SavedDeviceRNG
```

## Running

```@docs
KineticKernel
init
run!
run
kernel_step
parameters
WalnutsState
IsokineticState
warmup
replay_failure
```

## Adaptation

```@docs
WalnutsAdaptation
IsokineticAdaptation
TrajectoryRule
FixedTrajectory
AutocorrelationTrajectory
TrajectoryTuner
fit_trajectory_length!!
PooledAdaptation
```

### Inverse mass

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

### Step size

```@docs
StepSizeTuner
tune!!
adapted_step_size
DualAveraging
walnutpie_step_size_rule
EnergyNewton
```

### Tuners

```@docs
tuner
recording
fit!!
restart!!
adapted
restarts
online
StepSize
MicroSteps
```

## Parameters

```@docs
WalnutsParams
IsokineticParams
LowRankInverseMass
```

## Recording

```@docs
RecordPositions
RecordGradients
RecordStats
RecordMoments
Recording
storage
Device
Host
init_buffer
init_buffers
record!
start_buffer!
steps_buffer
record_step!
```

## Diagnostics

```@docs
check_energy
energy_statistics
BiasCheck
measure_bias
tune_step_size
```

### The phase of the curvature cap

```@docs
mode_phase_for_bias
mode_variance_factor
harmonic_step_map
```

## Targets

```@docs
Target
backend_rngs
batch_chains
has_hessian_vector_product
logdensity_and_hessian_vector_product
```
