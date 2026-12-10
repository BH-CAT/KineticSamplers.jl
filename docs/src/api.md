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
KineticSampler
KineticState
initialize
step
step!
step_warmup
warmup_done
getparams
getstats
setparams!!
setparameters!!
warmup_history
to_host
to_backend
saved_generator
restore_generator!
restored_generator
SavedDeviceRNG
RecordPositions
NoPositions
```

## Running

```@docs
init
init_chains
init_trace
advance!
run
kernel_step
parameters
chain
WalnutsState
IsokineticState
Chains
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
PooledAdaptation
```

### Inverse mass

```@docs
DiagonalMassAdaptation
LowRankMassAdaptation
HistoryMassAdaptation
HostMassAdaptation
HostMassStore
refit!
StiffDirections
```

### Step size

```@docs
DualAveraging
walnutpie_step_size_rule
EnergyNewton
```

## Parameters

```@docs
WalnutsParameters
IsokineticParameters
LowRankInverseMass
```

## Diagnostics

```@docs
check_energy
energy_statistics
BiasCheck
measure_bias
tune_step_size
RecordMoments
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
