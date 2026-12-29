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
AbstractKineticState
AbstractKineticAdapter
WalnutsState
IsokineticState
```

The warmup by [`Adaptation`](@ref), its schedule and rules are on the page [Warmup API](@ref).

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
has_hessian_vector_product
logdensity_and_hessian_vector_product
```
