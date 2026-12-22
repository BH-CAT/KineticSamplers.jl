module KineticSamplers

using ADTypes: AutoReactant
using Compat: @compat
using GPUArraysCore: @allowscalar
using LinearAlgebra: LinearAlgebra, SymTridiagonal, dot, eigmax, norm, svd
using LogDensityProblems: LogDensityOrder, capabilities, dimension, logdensity_and_gradient,
    logdensity_gradient_and_hessian
using Optimisers: Optimisers
using Random: AbstractRNG, Xoshiro, randn!
using ReactantCore: @trace, promote_to_traced, within_compile

@compat public AbstractKineticAlgorithm, AbstractIsokinetic, WALNUTS, MAMS, MCLMC
@compat public UTurnCriterion, GeneralizedUTurn, EndpointUTurn
@compat public StepSelection, DeterministicSelection, RandomizedSelection
@compat public WalnutsDynamics, EuclideanDynamics, IsokineticDynamics
@compat public IsokineticIntegrator, Leapfrog, McLachlan, BAOAB
@compat public MAMSRefresh, FullRefresh, LangevinRefresh
@compat public WalnutsAdaptation, IsokineticAdaptation, PooledAdaptation
@compat public TrajectoryRule, FixedTrajectory, AutocorrelationTrajectory
@compat public DiagonalMassAdaptation, LowRankMassAdaptation, HistoryMassAdaptation,
    init_inverse_mass, fit_inverse_mass!!, fitted_mass, fit_trajectory_length, recorders,
    InverseMassTuner, TrajectoryTuner, fit_trajectory_length!!,
    HostMassAdaptation, HostMassStore, StiffDirections
@compat public DualAveraging, walnutpie_step_size_rule, EnergyNewton, StepSizeTuner, tune!!, adapted_step_size
@compat public tuner, recording, fit!!, restart!!, adapted, restarts, online, StepSize, MicroSteps,
    step_size_statistic
@compat public WalnutsParams, IsokineticParams, LowRankInverseMass, KineticKernel
@compat public WalnutsState, IsokineticState
@compat public init, run, run!, parameters, warmup, refit!, replay_failure
@compat public check_energy, energy_statistics, BiasCheck, measure_bias, tune_step_size
@compat public init_buffer, init_buffers, record!, start_buffer!, storage, Device, Host, steps_buffer,
    record_step!, RecordPositions, RecordGradients, RecordStats, RecordMoments, Recording
@compat public metropolis_adjusted, stepping_style, OnePieceStep, LoopedStep,
    start_step, may_advance, advancing, advance_step, finish_step, info_vectors,
    draws_per_step, draw_momentum, draw_direction, draw_uniform
@compat public step!, step_single!, init_adaptation, step_warmup!, warmup!, warmup_done,
    warmup_check, step_size_target, kernel_params, getparams, getstats, setparams!!, warmup_history, recorded,
    to_host, to_backend
@compat public saved_generator, restore_generator!, restored_generator, SavedDeviceRNG
@compat public Target, backend_rngs, batch_chains, has_hessian_vector_product,
    logdensity_and_hessian_vector_product

include("draws.jl")
include("step_size.jl")
include("inverse_mass.jl")
include("samplers.jl")
include("kernel.jl")
include("isokinetic.jl")
include("sampling.jl")
include("chains.jl")
include("target.jl")
include("batch_means.jl")
include("recorders.jl")
include("recording.jl")
include("stiff_directions.jl")
include("low_rank_adaptation.jl")
include("history_adaptation.jl")
include("adaptation.jl")
include("host_adaptation.jl")
include("isokinetic_adaptation.jl")
include("curvature.jl")
include("pooled_adaptation.jl")
include("interface.jl")
include("tuners.jl")
include("bias_check.jl")

end
