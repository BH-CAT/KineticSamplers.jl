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
@compat public TrajectoryRule, AutocorrelationTrajectory, VarianceTrajectory
@compat public DiagonalMassAdaptation, LowRankMassAdaptation,
    init_inverse_mass, fit_inverse_mass!!, fitted_mass, fit_trajectory_length, recorders,
    InverseMassTuner, TrajectoryTuner,
    HessianConditioning
@compat public DualAveraging, walnutpie_step_size_rule, EnergyNewton, StepSizeTuner, tune!!
@compat public tuner, recording, fit!!, restart!!, adapted, restarts, online, report, fits, StepSize, MicroSteps,
    step_size_statistic, VarianceMass, CurvatureCap
@compat public Segment, refit_stage, trajectory_windows,
    default_adaptation, Adaptation, refresh_chains!
@compat public WalnutsParams, IsokineticParams, LowRankInverseMass, KineticKernel
@compat public AbstractKineticState, WalnutsState, IsokineticState, AbstractKineticAdapter
@compat public init, run!
@compat public check_energy, energy_statistics, BiasCheck, measure_bias, tune_step_size
@compat public init_buffer, init_buffers, record!, start_buffer!, storage, Device, Host, steps_buffer,
    record_step!, RecordPositions, RecordGradients, RecordStats, RecordMoments, Recording
@compat public metropolis_adjusted, stepping_style, WholeStep, SplitStep,
    start_step, may_advance, advancing, advance_step, finish_step, info_prototype,
    draws_per_step, draw_momentum, draw_direction, draw_uniform
@compat public step!, step_single!, init_adaptation, step_warmup!, warmup!, warmup_done,
    warmup_check, step_size_target, getparams, getstats, setparams!!, warmup_history, recorded,
    to_host, to_backend
@compat public saved_generator, restore_generator!, restored_generator, SavedDeviceRNG
@compat public arrays, array_layout, from_arrays
@compat public Target, backend_rngs, has_hessian_vector_product,
    logdensity_and_hessian_vector_product

include("positions.jl")
include("draws.jl")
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
include("low_rank_fit.jl")
include("hessian_conditioning.jl")
include("curvature.jl")
include("step_size.jl")
include("tuners.jl")
include("mass.jl")
include("trajectory.jl")
include("schedule.jl")
include("warmup.jl")
include("bias_check.jl")

end
