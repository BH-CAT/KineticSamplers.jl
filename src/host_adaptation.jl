"""
    HostMassAdaptation(history::HistoryMassAdaptation)

The adaptation of `history` with its store of draws and its fits on the host, between runs of
[`KineticSamplers.run`](@ref). A run samples with a fixed inverse mass, and its trace adds, for
each iteration, the draw's gradient (`grads`, one column per iteration), whether the draw moved
away from the start of its orbit (`kept`), and the warmup iteration it belongs to
(`iteration`, from 0; it restarts at 0 when the opening ends). [`refit!`](@ref) then passes the
run's draws to a [`HostMassStore`](@ref) and fits as `history` would. Every fit must fall on
the last iteration of a run, and the store's arrays and the fit (with the stiff directions'
Hessian-vector products) live on the host.
"""
struct HostMassAdaptation{H <: HistoryMassAdaptation}
    history::H
end

"""
    HostMassState(inverse_mass)

The state of a [`HostMassAdaptation`](@ref) within a run: the current inverse mass.
"""
struct HostMassState{L}
    inverse_mass::L
end

scheduled_mass(hm::HostMassAdaptation, num_warmup) =
    HostMassAdaptation(scheduled_mass(hm.history, num_warmup))

fresh_mass(hm::HostMassAdaptation, θ, inverse_mass) =
    HostMassState(initial_low_rank(hm.history, inverse_mass, θ))

Base.copy(ms::HostMassState) = HostMassState(copy(ms.inverse_mass))

mass_estimate(ms::HostMassState) = ms.inverse_mass

mass_freeze_iteration(hm::HostMassAdaptation) = mass_freeze_iteration(hm.history)

observe_mass(::HostMassAdaptation, ms::HostMassState, iteration, θ, grad, kept) = ms

mass_vectors(mass, θ, indices) = (;)
mass_vectors(::HostMassAdaptation, θ, indices) = (;
    grads = similar(θ, (axes(θ, 1), indices)), kept = similar(θ, Bool, indices),
    iteration = similar(θ, Int, indices),
)

# What a run's trace records about the draw of warmup iteration `iteration`.
mass_info(mass, iteration, state, info) = (;)
mass_info(::HostMassAdaptation, iteration, state, info) =
    (; grads = state.grad, kept = moved(info), iteration)

"""
    HostMassStore(adapt::WalnutsAdaptation, astate)

The host side of the [`HostMassAdaptation`](@ref) `adapt.mass` for the adaptation state
`astate` (from [`KineticSamplers.init`](@ref), on the host): the stored draws, the fit inverse
mass and its stiff summary, and `next`, the warmup iteration of the next draw. It holds plain
arrays, so it can be serialized with the adaptation state.
"""
mutable struct HostMassStore{M <: HistoryMassState}
    mass::M
    next::Int
end

function HostMassStore(adapt, astate)
    hm = host_mass(adapt.mass)
    θ = Array(adaptation_state(astate).state.θ)
    inverse_mass = host_copy(current_inverse_mass(adaptation_state(astate)))
    return HostMassStore(fresh_mass(hm.history, θ, inverse_mass), 0)
end

host_mass(hm::HostMassAdaptation) = hm
host_mass(mass) = throw(ArgumentError("adapt.mass must be a HostMassAdaptation, got $mass"))

adaptation_state(os::OpeningState) = os.astate
adaptation_state(astate) = astate

host_copy(inverse_mass::LowRankInverseMass) = LowRankInverseMass(
    Array(inverse_mass.stds), Array(inverse_mass.vecs), Array(inverse_mass.vals)
)

"""
    KineticSamplers.refit!(store::HostMassStore, adapt::WalnutsAdaptation, astate, trace;
                           device=identity)

Passes the draws of a run's `trace` (see [`HostMassAdaptation`](@ref)) to `store`, fitting
when one is due, and returns `astate`, the state the run returned, with the new inverse mass
when a fit happened. Throws if a fit falls before the last
iteration of the run, or if the run does not continue the store.
"""
function refit!(store::HostMassStore, adapt, astate, trace; device = identity)
    ha = host_mass(adapt.mass).history
    iterations, kept = Array(trace.iteration), Array(trace.kept)
    check_continues(ha, store, iterations)
    positions, grads = Array(trace.positions), Array(trace.grads)
    fitted = false
    for j in eachindex(iterations, kept)
        draw = iterations[j]
        if draw == 0 && store.next != 0
            store.mass = fresh_mass(ha, positions[:, j], store.mass.inverse_mass)
        end
        store.mass = observe_mass(ha, store.mass, draw, positions[:, j], grads[:, j], kept[j])
        fitted |= fit_due(ha, draw + 1) & (sum(store.mass.records .> 0) >= ha.min_draws)
        store.next = draw + 1
    end
    fitted || return astate
    return with_store_mass(astate, store; device)
end

"""
Throws unless the warmup iterations `iterations` of a run continue `store` (or restart at 0)
and every fit due among them is due after the last.
"""
function check_continues(ha, store, iterations)
    next = store.next
    for j in eachindex(iterations)
        draw = iterations[j]
        draw == next || draw == 0 || throw(
            ArgumentError(
                "the run's draw from warmup iteration $draw does not continue the store, " *
                    "which expects iteration $next"
            )
        )
        next = draw + 1
        fit_due(ha, next) && j < lastindex(iterations) && throw(
            ArgumentError(
                "a fit is due after warmup iteration $next, inside the run; runs must end " *
                    "where KineticSamplers.fit_due(adapt.mass.history, iteration) holds, " *
                    "here iterations $(ha.first_fit):$(ha.early_every):$(ha.early_end) and " *
                    "$(ha.early_end):$(ha.late_every):$(ha.last_fit) below $(ha.num_warmup)"
            )
        )
    end
    return nothing
end

"""
    with_store_mass(astate, store::HostMassStore; device=identity)

`astate` with the inverse mass of `store`, moved by `device` (for example
`x -> Reactant.to_rarray(x)` for a compiled run).
"""
with_store_mass(os::OpeningState, store::HostMassStore; device = identity) =
    OpeningState(with_store_mass(os.astate, store; device), os.remaining)

with_store_mass(astate::WalnutsAdaptationState, store::HostMassStore; device = identity) =
    WalnutsAdaptationState(
    astate.state, astate.step_size, HostMassState(device(store.mass.inverse_mass)),
    astate.trajectory_size_total, astate.trajectory_count, astate.iteration
)
