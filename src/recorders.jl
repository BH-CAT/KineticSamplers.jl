"""
    KineticSamplers.Device()

The storage of a recorder whose buffer stays on the chains' backend (the device under
Reactant) for the whole of a [`KineticSamplers.run!`](@ref): the buffer has room for all the
call's steps, and `run!` returns it as it is. See [`KineticSamplers.storage`](@ref).
"""
struct Device end

"""
    KineticSamplers.Host(; discard = 0)

The storage of a recorder whose buffer has room for one block: after each block,
[`KineticSamplers.run!`](@ref) copies it into a host buffer of all the call's steps, made by
[`KineticSamplers.init_buffer`](@ref) on a host copy of the state, along the one dimension of
each array that grows with the capacity, and returns the host buffer. Each array of the buffer
must have such a dimension. [`KineticSamplers.start_buffer!`](@ref) runs at the start of every
block. See [`KineticSamplers.storage`](@ref).

Of `m` blocks, the oldest `⌊discard m⌋` are left out of the result. A
[`KineticSamplers.Recording`](@ref) or a warmup phase frees them as it goes, so `discard = 0.5`
keeps the newer half of the steps in about half the memory.
"""
struct Host
    discard::Float64
    function Host(discard)
        0 <= discard < 1 || throw(ArgumentError("discard must be in [0, 1), got $discard"))
        return new(discard)
    end
end

Host(; discard = 0) = Host(discard)

"""
    DeviceBlocks(discard)

The storage of a recorder like [`KineticSamplers.Host`](@ref)`(; discard)` in a
[`KineticSamplers.Recording`](@ref), whose blocks are kept on the chains' backend.
"""
struct DeviceBlocks
    discard::Float64
end

# How many of the oldest of `blocks` blocks a recorder's result leaves out, by its storage.
discarded_blocks(storage, blocks) = 0
discarded_blocks(storage::Union{Host, DeviceBlocks}, blocks) = floor(Int, storage.discard * blocks)

"""
    KineticSamplers.storage(recorder)

Where [`KineticSamplers.run!`](@ref) keeps the buffer of `recorder`: [`KineticSamplers.Device`](@ref)`()`,
the default, or [`KineticSamplers.Host`](@ref)`()`. The built-in recorders return their `storage`
keyword.
"""
storage(recorder) = Device()

"""
    KineticSamplers.init_buffer(recorder, state, info, capacity)

The buffer `recorder` records `capacity` steps of the chains of `state` into, on the backend of
`state`: a struct, tuple or named tuple of arrays, or an array. `info` holds arrays and numbers
of the types and shapes of a step's `info` (see [`KineticSamplers.step!`](@ref)), whose values
are unspecified. A recorder defines a method, together with [`KineticSamplers.record!`](@ref).
The buffer starts as the recorder's first step expects it, for instance sums at zero.
[`KineticSamplers.steps_buffer`](@ref) makes an array with a steps dimension for one chain or
`K` chains alike.
"""
function init_buffer end

"""
    KineticSamplers.record!(recorder, buffer, i, state, info)
    KineticSamplers.record!(record::NamedTuple, buffers, i, state, info)

Records step `i` (in `1:capacity` of [`KineticSamplers.init_buffer`](@ref)) of the chains,
which are at `state` after the step with `info`, into `buffer`. Inside a block compiled with
Reactant it traces: `i` is a traced number, and the recorder follows the rules of code that
Reactant traces, as a log density does. Array settings of the recorder are arguments of the
compiled block; its other settings are constants of the program. Returns `nothing`.
[`KineticSamplers.record_step!`](@ref) writes a value into an array from
[`KineticSamplers.steps_buffer`](@ref).

A named tuple of recorders records step `i` with each of them into its buffer in `buffers`,
the named tuple of [`KineticSamplers.init_buffers`](@ref).
"""
function record! end

function record!(record::NamedTuple, buffers, i, state, info)
    foreach((r, b) -> record!(r, b, i, state, info), record, buffers)
    return nothing
end

"""
    KineticSamplers.start_buffer!(recorder, buffer)

Prepares `buffer` for a new block, for a recorder with [`KineticSamplers.Host`](@ref)`()`
storage, before the block's first [`KineticSamplers.record!`](@ref); traced like `record!`. By
default it does nothing, as for a buffer that every block overwrites; sums restart at zero.
"""
start_buffer!(recorder, buffer) = nothing

"""
    KineticSamplers.steps_buffer([eltype_of,] x, state, capacity)

An uninitialized array on the backend of `state` for `capacity` steps of a value `x` of the
chains of `state`, or for a position `x` such an array per array of `x`, made into a position
like `x` (see [`KineticSamplers.arrays`](@ref)): `axes(x)..., capacity` for one chain, and for
`K` chains, whose values have a trailing chain dimension, that dimension after the steps. For
one chain, `x` may be a number or an array; [`KineticSamplers.record_step!`](@ref) writes into
it. Each array's element type is `eltype_of(v)` of the array or number `v` of `x` it stores,
by default `eltype(v)`.
"""
steps_buffer(x, state, capacity) = steps_buffer(eltype, x, state, capacity)
steps_buffer(eltype_of, x, state, capacity) = map_arrays(x) do v
    steps = Base.OneTo(capacity)
    similar_axes(axs -> steps_axes(axs, state.logp, steps), steps_template(v, state), eltype_of(v))
end

# The array whose layout the steps of the value `v` of the chains of `state` take: a number is
# laid out like the log densities.
steps_template(v::Number, state) = state.logp
steps_template(v, state) = v

steps_axes(axs, ::AbstractArray{<:Any, 0}, steps) = (axs..., steps)
steps_axes(axs, ::AbstractVector, steps) = (Base.front(axs)..., steps, last(axs))

"""
    KineticSamplers.record_step!(buffer, i, x, state)

Writes the value `x` of the chains of `state` as step `i` of `buffer`, from
[`KineticSamplers.steps_buffer`](@ref).
"""
record_step!(buffer, i, x, state) =
    foreach((b, v) -> write_step!(b, i, v, state.logp), leaves(buffer), leaves(x))

write_step!(buffer::AbstractVector, i, x, ::AbstractArray{<:Any, 0}) =
    @allowscalar buffer[i] = scalar_leaf(x)
write_step!(buffer, i, x, ::AbstractArray{<:Any, 0}) = buffer[trailing_indices(buffer, i)...] = x
write_step!(buffer, i, x, ::AbstractVector) =
    buffer[ntuple(_ -> Colon(), ndims(buffer) - 2)..., i, :] = x

# Step `i` of thinning by `thin`: every step writes, the last of each `thin` steps last.
thinned_step(i, thin) = (i - 1) ÷ thin + 1

function thinned_capacity(thin, capacity)
    capacity % thin == 0 ||
        throw(ArgumentError("the steps $capacity are not a multiple of the thinning $thin"))
    return capacity ÷ thin
end

"""
    KineticSamplers.RecordPositions(; thin = 1, storage = KineticSamplers.Device())

Records the chains' positions every `thin` steps: `d × m`, or `d × m × K` for `K` chains,
with `m` the steps divided by `thin`, which must divide them. A position made of several
arrays (see [`KineticSamplers.arrays`](@ref)) is recorded as a position like it whose arrays
have these dimensions after their own.
"""
struct RecordPositions{S}
    thin::Int
    storage::S
end

function RecordPositions(; thin = 1, storage = Device())
    thin >= 1 || throw(ArgumentError("the thinning must be positive, got $thin"))
    return RecordPositions(thin, storage)
end

init_buffer(recorder::RecordPositions, state, info, capacity) =
    steps_buffer(state.θ, state, thinned_capacity(recorder.thin, capacity))

function record!(recorder::RecordPositions, buffer, i, state, info)
    record_step!(buffer, thinned_step(i, recorder.thin), state.θ, state)
    return nothing
end

"""
    KineticSamplers.RecordGradients(; thin = 1, storage = KineticSamplers.Device())

Records the gradients of the log density at the chains' positions (`state.grad`) every
`thin` steps, as [`KineticSamplers.RecordPositions`](@ref) records the positions: `d × m`, or
`d × m × K` for `K` chains.
"""
struct RecordGradients{S}
    thin::Int
    storage::S
end

function RecordGradients(; thin = 1, storage = Device())
    thin >= 1 || throw(ArgumentError("the thinning must be positive, got $thin"))
    return RecordGradients(thin, storage)
end

init_buffer(recorder::RecordGradients, state, info, capacity) =
    steps_buffer(state.grad, state, thinned_capacity(recorder.thin, capacity))

function record!(recorder::RecordGradients, buffer, i, state, info)
    record_step!(buffer, thinned_step(i, recorder.thin), state.grad, state)
    return nothing
end

"""
    KineticSamplers.RecordStats(; thin = 1, storage = KineticSamplers.Device())

Records every `thin` steps the chains' log densities as `logp` and each field of the step's
`info` under its name, in a named tuple of arrays from
[`KineticSamplers.steps_buffer`](@ref): a number per chain becomes `m`, or `m × K` for `K`
chains, with `m` the steps divided by `thin`.
"""
struct RecordStats{S}
    thin::Int
    storage::S
end

function RecordStats(; thin = 1, storage = Device())
    thin >= 1 || throw(ArgumentError("the thinning must be positive, got $thin"))
    return RecordStats(thin, storage)
end

stats(state, info) = (; logp = state.logp, info...)

function init_buffer(recorder::RecordStats, state, info, capacity)
    m = thinned_capacity(recorder.thin, capacity)
    return map(x -> steps_buffer(x, state, m), stats(state, info))
end

function record!(recorder::RecordStats, buffer, i, state, info)
    j = thinned_step(i, recorder.thin)
    values = stats(state, info)
    map(value_eltype, values) == map(value_eltype, buffer) || throw(
        ArgumentError(
            "the info of a step, $(map(value_eltype, values)), does not match its columns from " *
                "KineticSamplers.info_prototype, $(map(value_eltype, buffer))"
        )
    )
    foreach((b, x) -> record_step!(b, j, x, state), buffer, values)
    return nothing
end

"""
    KineticSamplers.RecordMoments(; center = nothing, storage = KineticSamplers.Device())

Records the sums over the steps of the chains' positions minus `center` (one position, a vector
of length `d` for vector positions, or `nothing` for none) as `sums` and of their squares as
`square_sums`, both like the chains' positions: `d`, or `d × K` for `K` chains, with the number
of steps summed as `steps`, one per chain. A center near the
chains keeps the square sums from losing precision to large means. The sums have no steps
dimension, so the storage cannot be [`KineticSamplers.Host`](@ref)`()`.
"""
struct RecordMoments{C, S}
    center::C
    storage::S
end

RecordMoments(; center = nothing, storage = Device()) = RecordMoments(center, storage)

init_buffer(recorder::RecordMoments, state, info, capacity) = (;
    moments_buffer(state.θ)...,
    steps = fill!(similar(state.logp, Int), 0),
)

function record!(recorder::RecordMoments, buffer, i, state, info)
    add_moments!(buffer, centered(state.θ, recorder.center))
    buffer.steps .+= 1
    return nothing
end

moments_buffer(like) = (; sums = zeros_like(like), square_sums = zeros_like(like))
zeros_like(x) = map_arrays(a -> fill!(similar(a), 0), x)

add_moments!(buffer, Y) =
    foreach(leaves(buffer.sums), leaves(buffer.square_sums), leaves(Y)) do sums, square_sums, y
    sums .+= y
    square_sums .+= y .^ 2
end

centered(Y, ::Nothing) = Y
centered(Y, center) = map_arrays((y, c) -> y .- c, Y, center)

"""
    MonitoredMoments(center, inverse_mass, storage)

Records the sums over the steps of the chains' monitored coordinates (see
`monitored_coordinates`) under `inverse_mass`, minus `center` (the coordinates of one chain or
`nothing`), as `sums` and of their squares as `square_sums`, each with a trailing chain
dimension. Its result, from
[`KineticSamplers.run!`](@ref) or a [`KineticSamplers.Recording`](@ref), also holds
`inverse_mass`, on the host.
"""
struct MonitoredMoments{C, M, S}
    center::C
    inverse_mass::M
    storage::S
end

init_buffer(recorder::MonitoredMoments, state, info, capacity) =
    moments_buffer(monitored_like(recorder.inverse_mass, state.θ, state.logp))

# An uninitialized array or position for the monitored coordinates of the chains at `Θ`.
function monitored_like(inverse_mass::LowRankInverseMass, Θ, logp)
    a = first(leaves(Θ))
    projections = similar_axes(_ -> (axes(inverse_mass.vals, 1), axes(logp, 1)), a, eltype(a))
    return (; coordinates = monitored_like(inverse_mass.stds, Θ, logp), projections)
end
monitored_like(::AbstractVector, Θ, ::AbstractVector) = map_arrays(similar, Θ)
monitored_like(::AbstractVector, θ, logp::AbstractArray{<:Any, 0}) =
    map_arrays(x -> chains_field(x, logp), θ)

record!(recorder::MonitoredMoments, buffer, i, state, info) = add_moments!(
    buffer, centered(monitored_coordinates(recorder.inverse_mass, state.θ), recorder.center)
)

start_buffer!(recorder::Union{RecordMoments, MonitoredMoments}, buffer) =
    foreach(x -> fill!(x, 0), leaves(buffer))

"""
    Batched()

The storage of a [`MonitoredMoments`](@ref) recorder whose buffer holds the sums of one block,
started afresh each block: the warmup and [`KineticSamplers.run!`](@ref) add them to a
`BatchMeans` on the host, the recorder's result `batches`.
"""
struct Batched end

keep_host!(kept::BatchMeans, buffer) =
    add_block!(kept, float_copy(buffer.sums), float_copy(buffer.square_sums))
float_copy(x) = map_arrays(a -> convert(Array{Float64}, Array(a)), x)

"""
    WindowCoordinates(rows, inverse_mass, storage)

Records the coordinates `rows` of the positions as `coordinates`, rows × steps × chains,
and their projections on the directions of `inverse_mass` as `projections`, directions × steps ×
chains (none for a diagonal `inverse_mass`). `rows` holds the linear indices into one chain's
position, or for a position made of several arrays a tuple of those into each array (see
`rows_by_array`), whose coordinates follow one another. Its result, from
[`KineticSamplers.run!`](@ref) or a [`KineticSamplers.Recording`](@ref), also holds
`inverse_mass`, on the host.
"""
struct WindowCoordinates{R, M, S}
    rows::R
    inverse_mass::M
    storage::S
end

# The coordinates `rows` of one chain, counted through the arrays of the chains `Θ` in order,
# as a tuple of the rows of each array.
function rows_by_array(Θ, rows)
    lengths = map(a -> length(a) ÷ chain_count(Θ), leaves(Θ))
    return map((n, stop) -> filter(in(1:n), rows .- (stop - n)), lengths, cumsum(lengths))
end

function init_buffer(recorder::WindowCoordinates, state, info, capacity)
    a = first(leaves(state.θ))
    window(n) = similar_axes(_ -> map(Base.OneTo, (n, capacity, state_chains(state))), a, eltype(a))
    return (;
        coordinates = window(sum(length, leaves(recorder.rows))),
        projections = window(direction_count(recorder.inverse_mass)),
    )
end

function record!(recorder::WindowCoordinates, buffer, i, state, info)
    K = state_chains(state)
    stop = 0
    for (a, rows) in zip(leaves(state.θ), leaves(recorder.rows))
        # Reactant cannot index with an empty vector.
        isempty(rows) && continue
        written = (stop + 1):(stop + length(rows))
        buffer.coordinates[written, i, :] = reshape(a, :, K)[rows, :]
        stop = last(written)
    end
    record_projections!(buffer.projections, i, recorder.inverse_mass, state.θ, K)
    return nothing
end

record_projections!(buffer, i, inverse_mass::AbstractVector, Θ, K) = nothing
record_projections!(buffer, i, inverse_mass::LowRankInverseMass, Θ, K) =
    buffer[:, i, :] = reshape(monitored_coordinates(inverse_mass, Θ).projections, :, K)

direction_count(inverse_mass::AbstractVector) = 0
direction_count(inverse_mass::LowRankInverseMass) = length(inverse_mass.vals)

storage(
    recorder::Union{
        RecordPositions, RecordGradients, RecordStats, RecordMoments, MonitoredMoments,
        WindowCoordinates,
    }
) = recorder.storage

"""
    monitored_coordinates(inverse_mass, Θ)

The positions `Θ` scaled by the standard deviations of `inverse_mass`, and for a
[`LowRankInverseMass`](@ref) the named tuple of these, `coordinates`, and of their coordinates
along its directions, `projections` (directions × chains).
"""
monitored_coordinates(inverse_mass::AbstractVector, Θ) =
    map_arrays((a, m) -> a ./ sqrt.(m), Θ, inverse_mass)
function monitored_coordinates(inverse_mass::LowRankInverseMass, Θ)
    Z = map_arrays((a, s) -> a ./ s, Θ, inverse_mass.stds)
    return (; coordinates = Z, projections = direction_coordinates(inverse_mass.vecs, Z))
end

# A recorder's settings split into its arrays, which compiled blocks take as arguments, and
# a skeleton of the rest, which they hold as constants.
settings_arrays(x::AbstractArray) = (x,)
settings_arrays(x) = isstructtype(typeof(x)) && !(x isa Number) ? arrays_of(fields(x)) : ()
arrays_of(t::Tuple) =
    isempty(t) ? () : (settings_arrays(first(t))..., arrays_of(Base.tail(t))...)

settings_skeleton(x::AbstractArray) = Leaf()
settings_skeleton(x::Union{Tuple, NamedTuple}) = map(settings_skeleton, x)
settings_skeleton(x) = isempty(settings_arrays(x)) ? x :
    Rebuilt{constructor(typeof(x))}(map(settings_skeleton, fields(x)))

with_settings(skeleton, arrays) = first(rebuild(skeleton, Tuple(arrays)))

# `record` with `f` of each of its array settings.
map_settings(f, record) = with_settings(settings_skeleton(record), map(f, settings_arrays(record)))

# `record` with its array settings on `backend`, those like a position of the chains of `state`
# laid out as the chains are.
settings_on(backend, record, state) =
    map_settings(x -> position_on(backend, x, one_position(state)), record)

"""
    KineticSamplers.run!(rng, ℓ, kernel::KineticKernel, state, n;
                         record = (; positions = RecordPositions(), stats = RecordStats()),
                         block = n, recording = nothing)
    KineticSamplers.run!(rngs::AbstractVector, ℓ, kernel::KineticKernel, state, n; record, block,
                         recording)

`n` transitions of [`KineticSamplers.step!`](@ref) from `state`, one chain or `K` chains as
for `step!`, written into the memory of `state`. Returns a named tuple with the keys of
`record`, a named tuple of recorders, each holding what its recorder recorded (see
[`KineticSamplers.init_buffer`](@ref) and [`KineticSamplers.record!`](@ref)) in fresh
memory, so that a `record` reused in another call starts empty. With the default, `positions`
is `d × n` (`d × n × K`) and `stats` holds `logp` and the `info` fields, `n` (`n × K`) each.

The steps run in blocks of `block`, which must divide `n`. `ℓ` is a log density or a
[`KineticSamplers.Target`](@ref); with a Reactant target each block is one program, compiled
on its first call and kept in the target, `state` is on the device, and a recorder's buffer
stays on the device or is copied to the host after each block, as its
[`KineticSamplers.storage`](@ref) says. A [`KineticSamplers.Recording`](@ref) passed as
`recording`, or each of a tuple of them, also records every step and keeps what it recorded in
earlier calls. The recorders of a fit rule (see [`KineticSamplers.recorders`](@ref)) record here as
in the warmup when `block` is the warmup's block length.
"""
function run!(
        rngs, ℓ, kernel::KineticKernel, state, n::Integer;
        record = (; positions = RecordPositions(), stats = RecordStats()), block = n,
        recording = nothing
    )
    block > 0 && n % block == 0 ||
        throw(ArgumentError("the steps $n are not a multiple of the block $block"))
    target = as_target(ℓ)
    (; backend) = target
    rngs = chain_generators(backend, rngs)
    record = map(for_run, settings_on(backend, record, state))
    kernel = KineticKernel(
        kernel.alg, to_backend(backend, arrays_on(backend, kernel.params, one_position(state)))
    )
    info = chains_info(kernel.alg, state)
    blocks = n ÷ block
    buffers = map(r -> init_buffer(r, state, info, block_capacity(storage(r), n, block)), record)
    discarded = map(r -> discarded_blocks(storage(r), blocks), record)
    host = map(record, buffers, discarded) do r, b, m
        host_buffer(storage(r), r, b, state, info, n - m * block, block)
    end
    dims = map((b, h, m) -> steps_dimensions(b, h, blocks - m), buffers, host, discarded)
    recordings = as_recordings(recording)
    foreach(r -> start_recording!(r, backend, kernel.alg, state, block), recordings)
    kept = map(r -> r.recorders, recordings)
    kept_buffers = map(r -> r.buffers, recordings)
    for b in 1:blocks
        run_block!(
            rngs, state, target, kernel, (; record, kept), (; record = buffers, kept = kept_buffers),
            (b - 1) * block, block
        )
        foreach(buffers, host, dims, discarded) do x, h, k, m
            b > m && copy_block!(h, x, k, b - m)
        end
        foreach(keep_block!, recordings)
    end
    return map((r, b, h) -> recorder_result(r, run_result(b, h)), record, buffers, host)
end

run_result(buffer, ::Nothing) = buffer
run_result(buffer, host) = host

# `recorder` as `run!` runs it outside a recording.
for_run(recorder) = recorder

recorder_result(recorder, result) = result
# The projections of these recorders mean something only with the inverse mass they used.
recorder_result(recorder::Union{WindowCoordinates, MonitoredMoments}, result) =
    merge(named_result(result), (; inverse_mass = to_host(recorder.inverse_mass)))

named_result(result::NamedTuple) = result
named_result(batches::BatchMeans) = (; batches)

chain_generators(backend, rngs::AbstractVector) = backend_rngs(backend, rngs)
chain_generators(backend, rng) = only(backend_rngs(backend, [rng]))

# A recorder's buffer as stored: for all the call's steps on the device, or for one block.
block_capacity(::Device, n, block) = n
block_capacity(storage, n, block) = block

block_step(::Device, offset, i) = offset + i
block_step(storage, offset, i) = i

# Runs before the steps of a block.
start_block!(::Device, recorder, buffer) = nothing
start_block!(storage, recorder, buffer) = start_buffer!(recorder, buffer)


# Where `run!` keeps on the host the blocks of a recorder's buffer `buffer` for `n` steps run in
# blocks of `block`: nothing for `Device()`, a buffer of all the steps for `Host()` and batch means
# for `Batched()`.
host_buffer(storage, recorder, buffer, state, info, n, block) = nothing
host_buffer(::Host, recorder, buffer, state, info, n, block) =
    init_buffer(map_settings(to_host, recorder), to_host(state), to_host(info), n)
host_buffer(::Batched, recorder, buffer, state, info, n, block) =
    kept_blocks(Batched(), buffer, block)

steps_dimensions(buffer, ::Union{Nothing, BatchMeans}, blocks) = nothing
steps_dimensions(buffer, host, blocks) =
    map((b, h) -> steps_dimension(b, h, blocks), leaves(buffer), leaves(host))

# The dimension of the host array `h` that holds `blocks` blocks of `b`, or `nothing` for `b`.
function steps_dimension(b, h, blocks)
    k = findall(map(!=, size(b), size(h)))
    blocks == 1 && isempty(k) && return nothing
    length(k) == 1 && size(h, only(k)) == blocks * size(b, only(k)) && return only(k)
    throw(
        ArgumentError(
            "a recorder with Host() storage needs a steps dimension in each array of its " *
                "buffer: an array of size $(size(b)) per block and $(size(h)) in all"
        )
    )
end

copy_block!(::Nothing, buffer, dims, b) = nothing
copy_block!(host::BatchMeans, buffer, dims, b) = keep_host!(host, buffer)
copy_block!(host, buffer, dims, b) =
    foreach((h, x, k) -> copy_leaf!(h, x, k, b), leaves(host), leaves(buffer), dims)

copy_leaf!(h, x, ::Nothing, b) = copyto!(h, host_leaf(x))
function copy_leaf!(h, x, k, b)
    steps = (b - 1) * size(x, k) .+ axes(x, k)
    return copyto!(view(h, ntuple(j -> j == k ? steps : Colon(), ndims(h))...), host_leaf(x))
end

"""
    run_block!(rngs, state, target, kernel, record, buffers, offset, block)

`block` transitions of the chains of `state`, written into its memory, each recorded by the
recorders of `record` into `buffers` at the step after `offset` for [`Device`](@ref) storage and
at the step of the block otherwise. With a Reactant target, one compiled program.
"""
run_block!(rngs, state, target::Target{<:Any, Nothing}, kernel, record, buffers, offset, block) =
    block_steps!(rngs, state, target.ℓ, kernel, record, buffers, offset, block)

function block_steps!(rngs, state, ℓ, kernel, record, buffers, offset, block)
    start_all!(record, buffers)
    i = traced(0)
    @trace track_numbers = false while i < block
        i += 1
        info = step!(rngs, state, ℓ, kernel)
        record_all!(record, buffers, offset, i, state, info)
    end
    return nothing
end

# A tuple or named tuple in `record` is a set of recorders, recorded as one.
start_all!(record, buffers) = foreach(start_one!, values(record), values(buffers))
start_one!(r, b) = start_block!(storage(r), r, b)
start_one!(r::Union{Tuple, NamedTuple}, b) = start_all!(r, b)

record_all!(record, buffers, offset, i, state, info) =
    foreach((r, b) -> record_one!(r, b, offset, i, state, info), record, buffers)
record_one!(r, b, offset, i, state, info) =
    record!(r, b, block_step(storage(r), offset, i), state, info)
record_one!(r::Union{Tuple, NamedTuple}, b, offset, i, state, info) =
    record_all!(r, b, offset, i, state, info)

"""
    KineticSamplers.init_buffers(record, state, alg, capacity)

The buffers of the recorders of the named tuple `record` for `capacity` steps of the chains of
`state` with the algorithm `alg`: a named tuple with the keys of `record`, from
[`KineticSamplers.init_buffer`](@ref) with the `info` of a step of `alg`, on the backend of
`state` whatever the recorders' [`KineticSamplers.storage`](@ref). A loop of
[`KineticSamplers.step!`](@ref) records step `i` with [`KineticSamplers.record!`](@ref):

```julia
buffers = KineticSamplers.init_buffers(record, state, kernel.alg, n)
for i in 1:n
    info = KineticSamplers.step!(rngs, state, ℓ, kernel)
    KineticSamplers.record!(record, buffers, i, state, info)
end
```
"""
function init_buffers(record, state, alg, capacity)
    info = chains_info(alg, state)
    return map(r -> init_buffer(r, state, info, capacity), record)
end
