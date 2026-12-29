"""
    KineticSamplers.Recording(recorders)

What the recorders of the named tuple `recorders` record over several calls of
[`KineticSamplers.run!`](@ref), each given the recording as its keyword `recording`; read it with
[`KineticSamplers.recorded`](@ref). [`KineticSamplers.recorders`](@ref) gives the recorders of a
mass or trajectory rule.

The first call sets the length of the blocks, which every later call must have, and the chains'
number, dimension and backend. A recorder with [`KineticSamplers.Host`](@ref)`()` storage has its
blocks appended on the host, less the oldest that its `discard` leaves out; one with
[`KineticSamplers.Device`](@ref)`()` storage accumulates over all the calls on the chains'
backend, so its buffer must not have a steps dimension (a sum or a maximum).
"""
mutable struct Recording
    # With their settings on the chains' backend once started.
    recorders::Any
    # The steps of a block (0 until started) and the steps per chain recorded.
    block::Int
    steps::Int
    # A block is kept when the steps recorded pass a multiple of `spacing`; `kept` counts the
    # blocks kept.
    spacing::Int
    kept::Int
    # The steps dimensions of the recorders' buffers (see `recording_dimensions`), their buffers
    # for a block and the copies kept of their blocks (see `kept_blocks`).
    dims::Any
    buffers::Any
    blocks::Any
end

Recording(recorders::NamedTuple) = spaced_recording(recorders, 1)

# A recording that keeps one block per `spacing` steps.
function spaced_recording(recorders::NamedTuple, spacing)
    spacing >= 1 || throw(ArgumentError("the spacing must be at least 1, got $spacing"))
    return Recording(recorders, 0, 0, spacing, 0, (;), (;), (;))
end

# The recordings that `run!` is given as its `recording`.
as_recordings(::Nothing) = ()
as_recordings(recording::Recording) = (recording,)
function as_recordings(recordings::Tuple{Vararg{Recording}})
    allunique(map(objectid, recordings)) ||
        throw(ArgumentError("a recording appears more than once in recording"))
    return recordings
end

# `recorder` as a recording of blocks of `n` steps runs it.
for_block(recorder, n) = recorder

# The steps per block that `recorder` records when it chooses its thinning by the block: a
# recording of it keeps blocks that many times further apart.
chosen_steps(recorder, n) = 1

# Makes the buffers of `recording` for blocks of `n` steps of `alg` from `state`, unless it has
# them.
function start_recording!(recording::Recording, backend, alg, state, n)
    if recording.block == 0
        recording.spacing *= maximum(r -> chosen_steps(r, n), recording.recorders; init = 1)
        record = map(r -> for_block(r, n), settings_on(backend, recording.recorders, state))
        info = chains_info(alg, state)
        recording.dims = recording_dimensions(record, state, info, n)
        recording.buffers = map(r -> init_buffer(r, state, info, n), record)
        recording.blocks = map((r, b) -> kept_blocks(storage(r), b, n), record, recording.buffers)
        recording.recorders, recording.block = record, n
    end
    recording.block == n || throw(
        ArgumentError("the recording holds blocks of $(recording.block) steps, got $n")
    )
    return recording
end

# The steps dimension of each array of the buffers of the recorders `record` for blocks of `n`
# steps of `state`.
function recording_dimensions(record, state, info, n)
    isempty(record) && return (;)
    state = rebuild_from(state, map(host_matrix, leaves(state)))
    info = to_host(info)
    dims = map(keys(record), values(record)) do name, recorder
        host = map_settings(to_host, recorder)
        one, two = (init_buffer(host, state, info, m) for m in (n, 2n))
        storage_dimensions(storage(recorder), name, one, two)
    end
    return NamedTuple{keys(record)}(dims)
end

storage_dimensions(::Union{Host, DeviceBlocks}, name, one, two) = steps_dimensions(one, two, 2)
storage_dimensions(::Batched, name, one, two) = nothing
function storage_dimensions(::Device, name, one, two)
    map(size, leaves(one)) == map(size, leaves(two)) || throw(
        ArgumentError(
            "the recorder $name has Device() storage, which accumulates over the blocks of a " *
                "recording or warmup phase, but its buffer has a steps dimension: pass " *
                "storage = Host()"
        )
    )
    return nothing
end

# What a recording keeps of the blocks of `buffer` (of `n` steps), by the recorder's storage:
# nothing for `Device()`, copies on the host for `Host()` and on the chains' backend for
# `DeviceBlocks`, and batch means for `Batched()`.
kept_blocks(::Device, buffer, n) = nothing
kept_blocks(::Host, buffer, n) = typeof(to_host(buffer))[]
kept_blocks(::DeviceBlocks, buffer, n) = typeof(buffer)[]
kept_blocks(::Batched, buffer, n) = BatchMeans(n, float_copy(buffer.sums))

keep!(storage, kept, buffer) = keep_host!(kept, buffer)
keep!(::DeviceBlocks, kept, buffer) = push!(kept, map_arrays(copy, buffer))

keep_host!(::Nothing, buffer) = nothing
keep_host!(kept::AbstractVector, buffer) = push!(kept, to_host(buffer))

# Counts the block that the buffers hold, and keeps it if the spacing selects it.
function keep_block!(recording::Recording)
    (; block, spacing) = recording
    recording.steps += block
    keeps_block(recording.steps, block, spacing) || return recording
    recording.kept += 1
    foreach(recording.recorders, recording.buffers, recording.blocks) do recorder, buffer, kept
        keep!(storage(recorder), kept, buffer)
        drop_blocks!(kept, storage(recorder), recording.kept)
    end
    return recording
end

# Whether the block ending at `steps` passes a multiple of `spacing`.
keeps_block(steps, block, spacing) = steps ÷ spacing > (steps - block) ÷ spacing

# Drops from `kept` those of the first `blocks` blocks that the result leaves out.
drop_blocks!(kept, storage, blocks) = nothing
function drop_blocks!(kept, storage::Union{Host, DeviceBlocks}, blocks)
    while length(kept) > blocks - discarded_blocks(storage, blocks)
        release!(popfirst!(kept))
    end
    return nothing
end

# Releases the device memory of the blocks of `recording`, which nothing may read afterward.
release_blocks!(::Nothing) = nothing
function release_blocks!(recording::Recording)
    foreach(recording.recorders, recording.blocks) do recorder, kept
        release_kept!(storage(recorder), kept)
    end
    return nothing
end

release_kept!(storage, kept) = nothing
release_kept!(::DeviceBlocks, kept) = foreach(release!, kept)

"""
    KineticSamplers.recorded(recording::Recording)

The results of the recorders of `recording` so far: a named tuple with the keys of its
recorders, as [`KineticSamplers.run!`](@ref) returns for one call. The results are copies.
"""
function recorded(recording::Recording)
    recording.steps > 0 || throw(ArgumentError("no run! has recorded into the recording"))
    return map(
        (r, buffer, kept, dims) -> recorder_result(r, stored_result(buffer, kept, dims)),
        recording.recorders, recording.buffers, recording.blocks, recording.dims
    )
end

stored_result(buffer, ::Nothing, dims) = rebuild_from(buffer, map(copy, leaves(buffer)))
stored_result(buffer, kept::BatchMeans, dims) = kept
function stored_result(buffer, kept, dims)
    arrays = map((x, k) -> blocks_array(x, k, length(kept)), leaves(buffer), dims)
    result = rebuild_from(buffer, arrays)
    foreach((b, x) -> copy_block!(result, x, dims, b), eachindex(kept), kept)
    return result
end

# A host array for `blocks` blocks of the array `x` along its steps dimension `k`.
blocks_array(x, ::Nothing, blocks) = Array{eltype(x)}(undef, size(x))
blocks_array(x, k, blocks) =
    Array{eltype(x)}(undef, ntuple(j -> j == k ? blocks * size(x, j) : size(x, j), ndims(x)))

to_host(recording::Recording) = with_buffers(
    (x, buffer) -> to_host(x), recording, map_settings(to_host, recording.recorders),
    map(to_host, recording.buffers)
)

# The host copy `recording` on `backend`, laid out on the devices as a recording started from the
# chains of `state`, whose steps give infos like `info`.
function recording_on(backend, recording::Recording, state, info)
    recorders = settings_on(backend, recording.recorders, state)
    buffers = map(recorders[keys(recording.buffers)], recording.buffers) do recorder, buffer
        position_on(backend, buffer, init_buffer(recorder, state, info, recording.block))
    end
    return with_buffers((x, buffer) -> position_on(backend, x, buffer), recording, recorders, buffers)
end

# `recording` with the recorders `recorders`, the buffers `buffers`, none if it has not started,
# and each block `x` that it keeps on the chains' backend replaced by `move(x, buffer)`.
function with_buffers(move, recording::Recording, recorders, buffers)
    (; block, steps, spacing, kept, dims) = recording
    blocks = map(recorders[keys(buffers)], buffers, recording.blocks) do recorder, buffer, held
        storage(recorder) isa DeviceBlocks ? typeof(buffer)[move(x, buffer) for x in held] : held
    end
    return Recording(recorders, block, steps, spacing, kept, dims, buffers, blocks)
end

# A host matrix of the size and element type of the device or host matrix `x`.
host_matrix(x) = Array{eltype(x)}(undef, size(x))
