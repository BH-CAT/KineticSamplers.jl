"""
    KineticSamplers.arrays(θ)

The arrays a position `θ` is made of, as a tuple: `(θ,)` for an ordinary array. A sampler acts
on one chain's position with array operations alone (broadcasting, `dot`, `sum`, `similar`,
`randn!`), but takes positions apart into their arrays to stack several chains along a trailing
dimension of each array, to batch the chains under Reactant, and to keep draws and trajectory
levels. Each array has at least one dimension.

A position type made of several arrays defines `arrays` together with
[`KineticSamplers.array_layout`](@ref) and [`KineticSamplers.from_arrays`](@ref). The
RecursiveArrayTools extension does this for `ArrayPartition` and `NamedArrayPartition`.
"""
arrays(θ::AbstractArray) = (θ,)

"""
    KineticSamplers.array_layout(θ)

What makes the position `θ` besides its [`KineticSamplers.arrays`](@ref), such as their names,
so that [`KineticSamplers.from_arrays`](@ref) can make a position like `θ` from other arrays.
It holds no arrays: Reactant's batching rejects traced values captured by the batched
function. An ordinary array has the layout `KineticSamplers.WholeArray()`.
"""
array_layout(::AbstractArray) = WholeArray()

"""
    KineticSamplers.from_arrays(layout, xs)

The position with the [`KineticSamplers.array_layout`](@ref) `layout` made of the arrays `xs`,
a tuple in the order of [`KineticSamplers.arrays`](@ref). The arrays may have other sizes than
those of the position `layout` came from, such as an added trailing dimension for chains.
"""
function from_arrays end

"""
    KineticSamplers.WholeArray()

The [`KineticSamplers.array_layout`](@ref) of a position that is one array.
"""
struct WholeArray end

# `x` with each of its array and number leaves replaced by `f` of it and of the leaves at the
# same place in `ys`, which have the structure of `x`. It rebuilds `x` level by level, so that
# inference holds for any number of leaves in all.
map_arrays(f::F, x::Number, ys...) where {F} = f(x, ys...)
map_arrays(f::F, x::AbstractArray, ys::Vararg{Any, N}) where {F, N} =
    map_layout(f, array_layout(x), x, ys...)
map_arrays(f::F, x::Union{Tuple, NamedTuple}, ys...) where {F} =
    map((vs...) -> map_arrays(f, vs...), x, ys...)
map_arrays(f::F, x, ys...) where {F} = isempty(leaves(x)) ? x :
    constructor(typeof(x))(map((vs...) -> map_arrays(f, vs...), fields(x), map(fields, ys)...)...)

map_layout(f::F, ::WholeArray, xs::Vararg{Any, N}) where {F, N} = f(xs...)
map_layout(f::F, layout, xs::Vararg{Any, N}) where {F, N} =
    from_arrays(layout, map((as...) -> map_arrays(f, as...), map(arrays, xs)...))

# An uninitialized array of element type `T` on the backend of the array `a`, with the axes
# `f(axes(a))`, where `f` reorders, drops or adds axes. The Reactant extension keeps the sharding
# of the dimensions taken from `a`.
similar_axes(f, a, T) = similar(a, T, f(axes(a)))

# The indices of the slices of the array `a` at `k` in its last dimension.
trailing_indices(a, k) = (ntuple(_ -> Colon(), ndims(a) - 1)..., k)

# The axis of the trailing dimension of the arrays of `x`, which stack chains, draws or
# levels, and a copy of the slices of `x` at the indices `k` of it.
trailing_axis(x) = (a = first(leaves(x)); axes(a, ndims(a)))
trailing_slice(x, k) = map_arrays(a -> a[trailing_indices(a, k)...], x)

chain_count(Θ) = length(trailing_axis(Θ))

# `dot` and `norm` of positions, array by array: LinearAlgebra's methods index a position made of
# several arrays one element at a time.
position_dot(x, y) = sum(map(dot, leaves(x), leaves(y)))
position_norm(x) = reduce(hypot, map(norm, leaves(x)))

# The sums and means of the stacked values `x` over the chains, their trailing dimension.
chain_sum(x) = map_arrays(a -> dropdims(sum(a; dims = ndims(a)); dims = ndims(a)), x)
chain_mean(x) = map_arrays(a -> a ./ chain_count(x), chain_sum(x))

# One number per chain, `x`, shaped to broadcast with the array `a` of the chains.
chain_row(x::AbstractArray{<:Any, 0}, a) = x
chain_row(x::AbstractVector, a) = reshape(x, ntuple(_ -> 1, ndims(a) - 1)..., length(x))

# Of one chain or several, by the log densities: the number of chains, and the dimension and an
# uninitialized position of one chain.
state_chains(state) = length(state.logp)
state_dimension(state) = sum(length, leaves(state.θ)) ÷ state_chains(state)
one_position(state) = one_position(state.θ, state.logp)
one_position(θ, ::AbstractArray{<:Any, 0}) = θ
one_position(Θ, ::AbstractVector) = map_arrays(a -> similar_axes(Base.front, a, eltype(a)), Θ)

# A host copy of the chains' positions, with a trailing chain dimension for one chain too.
host_positions(state) = map_arrays(a -> with_chains(Array(a), state.logp), state.θ)
with_chains(a, ::AbstractArray{<:Any, 0}) = reshape(a, size(a)..., 1)
with_chains(a, ::AbstractVector) = a

# `x` with its arrays on `backend` and its numbers on the host. An array or position moved
# there with the sizes of the position `like` is laid out on the devices as `like` is.
arrays_on(backend, x::Number, like) = x
arrays_on(backend, x::AbstractArray, like) = position_on(backend, x, like)
arrays_on(backend, x::Union{Tuple, NamedTuple}, like) = map(y -> arrays_on(backend, y, like), x)
arrays_on(backend, x, like) = isempty(leaves(x)) ? x :
    constructor(typeof(x))(map(y -> arrays_on(backend, y, like), fields(x))...)

# The Reactant extension adds the method of its backend.
position_on(::Nothing, x, like) = x
