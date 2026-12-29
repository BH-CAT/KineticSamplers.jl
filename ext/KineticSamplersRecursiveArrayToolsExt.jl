module KineticSamplersRecursiveArrayToolsExt

using KineticSamplers: KineticSamplers
using RecursiveArrayTools: ArrayPartition, NamedArrayPartition

struct PartitionLayout end

struct NamedPartitionLayout{N <: NamedTuple}
    names_to_indices::N
end

KineticSamplers.arrays(x::ArrayPartition) = x.x
KineticSamplers.array_layout(::ArrayPartition) = PartitionLayout()
KineticSamplers.from_arrays(::PartitionLayout, xs) = ArrayPartition(xs...)

KineticSamplers.arrays(x::NamedArrayPartition) = ArrayPartition(x).x
KineticSamplers.array_layout(x::NamedArrayPartition) =
    NamedPartitionLayout(getfield(x, :names_to_indices))
KineticSamplers.from_arrays(layout::NamedPartitionLayout, xs) =
    NamedArrayPartition(ArrayPartition(xs...), layout.names_to_indices)

end
