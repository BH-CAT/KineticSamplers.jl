module WalnutsReactantExt

using Reactant: ReactantRNG, TracedRArray, TracedRNumber
using Walnuts: Walnuts

# Reactant's bit generator has no 1-bit type, so take the direction from the top bit of a UInt32.
Walnuts.draw_direction(rng::ReactantRNG) = rand(rng, UInt32) >= 0x80000000

Walnuts.draw_uniform(rng::ReactantRNG, ::Type{TracedRNumber{T}}) where {T} = rand(rng, T)

# Matrices created inside a compiled function are row-major, so levels are stored as rows to
# keep each one contiguous; see https://github.com/EnzymeAD/Reactant.jl/issues/3600.
Walnuts.level_stack(x::TracedRArray, T, levels) = similar(x, T, (levels, axes(x, 1)))
Walnuts.stack_level(stack::TracedRArray, k) = stack[k, :]
Walnuts.set_stack_level!(stack::TracedRArray, k, x) = (stack[k, :] = x; nothing)

end
