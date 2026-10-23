module WalnutsReactantExt

using Reactant: ReactantRNG, TracedRNumber
using Walnuts: Walnuts

# Reactant's bit generator has no 1-bit type, so take the direction from the top bit of a UInt32.
Walnuts.draw_direction(rng::ReactantRNG) = rand(rng, UInt32) >= 0x80000000

Walnuts.draw_uniform(rng::ReactantRNG, ::Type{TracedRNumber{T}}) where {T} = rand(rng, T)

end
