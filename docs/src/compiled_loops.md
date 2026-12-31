```@meta
CurrentModule = KineticSamplers
```

# Compiling a sampling loop

[`KineticSamplers.run!`](@ref) compiles and runs blocks of steps by itself. This page is for
programs that contain sampling steps and other work.

Sampling after the warmup runs [`KineticSamplers.step!`](@ref) inside a function compiled with
`Reactant.@compile`, with the log density itself, in the same program as other work such as a
move of the chains. Pass it the kernel the warmup returned, whose params are on the device, and
compile it after the warmup: the inverse mass of that kernel can have another type than the
starting kernel's.

```julia
using Reactant: Reactant, @trace

function iteration!(rngs, state, Θ′, kernel, ℓ)
    @trace track_numbers = false for _ in 1:100
        KineticSamplers.step!(rngs, state, ℓ, kernel)
    end
    KineticSamplers.setparams!!(ℓ, state, Θ′)
    return nothing
end
program = Reactant.@compile iteration!(rngs, state, Θ′, kernel, ℓ)
program(rngs, state, Θ′, kernel, ℓ)
```

The steps and the move write into the memory of `state`, which the program does not return, so
each call reuses its buffers.

Write such loops with `track_numbers = false`, as the package writes its own, and pass the log
density as an argument of the compiled function rather than reading it from a global. A loop
with `track_numbers = false` carries only traced values from one iteration to the next: a
number that changes inside the loop, such as a counter, must already be traced when the loop
starts, for example a `Reactant.ConcreteRNumber` argument. A plain Julia number is changed only
once, when the loop is traced, and no error is raised.

To record the steps of such a program, make the recorders' buffers with
[`KineticSamplers.init_buffers`](@ref) before compiling, pass them to the program, and call
[`KineticSamplers.record!`](@ref) after each step:

```julia
record = (; positions = KineticSamplers.RecordPositions(), stats = KineticSamplers.RecordStats())
buffers = KineticSamplers.init_buffers(record, state, kernel.alg, 10 * 100)
function iteration!(rngs, state, Θ′, kernel, ℓ, buffers, offset)
    @trace track_numbers = false for i in 1:100
        info = KineticSamplers.step!(rngs, state, ℓ, kernel)
        KineticSamplers.record!(record, buffers, offset + i, state, info)
    end
    KineticSamplers.setparams!!(ℓ, state, Θ′)
    return nothing
end
program = Reactant.@compile iteration!(rngs, state, Θ′, kernel, ℓ, buffers, Reactant.ConcreteRNumber(0))
for j in 1:10
    program(rngs, state, Θ′, kernel, ℓ, buffers, Reactant.ConcreteRNumber(100 * (j - 1)))
end
```

The buffers stay on the device and hold all the steps, whatever the recorders' storage. With
`track_numbers = false` the recorders' number settings, such as `thin`, are constants of the
program, and the offset, a traced number, lets one program record every call's steps.
