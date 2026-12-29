"""
    build_walnutpie_driver(walnutpie_include; eigen_include="/usr/include/eigen3")

Compile `walnutpie/driver.cpp` against walnutpie's headers (the `include` directory of a
walnutpie checkout) and return the path of the executable.
"""
function build_walnutpie_driver(walnutpie_include; eigen_include = "/usr/include/eigen3")
    exe = joinpath(mktempdir(), "walnutpie_driver")
    source = joinpath(@__DIR__, "walnutpie", "driver.cpp")
    run(`g++ -std=c++20 -O2 -I$walnutpie_include -I$eigen_include $source -o $exe`)
    return exe
end

"""
    walnutpie_problem(target, θ0, step, cfg, num_transitions; adapt, seed)

A comparison problem: `target` is `DiagonalGaussian` or `Funnel`, run for `num_transitions`
transitions from `θ0` with unit mass and macro step size `step` (the initial step size when
`adapt` is true), with enough scripted draws for any tree up to `cfg.max_depth`.
"""
function walnutpie_problem(target, θ0, step, cfg, num_transitions; adapt, seed)
    rng = Xoshiro(seed)
    d = length(θ0)
    max_uniforms = num_transitions * (2^cfg.max_depth + cfg.max_depth)
    return (;
        target, θ0, inv_mass = ones(d), step, cfg, num_transitions, adapt,
        normals = randn(rng, d, num_transitions),
        directions = rand(rng, Bool, num_transitions * cfg.max_depth),
        uniforms = rand(rng, max_uniforms),
    )
end

function write_vector(io, v)
    print(io, length(v))
    for x in v
        print(io, ' ', repr(x))
    end
    return println(io)
end

# The driver reads walnutpie's step-size settings (its decayed Adam) and warmup settings with
# every problem.
function write_problem(io, problem; target_accept = 0.8, mass_init_count = 4.0, max_macro_steps_target = 15.0)
    rule = KineticSamplers.walnutpie_step_size_rule()
    println(io, "transition ", problem.target isa Funnel ? "funnel" : "gaussian")
    write_vector(io, problem.target isa Funnel ? Float64[] : problem.target.scales)
    write_vector(io, problem.inv_mass)
    write_vector(io, problem.θ0)
    (; max_depth, max_step_halvings, min_micro_steps, max_error) = problem.cfg
    println(
        io, join(
            map(
                repr, (
                    problem.step, max_depth, max_step_halvings, min_micro_steps,
                    max_error, problem.num_transitions, Int(problem.adapt),
                    target_accept, rule.rule.eta, rule.rule.beta...,
                    rule.rule.epsilon, rule.power, mass_init_count, max_macro_steps_target,
                )
            ), ' '
        )
    )
    write_vector(io, vec(problem.normals))
    write_vector(io, Int.(problem.directions))
    write_vector(io, problem.uniforms)
    return io
end

driver_lines(driver, input) =
    split(read(pipeline(`$driver`; stdin = IOBuffer(take!(input))), String), '\n'; keepempty = false)

function run_walnutpie(driver, problem)
    d = length(problem.θ0)
    return map(driver_lines(driver, write_problem(IOBuffer(), problem))) do line
        fields = split(line)
        num_alphas = parse(Int, fields[4])
        values = parse.(Float64, fields[5:end])
        length(values) == num_alphas + d || error("malformed walnutpie output line: $line")
        (;
            depth = parse(Int, fields[1]), logp = parse(Float64, fields[2]),
            step = parse(Float64, fields[3]), alphas = values[1:num_alphas],
            θ = values[(num_alphas + 1):end],
        )
    end
end

function run_reference(problem)
    draws = ScriptedDraws(problem.normals, problem.directions, problem.uniforms)
    θ = problem.θ0
    logp, grad = problem.target(θ)
    adam = StepSizeAdapter(problem.step, KineticSamplers.walnutpie_step_size_rule())
    return map(1:problem.num_transitions) do _
        step = problem.adapt ? KineticSamplers.step_size(adam) : problem.step
        alphas = Float64[]
        adapt = function (α)
            push!(alphas, α)
            problem.adapt && (adam = KineticSamplers.update(adam, α))
            return nothing
        end
        result = ReferenceWalnuts.transition(
            draws, problem.target, problem.inv_mass, step,
            problem.cfg, θ, grad, logp, adapt
        )
        θ, grad, logp = result.θ, result.grad, result.logp
        (; result.depth, logp, step, alphas, θ)
    end
end

@testset "agreement with walnutpie" begin
    walnutpie_include = get(ENV, "WALNUTPIE_INCLUDE", nothing)
    if walnutpie_include === nothing
        @info "Set WALNUTPIE_INCLUDE to the include directory of a walnutpie checkout to " *
            "compare with walnutpie."
        @test_skip "walnutpie comparison"
    else
        eigen_include = get(ENV, "EIGEN_INCLUDE", "/usr/include/eigen3")
        driver = build_walnutpie_driver(walnutpie_include; eigen_include)
        cfg = (;
            max_depth = 8, max_step_halvings = 5, min_micro_steps = 1, max_error = 0.5,
            uturn = :endpoint, min_depth = 0, step_selection = :deterministic,
        )
        problems = [
            (
                "Gaussian", DiagonalGaussian(collect(range(1.0, 10.0; length = 5))),
                fill(0.5, 5), 0.8,
            ),
            ("funnel", Funnel(5), [2.0, 0.1, -0.2, 0.3, 0.05], 0.4),
        ]
        @testset "$name, adapt = $adapt" for (name, target, θ0, step) in problems,
                adapt in (false, true)
            problem = walnutpie_problem(target, θ0, step, cfg, 200; adapt, seed = 20261022)
            expected = run_walnutpie(driver, problem)
            actual = run_reference(problem)
            @test length(actual) == length(expected) == problem.num_transitions
            for (a, e) in zip(actual, expected)
                @test a.depth == e.depth
                @test length(a.alphas) == length(e.alphas)
                @test a.alphas ≈ e.alphas rtol = 1.0e-8 atol = 1.0e-12
                @test a.step ≈ e.step rtol = 1.0e-10
                @test a.logp ≈ e.logp rtol = 1.0e-8 atol = 1.0e-10
                @test a.θ ≈ e.θ rtol = 1.0e-8 atol = 1.0e-10
            end
        end
    end
end
