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

"""
    walnutpie_adaptation(num_warmup=1000; kwargs...)

`WalnutsAdaptation` with walnutpie's settings: its decayed Adam per macro step, its diagonal
mass from every draw, and no opening.
"""
walnutpie_adaptation(num_warmup = 1000; kwargs...) = WalnutsAdaptation(
    num_warmup;
    step_size_rule = KineticSamplers.walnutpie_step_size_rule(), step_size_update = :macro_step,
    mass = KineticSamplers.DiagonalMassAdaptation(; skip_unmoved = false), opening = 0, kwargs...
)

function write_problem(
        io, mode, problem; initial_mass = problem.inv_mass,
        adapt = walnutpie_adaptation()
    )
    rule = adapt.step_size_rule
    println(io, mode, ' ', problem.target isa Funnel ? "funnel" : "gaussian")
    write_vector(io, problem.target isa Funnel ? Float64[] : problem.target.scales)
    write_vector(io, mode == "warmup" ? initial_mass : problem.inv_mass)
    write_vector(io, problem.θ0)
    (; max_depth, max_step_halvings, min_micro_steps, max_error) = problem.cfg
    println(
        io, join(
            map(
                repr, (
                    problem.step, max_depth, max_step_halvings, min_micro_steps,
                    max_error, problem.num_transitions, Int(problem.adapt),
                    adapt.target_accept, rule.rule.eta, rule.rule.beta...,
                    rule.rule.epsilon, rule.power,
                    adapt.mass.init_count, adapt.max_macro_steps_target,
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
    return map(driver_lines(driver, write_problem(IOBuffer(), "transition", problem))) do line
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

function run_walnutpie_warmup(driver, problem, initial_mass)
    d = length(problem.θ0)
    input = write_problem(IOBuffer(), "warmup", problem; initial_mass)
    return map(driver_lines(driver, input)) do line
        fields = split(line)
        values = parse.(Float64, fields[4:end])
        length(values) == 2d || error("malformed walnutpie output line: $line")
        (;
            step_size = parse(Float64, fields[1]), min_micro_steps = parse(Int, fields[2]),
            logp = parse(Float64, fields[3]), inv_mass = values[1:d], θ = values[(d + 1):end],
        )
    end
end

function run_reference_warmup(problem, initial_mass)
    draws = ScriptedDraws(problem.normals, problem.directions, problem.uniforms)
    alg = WALNUTS(;
        problem.cfg.max_error, problem.cfg.max_step_halvings, problem.cfg.max_depth,
        uturn = EndpointUTurn()
    )
    adapt = walnutpie_adaptation(; problem.cfg.min_micro_steps)
    astate = KineticSamplers.init(
        Xoshiro(0), problem.target, adapt, alg, problem.θ0; step_size = problem.step,
        inverse_mass = inv.(initial_mass)
    )
    return map(1:problem.num_transitions) do _
        inv_mass = KineticSamplers.parameters(adapt, astate).inverse_mass
        astate, _ = KineticSamplers.kernel_step(draws, problem.target, adapt, alg, astate)
        params = KineticSamplers.parameters(adapt, astate)
        (; params.step_size, params.min_micro_steps, astate.state.logp, inv_mass, astate.state.θ)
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
        @testset "warmup: $name" for (name, target, θ0, step) in problems
            problem = walnutpie_problem(target, θ0, step, cfg, 200; adapt = true, seed = 20261023)
            initial_mass = KineticSamplers.initial_mass(last(target(θ0)))
            expected = run_walnutpie_warmup(driver, problem, initial_mass)
            actual = run_reference_warmup(problem, initial_mass)
            @test length(actual) == length(expected) == problem.num_transitions
            # walnutpie scales the momentum by sqrt(1/M⁻¹) during warmup and by 1/sqrt(M⁻¹)
            # otherwise; on the funnel the rounding difference grows to ~1e-8 by iteration 200
            # and faster after that.
            pairs = zip(actual, expected)
            @test all(a.min_micro_steps == e.min_micro_steps for (a, e) in pairs)
            @test all(isapprox(a.step_size, e.step_size; rtol = 1.0e-6) for (a, e) in pairs)
            @test all(isapprox(a.inv_mass, e.inv_mass; rtol = 1.0e-6) for (a, e) in pairs)
            @test all(isapprox(a.logp, e.logp; rtol = 1.0e-6, atol = 1.0e-8) for (a, e) in pairs)
            @test all(isapprox(a.θ, e.θ; rtol = 1.0e-6, atol = 1.0e-8) for (a, e) in pairs)
        end
    end
end
