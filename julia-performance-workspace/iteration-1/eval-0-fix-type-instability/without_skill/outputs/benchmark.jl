# Warm timing of the optimized simulation loop (definitions from simulation.jl).
include_string(Main, join(readlines(joinpath(@__DIR__, "simulation.jl"))[1:33], "\n"))

ps = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]
simulate!(copy(ps), num_steps, damping)  # warm-up: compile everything
ps2 = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]
@time simulate!(ps2, num_steps, damping)
