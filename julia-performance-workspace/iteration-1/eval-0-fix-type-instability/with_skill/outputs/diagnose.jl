# Diagnosis script: show type instabilities in the ORIGINAL code.
# (Definitions copied from the original simulation.jl.)
using InteractiveUtils

num_steps = 2000
damping = 0.99

struct Particle
    pos::Real
    vel::Real
end

function total_energy(particles)
    e = 0
    for p in particles
        e += 0.5 * p.vel^2 + abs(p.pos)
    end
    e
end

function step_all(particles)
    out = []
    for p in particles
        push!(out, Particle(p.pos + 0.01 * p.vel, p.vel * damping))
    end
    out
end

particles = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:10]

println("=== @code_warntype total_energy ===")
@code_warntype total_energy(particles)
println()
println("=== @code_warntype step_all ===")
@code_warntype step_all(particles)
