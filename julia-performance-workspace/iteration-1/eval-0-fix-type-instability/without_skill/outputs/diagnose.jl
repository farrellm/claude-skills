# Diagnosis of the original simulation.jl using @code_warntype.
using InteractiveUtils

damping = 0.99  # non-const global, as in the original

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
println("=== total_energy ==="); @code_warntype total_energy(particles)
println("\n=== step_all ==="); @code_warntype step_all(particles)
