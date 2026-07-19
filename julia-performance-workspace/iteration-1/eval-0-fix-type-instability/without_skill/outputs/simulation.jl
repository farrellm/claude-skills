# Toy particle simulation: drift + damping, track mean total energy.
const num_steps = 2000
const damping = 0.99

struct Particle{T<:Real}
    pos::T
    vel::T
end

function total_energy(particles)
    e = 0.0
    for p in particles
        e += 0.5 * p.vel^2 + abs(p.pos)
    end
    e
end

function step_all!(particles, damping)
    for i in eachindex(particles)
        p = particles[i]
        particles[i] = Particle(p.pos + 0.01 * p.vel, p.vel * damping)
    end
    particles
end

function simulate!(particles, num_steps, damping)
    energies = Vector{Float64}(undef, num_steps)
    for step in 1:num_steps
        step_all!(particles, damping)
        energies[step] = total_energy(particles)
    end
    energies
end

particles = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]
energies = simulate!(particles, num_steps, damping)
println("mean energy: ", sum(energies) / length(energies))
@time begin
    ps = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]
    simulate!(ps, num_steps, damping)
end
