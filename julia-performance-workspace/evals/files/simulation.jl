# Toy particle simulation: drift + damping, track mean total energy.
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

particles = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]
energies = []
for step in 1:num_steps
    global particles = step_all(particles)
    push!(energies, total_energy(particles))
end
println("mean energy: ", sum(energies) / length(energies))
@time begin
    ps = [Particle(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]
    es = []
    for step in 1:num_steps
        global ps = step_all(ps)
        push!(es, total_energy(ps))
    end
end
