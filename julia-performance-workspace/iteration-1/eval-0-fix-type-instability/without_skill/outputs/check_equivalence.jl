# Verify the optimized code computes the same mean energy as the original,
# by feeding both implementations the *same* initial particles (seeded RNG).
using Random

const NSTEPS = 2000
const DAMP = 0.99

# --- original implementation (verbatim semantics) ---
module Old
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
    function run(init, nsteps)
        particles = [Particle(p[1], p[2]) for p in init]
        energies = []
        for step in 1:nsteps
            particles = step_all(particles)
            push!(energies, total_energy(particles))
        end
        sum(energies) / length(energies)
    end
end

# --- optimized implementation (same as simulation.jl) ---
module New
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
    function run(init, nsteps, damping)
        particles = [Particle(p[1], p[2]) for p in init]
        energies = simulate!(particles, nsteps, damping)
        sum(energies) / length(energies)
    end
end

Random.seed!(42)
init = [(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]

# Per-step energies: must be bitwise identical (same computation).
po = [Old.Particle(p[1], p[2]) for p in init]
eo = []
for s in 1:NSTEPS
    global po = Old.step_all(po)
    push!(eo, Old.total_energy(po))
end
pn = [New.Particle(p[1], p[2]) for p in init]
en = New.simulate!(pn, NSTEPS, DAMP)
allsame = all(eo[i] === en[i] for i in 1:NSTEPS)
println("all ", NSTEPS, " per-step energies bitwise equal: ", allsame)
allsame || error("per-step energies differ!")

# Final mean: Base.sum reassociates (SIMD) on Vector{Float64} but not on
# Vector{Any}, so the reduction may differ by 1 ulp. Same computation.
m_old = sum(eo) / length(eo)
m_new = sum(en) / length(en)
println("old mean energy: ", m_old)
println("new mean energy: ", m_new)
println("difference (ulps): ", abs(m_new - m_old) / eps(m_old))
abs(m_new - m_old) <= 2 * eps(m_old) || error("means differ by more than reduction-order noise!")
