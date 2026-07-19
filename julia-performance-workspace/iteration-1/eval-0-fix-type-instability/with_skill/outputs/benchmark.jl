# Benchmark + correctness check: original algorithm vs. fixed algorithm.
# Both are run on IDENTICAL initial particle data (same seeded RNG draws),
# so the energy series must match bit-for-bit.
using Random

module Original
    const damping = 0.99   # const here only so the module compiles the same
                           # dynamic-global behavior is timed via a non-const alias below
    damping_dyn = 0.99     # non-const, like the original script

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
            push!(out, Particle(p.pos + 0.01 * p.vel, p.vel * damping_dyn))
        end
        out
    end

    function run(init)
        particles = [Particle(x, v) for (x, v) in init]
        es = Float64[]
        for _ in 1:2000
            particles = step_all(particles)
            push!(es, total_energy(particles))
        end
        es
    end
end

module Fixed
    const damping = 0.99

    struct Particle{T<:Real}
        pos::T
        vel::T
    end

    function total_energy(particles::Vector{Particle{T}}) where {T}
        e = zero(0.5 * one(T)^2 + abs(one(T)))
        for p in particles
            e += 0.5 * p.vel^2 + abs(p.pos)
        end
        e
    end

    function step_all!(particles)
        for i in eachindex(particles)
            p = particles[i]
            particles[i] = Particle(p.pos + 0.01 * p.vel, p.vel * damping)
        end
        particles
    end

    function run(init)
        particles = [Particle(x, v) for (x, v) in init]
        energies = Vector{typeof(total_energy(particles))}(undef, 2000)
        for step in 1:2000
            step_all!(particles)
            energies[step] = total_energy(particles)
        end
        energies
    end
end

Random.seed!(42)
init = [(2 * rand() - 1, 2 * rand() - 1) for _ in 1:1000]

# Warm up (compile), then check correctness.
e_orig = Original.run(init)
e_fix = Fixed.run(init)
println("bit-identical energy series: ", e_orig == e_fix)
println("mean energy original: ", sum(e_orig) / length(e_orig))
println("mean energy fixed:    ", sum(e_fix) / length(e_fix))

# Timed runs (post-compilation).
print("original:")
@time Original.run(init)
print("fixed:   ")
@time Fixed.run(init)
print("fixed:   ")
@time Fixed.run(init)
