# simulation.jl performance fix

## Symptom

`@time` on the original script: **0.897 s, 22.06 M allocations, 400.6 MiB**
for 2000 steps over 1000 particles. That allocation count is the classic
signature of type instability: the compiler couldn't infer concrete types,
so every arithmetic operation heap-boxed its result and went through
dynamic dispatch.

## What was wrong

Confirmed with `@code_warntype` (see `diagnose.jl`):

1. **`struct Particle` had abstractly typed fields** (`pos::Real`,
   `vel::Real`). `Real` is abstract, so each field is stored as a boxed
   pointer and every read of `p.pos` / `p.vel` dispatches dynamically.
   This one poisons everything downstream.
2. **`total_energy` initialized `e = 0`** (an `Int`) then added `Float64`s,
   making `e` a `Union{Int,Float64}` variable — and with boxed fields the
   whole body inferred as `Body::Any`.
3. **`step_all` accumulated into `out = []`**, a `Vector{Any}`, allocating
   a fresh untyped vector (with `push!` growth) every step, and read the
   **non-`const` global `damping`**, which inferred as `::Any` and forced
   dynamic dispatch on the multiply.
4. **The main loop ran at top level over non-`const` globals**
   (`particles`, `num_steps`, `energies = []`), so none of it could be
   specialized, and `energies` was another `Vector{Any}` boxing every
   `Float64` pushed into it.

## What changed

- `Particle` is now parametric: `struct Particle{T<:Real}; pos::T; vel::T; end`
  — concrete `Particle{Float64}` in practice, stored inline in the vector.
- `total_energy` starts from `e = 0.0`; it now infers `Body::Float64`.
- `step_all` became `step_all!(particles, damping)`: updates the vector in
  place (each particle depends only on itself), takes `damping` as an
  argument instead of reading a global. Zero allocations per step.
- The main loop moved into `simulate!(particles, num_steps, damping)`,
  which stores energies in a pre-allocated `Vector{Float64}(undef, num_steps)`.
- The script-level globals `num_steps` and `damping` are now `const`.

Verified with `@code_warntype`: no `Any`/`Union` in any of the three
functions; `@allocated` on warmed-up `step_all!` and `total_energy` is 0.

## Correctness

`check_equivalence.jl` runs the original implementation and the fixed one
from the *same* seeded initial particles: all 2000 per-step total energies
are **bitwise identical**. The printed mean differs by exactly 1 ulp
(~1e-13 relative) only because Base's `sum` uses SIMD reassociation on a
`Vector{Float64}` but not on the original's `Vector{Any}` — the simulation
computation itself is unchanged. (The original script is unseeded, so its
printed mean varies run to run far more than that anyway.)

## Before / after

| | time | allocations | memory |
|---|---|---|---|
| original (`@time` block, warm functions) | 0.897 s | 22.06 M | 400.6 MiB |
| fixed (`@time` block, incl. top-level compile) | 0.031 s | 38.7 k | 1.9 MiB |
| fixed hot loop only (`benchmark.jl`, warm) | **0.0036 s** | **3** | 15.7 KiB |

Simulation loop: **~250x faster**, allocations reduced from 22 million to
3 (the energies output vector). Measured on Julia 1.12, Linux.

## Files

- `simulation.jl` — the fixed script (same filename, same output format)
- `diagnose.jl` — `@code_warntype` diagnosis of the original
- `check_equivalence.jl` — seeded old-vs-new correctness check
- `benchmark.jl` — warm timing of the fixed simulation loop
