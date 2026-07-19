# simulation.jl performance fix

## What was wrong

`@code_warntype` (see `diagnose.jl`) confirmed four classic type-stability /
allocation problems; every value in the hot loops was dynamically typed and
heap-boxed:

1. **Abstract struct fields.** `struct Particle; pos::Real; vel::Real; end`
   — `Real` is abstract, so each field is a heap-allocated box and every
   `p.pos` / `p.vel` access returns `::Real` (dynamic dispatch on all
   arithmetic). Two boxes per particle, per step: this alone accounts for
   most of the 22 M allocations.
2. **Non-`const` globals.** `damping` (used inside `step_all`) and
   `num_steps` were untyped globals; every use is a dynamic lookup with
   unknowable type, poisoning the arithmetic around it.
3. **Untyped containers.** `out = []` and `energies = []` are `Vector{Any}`,
   so every element is boxed; `step_all` also built a brand-new `Vector{Any}`
   (grown by `push!`) every step instead of updating in place.
4. **Type-unstable accumulator.** `e = 0` starts as `Int` and becomes
   `Float64` after the first `+=`; `@code_warntype` showed `e::Any` and
   `Body::Any` for `total_energy`.
5. **Work at top level.** The main loop ran in global scope on non-`const`
   globals (`global particles = ...`), so none of it could be specialized.

## What was changed

- `Particle{T<:Real}` with fields `pos::T, vel::T` — concrete, immutable,
  stored inline in `Vector{Particle{Float64}}` (no boxing at all).
- `num_steps` and `damping` made `const`.
- `total_energy` starts its accumulator at the correct zero
  (`zero(0.5 * one(T)^2 + abs(one(T)))`, i.e. `0.0` for `Float64`) so `e`
  has one concrete type throughout.
- `step_all` became `step_all!`, updating the particle vector in place
  (the struct is immutable, but the vector slot is overwritten) — zero
  allocations per step instead of a fresh `Vector{Any}`.
- The main loop moved into `simulate!`, which preallocates a concretely
  typed `energies` vector (`Vector{Float64}(undef, nsteps)`).

The computation is unchanged: same update formula, same summation order.
`benchmark.jl` runs both versions on identical seeded initial data and the
energy series are **bit-for-bit identical** (`e_orig == e_fix` is `true`).

## Before / after

Machine: Linux, Julia 1.12 (`/usr/bin/julia`). 1000 particles, 2000 steps.
Post-compilation timings from `benchmark.jl`:

|                | time      | allocations | memory      |
|----------------|-----------|-------------|-------------|
| original       | 0.959 s   | 22.02 M     | 398.6 MiB   |
| fixed          | 0.0036 s  | 6           | 31.4 KiB    |

~270x faster; allocations went from 22 million to 6 (the preallocated
energies vector plus the fresh particle vector, outside the hot loop).

The script's own `@time` output: 0.920 s / 22.06 M allocs (original) vs
0.034 s (fixed; 88% of that is one-time compilation of the top-level
`@time` block itself — the warm kernel time is the 0.0036 s above).

## Files

- `simulation.jl` — the fixed script (same printed output shape).
- `diagnose.jl` — `@code_warntype` on the original definitions.
- `benchmark.jl` — correctness check (bit-identical on same seed) and
  warm before/after timings.
