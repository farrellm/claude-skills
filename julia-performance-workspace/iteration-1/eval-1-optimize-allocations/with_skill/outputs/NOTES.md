# signal.jl allocation optimization

Machine: Linux, Julia 1.12 (`/usr/bin/julia`). Measured with `bench.jl`
(`julia bench.jl`), which runs the original implementations (inlined
verbatim) against the optimized ones in `signal.jl` on identical seeded
inputs, after a warm-up call so compilation is excluded.

## Before / after

`moving_average` (n = 1,000,000, w = 50):

|            | time      | allocated  | allocations | GC time |
|------------|-----------|------------|-------------|---------|
| original   | 194.7 ms  | 486.0 MiB  | 1,999,933   | 46.8 %  |
| optimized  | 1.4 ms    | 7.63 MiB   | 3           | 0.0 %   |

`normalize_rows!` (2000 x 2000):

|            | time      | allocated  | allocations | GC time |
|------------|-----------|------------|-------------|---------|
| original   | 152.4 ms  | 153.3 MiB  | 30,000      | 27.0 %  |
| optimized  | 7.3 ms    | 0.031 MiB  | 4           | 0.0 %   |

Roughly 140x and 20x faster; allocation counts drop from millions/tens of
thousands to a constant handful, and GC time goes to zero — which was the
production complaint.

## What changed

### `moving_average`

Original: `x[i:i+w-1]` copies a fresh w-element window every iteration
(slices copy in Julia), and `push!` on an empty `Float64[]` repeatedly
regrows the result — about 2 allocations per output element, ~486 MiB of
garbage, and O(n*w) work.

Optimized:
- Pre-allocate the output once: `Vector{Float64}(undef, n)`.
- Replace the per-window `mean` with a running sum: add the entering
  point, subtract the leaving point, divide by `w`. O(n) instead of
  O(n*w), no window copies at all.
- The only remaining allocation is the returned result vector itself.

Same signature, same output length, same empty-result behavior for
`length(x) < w`.

### `normalize_rows!`

Original: `A[i, :]` copies the row, and each of the 2000 rows made four
such copies (`mean`, `std`, the read in the update, plus the broadcast
temporary) — 30,000 allocations, ~153 MiB. It also traversed the matrix
row-wise, against Julia's column-major layout.

Optimized: three column-major passes with two small per-row accumulator
vectors (`mu`, `ss`, 16 KiB each — the only allocations):
1. accumulate row sums -> per-row means,
2. accumulate squared deviations -> corrected std
   (`sqrt(ss / (n - 1))`, matching `Statistics.std`),
3. normalize in place: `A[i,j] = (A[i,j] - mu[i]) / ss[i]`.

Column-major inner loops make every memory access sequential, which is
where most of the additional speedup beyond allocation removal comes from.
Same signature, still in place, still returns `A`.

A fully zero-allocation variant (per-row scalar accumulators, no `mu`/`ss`
vectors) is possible but traverses the matrix row-wise with a 16 KiB
stride; the two 16 KiB vectors buy cache-friendly access and are noise
next to the 30.5 MiB matrix.

## Correctness

Results are identical up to floating-point noise (different but equally
valid summation orders: the running sum vs. per-window pairwise `mean`;
sequential accumulation vs. pairwise `mean`/`std`):

- `moving_average`  max abs deviation: 8.4e-15
- `normalize_rows!` max abs deviation: 7.5e-15

Edge cases checked against the original: empty input, `w > length(x)`,
`w == 1`, `w == length(x)`, and a small 2x2 matrix. `bench.jl` asserts all
of this on every run.

One structural change to the script: the trailing `main()` call is now
guarded by `if abspath(PROGRAM_FILE) == @__FILE__`, so `julia signal.jl`
behaves exactly as before but the file can also be `include`d (as
`bench.jl` does) without side effects.

## Files

- `signal.jl` — optimized code (same filename, same function signatures)
- `bench.jl`  — before/after measurement + correctness harness
- `NOTES.md`  — this file
