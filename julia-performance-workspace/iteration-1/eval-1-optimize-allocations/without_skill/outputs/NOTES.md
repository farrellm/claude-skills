# Allocation optimization of signal.jl

Julia 1.12, measured with `bench.jl` in this directory (originals copied
verbatim into the harness, warm-up before timing, `@time` + `@allocated`).

## Changes

### `moving_average(x, w)`
- `x[i:i+w-1]` copied the window on every iteration (~950k slice copies)
  and `push!` repeatedly regrew the result vector.
- Now: preallocate `result = Vector{Float64}(undef, n)` and compute
  `mean(@view x[i:i+w-1])`. The view is not a copy, and `mean` over a view
  uses the same pairwise summation as over a slice, so the output is
  **bitwise identical** to the original.

### `normalize_rows!(A)`
- Each row did five row-sized allocations: `A[i, :]` copies for `mean`,
  `std`, and the update expression, plus the broadcast temporary and the
  `A[i, :] = ...` assignment path.
- Now: `row = @view A[i, :]` for `mean`/`std`, then an in-place scalar loop
  `A[i, j] = (A[i, j] - mu) / sigma`. Elementwise identical to
  `(row .- mu) / sigma`, so again bitwise identical output.

### Script structure
- `main()` is unchanged; its call is now guarded by
  `abspath(PROGRAM_FILE) == @__FILE__` so the file can be `include`d (e.g.
  by the benchmark) without side effects. `julia signal.jl` behaves as
  before. Function names and signatures are unchanged.

## Before / after

Correctness: `max |diff| = 0.0` for both functions (bitwise identical).

### moving_average (1,000,000 points, w = 50)
|            | time     | allocations              | GC time |
|------------|----------|--------------------------|---------|
| original   | 0.102 s  | 2.00 M allocs, 486 MiB   | 22%     |
| optimized  | 0.023 s  | 3 allocs, 7.6 MiB        | ~6%     |

`@allocated`: 509,649,880 B -> 7,999,688 B (**64x fewer bytes**; the
remaining 7.6 MiB is the returned result vector itself, which is
irreducible).

### normalize_rows! (2000 x 2000)
|            | time     | allocations              | GC time |
|------------|----------|--------------------------|---------|
| original   | 0.144 s  | 30.0 k allocs, 153 MiB   | 28%     |
| optimized  | 0.071 s  | 0 allocs, 0 B            | 0%      |

`@allocated`: 160,720,000 B -> **0 B** (fully allocation-free; it mutates
`A` in place as before).

## Files
- `signal.jl` — optimized code (drop-in replacement)
- `bench.jl` — correctness check + before/after measurements
- `NOTES.md` — this file
