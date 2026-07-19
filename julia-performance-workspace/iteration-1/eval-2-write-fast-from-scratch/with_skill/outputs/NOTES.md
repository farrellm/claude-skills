# rollstd — rolling sample standard deviation

## Approach

`rollstd(x::Vector{Float64}, w::Int)` computes the Bessel-corrected
(denominator `w - 1`) standard deviation of every length-`w` sliding
window in a **single O(n) pass** using the sliding-window Welford update.

The window state is its mean `m` and centered sum of squares `M2`.
Replacing the outgoing element `o` with the incoming element `n` is O(1):

```
m'  = m + (n - o)/w
M2' = M2 + (n - o) * ((n - m') + (o - m))
```

then `std = sqrt(max(M2, 0)/(w - 1))` (the clamp absorbs tiny negative
rounding residue on near-constant windows). The first window is seeded
with classic streaming Welford.

Why this formulation:

- **Complexity.** O(1) per output regardless of `w`, versus O(w) per
  window for the naive approach. Total work is independent of window
  size — confirmed by the benchmark (w = 20, 100, 5000 all run in the
  same time).
- **Numerical stability.** The textbook rolling-sum trick
  (`var = (Σx² − (Σx)²/w)/(w−1)`) suffers catastrophic cancellation when
  `|mean| ≫ std`. The Welford form works with centered quantities, so it
  stays accurate even on data offset by 1e6 (verified in the tests).
- **Performance hygiene** (per the Julia performance guidance): all work
  is inside a function with concrete argument types; the loop is
  type-stable (all-`Float64` state, `1/w` hoisted as `invw`); the only
  allocation is the pre-allocated output vector; `@inbounds` on the
  provably in-range indices. The loop carries a serial dependence
  (window state chains), so SIMD does not apply — O(1)/element with an
  allocation-free body is the right target, and at ~7–10 ns per element
  the pass is effectively memory-bandwidth/latency bound.

Input validation: requires `2 <= w <= length(x)` (a sample std of a
1-element window is undefined). Error messages use `lazy"..."` so the
happy path allocates nothing for them.

## Correctness

Checked element-wise (`rtol = 1e-8`, `atol = 1e-8`) against a naive
reference that calls `Statistics.std` on a view of each window:

| case | max abs err |
|---|---|
| randn, n=10_000, w=2 | 4.95e-11 |
| randn, n=10_000, w=97 | 2.44e-15 |
| randn, n=10_000, w=10_000 (one full-length window) | 0.0 |
| 1e6 + randn, n=10_000, w=250 (cancellation stress) | 1.23e-9 |
| constant vector, w=50 | 0.0 |
| trend + noise, n=20_000, w=500 | 2.15e-12 |

Note on the large-offset case: both the sliding update and the two-pass
reference accumulate rounding proportional to the data offset, so a few
units of `eps * |mean|` (≈ 1e-10 relative here) is the attainable
agreement — hence the 1e-8 tolerance.

## Measured performance (Julia 1.12, this machine)

`n = 10_000_000`, after warm-up:

| window w | time | allocations |
|---|---|---|
| 20 | 0.106 s (30% gc) | 3 allocs, 76.3 MiB (the output vector) |
| 100 | 0.074 s | 3 allocs, 76.3 MiB |
| 5000 | 0.077 s | 3 allocs, 76.3 MiB |

`@allocated` per call ≈ 80,003,064 bytes, vs 79,999,208 bytes for the
output vector itself — i.e. nothing beyond the result is allocated.
Time is flat in `w`, as expected for an O(n) algorithm; that is roughly
7.5 ns per element. For a latency-sensitive service the output vector
could also be passed in and reused (`rollstd!(out, x, w)` refactor) to
make the call fully allocation-free.

Head-to-head on n = 200_000, w = 100: naive 9.5 ms vs fast 1.3 ms
(≈ 7x at this small window; the gap grows linearly with `w`).

## Files

- `rollstd.jl` — implementation + correctness check + benchmark; run
  with `julia rollstd.jl`.
