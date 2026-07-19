# Memory and Arrays

Read this when the code is type-stable but still allocates too much, or
when array traversal itself is the bottleneck.

## Pre-allocation and in-place APIs

Design hot paths so the caller owns the memory:

```julia
function xinc!(ret::AbstractVector{T}, x::T) where T   # in-place kernel
    ret[1] = x; ret[2] = x + 1; ret[3] = x + 2
    return nothing
end

function loopinc()
    y = 0
    ret = Vector{Int}(undef, 3)     # allocated ONCE
    for i in 1:10^7
        xinc!(ret, i)
        y += ret[2]
    end
    y
end
```

Conventions: mutating functions take the destination first and end in `!`
(`mul!`, `copyto!`, `fill!`, `map!`). `out .= expr` broadcasts in place.
`similar(A)` allocates a matching uninitialized array. For repeated small
results, consider returning a `Tuple`/`NamedTuple`/StaticArray instead of
a `Vector` — those live on the stack.

## Broadcast fusion — and when to unfuse

Dotted operations fuse into a single loop with no temporaries:

```julia
y .= 3 .* x.^2 .+ 5 .* x        # one pass, zero allocations
@. y = 3x^2 + 5x                # same, via the @. macro
```

But fusion recomputes shared sub-expressions. If a broadcast expands a
small array along a large dimension, or a subexpression is reused, hoist
it:

```julia
# d is length-n, x is n×m: sqrt.(d) would be recomputed m times if fused
s = sqrt.(d)        # materialize once (or: @views via let-block)
x .= x ./ s         # then fuse the cheap part
```

Rule of thumb: fuse everything by default; unfuse (materialize) a
sub-expression when it is expensive AND reused/broadcast against a larger
shape.

## Views vs. copies

`A[2:end, :]` in an expression **copies**. When you only read the slice,
wrap in `view`/`@views`:

```julia
s = sum(@view A[2:end, j])
@views f(A[:, i], B[j, :])      # applies to every slice in the expression
```

But copying is not always bad. A `view` with an irregular index vector
(`view(A, inds, inds)`) has non-contiguous, cache-hostile access; if the
data is accessed many times (e.g., fed to a matmul), an explicit copy
into a contiguous array often wins despite the allocation. Measure both
when the index pattern is irregular and reused.

## Column-major order

Julia stores arrays column-major: `A[i, j]` and `A[i+1, j]` are adjacent
in memory. Getting this wrong costs an order of magnitude on large
arrays.

- Innermost loop over the **first** index:
  `for j in axes(A,2), i in axes(A,1)` — remember that in the compact
  `for a, b` syntax the *last* range is the innermost loop.
- Prefer writing whole columns (`out[:, i] = x`) over rows
  (`out[i, :] = x`).
- `eachindex(A)` gives the fastest iteration order for any array type and
  enables bounds-check elision; `for i in eachindex(A)` beats
  `for i in 1:length(A)` and also works for non-1-based arrays.

## StaticArrays.jl for small fixed sizes

For vectors/matrices whose size is small (roughly < 100 elements) and
known at compile time — 2D/3D points, small Jacobians, RGB values —
`SVector`/`SMatrix` put the size in the type. Operations unroll, stay on
the stack, and allocate nothing:

```julia
using StaticArrays
v = SVector(1.0, 2.0, 3.0)
w = 2v + cross(v, SVector(0.0, 0.0, 1.0))   # zero heap allocations
```

Arrays *of* SVectors (`Vector{SVector{3,Float64}}`) store the data inline
— a great layout for particle/point-cloud code. Use `MVector` only for
local scratch; don't store `MVector`s.

## Growing arrays

`push!`/`append!` amortize their reallocation and are fine for building
results of unknown length — often better than a fancy incremental scheme.
When the final size *is* known, `sizehint!(v, n)` or
`Vector{T}(undef, n)` avoids the growth copies entirely. Building via
`push!` into a concretely-typed empty vector (`Float64[]`) keeps the
result concrete; `[]` alone is `Vector{Any}`.

## Threads and BLAS

Julia threads and OpenBLAS threads don't know about each other. If your
`Threads.@threads` loop calls BLAS (matmul, factorizations), the default
BLAS thread pool oversubscribes cores. Set:

```julia
using LinearAlgebra
BLAS.set_num_threads(1)          # or env: OPENBLAS_NUM_THREADS=1
```

when Julia-level threading provides the parallelism. Conversely, for
single-threaded Julia code dominated by large BLAS calls, let BLAS have
the cores. MKL.jl (x86) or AppleAccelerate.jl (macOS) can outperform the
default OpenBLAS — a drop-in `using MKL` is worth trying when linear
algebra dominates.

## Miscellaneous allocation tweaks

- `x + y + z` beats `sum([x, y, z])` — don't build arrays to reduce a
  handful of scalars.
- `abs2(z)` beats `abs(z)^2` for complex `z`.
- Avoid `Any`-typed accumulators: `reduce`/`sum` with an `init` of the
  wrong type widens every step.
