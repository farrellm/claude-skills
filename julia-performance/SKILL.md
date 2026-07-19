---
name: julia-performance
description: How to write, optimize, and benchmark high-performance Julia code, based on the official Julia performance manual. Use this skill whenever the user writes or edits Julia code (.jl files), asks why Julia code is slow, mentions allocations, type stability, @code_warntype, BenchmarkTools, profiling, precompilation latency, or asks for a fast/efficient implementation of anything in Julia — even if they never say the word "performance". Consult it before writing any nontrivial Julia function.
---

# High-Performance Julia

Julia is fast because the compiler *specializes* every function on the
concrete types of its arguments. Nearly every Julia performance problem is
one of two things: the compiler couldn't infer concrete types (so it fell
back to dynamic dispatch and heap-boxed values), or the code allocates in
a hot loop. Almost every rule below exists to prevent one of those two.

## Workflow: measure, diagnose, fix, re-measure

Don't guess. The order is:

1. **Measure.** Use `@time` for a quick look (run twice — the first call
   includes compilation) or BenchmarkTools for real numbers:
   ```julia
   using BenchmarkTools
   @btime myfunc($x, $y)   # interpolate ($) inputs so globals don't pollute the timing
   ```
   A large or growing allocation count on numeric code is the classic
   smell of type instability — treat "X allocations" as a bug report.
2. **Diagnose.** `@code_warntype myfunc(x, y)` — scan the output for
   `Any` or `Union{...}` (shown in red in a terminal), especially on the
   return value and loop variables. Small `Union`s of a couple of concrete
   types are fine; `Any` is not. For whole-program analysis use
   `JET.@report_opt`; for finding *where* time goes use
   `Profile`/`@profile` (or ProfileView/`@profview`); for finding where
   allocations happen, `julia --track-allocation=user`.
3. **Fix the biggest problem first** using the rules below, then
   re-measure. One instability at the bottom of a call chain poisons
   everything above it, so fixes often cascade.

## The core rules

### Put code in functions; never work with untyped globals

Top-level script code and non-`const` globals have unknowable types, so
the compiler can't specialize anything that touches them. Wrap work in
functions and pass data as arguments. If you need a global, make it
`const` (or give it a declared type):

```julia
const TOLERANCE = 1e-9        # fine: type is fixed
tolerance = 1e-9              # slow: every use is a dynamic lookup
```

### Write type-stable functions

The return type must depend only on the argument *types*, never the
values. Watch for these patterns:

```julia
pos(x) = x < 0 ? 0 : x            # unstable: Int for x<0, else typeof(x)
pos(x) = x < 0 ? zero(x) : x      # stable

function f(n)
    x = 1                          # starts as Int...
    for i in 1:n; x /= 2; end      # ...becomes Float64: unstable variable
    x
end
# fix: start with the right type: x = 1.0, or x = oneunit(T)
```

Use `zero(x)`, `one(x)`, `oneunit(x)`, `oftype(x, y)`, and `convert` to
keep types aligned with the inputs. Make sure every branch returns the
same type.

### Concrete types in struct fields and containers

An abstractly-typed field or element forces a heap pointer and dynamic
dispatch on every access. Parameterize instead of annotating with an
abstract type:

```julia
struct Bad;  x::Real;                end   # every access is dynamic
struct Good{T<:Real}; x::T;          end   # concrete once constructed
struct Bad2; v::Array;               end   # Array is abstract too!
struct Good2{T}; v::Vector{T};       end

xs = Real[]        # Vector{Real}: boxed elements — avoid
xs = Float64[]     # concrete — fast
```

### Function barriers: split setup from kernel

When types genuinely can't be known up front (data loaded from a file, a
heterogeneous container, user config), do the messy part in an outer
function and pass the *values* to an inner kernel. Dispatch at the
barrier recovers full specialization inside:

```julia
function process(file)
    data = load(file)          # eltype unknown here — that's OK
    kernel(data)               # dispatch happens once, kernel is fast
end
kernel(data::Vector{T}) where {T} = ...  # fully typed hot loop
```

When pulling a value out of an untyped location, assert its type at the
boundary: `x = dict["n"]::Int`.

### Don't allocate in hot loops

- **Pre-allocate outputs** and fill them with in-place (`!`) functions or
  `out .= ...` rather than building a fresh array per iteration.
- **Fuse broadcasts with dots**: `y .= 3 .* x.^2 .+ 5 .* x` (or
  `@. y = 3x^2 + 5x`) compiles to a single allocation-free loop; the
  unfused `y = 3 * x.^2 + 5 * x` allocates a temporary per operation.
- **Slices copy by default.** Use `@views` / `view(A, :, j)` when you
  only read a slice. (Exception: if you'll make many irregular accesses
  into the slice, a contiguous copy can win on cache locality.)
- **Closures can box captured variables.** If a captured variable is ever
  reassigned, Julia boxes it as `Core.Box` (visible in `@code_warntype`)
  and everything touching it goes dynamic. Fix with a `let` rebind:
  `let r = r; f = () -> r + 1; end`.

### Iterate arrays in memory order

Julia arrays are column-major: the *first* index varies fastest in
memory. Nest loops so the first index is the innermost loop, and prefer
`eachindex(A)` / `axes(A, d)` for generic, bounds-check-friendly
iteration:

```julia
for j in axes(A, 2), i in axes(A, 1)   # i innermost: sequential access
    s += A[i, j]
end
```

### Verify, don't assume

After optimizing, confirm with the same tools: `@btime` shows the
speedup, and the allocation count for a tight numeric kernel should be
zero (check with `@allocated f(x)` after a warm-up call). Keep a
correctness check against the original implementation — an optimization
that changes answers isn't one.

## Going deeper

Read these when the situation calls for it:

- **references/type-stability.md** — when `@code_warntype` still shows
  red after the basics: specialization heuristics for `Type`/`Function`/
  `Vararg` arguments, `Val{N}` values-as-parameters, dispatch-abuse
  pitfalls, boxing details.
- **references/memory-and-arrays.md** — allocation-heavy numeric/array
  code: views vs. copies in depth, when to *unfuse* broadcasts,
  StaticArrays.jl, BLAS threading interaction.
- **references/latency-and-tuning.md** — slow package load / time to
  first X, PrecompileTools; and last-mile tuning: `@inbounds`, `@simd`,
  `@fastmath` (with their safety caveats), integer-division and string
  micro-optimizations.
