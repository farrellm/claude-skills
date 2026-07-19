# Latency, Precompilation, and Last-Mile Tuning

Two unrelated topics that both come up at the end of an optimization
pass: making Julia *start* fast (load/compile latency), and squeezing the
final constant factors out of an already-correct hot loop.

## Part 1: Latency (time-to-first-X)

### Precompile workloads with PrecompileTools.jl

Runtime speed comes from specialization, but each specialization is
compiled on first call. Packages can move that cost to precompile time:

```julia
module MyPkg
using PrecompileTools

@setup_workload begin
    data = rand(100)                 # setup NOT cached
    @compile_workload begin
        my_entry_point(data)         # everything reached here is
        my_other_api(data, 3)        # compiled into the pkgimage
    end
end
end
```

Make the workload hit the argument types real users pass. Native code is
cached in the package image, so first-call latency drops to near zero.

### Diagnosing load time

- `@time_imports using MyPkg` — per-dependency load cost. Cut or make
  optional (package extensions) the expensive ones.
- Avoid work in `__init__()`; it runs at every load, uncached.
- Invalidations (a package redefining methods others depended on) force
  recompilation of cached code; SnoopCompile's
  `@snoop_invalidations` finds them.
- `julia --trace-compile=stderr` shows what's being compiled at runtime —
  anything printed during "warm" use is a precompilation gap.

### Compile-time blowup from over-specialization

Watch for designs that force one compilation per value (heavy `Val` use,
type parameters carrying data, giant tuples/NamedTuples through deep call
chains). If compile time or `--trace-compile` output balloons, use a
function barrier and plain fields instead of type parameters (see
type-stability.md, "dispatch-abuse").

## Part 2: Performance annotations

These are *last-mile* tools. Apply them only to code that is already
type-stable and allocation-free — they multiply good code, they don't fix
bad code. Each trades away a safety guarantee; keep the scope minimal.

### `@inbounds`

Skips bounds checking. Out-of-bounds access becomes memory corruption,
not an error — only use when the index range is provably valid, and
prefer making it unnecessary: iterating with `eachindex(A)` /
`axes(A, d)` lets the compiler elide the checks safely on its own.

```julia
for i in eachindex(x)      # bounds checks already elided — no macro needed
    s += x[i]
end
```

### `@simd`

`for`-loop annotation promising iterations are order-independent, which
licenses vectorization (including floating-point reassociation, so
results can differ in the last bits):

```julia
@simd for i in eachindex(a)
    s += a[i] * b[i]
end
```

Requirements: innermost loop, no branches/`break`/`continue`, loop body
free of dispatch. `@simd ivdep` additionally asserts no memory
dependences between iterations — dangerous, use only when indices
provably never alias. Check whether it actually helped: often the
compiler already vectorized (`@code_llvm` showing `<4 x double>` etc.).

### `@fastmath`

Allows IEEE-violating rewrites (reassociation, `x*0 → 0`, no NaN/Inf
handling, fused/approximate operations) for the annotated expression.
Never use where NaN/Inf are meaningful inputs, where the algorithm
depends on exact rounding (compensated/Kahan summation gets *deleted* by
`@fastmath` — the compensation term folds to zero), or across code you
don't own. Scope it to a single expression, not a whole function.

### Subnormals

Exponentially-decaying computations (PDE damping, IIR filter tails) can
hit subnormal floats, which are extremely slow on some CPUs.
`set_zero_subnormals(true)` flushes them to zero process-wide — it
changes results, so verify tolerance, and remember it affects *all*
threads and libraries in the process.

## Part 3: Micro-tweaks

- Integer division: `div(x, y)` / `x ÷ y`, `fld`, `cld`, `rem`, `mod` —
  don't compute `floor(Int, x / y)` through floating point.
- Fix deprecation warnings — a deprecated call does a slow lookup and
  prints; in a loop it's catastrophic.
- I/O: `println(io, a, " ", b)` beats `println(io, "$a $b")` — string
  interpolation materializes an intermediate `String` per call.
- Error paths: use `lazy"..."` (LazyString) in `throw`/`@warn` messages
  so the message is only built if actually used — keeps the happy path
  allocation-free and can make the function inlineable.
- `BigInt`/`BigFloat` loops: every operation allocates; use
  MutableArithmetics.jl to reuse buffers when arbitrary precision is
  required in hot code.
