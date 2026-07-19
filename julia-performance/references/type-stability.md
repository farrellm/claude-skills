# Type Stability: The Deep End

Read this when `@code_warntype` still shows `Any`/`Union` after applying
the core rules, or when you're designing an API that must stay inferrable.

## Reading `@code_warntype`

Run `@code_warntype f(args...)` and read from the bottom up:

- **`Body::Any` or `Body::Union{...}`** — the return type is unstable;
  callers of this function will also be unstable. Fix this first.
- **Variables annotated `::Any`** — dynamic dispatch on every use.
- **`::Union{T, U}` of a few concrete types** — usually fine; the
  compiler union-splits small unions efficiently. `Union{T, Missing}` and
  `Union{T, Nothing}` are idiomatic and optimized.
- **`Core.Box`** — a captured variable got boxed (see below).

`Cthulhu.@descend` lets you interactively drill into callees when the
instability originates deeper in the call chain. `JET.@report_opt`
automates finding dynamic dispatch across a whole call graph.

## Annotating values from untyped locations

When a value comes from a place the compiler can't see through — a
`Vector{Any}`, an untyped `Dict`, a JSON blob, `getfield` on an abstract
field — assert the type at the extraction point so instability doesn't
propagate:

```julia
x = a[1]::Int32                     # error if not exactly Int32
x = convert(Int32, a[1])::Int32     # convert-then-assert: accepts any
                                    # value convertible to Int32
```

The `convert(...)::T` double form matters because `convert` on its own is
only *expected* to return `T` — the assertion makes it a compiler
guarantee even if someone defines a misbehaving `convert` method.

## When Julia deliberately does NOT specialize

For three argument kinds, Julia skips specialization unless the type
appears in the method's own type parameters — because specializing on
every function or type passed around would explode compile time:

- `f(::Type)` — not specialized. Write `f(::Type{T}) where {T}`.
- `f(g::Function)` — not specialized on the specific function. Write
  `f(g::G) where {G}` (or just `f(g::G) where {G<:Function}`) if `g` is
  called in a hot loop. This matters for higher-order kernels.
- `f(x...)` (`Vararg`) — write `f(x::Vararg{Any,N}) where {N}` when you
  need per-arity specialization.

The mere annotation isn't what helps — it's using the parameter (`T`,
`G`, `N`) in the signature that forces specialization. Check with
`@code_warntype` on a *wrapper* that calls the function, since
`@code_warntype` directly on it can lie about specialization.

## Values-as-parameters: `Val`

When behavior must depend on a *value* known at compile time (an array
dimensionality, a flag), lift it into the type domain:

```julia
mkarray(N) = fill(0.0, ntuple(d -> 3, N)...)        # N unknown: unstable
mkarray(::Val{N}) where {N} = fill(0.0, ntuple(d -> 3, Val(N)))  # stable

mkarray(Val(3))   # caller must pass Val(3) — a literal, not Val(n)!
```

`Val` only helps when the *caller* knows the value statically (a literal,
or a type parameter already in scope). `Val(some_runtime_int)` just moves
the instability to the call site. If the value is runtime data, use a
function barrier instead: the dispatch at the barrier is one dynamic call,
after which everything inside is specialized.

## The dispatch-abuse warning

It's tempting to encode data in type parameters (`Car{Make, Model}`) so
dispatch does your logic. This pays off only when collections are
homogeneous (so the container has one concrete eltype) or the per-object
work is heavy. With heterogeneous type-parameterized objects you get:

- a boxed, abstractly-typed container (every access dispatches),
- one compiled specialization *per parameter combination* (compile-time
  and memory blowup),
- dynamic dispatch at every method boundary.

If objects of many "kinds" flow through the same collections and
branches, store the kind as a plain field and branch on values.

## Captured variables and boxing

A closure that captures a variable which is **assigned after or across**
the closure's creation forces that variable into a `Core.Box`, and every
read becomes `Any`-typed:

```julia
function slow()
    r = 1
    f = () -> r        # r captured
    r = 2              # ...and reassigned → r is boxed, f() infers Any
    f()
end
```

Fixes, in order of preference:

1. Restructure so the captured variable is never reassigned.
2. Shadow with `let`: `f = let r = r; () -> r; end` — the `let`-bound `r`
   is a fresh, never-reassigned binding.
3. Annotate the variable (`r::Int = 1`) so at least the box is typed.
4. FastClosures.jl's `@closure` automates the `let` trick.

`@code_warntype` shows boxing as `Core.Box` — grep for it whenever a
function containing a closure or a `do`-block is mysteriously slow. Note
that inner functions, `do`-blocks, and generators are all closures.

## Multiple return-type patterns

- A function returning different types on different branches is unstable
  even if each branch is concrete. Return the same type everywhere, or
  accept a small `Union` (2–3 concrete types) knowingly.
- `Union{T, Nothing}` for "no result" is idiomatic and fast; returning
  `nothing` vs. `-1` vs. `false` from different branches is not.
- For "kernel + several derived results", return a concretely-typed
  `NamedTuple` built in one place.
