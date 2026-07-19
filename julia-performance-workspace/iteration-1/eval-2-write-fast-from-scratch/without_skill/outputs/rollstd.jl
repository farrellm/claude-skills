# rollstd.jl
#
# Fast rolling (sliding-window) sample standard deviation.
#
# Run with:  julia rollstd.jl
#
# Algorithm
# ---------
# For each window we need var = (Σ(x-μ)²)/(w-1).  A naive per-window pass is
# O(n·w).  Maintaining running Σx and Σx² is O(n) but numerically fragile
# (catastrophic cancellation when |mean| >> std, and drift from millions of
# add/subtract updates).
#
# This implementation slides *anchored* sums instead:
#
#   s = Σ(x[j] - a),   q = Σ(x[j] - a)²      (a = mean of the block's first window)
#   var = (q - s²/w) / (w - 1)
#
# Because the data are centered near the anchor, q and s²/w are of similar,
# small magnitude and the cancellation problem disappears.  To bound drift
# from the incremental +new/-old updates, the sums are recomputed from
# scratch (and re-anchored) every `blocklen` outputs.  With blocklen ≈ w the
# amortized cost of the rebuilds is O(1) per output, so the whole routine is
# O(n) with a single allocation: the output vector.

"""
    rollstd(x::Vector{Float64}, w::Int) -> Vector{Float64}

Sample standard deviation of each length-`w` sliding window of `x`.
Returns a vector of length `length(x) - w + 1`.  Requires `w >= 2` and
`length(x) >= w`.  O(length(x)) time, allocates only the output vector.
"""
function rollstd(x::Vector{Float64}, w::Int)
    n = length(x)
    w >= 2 || throw(ArgumentError("window length w must be >= 2, got $w"))
    n >= w || throw(ArgumentError("need length(x) >= w, got length(x) = $n, w = $w"))

    nout = n - w + 1
    out = Vector{Float64}(undef, nout)
    invw = 1.0 / w
    invwm1 = 1.0 / (w - 1)
    # Re-anchor / rebuild the sums every `blocklen` outputs.  The rebuild is
    # O(w), so blocklen >= w keeps the amortized cost O(1) per output while
    # bounding incremental round-off drift to ~blocklen updates.
    blocklen = max(w, 128)

    i = 1
    @inbounds while i <= nout
        # --- exact rebuild for the window starting at i, anchored at its mean
        a = 0.0
        for j in i:(i + w - 1)
            a += x[j]
        end
        a *= invw
        s = 0.0
        q = 0.0
        for j in i:(i + w - 1)
            d = x[j] - a
            s += d
            q += d * d
        end
        out[i] = sqrt(max(q - s * s * invw, 0.0) * invwm1)

        # --- slide incrementally through the rest of the block
        stop = min(i + blocklen - 1, nout)
        for k in (i + 1):stop
            dold = x[k - 1] - a
            dnew = x[k + w - 1] - a
            s += dnew - dold
            q += dnew * dnew - dold * dold
            out[k] = sqrt(max(q - s * s * invw, 0.0) * invwm1)
        end
        i = stop + 1
    end
    return out
end

# ---------------------------------------------------------------------------
# Correctness check against a naive O(n·w) reference
# ---------------------------------------------------------------------------

using Statistics: std, mean
using Random: Xoshiro, randn!

"Naive reference: one independent Statistics.std per window."
function rollstd_naive(x::Vector{Float64}, w::Int)
    nout = length(x) - w + 1
    out = Vector{Float64}(undef, nout)
    for i in 1:nout
        out[i] = std(view(x, i:(i + w - 1)))
    end
    return out
end

function check(x::Vector{Float64}, w::Int, label::String)
    fast = rollstd(x, w)
    ref = rollstd_naive(x, w)
    scale = max(maximum(ref), 1e-12)   # tolerance relative to the data's std scale
    err = maximum(abs.(fast .- ref)) / scale
    ok = err <= 1e-11
    println(rpad(label, 46), "max rel err = ", err, ok ? "  PASS" : "  FAIL")
    ok || error("correctness check failed: $label")
    return nothing
end

function run_checks()
    println("Correctness checks (vs. naive per-window Statistics.std)")
    rng = Xoshiro(42)
    for (n, w) in ((10_000, 2), (10_000, 5), (10_000, 20), (10_000, 500),
                   (777, 777),        # single window (n == w)
                   (1000, 999))       # two windows
        check(randn(rng, n), w, "randn            n=$n w=$w")
    end
    # Large offset: mean >> std, the classic cancellation trap for Σx²-based code.
    check(1.0e9 .+ randn(rng, 10_000), 100, "1e9 + randn      n=10000 w=100")
    # Trend + noise, and a constant vector (exact zeros).
    check([0.001 * i + sin(i / 10) for i in 1:20_000] .+ randn(rng, 20_000),
          250, "trend + noise    n=20000 w=250")
    check(fill(3.5, 5_000), 100, "constant         n=5000 w=100")
    println()
end

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

function bench(x::Vector{Float64}, w::Int; reps::Int = 5)
    rollstd(x, w)                       # warm-up / compile
    best = Inf
    local alloc
    for _ in 1:reps
        a0 = Base.gc_num()
        t0 = time_ns()
        r = rollstd(x, w)
        t1 = time_ns()
        alloc = Base.gc_alloc_count(Base.GC_Diff(Base.gc_num(), a0))
        best = min(best, (t1 - t0) / 1e9)
        length(r) == length(x) - w + 1 || error("bad length")
    end
    bytes = @allocated rollstd(x, w)
    n = length(x)
    println(rpad("n = $n, w = $w", 26),
            "best of $reps: ", round(best * 1e3, digits = 2), " ms   (",
            round(1e-6 * n / best, digits = 1), " M elem/s)   ",
            bytes, " bytes / ", alloc, " allocs")
    return nothing
end

function run_bench()
    println("Benchmark (10 million elements, best of 5 runs)")
    rng = Xoshiro(1)
    x = Vector{Float64}(undef, 10_000_000)
    randn!(rng, x)
    for w in (5, 20, 100, 1_000, 10_000, 100_000)
        bench(x, w)
    end
    println()
    println("For reference, naive O(n·w) on n = 1_000_000, w = 100:")
    y = randn(rng, 1_000_000)
    rollstd_naive(y, 100)
    t = @elapsed rollstd_naive(y, 100)
    println("  naive: ", round(t * 1e3, digits = 1), " ms  (rollstd does 10x the data in a fraction of that)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_checks()
    run_bench()
end
