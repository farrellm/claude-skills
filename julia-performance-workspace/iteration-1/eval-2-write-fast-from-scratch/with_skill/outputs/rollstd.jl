# rollstd.jl — fast rolling sample standard deviation.
#
# Run with: julia rollstd.jl
#
# Approach: a single O(n) pass using the sliding-window Welford update.
# The window's mean `m` and centered sum of squares `M2` are maintained
# incrementally; replacing the outgoing element `o` with the incoming
# element `n` costs O(1):
#
#     m'  = m + (n - o)/w
#     M2' = M2 + (n - o) * ((n - m') + (o - m))
#
# This is dramatically more accurate than the textbook rolling
# sum / sum-of-squares trick (variance = E[x^2] - E[x]^2 suffers
# catastrophic cancellation when |mean| >> std), while staying one
# subtraction-free-of-allocation pass. The only allocation is the output
# vector. The loop has a serial dependence (each window state depends on
# the previous), so SIMD does not apply; O(1) work per element is the
# right complexity target.

using Statistics
using Random

"""
    rollstd(x::Vector{Float64}, w::Int) -> Vector{Float64}

Sample standard deviation (Bessel-corrected, denominator `w - 1`) of each
length-`w` sliding window of `x`. Returns a vector of length
`length(x) - w + 1`. Requires `2 <= w <= length(x)`.
"""
function rollstd(x::Vector{Float64}, w::Int)
    n = length(x)
    w >= 2 || throw(ArgumentError(lazy"window length w must be at least 2, got $w"))
    w <= n || throw(ArgumentError(lazy"window length w = $w exceeds length(x) = $n"))

    out = Vector{Float64}(undef, n - w + 1)
    invw = 1.0 / w
    invwm1 = 1.0 / (w - 1)

    # Initialize the first window with classic streaming Welford.
    m = 0.0
    M2 = 0.0
    @inbounds for k in 1:w
        xk = x[k]
        delta = xk - m
        m += delta / k
        M2 += delta * (xk - m)
    end
    @inbounds out[1] = sqrt(max(M2, 0.0) * invwm1)

    # Slide: replace the outgoing element with the incoming one, O(1) each.
    @inbounds for i in (w + 1):n
        xin = x[i]
        xout = x[i - w]
        delta = xin - xout
        mnew = m + delta * invw
        M2 += delta * ((xin - mnew) + (xout - m))
        m = mnew
        out[i - w + 1] = sqrt(max(M2, 0.0) * invwm1)
    end

    return out
end

"""
    rollstd_naive(x, w)

Reference implementation: `Statistics.std` over each window. O(n * w).
"""
function rollstd_naive(x::Vector{Float64}, w::Int)
    n = length(x)
    out = Vector{Float64}(undef, n - w + 1)
    for i in 1:(n - w + 1)
        out[i] = std(view(x, i:(i + w - 1)))
    end
    return out
end

# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------

function check_correctness()
    rng = MersenneTwister(42)
    ok = true
    cases = [
        ("random N(0,1), n=10_000, w=2",        randn(rng, 10_000),                 2),
        ("random N(0,1), n=10_000, w=97",       randn(rng, 10_000),                 97),
        ("random N(0,1), n=10_000, w=10_000",   randn(rng, 10_000),                 10_000),
        ("large mean 1e6, n=10_000, w=250",     1e6 .+ randn(rng, 10_000),          250),
        ("constant vector, n=1_000, w=50",      fill(3.25, 1_000),                  50),
        ("trend + noise, n=20_000, w=500",      collect(0.0:0.001:19.999) .+ 0.01 .* randn(rng, 20_000), 500),
    ]
    println("Correctness check (fast vs naive Statistics.std):")
    for (name, x, w) in cases
        fast = rollstd(x, w)
        ref = rollstd_naive(x, w)
        # Element-wise comparison; atol guards windows where std ~ 0.
        # Both the sliding update and the reference accumulate rounding
        # proportional to the data's offset (|mean| >> std in the 1e6 case),
        # so the tolerance can't be tighter than a few units of eps * |mean|.
        pass = all(isapprox.(fast, ref; rtol = 1e-8, atol = 1e-8))
        maxerr = maximum(abs.(fast .- ref))
        ok &= pass
        println("  ", pass ? "PASS" : "FAIL", "  max abs err = ",
                round(maxerr, sigdigits = 3), "  [", name, "]")
    end
    ok || error("correctness check failed")
    println("All correctness checks passed.\n")
end

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

function benchmark()
    rng = MersenneTwister(1)
    n = 10_000_000
    x = randn(rng, n)

    println("Benchmark: n = ", n)
    for w in (20, 100, 5_000)
        rollstd(x, w)                      # warm up (compile) before timing
        print("  rollstd(x, ", lpad(w, 5), "):  ")
        @time rollstd(x, w)
        allocs = @allocated rollstd(x, w)
        nout = n - w + 1
        println("      @allocated: ", allocs, " bytes (output vector alone = ",
                8 * nout, " bytes)")
    end

    # Naive comparison on a smaller input so it finishes quickly.
    nsmall = 200_000
    xs = randn(rng, nsmall)
    w = 100
    rollstd_naive(xs, w); rollstd(xs, w)   # warm up
    println("\n  Naive vs fast on n = ", nsmall, ", w = ", w, ":")
    print("    naive: ")
    @time rollstd_naive(xs, w)
    print("    fast:  ")
    @time rollstd(xs, w)
end

check_correctness()
benchmark()
