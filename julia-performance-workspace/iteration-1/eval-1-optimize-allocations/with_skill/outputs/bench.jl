# Benchmark + correctness harness for the signal.jl optimization.
# Runs the ORIGINAL implementations (inlined below, verbatim from
# evals/files/signal.jl) against the optimized ones in ./signal.jl.
#
# Usage: julia bench.jl

using Statistics
using Random

module Original
using Statistics

function moving_average(x::Vector{Float64}, w::Int)
    result = Float64[]
    for i in 1:(length(x) - w + 1)
        window = x[i:i+w-1]
        push!(result, mean(window))
    end
    result
end

function normalize_rows!(A::Matrix{Float64})
    for i in 1:size(A, 1)
        mu = mean(A[i, :])
        sigma = std(A[i, :])
        A[i, :] = (A[i, :] .- mu) / sigma
    end
    A
end
end # module Original

module Optimized
include("signal.jl")   # its main() is guarded by PROGRAM_FILE, so nothing runs
end # module Optimized

function measure(f, args...; label)
    f(deepcopy.(args)...)                       # warm up (compile)
    a = deepcopy.(args)
    stats = @timed f(a...)
    println(rpad(label, 34),
            lpad(string(round(stats.time * 1000; digits = 2)), 9), " ms  ",
            lpad(string(round(stats.bytes / 1024^2; digits = 3)), 10), " MiB  ",
            lpad(string(Base.gc_alloc_count(stats.gcstats)), 9), " allocs  ",
            lpad(string(round(100 * stats.gctime / stats.time; digits = 1)), 5), " % GC")
    stats
end

function main()
    Random.seed!(42)
    x = randn(1_000_000)
    A = randn(2000, 2000)
    w = 50

    println("== moving_average (n = $(length(x)), w = $w) ==")
    measure(Original.moving_average, x, w; label = "original")
    measure(Optimized.moving_average, x, w; label = "optimized")

    println("\n== normalize_rows! (2000 x 2000) ==")
    measure(Original.normalize_rows!, A; label = "original")
    measure(Optimized.normalize_rows!, A; label = "optimized")

    # ---- correctness ----
    println("\n== correctness ==")
    ma0 = Original.moving_average(x, w)
    ma1 = Optimized.moving_average(x, w)
    @assert length(ma0) == length(ma1)
    dev = maximum(abs.(ma0 .- ma1))
    println("moving_average  max abs deviation: ", dev)
    @assert dev < 1e-10

    B0 = deepcopy(A); B1 = deepcopy(A)
    Original.normalize_rows!(B0)
    Optimized.normalize_rows!(B1)
    dev = maximum(abs.(B0 .- B1))
    println("normalize_rows! max abs deviation: ", dev)
    @assert dev < 1e-10

    # edge cases
    @assert Optimized.moving_average(Float64[], 3) == Original.moving_average(Float64[], 3)
    @assert Optimized.moving_average([1.0, 2.0], 5) == Original.moving_average([1.0, 2.0], 5)
    @assert Optimized.moving_average([1.0, 2.0, 3.0], 1) == Original.moving_average([1.0, 2.0, 3.0], 1)
    @assert Optimized.moving_average([1.0, 2.0, 3.0], 3) == Original.moving_average([1.0, 2.0, 3.0], 3)
    C0 = [1.0 2.0; 5.0 9.0]; C1 = copy(C0)
    Original.normalize_rows!(C0); Optimized.normalize_rows!(C1)
    @assert maximum(abs.(C0 .- C1)) < 1e-14
    println("edge cases OK")
end

main()
