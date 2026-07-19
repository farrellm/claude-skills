# Usage: julia grade_rollstd.jl <rollstd.jl>
# Checks rollstd correctness vs an independent naive impl, O(n) scaling, allocations.
using Statistics, Random

const path = abspath(ARGS[1])

# Load only the definitions: strip obvious top-level test/benchmark invocations by
# including in a module; guarded scripts skip their main, unguarded ones will just
# run their own checks once (harmless, only slower).
R = Module(:R)
Base.eval(R, :(using Statistics, Random))
Base.include(R, path)

gnaive(x, w) = [std(@view x[i:i+w-1]) for i in 1:(length(x)-w+1)]

# --- correctness ---
Random.seed!(7)
x = randn(10_000)
worst = 0.0
for w in (2, 5, 50, 500)
    r = R.rollstd(x, w)
    n = gnaive(x, w)
    global worst = max(worst, maximum(abs.(r .- n) ./ max.(abs.(n), 1e-12)))
end
println("RELERR|", worst)

# --- O(n) vs O(n*w): head-to-head at n=1e6, w=1000 ---
x2 = randn(1_000_000)
R.rollstd(x2, 1000); gnaive(x2[1:5000], 1000)   # warm-up
t_fast = minimum([@elapsed R.rollstd(x2, 1000) for _ in 1:3])
t_naive = @elapsed gnaive(x2, 1000)
println("SPEED|naive|", t_naive, "|fast|", t_fast, "|ratio|", t_naive / t_fast)

# --- allocations ---
R.rollstd(x2, 100)
a = @allocated R.rollstd(x2, 100)
outbytes = (1_000_000 - 100 + 1) * 8
println("ALLOC|", a, "|outbytes|", outbytes)
