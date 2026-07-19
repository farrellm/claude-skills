# Usage: julia grade_signal.jl <optimized-signal.jl> <original-signal.jl>
# Compares correctness, allocations, and speed of moving_average / normalize_rows!.
using Statistics, Random

const optpath = abspath(ARGS[1])
const origpath = abspath(ARGS[2])

# Strip an unguarded trailing `main()` call so include doesn't run benchmarks.
function loadmod(name::Symbol, path::String)
    src = replace(read(path, String), r"^main\(\)\s*$"m => "")
    tmp = tempname() * ".jl"
    write(tmp, src)
    m = Module(name)
    Base.eval(m, :(using Statistics, Random))
    Base.include(m, tmp)
    m
end

Orig = loadmod(:Orig, origpath)
Opt = loadmod(:Opt, optpath)

# --- correctness ---
Random.seed!(42)
x = randn(10_000)
d1 = maximum(abs.(Orig.moving_average(copy(x), 50) .- Opt.moving_average(copy(x), 50)))
A = randn(300, 400)
A1, A2 = copy(A), copy(A)
Orig.normalize_rows!(A1); Opt.normalize_rows!(A2)
d2 = maximum(abs.(A1 .- A2))
println("DIFF_MA|", d1)
println("DIFF_NR|", d2)

# --- allocations (warmed) ---
x2 = randn(100_000)
Opt.moving_average(x2, 50)
a_ma = @allocated Opt.moving_average(x2, 50)
outbytes = (100_000 - 50 + 1) * 8
println("ALLOC_MA|", a_ma, "|outbytes|", outbytes)

B = randn(500, 500)
Opt.normalize_rows!(copy(B))
Bw = copy(B)
a_nr = @allocated Opt.normalize_rows!(Bw)
println("ALLOC_NR|", a_nr)

# --- speed (warmed, min of 3) ---
x3 = randn(1_000_000)
t_orig_ma = minimum([@elapsed Orig.moving_average(x3, 50) for _ in 1:3])
t_opt_ma = minimum([@elapsed Opt.moving_average(x3, 50) for _ in 1:3])
C = randn(1000, 1000)
t_orig_nr = minimum([(D = copy(C); @elapsed Orig.normalize_rows!(D)) for _ in 1:3])
t_opt_nr = minimum([(D = copy(C); @elapsed Opt.normalize_rows!(D)) for _ in 1:3])
println("TIME_MA|orig|", t_orig_ma, "|opt|", t_opt_ma)
println("TIME_NR|orig|", t_orig_nr, "|opt|", t_opt_nr)
