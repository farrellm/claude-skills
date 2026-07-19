# Benchmark harness: compares the original implementations (inlined here as
# *_orig) against whatever is currently in signal.jl, checking that the
# results agree up to floating-point noise.
using Statistics
using Random

# --- original implementations (copied verbatim from evals/files/signal.jl) ---
function moving_average_orig(x::Vector{Float64}, w::Int)
    result = Float64[]
    for i in 1:(length(x) - w + 1)
        window = x[i:i+w-1]
        push!(result, mean(window))
    end
    result
end

function normalize_rows_orig!(A::Matrix{Float64})
    for i in 1:size(A, 1)
        mu = mean(A[i, :])
        sigma = std(A[i, :])
        A[i, :] = (A[i, :] .- mu) / sigma
    end
    A
end

# --- optimized implementations ---
include(joinpath(@__DIR__, "signal.jl"))  # main() is guarded, so this only defines functions

function run()
    Random.seed!(42)
    x = randn(1_000_000)
    A0 = randn(2000, 2000)

    # correctness ------------------------------------------------------------
    ma_o = moving_average_orig(x, 50)
    ma_n = moving_average(x, 50)
    @assert length(ma_o) == length(ma_n)
    println("moving_average  max |diff| = ", maximum(abs.(ma_o .- ma_n)))

    A_o = copy(A0); normalize_rows_orig!(A_o)
    A_n = copy(A0); normalize_rows!(A_n)
    println("normalize_rows! max |diff| = ", maximum(abs.(A_o .- A_n)))

    # warm-up so timings exclude compilation ---------------------------------
    moving_average_orig(x, 50); moving_average(x, 50)
    normalize_rows_orig!(copy(A0)); normalize_rows!(copy(A0))

    # timings ----------------------------------------------------------------
    println("\n--- moving_average (1_000_000 points, w = 50) ---")
    print("original : "); @time moving_average_orig(x, 50)
    print("optimized: "); @time moving_average(x, 50)

    println("\n--- normalize_rows! (2000 x 2000) ---")
    B = copy(A0); print("original : "); @time normalize_rows_orig!(B)
    B = copy(A0); print("optimized: "); @time normalize_rows!(B)

    # allocation counts (after warm-up) --------------------------------------
    println("\n--- @allocated (bytes) ---")
    a1 = @allocated moving_average_orig(x, 50)
    a2 = @allocated moving_average(x, 50)
    println("moving_average   original : ", a1)
    println("moving_average   optimized: ", a2)
    B = copy(A0); a3 = @allocated normalize_rows_orig!(B)
    B = copy(A0); a4 = @allocated normalize_rows!(B)
    println("normalize_rows!  original : ", a3)
    println("normalize_rows!  optimized: ", a4)
end

run()
