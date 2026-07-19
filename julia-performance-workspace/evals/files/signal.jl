using Statistics

"Moving average of x with window w (output length: length(x) - w + 1)."
function moving_average(x::Vector{Float64}, w::Int)
    result = Float64[]
    for i in 1:(length(x) - w + 1)
        window = x[i:i+w-1]
        push!(result, mean(window))
    end
    result
end

"Z-score each row of A in place."
function normalize_rows!(A::Matrix{Float64})
    for i in 1:size(A, 1)
        mu = mean(A[i, :])
        sigma = std(A[i, :])
        A[i, :] = (A[i, :] .- mu) / sigma
    end
    A
end

function main()
    x = randn(1_000_000)
    A = randn(2000, 2000)
    @time ma = moving_average(x, 50)
    @time normalize_rows!(A)
    println(sum(ma), " ", sum(A))
end

main()
