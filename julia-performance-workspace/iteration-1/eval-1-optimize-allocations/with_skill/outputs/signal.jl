using Statistics

"Moving average of x with window w (output length: length(x) - w + 1)."
function moving_average(x::Vector{Float64}, w::Int)
    n = length(x) - w + 1
    n < 1 && return Float64[]
    result = Vector{Float64}(undef, n)   # single allocation: the output
    s = 0.0
    @inbounds for i in 1:w               # sum of the first window
        s += x[i]
    end
    @inbounds result[1] = s / w
    @inbounds for i in 2:n               # slide: add the new point, drop the old
        s += x[i + w - 1] - x[i - 1]
        result[i] = s / w
    end
    result
end

"Z-score each row of A in place."
function normalize_rows!(A::Matrix{Float64})
    m, n = size(A)
    (m == 0 || n == 0) && return A
    mu = zeros(m)                        # per-row mean accumulators
    ss = zeros(m)                        # per-row sum-of-squares accumulators
    @inbounds for j in 1:n, i in 1:m     # column-major pass: row sums
        mu[i] += A[i, j]
    end
    @inbounds for i in 1:m
        mu[i] /= n
    end
    @inbounds for j in 1:n, i in 1:m     # column-major pass: squared deviations
        d = A[i, j] - mu[i]
        ss[i] += d * d
    end
    @inbounds for i in 1:m               # corrected std, as Statistics.std does
        ss[i] = sqrt(ss[i] / (n - 1))
    end
    @inbounds for j in 1:n, i in 1:m     # column-major pass: normalize in place
        A[i, j] = (A[i, j] - mu[i]) / ss[i]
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

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
