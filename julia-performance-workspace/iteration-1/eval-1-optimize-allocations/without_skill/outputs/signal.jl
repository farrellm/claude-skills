using Statistics

"Moving average of x with window w (output length: length(x) - w + 1)."
function moving_average(x::Vector{Float64}, w::Int)
    n = length(x) - w + 1
    result = Vector{Float64}(undef, max(n, 0))
    for i in 1:n
        # mean over a view: same pairwise summation as before, no slice copy
        result[i] = mean(@view x[i:i+w-1])
    end
    result
end

"Z-score each row of A in place."
function normalize_rows!(A::Matrix{Float64})
    for i in 1:size(A, 1)
        row = @view A[i, :]           # view instead of a copying slice
        mu = mean(row)
        sigma = std(row)
        @inbounds for j in axes(A, 2) # in-place update, no broadcast temporaries
            A[i, j] = (A[i, j] - mu) / sigma
        end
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
