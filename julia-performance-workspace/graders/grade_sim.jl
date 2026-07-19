# Usage: julia grade_sim.jl <path-to-simulation.jl>
# Runs the script, parses the printed mean energy and the @time line.
file = abspath(ARGS[1])

out = IOBuffer()
code = 0
try
    run(pipeline(`julia $file`; stdout=out, stderr=out))
catch
    global code = 1
end
s = String(take!(out))
println("EXIT|", code)

m = match(r"mean energy:?\s*([-+0-9.eE]+)", s)
println("MEAN|", m === nothing ? "none" : m.captures[1])

t = match(r"([0-9]+\.[0-9]+)\s+seconds\s+\(([0-9.]+)\s*([kMG]?)\s+allocations", s)
if t === nothing
    println("TIMED|none")
else
    mult = Dict("" => 1.0, "k" => 1e3, "M" => 1e6, "G" => 1e9)[t.captures[3]]
    allocs = parse(Float64, t.captures[2]) * mult
    println("TIMED|", t.captures[1], "|", allocs)
end
print("OUTPUT_BEGIN\n", s, "\nOUTPUT_END\n")
