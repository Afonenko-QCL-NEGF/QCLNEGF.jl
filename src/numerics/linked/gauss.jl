# Positive Gauss–Legendre nodes on the reference interval.
function gauss_rule(order)
    order >= 2 || throw(ArgumentError("use Gauss order at least two"))
    steps = collect(1:order-1)
    gauss = eigen(SymTridiagonal(zeros(order), steps ./ sqrt.(4 .* steps.^2 .- 1)))
    return (;nodes=gauss.values, weights=2 .* gauss.vectors[1, :].^2)
end
