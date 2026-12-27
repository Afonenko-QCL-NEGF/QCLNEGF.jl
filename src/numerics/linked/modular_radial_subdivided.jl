"""
    _modular_radial_subdivided(lo,hi,order::Int)

Дополнительное прямое усреднение по dt/(hi−lo), t=(k∥ L₀)².
Каждая половина кольца получает 2order узлов Гаусса — Лежандра
и половину массы. Сравнение с GL(2order) на целом кольце сохраняется
отдельно. Совпадение этих правил не гарантирует обнаружения узкой линии.
"""
function _modular_radial_subdivided(lo,hi,order::Int)
    a,b = Float64(lo),Float64(hi)
    0<=a<b && isfinite(b) && 2<=order<=32 ||
        throw(ArgumentError("неверные грани кольца или порядок составного контроля"))
    h = b-a
    mid = a+h/2
    n = 2order
    g = gauss_rule(n)
    # Обе половины строим в одной координате исходного кольца.
    u = @. (1+g.nodes)/4
    nodes = [a .+ h.*u; a .+ h.*(.5 .+ u)]
    weights = [g.weights;g.weights]/4
    a<nodes[1]<nodes[n]<mid<nodes[n+1]<nodes[end]<b && all(>(0),diff(nodes)) &&
        all(>(0),weights) && abs(sum(weights)-1)<=2.e-13 ||
        throw(ArgumentError("непредставимые узлы или неверная мера половин кольца"))
    return (;nodes,weights)
end
