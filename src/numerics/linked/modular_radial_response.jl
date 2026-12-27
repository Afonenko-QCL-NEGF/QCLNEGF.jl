# Входные n,p заданы на исходных кольцах. Одно правило на кольцо должно
# обслуживать всю цепь, все классы и обе кинетики. Усредняем полные
# матрицы до применения исходных угловых и радиальных ядер.
function _modular_radial_response(q,x,sigma,rules;balance::Bool=true)
    length(rules)==q.op.nk || throw(DimensionMismatch("ожидалось правило на каждое кольцо"))
    sizes = [length(r.nodes) for r in rules]
    for (r,n) in zip(rules,sizes)
        n==length(r.weights)>0 && all(>(0),r.weights) && all(isfinite,r.nodes) &&
            all(>(0),diff(r.nodes)) && abs(sum(r.weights)-1.)<=2.e-13 ||
            throw(ArgumentError("неверная положительная мера кольца"))
    end
    total = nothing
    for j in 1:maximum(sizes)
        # На более коротких кольцах используем последний узел только
        # как заполнитель для прямоугольной рабочей области. Вклад ноль.
        nodes = [r.nodes[min(j,n)] for (r,n) in zip(rules,sizes)]
        line = _modular_radial_line(q,nodes)
        data = linked_modular_green(line,x.U,sigma,x.n,x.p;balance)
        isnothing(total) && (total=map(v->isnothing(v) ? nothing : zero(v),data))
        for (k,r) in enumerate(rules)
            j>sizes[k] && continue
            weight = r.weights[j]
            for key in keys(data)
                a = data[key]
                isnothing(a) && continue
                dest = selectdim(total[key],ndims(a),k)
                src = selectdim(a,ndims(a),k)
                if key===:residual
                    dest .= max.(dest,src)
                else
                    dest .+= weight .* src
                end
            end
        end
    end
    # Внутренние связи БДД не зависят от t. Ток через них линейно
    # выражается через L, воспроизводим его в том же порядке действий.
    hop = first(q.line.spaces).geometry.links
    for k in 1:q.op.nk, e in 1:q.op.ne, i in 1:q.op.nz-1
        total.face_current[i+1,e,k] = 2*(hop[i]*imag(total.L[i,i+1,e,k]))
    end
    return total
end
