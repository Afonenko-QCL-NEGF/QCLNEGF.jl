# Из журнала подготовки восстанавливаются все шесть скалярных
# произведений в текущем окне. Большие векторы проб не перечитываются.
function _modular_anderson_replay!(state,columns,d,i)
    (;raw,defects) = state
    depth = size(raw,1)
    if i>depth
        popfirst!(defects)
        raw[1:end-1,1:end-1,:] .= raw[2:end,2:end,:]
    end
    push!(defects,d)
    m = length(defects)
    for j in 1:m
        for g in 1:3
            col = columns[g]
            raw[j,m,g] = raw[m,j,g] = col[j]
        end
        old = defects[j]
        raw[j,m,4] = raw[m,j,4] = dot(old.dU,d.dU)
        raw[j,m,5] = raw[m,j,5] = dot(old.profile,d.profile)
        raw[j,m,6] = raw[m,j,6] = old.number*d.number
    end
    for g in 1:3
        v = raw[m,m,g]
        v>=0 || throw(ArgumentError("отрицательная норма в журнале истории"))
        for j in 1:m-1
            abs(raw[j,m,g])<=(1+1e-10)*sqrt(v)*sqrt(raw[j,j,g]) ||
                throw(ArgumentError("невозможное скалярное произведение истории"))
        end
    end
    G,denominators,limited = _modular_anderson_gram!(state,m)
    (;peak,coeff,ridge,failure) = _field_anderson_solution(G)
    result = (;denominators,limited,peak,coeff,ridge)
    return failure ? (;result...,failure) : result
end
