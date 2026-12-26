# Память полной матричной итерации. Не сжимаем слабые источники в
# Float32. Внедиагональные элементы уже представлены дважды.
function _source_inner(A,B,weights)
    size(A)==size(B) && ndims(A)==5 && size(A)[4:5]==size(weights) ||
        throw(DimensionMismatch("оси скалярного произведения инжекций"))
    s = 0.
    for j in axes(A,5), k in axes(A,4)
        a = view(A,:,:,:,k,j)
        b = view(B,:,:,:,k,j)
        s += weights[k,j]*real(dot(a,b))
    end
    return s
end

function _source_history_row(input,fresh,info)
    return (;fresh,dn=fresh.n-input.n,dp=fresh.p-input.p,dU=fresh.U-input.U,info.before)
end

function _source_gram(rows,weights,kT)
    last = rows[end].fresh
    scale(A) = max(_source_inner(A,A,weights),floatmin(Float64))
    n,p = scale(last.n),scale(last.p)
    gram = zeros(length(rows),length(rows))
    for j in eachindex(rows), i in 1:j
        x,y = rows[i],rows[j]
        a = _source_inner(x.dn,y.dn,weights)/n
        b = _source_inner(x.dp,y.dp,weights)/p
        u = dot(x.dU,y.dU)/(length(x.dU)*kT^2)
        gram[i,j] = gram[j,i] = a+b+u+x.before*y.before
    end
    return gram
end

# Пробу ускорения вне конуса отбрасываем локально по обеим инжекциям
# ячейки. Значение карты, к которому возвращаемся, никогда не правится.
function _source_fallback!(trial,plain,weights)
    count = 0
    rejected = total = 0.
    work = Matrix{ComplexF64}(undef,size(plain.n,1),size(plain.n,2))
    positive(a) = ishermitian(a) && all(isfinite,a) &&
        issuccess(cholesky!(Hermitian(copyto!(work,a));check=false))
    for j in axes(trial.n,5), k in axes(trial.n,4), e in axes(trial.n,3)
        a = view(trial.n,:,:,e,k,j)
        b = view(trial.p,:,:,e,k,j)
        x = view(plain.n,:,:,e,k,j)
        y = view(plain.p,:,:,e,k,j)
        total += weights[k,j]*(sum(abs2,x)+sum(abs2,y))
        positive(a) && positive(b) && continue
        count += 1
        for i in eachindex(a)
            rejected += weights[k,j]*(abs2(a[i]-x[i])+abs2(b[i]-y[i]))
        end
        copyto!(a,x)
        copyto!(b,y)
    end
    return (;count,change=sqrt(rejected/max(total,floatmin(Float64))))
end

function _source_prediction!(rows,input,fresh,info,weights,kT,depth,widths)
    plain = (;candidate=fresh,coefficients=[1.],count=0,change=0.)
    iszero(depth) && return plain
    length(rows)==depth && popfirst!(rows)
    push!(rows,_source_history_row(input,fresh,info))
    length(rows)<2 && return plain
    c = _width_extrapolate(_source_gram(rows,weights,kT))
    any(!iszero,view(c,1:length(c)-1)) || return plain
    candidate = (;n=copy(fresh.n),p=copy(fresh.p),U=copy(fresh.U),fresh.mu)
    for j in 1:length(c)-1
        for k in (:n,:p,:U)
            a,b,y = candidate[k],rows[j].fresh[k],fresh[k]
            @. a += c[j]*(b-y)
        end
    end
    candidate.U .-= dot(widths,candidate.U)/sum(widths)
    limit = _source_fallback!(candidate,fresh,weights)
    return (;candidate,coefficients=c,limit...)
end
