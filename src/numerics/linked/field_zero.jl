# Подготовка нижней линии при v=0. В равновесии матрицы комплексно
# симметричны. Смешиваем группы по остатку энергии относительно LO.
# В свежей подстановке LA по-прежнему связывает все группы.
mutable struct _FieldZeroMix
    residual::Vector{Matrix{ComplexF64}}
    trial::Vector{Matrix{ComplexF64}}
    gram::Array{ComplexF64,3}
end

_field_zero_mix(h) = _FieldZeroMix(Matrix{ComplexF64}[],Matrix{ComplexF64}[],zeros(ComplexF64,0,0,h))

function _field_zero_coefficients!(history,X,Y,h)
    r,_,n,nk = size(X)
    n%h==0 || throw(ArgumentError("неполное число сдвигов LO"))
    v = Matrix{ComplexF64}(undef,r*(r+1)÷2*(n÷h)*nk,h)
    d = similar(v)
    for a in 1:h
        t = 0
        for k in 1:nk, e in a:h:n, j in 1:r, i in 1:j
            t += 1
            base = X[i,j,e,k]
            delta = Y[i,j,e,k]-base
            d[t,a] = (i==j ? 1. : sqrt(2.))*delta
            v[t,a] = base+.7delta
        end
    end
    b = history.gram
    if length(history.trial)>=7
        popfirst!(history.trial)
        popfirst!(history.residual)
        b = b[2:end,2:end,:]
    end
    push!(history.trial,v)
    push!(history.residual,d)
    m = length(history.trial)
    B = Array{ComplexF64}(undef,m,m,h)
    B[1:m-1,1:m-1,:] .= b
    c = Matrix{ComplexF64}(undef,m,h)
    for a in 1:h
        for j in 1:m
            u = dot(view(history.residual[j],:,a),view(d,:,a))
            B[j,m,a] = u
            B[m,j,a] = conj(u)
        end
        B[m,m,a] = real(B[m,m,a])
        gram = view(B,:,:,a)
        ridge = max(1e-32,minimum(real,diag(gram))*1e-10)
        weights = (gram+ridge*I)\ones(m)
        weights ./= sum(weights)
        if !all(isfinite,weights) || maximum(abs,weights)>50
            fill!(weights,0.)
            weights[end] = 1.
        end
        c[:,a] .= weights
    end
    history.gram = B
    return c
end

# При малой ширине абсолютный критерий может пропустить смену знака
# во всём блоке. Проверяем относительный знак до свободных подстановок.
function _field_zero_dissipative(A)
    M = Symmetric(-imag.(A))
    isposdef(M) && return true
    d = eigvals(M)
    return first(d)>=-1e-14*min(1.,maximum(abs,d))
end

function _field_zero_trial!(history,X,Y,h,workers)
    weights = _field_zero_coefficients!(history,X,Y,h)
    fixed = last(history.trial)
    r,_,n,nk = size(X)
    out = similar(X)
    accepted = ones(h)
    N._production_worker_ranges!(h,min(workers,h);nested=true) do _,lo,hi
        predicted = Vector{ComplexF64}(undef,size(fixed,1))
        for a in lo:hi
            fill!(predicted,0.)
            for (j,old) in enumerate(history.trial)
                @views predicted .+= weights[j,a] .* old[:,a]
            end
            start = 0
            # Пустой хвост не должен подавлять ускорение всей группы LO.
            for k in 1:nk, e in a:h:n
                for back in 0:8
                    α = back==8 ? 0. : .5^back
                    t = start
                    for j in 1:r, i in 1:j
                        t += 1
                        x = fixed[t,a]+α*(predicted[t]-fixed[t,a])
                        out[i,j,e,k] = out[j,i,e,k] = x
                    end
                    accepted[a] = min(accepted[a],α)
                    _field_zero_dissipative(view(out,:,:,e,k)) && break
                end
                start += r*(r+1)÷2
            end
        end
    end
    return out,minimum(accepted)
end

# При вещественной раме в нуле тепловая резольвента взаимна. На
# действительной оси регулярное слагаемое тогда одновременно эрмитово
# и симметрично. До умножения на Q берём его вещественную симметричную
# часть. Иначе округление мнимой кососимметричной части при Q R Qᵀ
# создаёт ширину в почти пустых ячейках. Саму Σ и её знак не исправляем.
function _field_zero_regular(thermal,z)
    all(isreal,z) || throw(ArgumentError("ожидалась вещественная ось нижней линии"))
    _contour_triangle_check(thermal.G)
    regular = _contour_regular(thermal.G,thermal.mu,thermal.omega,thermal.moment,z)
    all(v->abs(imag(v))<=1.e-12,regular) || error("регулярный член в нуле не вещественный")
    regular .= real.(regular)
    return regular
end

function _field_zero_real(p,chain,thermal,op,rule,kT,seed,steps,workers;observe=identity)
    seed>0 && isfinite(seed) && steps>0 || throw(ArgumentError("неверный старт нижней линии"))
    (;pad,step) = rule
    w = _field_split_weights(rule,thermal.mu,kT,0)
    z = w.lower
    basis = _field_frame(chain)
    plan = _contour_plan(op,rule,z,thermal.mu,kT)
    regular = _field_zero_regular(thermal,z)
    S = zeros(ComplexF64,p.r,p.r,rule.length,p.nk)
    for k in 1:p.nk, e in 1:rule.length, i in 1:p.r
        S[i,i,e,k] = -im*seed
    end
    fixed = _contour_scatter!(similar(S),plan,op,regular,true,workers)
    history = NamedTuple[]
    mixing = _field_zero_mix(pad)
    previous = nothing
    free = false
    free_count = 0
    for i in 1:steps
        G = _field_chain(chain,basis,z,S,thermal.potential,step,0,workers;projected_only=true).green
        inner = view(G,:,:,w.centre,:)
        fresh = _contour_scatter!(similar(S),plan,op,G,false,workers)
        fresh .+= fixed
        r_sigma = _matsubara_relative(fresh,S)
        r_green = i==1 ? 1. : _matsubara_relative(inner,previous)
        minimum_S = min(_matsubara_minimum(S),_matsubara_minimum(fresh))
        minimum_G = _matsubara_minimum(inner)
        min(minimum_S,minimum_G)>=-1e-10 || error("нарушена положительность нижней линии")
        free_count = free && max(r_sigma,r_green)<=1e-8 ? free_count+1 : 0
        stop = free_count>=8 || i==steps
        mode = free ? :free : :prepare
        fraction = 1.
        if !stop
            if free || (r_sigma<3e-11 && r_green<2e-9)
                mixing = nothing
                free = true
                S = fresh
            else
                S,fraction = _field_zero_trial!(mixing,S,fresh,pad,workers)
            end
        end
        row = (;step=i,mode,free_count,r_sigma,r_green,minimum_S,minimum_G,fraction)
        push!(history,row)
        observe(row)
        if stop
            return (;used=S,free_count,history,passed=free_count>=8)
        end
        previous = inner
    end
end
