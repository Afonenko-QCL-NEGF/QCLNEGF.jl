# При одной температуре электронов и фононов L=fA и P=fb A.
# Для каждого сдвига ±Ω сумма двух кинетик даёт веса
# ½ ± tanh(Ω/2kT) (f(E±Ω)−½). На упругой вершине вес единичный.
# Применяется только при подготовке нулевого поля.
# При нулевом поле и одной температуре электронов и фононов
# G Γ G† в вещественной раме симметрична. Проверку мнимой и
# кососимметричной части перед свёрткой выполняет _bdd_thermal_spectrum.
function _bdd_real_plan(op,rule,z,μ,kT;tile=rule.length)
    tile isa Int && tile>0 || throw(ArgumentError("неверная длина участка свёртки"))
    length(z)==rule.length+2rule.pad || throw(DimensionMismatch("запас обеих границ"))
    p=_contour_plan(op,rule,z,μ,kT;workrows=0)
    isreal(p.Q) && isreal(p.P) || throw(ArgumentError("требуется вещественная рама"))
    rows=min(tile,rule.length)
    work=Array{Float64}(undef,rows+2rule.pad,length(op.wk),length(p.pairs))
    plus=Matrix{Float64}(undef,size(p.plus))
    return (;p...,Q=real.(p.Q),P=real.(p.P),work,odd=nothing,plus,minus=similar(plus))
end

function _bdd_thermal_lift!(S,plan,op,A::AbstractArray{Float64,4},f,workers)
    if get(op,:reduced,false)
        _bdd_thermal_lift!(view(S,:,:,:,1:1),_single_plan(plan,op),_single_op(op),
            _radial_sum(A,op.wk),f,workers)
        return _replicate_radial!(S)
    end
    @assert size(plan.work,1)==size(A,3)==length(f)
    _field_lift!(plan,A,plan.work,false,workers)
    _bdd_real_shift!(plan,f,workers)
    _field_lower!(S,plan,op,A,false,workers)
    return nothing
end

# Факторы меняются с μ, фазой и началом участка. Вторая матрица
# (f−½)A не нужна. Пары хранятся по одному треугольнику, сдвиги
# ±Ω считываются до изменения первой строки своего блока.
function _bdd_real_shift!(p,f,workers)
    (;work,plus,minus,shifts,t)=p
    pad=maximum(shifts)
    n=size(work,1)-2pad
    for g in eachindex(shifts)
        h=shifts[g]
        a=t[g]
        @inbounds @simd for i in 1:n
            plus[i,g]=.5+a*(f[i+pad+h]-.5)
            minus[i,g]=.5-a*(f[i+pad-h]-.5)
        end
    end
    return _bdd_real_rows!(p,workers,Val(iszero(mod(n,64)) ? 64 : 0))
end

function _bdd_real_rows!(p,workers,::Val{full}) where full
    (;C,plus,minus,shifts,work)=p
    pad,ng=maximum(shifts),length(shifts)
    m,nk,nt=size(work)
    n=m-2pad
    X=vec(work)
    N._production_worker_ranges!(nt,min(nt,workers);nested=true) do _,lo,hi
        B=Vector{Float64}(undef,64)
        tile=Matrix{Float64}(undef,64,nk)
        @inbounds for l in lo:hi
            first=(l-1)*nk*m
            for offset in 0:64:n-1
                rows=full==0 ? min(64,n-offset) : full
                fill!(tile,0.)
                for k in 1:nk
                    src=first+offset+(k-1)*m+pad
                    for g in 1:ng
                        ix=(k-1)*ng+g
                        h=shifts[g]
                        if iszero(h)
                            @simd ivdep for i in 1:rows
                                B[i]=X[src+i]
                            end
                        else
                            @simd ivdep for i in 1:rows
                                B[i]=muladd(plus[offset+i,g],X[src+h+i],minus[offset+i,g]*X[src-h+i])
                            end
                        end
                        for q in 1:nk
                            b=C[ix,q,l]
                            @simd ivdep for i in 1:rows
                                tile[i,q]=muladd(b,B[i],tile[i,q])
                            end
                        end
                    end
                end
                for q in 1:nk
                    dest=first+offset+(q-1)*m
                    @simd ivdep for i in 1:rows
                        X[dest+i]=tile[i,q]
                    end
                end
            end
        end
    end
    return nothing
end

function _bdd_thermal_scatter!(S,plan,op,A,w,workers)
    iszero(w.stride) || throw(ArgumentError("требуется тепловое равновесие"))
    n,nk=size(S,3),size(S,4)
    pad=maximum(plan.shifts)
    tile=size(plan.work,1)-2pad
    r=size(plan.Q,2)
    eltype(A)===eltype(plan.work)===Float64 && isnothing(plan.odd) ||
        throw(ArgumentError("требуется вещественная матрица"))
    size(A)==(r,r,n+2pad,nk) && size(S)==(r,r,n,nk) && length(w.f)==size(A,3) &&
        size(plan.plus,1)==n && 0<tile<=n ||
        throw(DimensionMismatch("оси тепловой ширины"))
    for offset in 1:tile:n
        fin=min(offset+tile-1,n)
        m=fin-offset+1+2pad
        function block(x)
            _,k,l=size(x)
            return reshape(view(vec(x),1:m*k*l),m,k,l)
        end
        active=(;plan...,work=block(plan.work))
        rows=offset:fin+2pad
        _bdd_thermal_lift!(view(S,:,:,offset:fin,:),active,op,view(A,:,:,rows,:),
            view(w.f,rows),workers)
    end
    all(isfinite,S) || error("нечисловая тепловая ширина")
    return S
end
