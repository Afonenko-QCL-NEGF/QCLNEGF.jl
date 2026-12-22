# Обе кинетики рассчитаны независимо. Сумма L+P остаётся положительной
# и в ячейках, где скачок G вычислялся бы с потерей значащих цифр.
function _bdd_thermal_spectrum(L,P,w)
    iszero(w.stride) || throw(ArgumentError("требуется нулевое поле"))
    r,c,m,nk=size(L)
    size(L)==size(P) && r==c && m==length(w.f)==length(w.fb) ||
        throw(DimensionMismatch("оси тепловой свёртки"))
    A=similar(L,Float64)
    for k in 1:nk,e in 1:m
        scale=err=0.
        f,fb=w.f[e],w.fb[e]
        @inbounds for j in 1:r,i in 1:r
            l,p=L[i,j,e,k],P[i,j,e,k]
            v=.5*(real(l+p)+real(L[j,i,e,k]+P[j,i,e,k]))
            A[i,j,e,k]=v
            scale+=v^2
            err+=abs2(l-f*v)+abs2(p-fb*v)
        end
        isfinite(scale) && err<=1.e-20*max(scale,1.) ||
            throw(ArgumentError("кинетики не образуют вещественный тепловой спектр"))
    end
    return A
end

function _bdd_thermal_inject(op,w,sub,mu,kT,lo,workers)
    L,P=map(u->u.green,lo.kinetics)
    A=_bdd_thermal_spectrum(L,P,w)
    tile=_field_radial_tile(sub.length,sub.pad)
    plan=_bdd_real_plan(op,sub,w.lower,mu,kT;tile)
    r=size(A,1)
    W=Array{Float64}(undef,r,r,sub.length,size(A,4))
    _bdd_thermal_scatter!(W,plan,op,A,w,workers)
    n=similar(W,ComplexF64)
    p=similar(n)
    _bdd_occupy!(n,p,W,w)
    return (;n,p)
end
