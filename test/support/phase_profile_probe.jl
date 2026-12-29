# Инструмент проверки при фиксированных Γ,U. Не входит в карту подготовки.
module PhaseProfileProbe

import QCLNEGF
using LinearAlgebra
const LT = QCLNEGF.LinkedTransport

# Одно общее условие d'c = -Q. Вырождение не маскируем регуляризацией.
function minimum_on_sheet(G,b,d,Q)
    dot(d,d)>eps() || return (;reason="empty")
    c0 = (-Q/dot(d,d))*d
    Z = nullspace(transpose(d))
    B = Symmetric(Z'*G*Z)
    e = eigvals(B)
    first(e)>1.e-8*last(e)>0 || return (;reason="rank",e)
    c = c0-Z*(B\(Z'*(b+G*c0)))
    return (;reason="ok",e,c)
end

function shifted(x,h,c)
    dn = h .* reshape(c,:,1,1,1)
    return (;x...,n=x.n.+dn,p=x.p.-dn)
end

function profile(q,z,fft)
    s = LT._modular_phase_sigma(q,z,fft)
    v = LT._modular_phase_response(q,z,s)
    return LT._modular_phase_profile(q,v.L,z.weights)
end

function sample(q,z,fft,metric)
    raw = LT._modular_phase_raw(q,z,fft)
    r = LT._modular_charge_difference(metric,raw.y,z)
    return raw,r,profile(q,z,fft)
end

function stats(q,raw,r,a,fft)
    (;Q=raw.Q,D=raw.D,residual=raw.residual,m=raw.m,W=norm(r),profile=a,next_profile=profile(q,raw.y,fft))
end

function probe(q,x,raw,a,check)
    (;profiles,grids,scales) = q.el
    B = Matrix(LT.RefOps.build_poisson_matrix(profiles,grids))
    w,N,λ,sheet = grids.wˣ,profiles.Nᴰ,scales.λ_P,q.units.target_dimless
    target = w .* (N .+ (B*x.U)./λ) ./ sheet
    @assert abs(sum(target)-1)<1.e-12
    fft = LT._modular_phase_fft(q,x)
    h = LT._modular_phase_filling(x).n
    metric = LT._modular_newton_metric(q,x,raw.y)
    r = LT._modular_charge_difference(metric,raw.y,x)
    n = length(target)
    C = zeros(n,n)
    A = Vector{Vector{Float64}}()
    t = 0.125
    for j in 1:n
        check(j)
        c = zeros(n)
        c[j] = t
        z = shifted(x,h,c)
        @assert min(minimum(z.n),minimum(z.p))>=0
        y,m = LT._modular_phase_prepare_map(q,z,:damped,fft)
        v = profile(q,z,fft)
        @assert abs(sum(v)-m.I)<1.e-12
        C[:,j] .= (v.-a)./t
        p = LT._modular_charge_difference(metric,y,z)
        p .= (p.-r)./t
        push!(A,p)
    end
    check(n+1)
    test = [isodd(i) ? t : -t for i in 1:n]
    z = shifted(x,h,test)
    v = profile(q,z,fft)
    y,_ = LT._modular_phase_prepare_map(q,z,:damped,fft)
    p = LT._modular_charge_difference(metric,y,z)
    pred = copy(r)
    for j in 1:n
        axpy!(test[j],A[j],pred)
    end
    err_profile = norm(v-a-C*test)/norm(C*test)
    err_r = norm(p-pred)/norm(pred)
    @assert max(err_profile,err_r)<1.e-9
    G = [dot(u,v) for u in A,v in A]
    b = [dot(u,r) for u in A]
    d = vec(sum(C;dims=1))
    s = svdvals(C)
    fit = minimum_on_sheet(G,b,d,raw.Q)
    function trial(c)
        check(n+2)
        z = shifted(x,h,c)
        step = norm(LT._modular_charge_difference(metric,z,x))
        floor = min(minimum(z.n),minimum(z.p))
        fp = a+C*c
        wr = sqrt(max(0.,dot(r,r)+2*dot(c,b)+dot(c,G*c)))
        pre = (;c,step,floor,fp,wr)
        floor>=0 && step<=.1 || return (;pre...,reason="bounds")
        lt,r2,p2 = sample(q,z,fft,metric)
        verdict = LT._modular_phase_constraint_verdict(raw,lt)
        improvement = abs(lt.D)<abs(raw.D) && lt.residual<=raw.residual && norm(r2)<=norm(r)
        return (;pre...,stats(q,lt,r2,p2,fft)...,reason=String(verdict),improvement,
            error_profile=norm(p2-fp),error_W=abs(norm(r2)-wr))
    end
    number = sum(d)>sqrt(eps()) ? trial(fill(-raw.Q/sum(d),n)) : (;reason="rank")
    spatial = last(s)>sqrt(eps())*first(s) ? trial(C\(target-a)) : (;reason="rank")
    optimal = fit.reason=="ok" ? trial(fit.c) : (;reason=fit.reason)
    rows(M) = [collect(row) for row in eachrow(M)]
    return (;w,N,lambda=λ,sheet,B=rows(B),U=x.U,target,base=stats(q,raw,r,a,fft),
        C=rows(C),G=rows(G),b,d,s,fit,number,spatial,optimal,err_profile,err_r)
end
end
