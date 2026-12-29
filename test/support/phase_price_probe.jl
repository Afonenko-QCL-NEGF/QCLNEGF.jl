# Независимое продолжение проверки по малой матрице Грама, без изменения Solver.
module PhasePriceProbe
using LinearAlgebra
import ..PhaseProfileProbe as P
const LT = P.LT

# Z устраняет единственное условие по числу. Отклик D в малой задаче линейный.
function price(G,d,c,g,D0,wmin,limit)
    Z = nullspace(transpose(d))
    B = Symmetric(Z'*G*Z)
    e = eigvals(B)
    @assert first(e)>1.e-8*last(e)>0 && limit>=wmin
    v = Z*(B\(Z'*g))
    tau2 = dot(v,g)
    @assert tau2>0
    reach = sqrt((limit^2-wmin^2)*tau2)
    Dmin = D0 + dot(g,c)
    cost = hypot(wmin,Dmin/sqrt(tau2))
    bounded = c - clamp(Dmin,-.95*reach,.95*reach)/tau2*v
    exact = c - Dmin/tau2*v
    return (;bounded,exact,Dmin,reach,cost,tau=sqrt(tau2),e)
end

function probe(q,x,raw,a,check,old)
    @assert abs(old["base"]["Q"]-raw.Q)<1.e-13
    @assert abs(old["base"]["D"]-raw.D)<1.e-13
    @assert norm(a-old["base"]["profile"])<1.e-13
    G = stack(old["G"];dims=1)
    d,b,c = old["d"],old["b"],old["optimal"]["c"]
    metric = LT._modular_newton_metric(q,x,raw.y)
    fft = LT._modular_phase_fft(q,x)
    h = LT._modular_phase_filling(x).n
    step = 1.e-6
    probes = Float64[]
    for i in eachindex(d)
        check(i)
        t = zeros(length(d))
        t[i] = step
        z = P.shifted(x,h,t)
        @assert min(minimum(z.n),minimum(z.p))>=0
        data = LT._modular_phase_raw(q,z,fft)
        @assert abs(data.Q-raw.Q-step*d[i])<1.e-12
        push!(probes,data.D)
    end
    g = (probes.-raw.D)./step
    limit = old["base"]["W"]
    fit = price(G,d,c,g,raw.D,old["optimal"]["wr"],limit)
    errors = [old[k]["D"]-raw.D-dot(g,old[k]["c"]) for k in ("number","spatial","optimal")]
    function trial(t)
        check(12)
        z = P.shifted(x,h,t)
        sizeW = norm(LT._modular_charge_difference(metric,z,x))
        floor = min(minimum(z.n),minimum(z.p))
        Wpred = sqrt(max(0.,limit^2+2*dot(t,b)+dot(t,G*t)))
        pre = (;c=t,sizeW,floor,Wpred,Dpred=raw.D+dot(t,g),Qpred=raw.Q+dot(t,d))
        floor>=0 && sizeW<=.1 || return (;pre...,reason="bounds")
        y,r,v = P.sample(q,z,fft,metric)
        verdict = LT._modular_phase_constraint_verdict(raw,y)
        return (;pre...,P.stats(q,y,r,v,fft)...,reason=String(verdict))
    end
    bounded = trial(fit.bounded)
    exact = fit.bounded==fit.exact ? (;reason="same") : trial(fit.exact)
    return (;probes,step,g,fit,errors,bounded,exact,base=old["base"])
end
end
