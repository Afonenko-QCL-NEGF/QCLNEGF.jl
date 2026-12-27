module LinkedModularRadialBalanceTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function state(q)
    x = LT.linked_modular_seed(q;width=.075,mu=.019,potential=[-.015,.011,.003])
    iszero(q.line.shift) && return x
    for k in 1:q.op.nk, e in 1:q.op.ne
        for i in 1:q.op.nz
            x.n[i,i,e,k] = .017+.003i+.002k+.01*e/q.op.ne+.002sin(e+i)
            x.p[i,i,e,k] = .048-.001i+.005k-.017*e/q.op.ne+.004cos(e-k)
        end
        if q.model.covariance===:full
            u = [.04cis(.13e0*e),.02im*k,.03]
            v = [.025,.05cis(.23e0*e),.03im]
            x.n[:,:,e,k] .+= Hermitian(u*u')
            x.p[:,:,e,k] .+= Hermitian(v*v')
        end
    end
    return x
end

# Два отрезка разной ширины в каждом из двух колец. Правило середины
# на каждом отрезке точно интегрирует 1 и t. Номер узла общий для всех E.
function panels(q)
    return map(1:2) do k
        lo,hi = q.radial.faces[k:k+1]
        a = (.25,.625)[k]
        mid = lo+a*(hi-lo)
        nodes,weights = [(lo+mid)/2,(mid+hi)/2],[a,1-a]
        @test dot(nodes,weights)≈(lo+hi)/2 rtol=8eps()
        (;nodes,weights)
    end
end

# Независимая окаймлённая система в исходных координатах, без перехода
# в метрику корня ширин. Фиксированный заряд доноров вносится один раз.
function potential(q,profile)
    (;profiles,grids,scales) = q.el
    w = grids.wˣ
    A = LT.RefOps.build_poisson_matrix(profiles,grids)
    b = scales.λ_P .* (q.units.target_dimless .* profile ./ w .- profiles.Nᴰ)
    return ([A ones(length(w)); w' 0.] \ [b;0.])[1:end-1]
end

@views function trace_defect(q,x,y)
    error = 0.
    for k in 1:q.op.nk, e in 1:q.op.ne
        z = tr(x.n[:,:,e,k]*y.P[:,:,e,k]-x.p[:,:,e,k]*y.L[:,:,e,k])
        error = max(error,abs(real(z)-sum(y.collision[:,e,k])))
    end
    return error
end

# Сначала суммируем по энергии на каждом подузле. Исходную меру
# восстанавливаем из границ в t, не из весов оператора рассеяния.
@views function check_direct(q,x,sigma,rules,samples,out)
    (;op,line,units) = q
    (;nz,ne,nk) = op
    (;data,moments,metrics) = out
    W = diff(q.radial.faces)/(4π)
    @test W≈op.wk rtol=16eps()
    profile = zeros(nz,2)
    current,flux = zeros(nz+1),zeros(nz+1)
    source,excluded = zeros(nz),zeros(nz)
    collision,seam = zeros(ne),zeros(ne,2)
    for a in 1:2, k in 1:nk, e in 1:ne
        y = samples[a]
        weight = W[k]*rules[k].weights[a]*units.spin*op.step/(2π)
        L,P = y.L[:,:,e,k],y.P[:,:,e,k]
        profile[:,a] .+= weight .* real.(diag(L)) ./ units.target_dimless
        factor = weight*units.current_scale
        energy = (op.en[e]-line.voltage/2)*units.energy_scale_eV
        J = y.face_current[:,e,k]
        current .+= factor .* J
        flux .+= (factor*energy) .* J
        seam[e,1] += factor*J[1]
        seam[e,2] += factor*J[end]
        source .+= factor .* y.collision[:,e,k]
        excluded .+= factor .* y.excluded[:,e,k]
        collision[e] += factor*real(tr(x.n[:,:,e,k]*P-x.p[:,:,e,k]*L))
    end
    total = vec(sum(profile;dims=2))
    @test out.profile≈total rtol=2.e-12
    @test metrics.I≈sum(total) rtol=2.e-12
    @test out.fresh.U≈potential(q,total) rtol=2.e-12 atol=2.e-12
    @test abs(dot(q.el.grids.wˣ,out.fresh.U))<2.e-12
    U = sum(potential(q,v) for v in eachcol(profile))
    @test U-out.fresh.U≈potential(q,zeros(nz)) rtol=2.e-12 atol=2.e-12
    @test moments.current≈current rtol=2.e-11 atol=1.e-6
    @test moments.flux≈flux rtol=2.e-11 atol=1.e-8
    @test moments.source≈source rtol=2.e-11 atol=1.e-6
    @test moments.excluded≈excluded rtol=2.e-11 atol=1.e-6
    @test moments.seam≈seam rtol=2.e-11 atol=1.e-6
    @test moments.collision[:,1]≈collision rtol=2.e-11 atol=1.e-6
    @test metrics.used≈dot(op.en.-line.voltage/2,collision)*units.energy_scale_eV rtol=2.e-11 atol=1.e-8
    @test metrics.field≈current[1]*line.voltage*units.energy_scale_eV rtol=2.e-11 atol=1.e-8
    @test trace_defect(q,x,data)<1.e-10
    local_error = seam_error = 0.
    for k in 1:nk, e in 1:ne
        J = data.face_current[:,e,k]
        C = sigma[:,:,e+q.pad,k]*data.L[:,:,e,k]+x.n[:,:,e,k]*data.G[:,:,e,k]'
        local_error = max(local_error,norm(2imag.(diag(C))-data.collision[:,e,k],Inf),
            norm(-diff(J)+data.collision[:,e,k]-data.excluded[:,e,k]-data.continuity[:,e,k],Inf))
        j = e+line.shift
        1<=j<=ne && (seam_error = max(seam_error,abs(J[end]-data.face_current[1,j,k])))
    end
    @test local_error<1.e-10
    @test seam_error<1.e-10
end

# Один переход между двумя независимыми радиусами, включая одно кольцо.
# В M10 сохраняются все недиагональные члены пространственной ковариации.
function event(C,L,P)
    size(C,2)==1 && return dot(vec(C),real.(diag(L).*diag(P)))
    return real(tr((C.*L)*P))
end

@views function check_channel(q,rules,samples,t,y)
    @test isnothing(t.probes)
    (;op,units) = q
    W = diff(q.radial.faces)/(4π)
    rate = units.spin*op.step*units.current_scale/(2π)
    elastic = absorption = emission = power = cross = 0.
    for i in 1:2, j in 1:2, a in 1:2, b in 1:2, (r,m) in enumerate(t.shifts)
        g,h = minmax(t.rings.group[i],t.rings.group[j])
        C = t.covariance[:,:,r,g+(h-1)*h÷2]
        w = rate*W[i]*W[j]*rules[i].weights[a]*rules[j].weights[b]
        low,high = samples[a],samples[b]
        for e in 1:op.ne-m
            up = w*event(C,low.L[:,:,e,i],high.P[:,:,e+m,j])
            if iszero(m)
                elastic += up
                pair = up
            else
                u = t.absorption[r]*up
                d = w*t.emission[r]*event(C,high.L[:,:,e+m,j],low.P[:,:,e,i])
                absorption += u
                emission += d
                power += (u-d)*m*op.step*units.energy_scale_eV
                pair = u+d
            end
            i==j && a!=b && (cross += pair)
        end
    end
    total = elastic+absorption+emission
    tol = 2.e-11*(y.gain+y.loss)
    ptol = tol*units.energy_scale_eV*maximum(abs,op.en.-q.line.voltage/2)
    @test cross>tol
    @test abs(y.gain-total)<=tol && abs(y.loss-total)<=tol
    @test abs(y.collision)<=tol
    @test abs(y.pairs.elastic-elastic)<=tol
    @test abs(y.pairs.absorption-absorption)<=tol
    @test abs(y.pairs.emission-emission)<=tol
    @test abs(y.power-power)<=ptol && abs(y.pairs.power-power)<=ptol
    return power
end

function check_rules(q)
    x = state(q)
    sigma = LT.linked_modular_sigma(x.n,x.p;q.pad,q.workers,q.max_bytes)
    rules = panels(q)
    samples = map(1:2) do a
        line = LT._modular_radial_line(q,[r.nodes[a] for r in rules])
        LT.linked_modular_green(line,x.U,sigma,x.n,x.p;balance=true)
    end
    data = LT._modular_radial_response(q,x,sigma,rules;balance=true)
    for key in (:G,:L,:P,:face_current,:collision,:excluded,:continuity), k in 1:2
        slice(y) = selectdim(y[key],ndims(y[key]),k)
        a,b = rules[k].weights
        @test slice(data)≈a*slice(samples[1])+b*slice(samples[2]) rtol=8eps() atol=8eps()
    end
    @test data.residual==max.(samples[1].residual,samples[2].residual)
    out = LT._modular_complete_step(q,x,data;check_pairs=true)
    @test out.metrics.jump<1.e-10 && out.metrics.psd_relative>=-1.e-10
    if iszero(q.line.shift)
        @test out.metrics.kms<1.e-10
        @test maximum(abs,out.moments.current)<1.e-5
    end
    check_direct(q,x,sigma,rules,samples,out)
    parts = map(1:2) do a
        w = reshape([r.weights[a] for r in rules],1,1,1,:)
        LT.linked_modular_scatter(q.op,w.*samples[a].L,w.*samples[a].P;channels=false)
    end
    @test out.fresh.n≈parts[1].n+parts[2].n rtol=2.e-12
    @test out.fresh.p≈parts[1].p+parts[2].p rtol=2.e-12
    power = sum(check_channel(q,rules,samples,t,out.channels[t.channel]) for t in q.op.terms)
    @test out.metrics.fresh≈power rtol=2.e-11 atol=1.e-8

    # Меняем только доли двух узлов первого кольца для P. Положительность,
    # первичный ток, заряд и взаимность свежих пар не выявляют ошибку.
    P = copy(data.P)
    @views P[:,:,:,1] .= .75 .* samples[1].P[:,:,:,1] .+ .25 .* samples[2].P[:,:,:,1]
    bad = LT._modular_complete_step(q,x,(;data...,P);check_pairs=true)
    @test bad.profile==out.profile && bad.fresh.U==out.fresh.U
    @test bad.moments.current==out.moments.current && bad.fresh.n==out.fresh.n
    @test !isapprox(bad.fresh.p,out.fresh.p;rtol=1.e-8)
    @test bad.metrics.psd_relative>=-1.e-10
    @test all(y->abs(y.collision)<=2.e-11*(y.gain+y.loss),bad.channels)
    @test bad.metrics.jump>1.e-6
    @test :jump in LT.linked_modular_failures(bad.metrics,q.line.shift)
    @test trace_defect(q,x,bad.data)>1.e-6
end

@testset "Общая мера в цепи БДД и независимые партнёры рассеяния" begin
    c = joint_grid()
    faces = [c.g.x .- c.g.wˣ/2;last(c.g.x)+last(c.g.wˣ)/2] .* (1e9*c.s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps()*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",c.phys.interfaces))<=16eps()*10
    for (model,shift) in ((:M5,4),(:M8,-4),(:M10,4),(:M8,0))
        @testset "$model, сдвиг $shift" begin
            q = LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,
                LT.linked_modular_model(model);shift,periods=3,workers=1,max_bytes=2^27,phases=9,
                la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
            check_rules(q)
        end
    end
end
end
