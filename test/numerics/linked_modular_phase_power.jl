module LinkedModularPhasePowerTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture(id,m,factor)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(id);shift=m,periods=3,workers=1,max_bytes=2^27,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    q = LT.linked_modular_offgrid(base,factor)
    x = LT.linked_modular_seed(q;width=.09,mu=.071,potential=[.017,-.003,-.013])
    for k in 1:q.op.nk,e in 1:q.op.ne,z in 1:q.op.nz
        x.n[z,z,e,k] *= 1+.17sin(.27*e+.53z+.21k)
        x.p[z,z,e,k] *= 1+.21cos(.14*e+.16z-.61k)
    end
    return base,q,x
end

# Прямое среднее полных физических матриц по соседним подузлам.
function average(A,s)
    nz,_,ne,nk = size(A)
    B = reshape(A,nz,nz,s,ne÷s,nk)
    return dropdims(sum(B;dims=3);dims=3) ./ s
end

# Независимая сверка разложения через полные следы. Вместо произведения
# центрированных сомножителей вычитаем произведение средних из среднего.
function check_terms(base,q,L,P,source,info)
    (;op,units) = q
    s = q.offgrid.factor
    l,h,n,p = map(X->average(X,s),(L,P,source.n,source.p))
    coord = covn = covp = raw = mean = 0.
    for k in 1:op.nk,j in 1:base.op.ne
        w = units.spin*base.op.step*op.wk[k]*units.current_scale/(2π)
        E = (base.op.en[j]-base.line.voltage/2)*units.energy_scale_eV
        gn = real(tr(n[:,:,j,k]*h[:,:,j,k]))
        gp = real(tr(p[:,:,j,k]*l[:,:,j,k]))
        mean += w*E*(gn-gp)
        for a in 1:s
            e = (j-1)*s+a
            delta = (a-(s+1)÷2)*op.step*units.energy_scale_eV
            gain = real(tr(source.n[:,:,e,k]*P[:,:,e,k]))
            loss = real(tr(source.p[:,:,e,k]*L[:,:,e,k]))
            raw += w/s*(E+delta)*(gain-loss)
            coord += w/s*delta*(gain-loss)
            covn += w/s*E*(gain-gn)
            covp -= w/s*E*(loss-gp)
        end
    end
    @test info.coordinate≈coord atol=1.e-9
    @test info.covariance_n≈covn atol=1.e-9
    @test info.covariance_p≈covp atol=1.e-9
    @test info.delta≈raw-mean atol=1.e-9
    @test abs(info.remainder)<=1.e-9
    return (;mean,raw)
end

function compare_channel(row,ref)
    for k in (:gain,:loss,:collision,:power)
        @test row[k]≈ref[k] rtol=1.e-10 atol=1.e-9
    end
    for k in (:elastic,:absorption,:emission,:absorption_power,:emission_power)
        @test row[k]≈ref.pairs[k] rtol=1.e-10 atol=1.e-9
    end
    @test row.pair_power≈ref.pairs.power atol=1.e-9 rtol=1.e-10
    @test row.pair_power≈row.absorption_power-row.emission_power atol=1.e-9
    @test row.pair_power≈row.power atol=1.e-9
end

@testset "Баланс реального шага на совпадающих физических парах" begin
    for (id,m,s) in ((:M3,1,3),(:M4,-2,3),(:M5,1,5),(:M6,-1,3),(:M7,3,3),(:M8,-2,5))
        base,q,x = fixture(id,m,s)
        r = LT.linked_modular_step(q,x;check_pairs=true)
        (;L,P) = r.data
        saved = deepcopy((L,P,r.used,r.fresh))
        v = LT.linked_modular_phase_power(q,r)
        @test saved==(L,P,r.used,r.fresh)
        @test (v.factor,v.ne,v.shift)==(s,q.op.ne,s*m)
        @test keys(v.channels)==q.op.channels
        @test v.left_current≈r.moments.current[1] atol=1.e-6
        @test v.field≈r.metrics.field atol=1.e-9
        @test v.field≈v.left_current*q.line.voltage*q.units.energy_scale_eV atol=1.e-9
        for k in keys(v.resolved)
            @test v.resolved[k]≈r.metrics[k] atol=1.e-9 rtol=1.e-10
        end
        for k in (:used,:fresh)
            d = check_terms(base,q,L,P,r[k],v[k])
            @test v.resolved[k]≈d.raw atol=1.e-9
            @test v.mean[k]≈d.mean atol=1.e-9
        end
        @test v.mean.field_plus_used≈v.field+v.mean.used atol=1.e-9
        @test v.mean.field_plus_fresh≈v.field+v.mean.fresh atol=1.e-9
        @test v.fresh.delta≈v.resolved.field_plus_fresh-v.mean.field_plus_fresh atol=1.e-9
        @test abs(v.fresh.coordinate)<=1.e-9
        @test maximum(v.commute)<=1.e-10
        # Эталон на исходной оси и свёртка на подузлах собраны полным путём.
        l,h = average(L,s),average(P,s)
        collapsed = LT.linked_modular_scatter(base.op,l,h)
        resolved = LT.linked_modular_scatter(q.op,L,P)
        (;spin,current_scale,energy_scale_eV) = q.units
        events = LT.linked_modular_power(base.op,l,h,collapsed.by_channel;
            spin,current_scale,energy_scale_eV,voltage=base.line.voltage,check_pairs=true)
        @test average(r.fresh.n,s)≈collapsed.n rtol=1.e-10
        @test average(r.fresh.p,s)≈collapsed.p rtol=1.e-10
        for t in q.op.terms
            c = v.channels[t.channel]
            @test maximum(c.commute)<=1.e-10
            compare_channel(c.resolved,r.channels[t.channel])
            compare_channel(c.mean,events[t.channel])
            check_terms(base,q,L,P,resolved.by_channel[t.channel],c)
            @test abs(c.coordinate)<=1.e-9
            if all(iszero,t.shifts)
                @test iszero(c.resolved.pair_power) && iszero(c.mean.pair_power)
                @test abs(c.delta)<=1.e-9
            end
        end
        for k in (:delta,:coordinate,:covariance_n,:covariance_p)
            @test sum(c->c[k],v.channels)≈v.fresh[k] atol=1.e-9
        end
    end
end

# Одна разрешённая пара LO. Входы только для измерения произведения.
# На нижнем конце есть L, на верхнем P. Эмиссия в точности нулевая.
# Перестановка одного конца меняет ковариацию при прежних средних.
function one_pair(base,q,alpha,beta)
    (;op,units) = q
    s = q.offgrid.factor
    t = only(t for t in op.terms if t.channel===:LO)
    u = only(t for t in base.op.terms if t.channel===:LO)
    L = zeros(ComplexF64,op.nz,op.ne,op.nk)
    P = zero(L)
    for a in 1:s
        d = a-2
        L[1,a,1] = 1+alpha*d
        P[1,a+op.stride,2] = 1+beta*d
    end
    function buffers(A,B)
        return (;L=A,P=B,part=(;n=zero(A),p=zero(B)),total=(;n=zero(A),p=zero(B)))
    end
    reduced(A) = dropdims(sum(reshape(A,op.nz,s,base.op.ne,op.nk);dims=2);dims=2) ./ s
    raw,avg = buffers(L,P),buffers(reduced(L),reduced(P))
    scales = (;units...,q.line.voltage)
    a = LT._modular_phase_channel!(op,t,raw,scales,1,nothing)
    b = LT._modular_phase_channel!(base.op,u,avg,scales,1,nothing)
    c = LT._modular_phase_contrast(op,base.op,scales,s,raw,avg,raw.part,avg.part,a.power-b.power)
    # M4 имеет две группы LO, номер (1,2) в треугольном хранении равен 2.
    rate = units.spin*units.current_scale*base.op.step*op.wk[1]*op.wk[2]*
        only(t.absorption)*t.covariance[1,1,1,2]/(2π)
    power = rate*op.stride*op.step*units.energy_scale_eV
    @test power>0
    @test iszero(a.emission) && iszero(b.emission)
    @test b.absorption≈rate rtol=1.e-12
    @test a.pair_power≈power*(1+2alpha*beta/3) rtol=1.e-12
    @test b.pair_power≈power rtol=1.e-12
    @test abs(c.coordinate)<=1.e-12*power
    @test abs(c.remainder)<=1.e-12*power
    @test c.delta≈power*2alpha*beta/3 atol=1.e-12*power
    return c.delta
end

@testset "Постоянные фазы и перестановка одного партнёра" begin
    base,q,_ = fixture(:M4,1,3)
    flat = one_pair(base,q,0.,0.)
    positive = one_pair(base,q,.5,.75)
    negative = one_pair(base,q,.5,-.75)
    both = one_pair(base,q,-.5,-.75)
    @test negative<0<positive
    @test abs(flat)<=1.e-10*positive
    @test negative≈-positive rtol=1.e-10
    @test both≈positive rtol=1.e-10
end

@testset "Подмена фаз, пары, мощности или ресурса" begin
    base,q,x = fixture(:M5,1,3)
    r = LT.linked_modular_step(q,x;check_pairs=true)
    power = LT.linked_modular_phase_power
    plan = LT.linked_modular_phase_plan
    (;nz,ne,nk) = q.op
    p = plan(nz,ne,nk,3)
    @test p.disk_bytes==0
    @test p.extra_bytes==32nz^2*ne*nk+8nz+256nz*ne*nk+1024ne+4096
    @test p.extra_bytes>=sizeof(x.n)+sizeof(x.p)+sizeof(x.U)
    @test_throws ArgumentError plan(nz,ne,0,3)
    @test_throws ArgumentError plan(nz,ne-1,nk,3)
    @test_throws ArgumentError plan(nz,ne,nk,2)
    @test_throws ArgumentError plan(typemax(Int),ne,nk,3)
    required = q.storage.required_bytes+p.extra_bytes
    @test_throws ArgumentError power((;q...,max_bytes=required-1),r)
    @test power((;q...,max_bytes=required),r).factor==3
    @test_throws ArgumentError power(base,r)
    @test_throws ArgumentError power(q,LT.linked_modular_step(q,x))
    @test_throws ArgumentError power(q,(;r...,metrics=(;r.metrics...,field=r.metrics.field+1.)))
    tamper = deepcopy(r)
    tamper.fresh.n[1,1,3,1] += .2
    @test_throws ArgumentError power(q,tamper)
    tamper = deepcopy(r)
    tamper.data.P[:,:,1:3,:] .= reverse(tamper.data.P[:,:,1:3,:];dims=3)
    @test_throws ArgumentError power(q,tamper)
    lo = r.channels.LO
    changed = (;lo...,pairs=(;lo.pairs...,emission_power=lo.pairs.emission_power+1.))
    @test_throws ArgumentError power(q,(;r...,channels=(;r.channels...,LO=changed)))
    for key in (:shifts,:emission)
        op = deepcopy(q.op)
        t = only(t for t in op.terms if t.channel===:LO)
        getproperty(t,key)[1] += 1
        @test_throws ArgumentError power((;q...,op),r)
    end
end
end
