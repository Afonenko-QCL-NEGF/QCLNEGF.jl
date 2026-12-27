module LinkedModularSubcellLinksTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const adaptive = (;quadrature=:adaptive,cell_level=2,guard_order=2,check_pairs=true)

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps()*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps()*10
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M8);shift=1,periods=3,workers=1,max_bytes=2^28,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    q = LT.linked_modular_offgrid(base,3)
    x = LT.linked_modular_seed(q;width=.09,mu=.071,potential=[.017,-.003,-.013])
    for k in 1:q.op.nk,e in 1:q.op.ne,z in 1:q.op.nz
        r = mod1(e,3)-2
        x.n[z,z,e,k] *= 1+.17sin(.27*e+.53z+.21k)+.11r
        x.p[z,z,e,k] *= 1+.21cos(.14*e+.16z-.61k)-.08r
    end
    return base,q,x
end

# Прямой интеграл по всем исходным граням подъячеек, включая влияние
# соседних r на дисперсию. За окном сохраняется только вещественная часть.
function sigma(q,x,ψ)
    (;nz,ne,nk) = q.op
    S = zeros(ComplexF64,nz,nz,ne+2q.pad,nk)
    for j in 1-q.pad:ne+q.pad,i in 1:ne
        d = j-i+ψ
        c = log(abs((d+.5)/(d-.5)))/(2π) - (j==i ? .5im : 0im)
        for k in 1:nk,z in 1:nz
            S[z,z,j+q.pad,k] += c*(x.n[z,z,i,k]+x.p[z,z,i,k])
        end
    end
    return S
end

# Пары на родительской оси. При ненулевой передаче одна пара заполняет
# обе ориентации n,p. Поток вверх даёт положительную мощность электронов.
function transitions(base,t,L,P)
    (;op,units) = base
    n,p = zero(L),zero(P)
    power = 0.
    for a in eachindex(t.shifts),i in 1:op.nk,j in 1:op.nk
        m = t.shifts[a]
        u,v = minmax(t.rings.group[i],t.rings.group[j])
        pair = u+v*(v-1)÷2
        for e in 1:op.ne-m,z in 1:op.nz
            l,h = (z,z,e,i),(z,z,e+m,j)
            c = t.covariance[z,1,a,pair]
            if iszero(m)
                n[l...] += op.wk[j]*c*L[h...]
                p[l...] += op.wk[j]*c*P[h...]
                continue
            end
            up,down = c*t.absorption[a],c*t.emission[a]
            n[h...] += op.wk[i]*up*L[l...]
            p[h...] += op.wk[i]*down*P[l...]
            n[l...] += op.wk[j]*down*L[h...]
            p[l...] += op.wk[j]*up*P[h...]
            net = real(up*L[l...]*P[h...]-down*L[h...]*P[l...])
            power += op.wk[i]*op.wk[j]*(m*op.step)*net
        end
    end
    power *= units.spin*op.step*units.current_scale*units.energy_scale_eV/(2π)
    return (;n,p,power)
end

function reference(base,q,x,ψ)
    S = sigma(q,x,ψ)
    G,L,P,n,p = ntuple(_->zero(x.n),5)
    faces = zeros(q.op.nz+1,q.op.ne,q.op.nk)
    powers = Dict(key=>0. for key in base.op.channels)
    for r in 1:3
        rows = r:3:q.op.ne
        φ = (r-2+ψ)/3
        z = base.op.en .+ φ*base.op.step
        @test z≈q.op.en[rows].+ψ*q.op.step rtol=8eps()
        line = (;base.line...,z)
        d = LT.linked_modular_green(line,x.U,S[:,:,r:3:end,:],
            x.n[:,:,rows,:],x.p[:,:,rows,:];balance=true)
        G[:,:,rows,:] .= d.G
        L[:,:,rows,:] .= d.L
        P[:,:,rows,:] .= d.P
        faces[:,rows,:] .= d.face_current
        for t in base.op.terms
            events = transitions(base,t,d.L,d.P)
            n[:,:,rows,:] .+= events.n
            p[:,:,rows,:] .+= events.p
            # Пара посчитана с h. Физическая мера одной цепи равна h/3.
            powers[t.channel] += events.power/3
        end
    end
    return (;G,L,P,n,p,face_current=faces,powers)
end

function power(q,en,d)
    (;op,units) = q
    total = 0.
    for k in 1:op.nk,e in 1:op.ne
        gain = tr(d.n[:,:,e,k]*d.P[:,:,e,k])
        loss = tr(d.p[:,:,e,k]*d.L[:,:,e,k])
        total += op.wk[k]*(en[e]-q.line.voltage/2)*real(gain-loss)
    end
    return units.spin*op.step*units.current_scale*units.energy_scale_eV/(2π)*total
end

function folded(A)
    nz,_,ne,nk = size(A)
    cells = reshape(A,nz,nz,3,ne÷3,nk)
    return dropdims(sum(cells;dims=3);dims=3)
end

erase(A) = repeat(folded(A)./3;inner=(1,1,3,1))

@testset "M8 в поле, три подцентра и общая фаза Фейера" begin
    base,q,x = fixture()
    @test q.pad==3*base.pad && q.line.shift==3 && q.groups.groups==3
    @test q.line.voltage≈base.line.voltage rtol=8eps()
    @test q.op.wk===base.op.wk && q.op.step==base.op.step/3
    @test q.op.stride==3*base.op.stride && q.op.channels==base.op.channels
    @test length(q.op.channels)==5 && :LO in q.op.channels && :acoustic in q.op.channels
    for (a,b) in zip(base.op.terms,q.op.terms)
        @test a.channel==b.channel && b.shifts==3 .* a.shifts
        @test b.covariance===a.covariance && b.rings===a.rings
        @test b.emission===a.emission && b.absorption===a.absorption
        if a.channel in (:LO,:acoustic)
            @test any(>(0),a.shifts)
        end
    end
    before = deepcopy(x)
    result = LT.linked_modular_step(q,x;adaptive...)
    (;info,direct) = result.cells
    @test result.used===direct.used===x && x==before
    ψ = [-sqrt(2.)/4,0.,sqrt(2.)/4]
    @test info.nodes≈ψ atol=2e-16
    @test info.weights≈fill(1/3,3) atol=2e-16
    refs = [reference(base,q,x,t) for t in ψ]
    average(key) = sum(d[key] for d in refs)/3
    for key in (:G,:L,:P,:face_current)
        @test direct.data[key]≈refs[2][key] rtol=2e-9 atol=2e-10
        @test result.data[key]≈average(key) rtol=2e-9 atol=2e-10
    end
    for key in (:n,:p)
        @test direct.fresh[key]≈refs[2][key] rtol=2e-9 atol=2e-12
        @test result.fresh[key]≈average(key) rtol=2e-9 atol=2e-12
    end
    (;op,units) = q
    d = (;n=average(:n),p=average(:p),L=average(:L),P=average(:P))
    J = average(:face_current)
    w = units.spin*op.step.*op.wk./(2π)
    profile = [sum(w[k]*real(d.L[z,z,e,k]) for k in 1:op.nk,e in 1:op.ne)
        for z in 1:op.nz]./units.target_dimless
    current = [sum(w[k]*J[z,e,k] for k in 1:op.nk,e in 1:op.ne)
        for z in 1:op.nz+1].*units.current_scale
    U,_ = LT._field_poisson(q.el,x.U,units.target_dimless,profile)
    @test result.profile≈profile rtol=2e-9 atol=2e-12
    @test result.fresh.U≈U rtol=2e-9 atol=2e-12
    @test result.moments.current≈current rtol=2e-9 atol=1e-5
    @test info.energy.balance.field≈current[1]*q.line.voltage*units.energy_scale_eV rtol=2e-9 atol=5e-7

    # Внутри ψ сверяем знаки и меру через пары и первый момент столкновений.
    # Произведение средних инжекций и кинетик измеряем отдельно.
    resolved = 0.
    for j in eachindex(ψ)
        row,a = info.rows[j],refs[j]
        v = power(q,op.en .+ ψ[j]*op.step,a)
        @test v≈sum(values(a.powers)) rtol=2e-9 atol=5e-7
        @test row.balance.fresh≈v rtol=2e-9 atol=5e-7
        for key in (:LO,:acoustic)
            @test row.powers[key]≈a.powers[key] rtol=2e-9 atol=5e-7
        end
        resolved += v/3
    end
    product = power(q,op.en,d)
    @test info.energy.balance.fresh≈resolved rtol=2e-9 atol=5e-7
    @test result.metrics.fresh≈product rtol=2e-9 atol=5e-7
    @test abs(resolved-product)>2048eps()*max(1.,abs(resolved),abs(product))
    @test info.energy.balance.fresh-result.metrics.fresh≈resolved-product rtol=2e-6

    # Меняем только различия внутри троек. Суммы по r, U и μ сохранены.
    y = result.fresh
    flat = (;n=erase(y.n),p=erase(y.p),y.U,y.mu)
    for key in (:n,:p)
        @test folded(y[key])≈folded(flat[key]) rtol=8eps()
        @test norm(y[key]-flat[key])>sqrt(eps())*norm(y[key])
    end
    next = LT.linked_modular_step(q,y;adaptive...)
    erased = LT.linked_modular_step(q,flat;adaptive...)
    @test next.used.U===erased.used.U===y.U && next.used.mu==erased.used.mu
    for key in (:G,:L,:P)
        @test norm(next.data[key]-erased.data[key])>sqrt(eps())*norm(next.data[key])
    end
    for key in (:n,:p)
        @test norm(next.fresh[key]-erased.fresh[key])>sqrt(eps())*norm(next.fresh[key])
    end
end
end
