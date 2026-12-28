module LinkedModularCellGuardMomentsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture(cells=[1,1,1])
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,shift;id=:E0,backend=:band,dispersion=:causal,workers=1)
    model = id===:E0 ? LT.linked_modular_model(:E0;representation=:bdd_coordinates) :
        LT.linked_modular_model(id)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,backend,dispersion,workers,max_bytes=2^27,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function source(q;full=false)
    (;nz,ne,nk) = q.op
    U = collect(range(-.0137,.0173;length=nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.012,potential=U)
    for k in 1:nk,j in 1:ne
        x.n[:,:,j,k] .*= 1+.08sin(.21j+.7k)
        x.p[:,:,j,k] .*= 1+.09cos(.16j-.4k)
        if full
            v = [.025cis(.31i+.27j)+.01k for i in 1:nz]
            w = [.043cis(-.13i+.08j)+.006im*k for i in 1:nz]
            x.n[:,:,j,k] .+= v*v'
            x.p[:,:,j,k] .+= w*w'
        end
    end
    return x
end

# Независимый эталон. В каждом физическом периоде вычисляем Σ явной
# суммой по всей оси источников, включая дисперсию на обоих запасах.
# Обращаем полную матрицу на общих торцах, в том числе для Ванье.
function direct_moments(q,x,order)
    (;nz,ne,nk,en,step) = q.op
    (;h,shift,voltage,spaces) = q.line
    d = iszero(shift) ? ne : abs(shift)
    rule = LT.gauss_rule(order)
    Γ = x.n+x.p
    mass,m1,m2 = zero(Γ),zero(Γ),zero(Γ)
    edge = zeros(ne,nk)
    edge_height = Inf
    rows(j) = (j-1)*nz+1:j*nz
    for lane in 1:d,k in 1:nk
        energies = collect(lane:d:ne)
        shift<0 && reverse!(energies)
        origin = energies[1+fld(length(energies),2)]
        space = only(s for s in spaces if s.periods==length(energies)+2h)
        (;W,offsets) = space
        H = Matrix(LT._modular_open_hamiltonian(space,k,x.U,voltage))
        for a in 1:order,sign in (-1,1)
            # Параметр t имеет единичный модуль. Направление обхода
            # верхней полуокружности совпадает с ростом энергии.
            v = (1+rule.nodes[a])/2
            θ = (π/2)*v^3
            t = complex(sign*cos(θ),sin(θ))
            w = (3/16)*step*rule.weights[a]*v^2*complex(sin(θ),-sign*cos(θ))
            z = en[origin]+step*t/2
            B = z*I-H
            for (j,m) in enumerate(offsets)
                block = view(B,rows(j),rows(j))
                for l in 1:ne
                    u = z+m*voltage-en[l]
                    coeff = (log(u+step/2)-log(u-step/2))/(2π)
                    block .-= coeff .* view(Γ,:,:,l,k)
                end
            end
            G = W*inv(W'*B*W)*W'
            for (j,e) in enumerate(energies)
                span = rows(j+h)
                R = view(G,span,span)
                for (A,weight) in ((mass,w),(m1,w*t),(m2,w*t*t))
                    T = weight*R
                    view(A,:,:,e,k) .+= im .* (T-T')
                end
                if a==1
                    edge[e,k] -= imag(z)*imag(tr(R))
                    edge_height = min(edge_height,imag(z))
                end
            end
        end
    end
    return (;mass,m1,m2,edge,edge_height)
end

@testset "Масса, комплексные моменты и ядро Пуассона на общей Σ" begin
    c,w = fixture(),fixture([3,3,3])
    order = 5
    for (sample,id,shift,full) in ((c,:E0,0,false),(c,:E0,-4,true),
            (c,:E0,4,false),(w,:M1,4,true),(w,:M2,-4,false))
        q = problem(sample,shift;id,workers=2)
        direct = problem(sample,shift;id,backend=:direct)
        x = source(q;full)
        ref = direct_moments(direct,x,order)
        for task in (q,direct)
            base = LT.linked_modular_cell_guard(task,x;order)
            y = LT.linked_modular_cell_guard(task,x;order,moments=true)
            @test keys(base)==(:mass,:order,:points,:dyson,:required_bytes)
            @test base.mass==y.mass && base.dyson==y.dyson
            @test y.points==2order && y.order==order
            @test y.edge_height isa Float64 && y.edge_height>0
            @test y.edge_height ≈ ref.edge_height rtol=2e-14
            @test y.edge isa Matrix{Float64} && all(>=(0.),y.edge)
            @test y.edge ≈ ref.edge rtol=2e-9 atol=2e-11
            for key in (:mass,:m1,:m2)
                @test y[key] isa Array{ComplexF64,4} && size(y[key])==size(x.n)
                @test all(ishermitian,eachslice(y[key];dims=(3,4)))
                @test y[key] ≈ ref[key] atol=2e-10 rtol=2e-9
            end
        end
    end
end

@testset "Точный предел памяти дополнительных выходов" begin
    q = problem(fixture(),-4)
    x = source(q;full=true)
    (;nz,ne,nk) = q.op
    order = 4
    extra = LT._modular_cell_guard_bytes(nz,ne,nk,q.pad,q.workers,order)
    budget = q.storage.required_bytes+extra
    limit = budget+2sizeof(x.n)+8ne*nk
    short = (;q...,max_bytes=limit-1)
    fit = (;q...,max_bytes=limit)
    @test LT.linked_modular_cell_guard(short,x;order).required_bytes==budget
    @test_throws ArgumentError LT.linked_modular_cell_guard(short,x;order,moments=true)
    @test LT.linked_modular_cell_guard(fit,x;order,moments=true).required_bytes==limit
end

# Малый электронный оператор. ΔE=1, ячейки [-1,0] и [0,1].
# Второй узел даёт широкое направление вне резонанса. Связи
# строго отрицательны. Рассеяние и самосогласование здесь не нужны.
function edge_problem(shift,delta,gamma)
    hop = -2.0^(-130)
    widths,centres = [.5,.5],[.25,.75]
    spatial = (;widths,centres)
    nodes,weights = [0.,1.],[.25,.75]./(4π)
    slope = fill(2.0^(-100),2)
    base = [delta-shift*(.5-centres[1]),1024.]
    radial = (;nodes,weights,base,slope,faces=[0.,.25,1.])
    diagonal = base .+ slope .* transpose(nodes.^2)
    chain = (;diagonal,links=[hop],hop,left=-hop,right=-hop,periods=3,
        x=centres,radial,spatial)
    en = [-.5,.5]
    op = LT.LinkedModularKernels(2,2,2,centres,widths,nodes,en,weights,.2,1.,1,
        (),Int[],:elastic_cutoff,:diagonal,1,1,Int[],LT._ModularTerm[])
    line = LT.linked_modular_line(chain,en,1.,shift;periods=3,backend=:band,max_bytes=2^25)
    model = LT.linked_modular_model(:E0;representation=:bdd_coordinates)
    q = (;op,line,model,dispersion=:causal,pad=abs(shift),workers=1,
        storage=(;required_bytes=2^23),max_bytes=2^26)
    n = zeros(ComplexF64,2,2,2,2)
    p = zero(n)
    n[1,1,:,:] .= gamma
    p[2,2,:,:] .= .125
    return q,(;n,p,U=zeros(2),mu=0.)
end

@testset "Внутренний полюс при неполном ранге Γ" begin
    for delta in (.271,.731)
        q,x = edge_problem(0,delta,0.)
        y = LT.linked_modular_cell_guard(q,x;order=40,moments=true)
        t = 2delta-1
        @test y.mass[1,1,2,1] ≈ 1 atol=1e-8
        @test y.m1[1,1,2,1] ≈ t atol=1e-8
        @test y.m2[1,1,2,1] ≈ t^2 atol=1e-8
        @test maximum(y.edge)<1e-5
    end
end

@testset "Повтор на двух частях каждой полудуги сохраняет полюс" begin
    delta = .271
    q,x = edge_problem(0,delta,0.)
    saved = deepcopy(x)
    control = LT.linked_modular_cell_guard(q,x;order=24,moments=true)
    split = LT.linked_modular_cell_guard(q,x;order=24,moments=true,split_arc=true)
    refined = LT.linked_modular_cell_guard(q,x;order=48,moments=true,split_arc=true)
    @test x==saved
    @test (control.points,split.points,refined.points)==(48,96,192)
    @test control.required_bytes==split.required_bytes
    @test 0<refined.edge_height<split.edge_height<control.edge_height
    for r in (split,refined), (degree,key) in enumerate((:mass,:m1,:m2))
        @test r[key][1,1,2,1] ≈ (2delta-1)^(degree-1) atol=1e-8
        @test abs(r[key][1,1,1,1])<1e-8
    end
end

@testset "Согласные дуги делят пик у грани, краевой отклик видит его" begin
    # Воспроизводим слепой контроль при γ ≪ |δ| ≪ η. На двух
    # порядках масса и моменты согласуются, хотя почти весь пик
    # на деле принадлежит одной ячейке. Индикатор нужен отдельно.
    for shift in (-1,0,1), side in (-1,1)
        q,x = edge_problem(shift,side*2.0^(-51),2.0^(-72))
        for order in (12,24)
            y = LT.linked_modular_cell_guard(q,x;order,moments=true)
            @test all(v->abs(v-.5)<4e-6,y.mass[1,1,:,1])
            @test y.m1[1,1,:,1] ≈ [.5,-.5] atol=8e-6
            @test y.m2[1,1,:,1] ≈ [.5,.5] atol=8e-6
            @test all(v->.99<v<1.001,y.edge)
        end
    end
end
end
