module LinkedModularCellDiagonalNodeTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    # У LO при двух группах одна группа содержит два разных кольца.
    n = NumericalParameters(;N_z=6,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[2,2,2],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=3,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,5,7]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[3,5]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,id,shift)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=3,workers=2,max_bytes=2^27,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sample(q)
    U = collect(range(-.014,.018;length=q.op.nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=U)
    if !iszero(q.line.shift)
        for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
            x.n[i,i,e,k] *= 1+.08sin(.21*e+.7k+.3i)
            x.p[i,i,e,k] *= 1+.09cos(.16*e-.4k-.7i)
        end
    end
    return x
end

# Прямой подсчёт изменения энергии по каждой встречной паре.
# Инжекции и энергии отдельных узлов в эту формулу не входят.
function pair_power(q,data,t)
    (;op,units) = q
    result = 0.
    for (r,m) in enumerate(t.shifts)
        iszero(m) && continue
        up = down = 0.
        for i in 1:op.nk,j in 1:op.nk
            a,b = minmax(t.rings.group[i],t.rings.group[j])
            pair = a+(b-1)*b÷2
            for e in 1:op.ne-m,z in 1:op.nz
                c = op.wk[i]*op.wk[j]*t.covariance[z,1,r,pair]
                up += c*real(data.L[z,z,e,i]*data.P[z,z,e+m,j])
                down += c*real(data.L[z,z,e+m,j]*data.P[z,z,e,i])
            end
        end
        result += m*op.step*units.energy_scale_eV*(t.absorption[r]*up-t.emission[r]*down)
    end
    return result*units.spin*op.step*units.current_scale/(2π)
end

function compare(q,x,phase)
    weight = .37
    data = LT.linked_modular_cell_phase(q,x,phase;balance=true)
    z = LT._modular_compact(q,x)
    saved = deepcopy((x,z,data))
    @test any(!iszero,diag(data.L[:,:,3,1],1))
    direct = LT._modular_cell_node(q,x,data,phase,weight,true)
    node = LT._modular_cell_diagonal_node
    actual = node(q,x,data,phase,weight,true)
    @test typeof(actual)===typeof(direct)
    @test !haskey(actual,:collisions)
    resolved = node(q,z,data,phase,weight,true;channel_collisions=true)
    @test keys(resolved.collisions)==q.op.channels
    @test all(k->resolved[k]==actual[k],keys(actual))
    @test sum(resolved.collisions)≈actual.balance.collision_fresh atol=1e-8
    @test actual==node(q,z,data,phase,weight,true)
    @test actual==node((;q...,workers=1),z,data,phase,weight,true)
    @test node(q,z,data,phase,weight,false)==(;actual...,pair_error=0.)
    @test (x,z,data)==saved
    for k in (:phase,:weight,:profile,:current,:dyson)
        @test actual[k]==direct[k]
    end
    for k in keys(direct.balance)
        # Упаковка убирает точные нули из dot. Изменяется порядок
        # суммирования BLAS при компенсации прихода и ухода.
        atol = k in (:spread,:seam_L1,:continuity_L1,:collision_used,:collision_fresh) ?
            1.e-8 : 1.e-10
        @test actual.balance[k]≈direct.balance[k] rtol=2e-11 atol=atol
    end
    @test keys(actual.powers)==q.op.channels
    for t in q.op.terms
        observed = actual.powers[t.channel]
        @test observed≈direct.powers[t.channel] rtol=2e-11 atol=1e-10
        @test observed≈pair_power(q,data,t) rtol=2e-11 atol=1e-10
    end
    # Сравнение с тем же порядком суммирования по парам проверяет
    # саму регистрацию остатка, в том числе при его малости.
    scale = (;q.units...,q.line.voltage)
    expected_error = maximum(q.op.terms) do t
        m = (;gain=0.,loss=0.,power=actual.powers[t.channel])
        abs(LT._modular_events(q.op,t,data.L,data.P,scale,m).power_error)
    end
    @test actual.pair_error==expected_error
    @test actual.pair_error≈direct.pair_error atol=1e-10
    gates(row) = LT._modular_cell_balance_failures(LT._modular_cell_energy([row],q.op.channels))
    @test gates(actual)==gates(direct)
    return actual.pair_error
end

@testset "Моменты и парные потоки внутри энергетической ячейки M3…M8" begin
    c = fixture()
    registered = false
    for id in (:M3,:M4,:M5,:M6,:M7,:M8), shift in (-4,0,4)
        q = problem(c,id,shift)
        x = sample(q)
        for phase in (0.,shift<0 ? .317 : -.233)
            registered |= compare(q,x,phase)>0
        end
    end
    @test registered
end

@testset "Запрещено молча отбрасывать элементы источников или кинетик" begin
    c = fixture()
    q = problem(c,:M8,4)
    x = sample(q)
    z = LT._modular_compact(q,x)
    data = LT.linked_modular_cell_phase(q,x,.25;balance=true)
    node = LT._modular_cell_diagonal_node
    for key in (:n,:p)
        bad = deepcopy(x)
        bad[key][1,2,1,2] = 1.e-25im
        bad[key][2,1,1,2] = -1.e-25im
        @test_throws ArgumentError node(q,bad,data,.25,.5,true)
    end
    bad = deepcopy(data)
    bad.L[1,2,1,2] += .01im
    @test_throws ArgumentError node(q,z,bad,.25,.5,false)
    @test_throws ArgumentError node(q,(;z...,p=-z.p),data,.25,.5,true)
    @test_throws ArgumentError node(problem(c,:M9,4),x,data,.25,.5,true)
    @test_throws ArgumentError node(q,x,data,.5,.5,true)
    @test_throws ArgumentError node((;q...,workers=0),x,data,.25,.5,true)
end
end
