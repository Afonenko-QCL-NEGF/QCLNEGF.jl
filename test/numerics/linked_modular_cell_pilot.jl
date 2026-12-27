module LinkedModularCellPilotTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const pilot = LT._modular_cell_pilot
const nested = LT._modular_cell_nested

function fixture(shift)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift,periods=3,workers=1,max_bytes=2^28,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=[-.014,.002,.018])
    for k in 1:q.op.nk,e in 1:q.op.ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
    end
    return q,x
end

function reference(q,x,rule)
    (;nz,ne,nk,step) = q.op
    out = zeros(nz+1,ne,nk,length(rule.nodes))
    for (j,t) in pairs(rule.nodes)
        data = LT.linked_modular_cell_phase(q,x,t)
        for k in 1:nk,e in 1:ne
            A = data.L[:,:,e,k]+data.P[:,:,e,k]
            out[1:nz,e,k,j] .= (step/(2π)).*real.(diag(A))
            out[end,e,k,j] = (step/(2π))*real(tr(A))
        end
    end
    return out
end

function check(q,x,plan0,plan1,control,ref;compact=false,fast=false,reuse=false)
    (;nz,ne,nk) = q.op
    z = compact ? LT._modular_compact(q,x) : x
    short = fast ? LT._modular_compact(q,x) : nothing
    cache = reuse ? LT._modular_cell_reuse(q,z) : nothing
    first = if !compact
        LT.linked_modular_cell_phase(q,z,0.;balance=true)
    elseif isnothing(cache)
        LT._modular_cell_diagonal(q,z,0.)
    else
        map(copy,LT._modular_cell_reuse!(cache,0.))
    end
    before = deepcopy((z,first,short))
    values = pilot(q,z,plan0.low,compact;first,short,cache)
    @test values isa Array{Float64,4} && size(values)==(nz+1,ne,nk,length(plan0.low.nodes))
    @test values≈ref rtol=2.e-9 atol=2.e-11
    for j in axes(values,4), k in 1:nk,e in 1:ne
        @test values[end,e,k,j]==foldl(+,view(values,1:nz,e,k,j);init=0.)
    end
    snapshot = copy(values)
    env,other = LT._modular_envelope(nz,ne,nk),LT._modular_envelope(nz,ne,nk)
    pair = nested(q,z,plan1,compact,control;first,short,cache,check_pairs=true,envelope=env)
    separate(rule,envelope=nothing) = LT._modular_cell_collect(q,z,rule,compact,control;
        first,short,cache,check_pairs=true,envelope)
    low = separate(plan1.low)
    high = separate(plan1.high,other)
    # Обе меры, обе кинетики, моменты, max невязки и исправленные токи.
    @test isequal(pair,(;low,high))
    @test isequal(env,other)
    @test !Base.mightalias(pair.low.data.L,pair.high.data.L)
    @test !Base.mightalias(pair.low.moments.real_P2,pair.high.moments.real_P2)
    if compact
        @test !hasproperty(pair.low,:rows) && !hasproperty(pair.high,:rows)
    else
        @test length(pair.low.rows)==length(plan1.low_index)
        @test length(pair.high.rows)==length(plan1.high.nodes)
        for (j,i) in pairs(plan1.low_index)
            a,b = pair.low.rows[j],pair.high.rows[i]
            @test a.phase==b.phase==plan1.low.nodes[j]
            @test a.weight==plan1.low.weights[j] && b.weight==plan1.high.weights[i]
            @test a==(;b...,weight=a.weight)
            @test !Base.mightalias(a.profile,b.profile) && !Base.mightalias(a.current,b.current)
        end
    end
    @test before==(z,first,short) && values==snapshot
    return values
end

@testset "Пилот и вложенная пара общих фаз на полевой БДД" begin
    # В одной опоре есть центр, во второй центр отдельно. На двух
    # последовательных шагах роли меняются. Перекрёстные узлы пилота
    # не должны попадать в экстремумы окончательной меры.
    a = LT._modular_cell_panels([-.5,.5],[15];max_nodes=15)
    b = LT._modular_cell_panels([-.5,-.05,.14,.5],[3,7,3];max_nodes=15)
    @test any(iszero,a.low.nodes) && !any(iszero,b.high.nodes)
    for (shift,plan0,plan1) in ((4,a,b),(-4,b,a))
        q,x = fixture(shift)
        control = LT._modular_cell_guard_pair(q,x,4;moments=true)
        ref = reference(q,x,plan0.low)
        check(q,x,plan0,plan1,control,ref)
        check(q,x,plan0,plan1,control,ref;fast=true)
        short = check(q,x,plan0,plan1,control,ref;compact=true)
        cached = check(q,x,plan0,plan1,control,ref;compact=true,reuse=true)
        @test isequal(short,cached)
    end
end

@testset "Смена источников, потенциала и защита схемы вложения" begin
    q,x = fixture(-4)
    t = LT._modular_cell_panels([-.5,.5],[7];max_nodes=7)
    control = LT._modular_cell_guard_pair(q,x,4;moments=true)
    z = LT._modular_compact(q,x)
    cache = LT._modular_cell_reuse(q,z)
    ephemeral = LT._modular_cell_reuse!(cache,0.)
    first = map(copy,ephemeral)
    @test_throws ArgumentError pilot(q,z,t.low,true;first=ephemeral,cache)
    original = pilot(q,z,t.low,true;first,cache)
    saved = copy(original)
    for changed in ((;z...,n=.8*z.n),(;z...,p=1.2*z.p),(;z...,U=z.U+[.012,-.003,-.008]))
        @test_throws ArgumentError pilot(q,changed,t.low,true;first,cache)
        @test_throws ArgumentError nested(q,changed,t,true,control;first,cache)
        fresh = LT._modular_cell_reuse(q,changed)
        centre = map(copy,LT._modular_cell_reuse!(fresh,0.))
        y = pilot(q,changed,t.low,true;first=centre,cache=fresh)
        @test !isapprox(y,original)
        @test y≈reference(q,LT._modular_expand(changed),t.low) rtol=2.e-9 atol=2.e-11
    end
    @test original==saved
    for index in ([2,4,8],[2,4,4],[2,3,6])
        @test_throws ArgumentError nested(q,z,(;t...,low_index=index),true,control;first,cache)
    end
    @test_throws DimensionMismatch nested(q,z,(;t...,low_index=[2,4]),true,control;first,cache)
    @test_throws ArgumentError pilot(q,z,(;t.low...,weights=zero(t.low.weights)),true;first,cache)
    limited = (;q...,max_bytes=q.storage.required_bytes+sizeof(original)-1)
    @test_throws ArgumentError pilot(limited,z,t.low,true;first)
    full = LT.linked_modular_cell_phase(q,x,0.;balance=true)
    @test_throws ArgumentError pilot(q,x,t.low,false;first=full,short=(;z...,p=.9*z.p))
end

end
