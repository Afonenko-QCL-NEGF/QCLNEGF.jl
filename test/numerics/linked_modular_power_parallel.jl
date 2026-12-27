module LinkedModularPowerParallelTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(c,id,shift)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=3,workers=4,max_bytes=2^27,phases=17,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
end

scales(q) = (;q.units.spin,q.units.current_scale,q.units.energy_scale_eV,q.line.voltage)

function compare(q,L,P)
    op = q.op
    src = LT.linked_modular_scatter(op,L,P).by_channel
    saved = deepcopy((L,P,src))
    power(;kwargs...) = LT.linked_modular_power(op,L,P,src;scales(q)...,check_pairs=true,kwargs...)
    ref = power()
    compact = q.model.id in (:M5,:M8)
    limit = 2sizeof(ComplexF64)*op.nz*op.ne*op.nk
    @test limit<=q.storage.matrix
    @test LT._modular_pair_packable(op,L,P,limit)==compact
    @test !LT._modular_pair_packable(op,L,P,limit-1)
    @test isequal(power(;workers=4,pair_workspace_bytes=limit-1),ref)
    for workers in (1,2,4,17)
        @test isequal(power(;workers,pair_workspace_bytes=limit),ref)
    end
    cheap = LT.linked_modular_power(op,L,P,src;scales(q)...,workers=4)
    l,p = LT._modular_cell_node_line(op,L),LT._modular_cell_node_line(op,P)
    for t in op.terms
        x = ref[t.channel]
        @test isequal(cheap[t.channel],(;x...,pairs=nothing))
        events = LT._modular_events_diagonal
        if compact
            @test isequal(events(op,t,l,p,scales(q),x,4),x.pairs)
        else
            @test_throws ArgumentError events(op,t,l,p,scales(q),x,4)
        end
    end
    @test isequal((L,P,src),saved)
    @test_throws ArgumentError power(;workers=0)
    @test_throws ArgumentError power(;workers=2,pair_workspace_bytes=-1)
    # Диагонали верны, нарушена эрмитовость только вдали от диагонали.
    for A in (L,P)
        bad = copy(A)
        bad[1,end,1,1] = NaN
        a,b = A===L ? (bad,P) : (L,bad)
        @test_throws ArgumentError LT.linked_modular_power(op,a,b,src;
            scales(q)...,workers=4,check_pairs=true)
    end
    return ref
end

@testset "Парные потоки БДД на полных кинетиках, оба поля и нуль" begin
    c = joint_grid()
    faces = [c.g.x .- c.g.wˣ/2;last(c.g.x)+last(c.g.wˣ)/2] .* (1e9c.s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",c.phys.interfaces))<=16eps(Float64)*10
    for id in (:M5,:M8,:M9,:M10), shift in (-3,0,3)
        q = problem(c,id,shift)
        x = LT.linked_modular_seed(q;width=.04,mu=.031)
        step = LT.linked_modular_step(q,x;check_pairs=true)
        (;L,P) = step.data
        @test !iszero(view(L,1,2,:,:)) && !iszero(view(P,1,2,:,:))
        @test isequal(compare(q,L,P),step.channels)
    end
end

@testset "Поглощение, испускание и нулевая передача LA" begin
    q = problem(joint_grid(),:M5,0)
    op = q.op
    A = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    B = zero(A)
    A[1,1,21,1],B[1,1,20,2] = .7,.3
    down = compare(q,A,B).acoustic.pairs
    up = compare(q,B,A).acoustic.pairs
    @test down.power<0<up.power
    @test iszero(down.absorption) && iszero(up.emission)
    @test down.power≈-down.emission*op.step*q.units.energy_scale_eV
    @test up.power≈up.absorption*op.step*q.units.energy_scale_eV
    B[1,1,20,2],B[1,1,21,2] = 0.,.3
    elastic = compare(q,A,B).acoustic.pairs
    @test elastic.elastic>0 && iszero(elastic.absorption) && iszero(elastic.emission)
    @test iszero(elastic.power)
end
end
