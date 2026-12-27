module LinkedModularSubcellTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(id,shift)
    cells = [1,1,1]
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    model = LT.linked_modular_model(id)
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;
        shift,periods=3,workers=1,max_bytes=2^28,phases=17,history=0,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    return q
end


const compare = LT.linked_modular_subcell_control

function sample(q)
    x = LT.linked_modular_seed(q;width=.09,mu=.031,potential=[.017,-.003,-.014])
    for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
        common = 1+.17sin(.27*e+.53i+.21k)
        split = iszero(q.line.shift) ? 0. : .09cos(.42*e-.2i)
        x.n[i,i,e,k] *= common+split
        x.p[i,i,e,k] *= common-split
    end
    return x
end

function check_within(q,g,a,b)
    (;op,units) = q
    function distance(A,B)
        total(X) = sum(op.wk[k]*norm(X[:,:,:,k])^2 for k in 1:op.nk)
        return sqrt(total(A-B)/max(total(A),total(B),floatmin(Float64)))
    end
    @test g.number==sum(b.profile)-sum(a.profile)
    @test g.current==norm(a.moments.current-b.moments.current,Inf)
    @test g.potential==norm(a.fresh.U-b.fresh.U,Inf)
    @test g.power==abs(b.metrics.fresh-a.metrics.fresh)
    for key in (:G,:L,:P)
        @test g[key]≈distance(a.data[key],b.data[key]) rtol=2.e-12
    end
    @test g.fresh_n≈distance(a.fresh.n,b.fresh.n) rtol=2.e-12
    @test g.fresh_p≈distance(a.fresh.p,b.fresh.p) rtol=2.e-12
    @test g.used_n==g.used_p==0.
    d = a.data.L-b.data.L
    area = sum(op.wk[k]*norm(real.(diag(d[:,:,e,k])),1) for k in 1:op.nk,e in 1:op.ne)
    @test g.profile≈area*op.step*units.spin/(2π*units.target_dimless) rtol=2.e-12
    @test min(g.G,g.L,g.P,g.fresh_n,g.fresh_p)>0.
end

function reject_changes(base,q,r)
    c = r.cells
    d = c.direct
    adopt(step) = (;r...,cells=(;c...,direct=step))
    @test_throws ArgumentError compare(base,q,r;check_pairs=false)
    @test_throws ArgumentError compare(base,q,d)
    @test_throws ArgumentError compare(base,q,(;r...,radial=(;)))
    @test_throws ArgumentError compare(base,q,(;r...,cells=Base.structdiff(c,(;direct=nothing))))
    @test_throws ArgumentError compare(base,q,(;r...,cells=(;c...,info=(;c.info...,compact=true))))
    @test_throws ArgumentError compare(base,q,(;d...,cells=c))
    @test_throws ArgumentError compare(base,q,adopt(Base.structdiff(r,(;cells=nothing))))
    @test_throws ArgumentError compare(base,q,adopt((;d...,window=nothing)))
    broken = (;d.channels.LO...,pairs=nothing)
    @test_throws ArgumentError compare(base,q,adopt((;d...,channels=(;d.channels...,LO=broken))))
    for which in (:used,:fresh)
        x = d[which]
        for y in ((;x...,n=2x.n),(;x...,p=2x.p),(;x...,U=x.U.+.001),(;x...,mu=x.mu+.001))
            change = NamedTuple{(which,)}((y,))
            @test_throws ArgumentError compare(base,q,adopt(merge(d,change)))
            @test_throws ArgumentError compare(base,q,merge(r,change))
        end
    end
    @test_throws DimensionMismatch compare(base,q,(;r...,cells=(;c...,high=c.high[:,:,2:end,:])))
    @test_throws ArgumentError compare(base,q,(;r...,cells=(;c...,high=zero(c.high))))
    @test_throws ArgumentError compare(base,q,(;r...,cells=(;c...,low=fill(ComplexF64(NaN),size(c.low)))))
    @test_throws ArgumentError compare(base,(;q...,dispersion=:truncated),r)
    @test_throws ArgumentError compare(base,(;q...,line=(;q.line...,backend=:direct)),r)
    @test_throws ArgumentError compare(base,(;q...,la_sampling=:resolved),r)
    @test_throws ArgumentError compare(base,(;q...,storage=(;q.storage...,history=1)),r)
    @test_throws ArgumentError compare(base,(;q...,offgrid=(;q.offgrid...,factor=7)),r)
    @test_throws ArgumentError compare(base,(;q...,offgrid=(;q.offgrid...,extra_bytes=1)),r)
    @test_throws ArgumentError compare(base,(;q...,model=LT.linked_modular_model(:M9)),r)
    plan = LT.linked_modular_cell_plan(q.op.nz,q.op.ne,q.op.nk,q.pad,q.workers;level=2,guard_order=2)
    minimum_bytes = q.storage.required_bytes+plan.extra_bytes
    @test_throws ArgumentError compare(base,(;q...,max_bytes=minimum_bytes-1),r)
end

@testset "Раздельно перенос между подцентрами и интегрирование внутри каждой подъячейки" begin
    for (model,shift,s,acc) in ((:M8,1,3,:diagonal),(:M5,-2,5,:none),(:M3,0,3,:diagonal))
        base = problem(model,shift)
        q = LT.linked_modular_offgrid(base,s)
        x = sample(q)
        r = LT.linked_modular_step(q,x;quadrature=:adaptive,cell_level=2,guard_order=2,
            accelerator=acc,check_pairs=true,cell_moments=model===:M5)
        before = deepcopy(r)
        a = compare(base,q,r)
        @test keys(a)==(:centres,:transfer,:info)
        @test keys(a.info)==(:integral,:sources,:dispersion,:within)
        @test keys(a.info.sources)==keys(a.info.within)
        @test r.cells.direct.used==r.used==x
        @test q.line.shift==s*shift && q.pad==s*base.pad
        @test q.op.en[s÷2+1:s:end]==base.op.en
        # Чистый путь центров по тому же входу. Подмена конечной
        # опоры средним шагом меняет sources и запрещена в старом API.
        direct = LT.linked_modular_step(q,x;check_pairs=true)
        @test direct==r.cells.direct
        old = LT.linked_modular_offgrid_control(base,q,direct)
        @test old.centres==a.centres && old.transfer==a.transfer
        @test old.info==Base.structdiff(a.info,(;within=nothing))
        @test_throws ArgumentError LT.linked_modular_offgrid_control(base,q,r)
        @test a.info.sources.used_n>0 && a.info.sources.used_p>0 && a.info.dispersion>0
        check_within(q,a.info.within,direct,r)
        model===:M8 && reject_changes(base,q,r)
        @test r==before
    end
end

end
