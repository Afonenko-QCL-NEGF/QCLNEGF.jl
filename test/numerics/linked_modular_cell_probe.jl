module LinkedModularCellProbeTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(c,id;shift=1)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=3,workers=1,max_bytes=2^27,backend=:band,
        la_options=(;cutoff=3.5u"meV",order=16,phase_limit=6.,nangle=8))
end

function sample(q)
    x = LT.linked_modular_seed(q;width=.065,mu=.019,potential=[.006,-.013,.003])
    for k in 1:q.op.nk,e in 1:q.op.ne
        x.n[:,:,e,k] .*= .91+.08sin(.23*e+.37k)
        x.p[:,:,e,k] .*= 1+.17cos(.34*e-.21k)
    end
    return x
end

# Прямой интеграл по исходным граням. Для B ширину и оба источника
# не интерполируем, а момент мощности берём в новой точке.
function within(q,moved,x,offset)
    (;nz,ne,nk) = q.op
    W = x.n+x.p
    S = Array{ComplexF64}(undef,nz,nz,ne+2q.pad,nk)
    LT._bdd_cell_segment!(S,W,offset-q.pad,0.,1)
    S[:,:,q.pad+1:q.pad+ne,:] .-= .5im .* W
    data = LT.linked_modular_green(moved.line,x.U,S,x.n,x.p)
    return LT._modular_complete_step(moved,x,data;audit=false)
end

@views function transported(x,offset)
    f = abs(offset)
    function move(a)
        b = (1-f).*a
        if offset>0
            b[:,:,1:end-1,:] .+= f .* a[:,:,2:end,:]
        else
            b[:,:,2:end,:] .+= f .* a[:,:,1:end-1,:]
        end
        return b
    end
    return (;n=move(x.n),p=move(x.p),x.U,x.mu)
end

function nodes(q,r)
    (;op,units) = q
    charge = zeros(op.ne,op.nk)
    current = similar(charge)
    for e in 1:op.ne,k in 1:op.nk
        factor = units.spin*op.step*op.wk[k]/(2π)
        charge[e,k] = factor*real(tr(r.data.L[:,:,e,k]))/units.target_dimless
        flow = r.data.face_current[:,e,k]
        J = dot(op.widths,flow[1:end-1]+flow[2:end])/(2sum(op.widths))
        current[e,k] = factor*units.current_scale*J
    end
    return (;charge,current,op.en,op.radii)
end

function check_row(v,q,r)
    for name in (:I,:wn,:wp,:width,:dU,:rP,:jump)
        @test v[name]≈r.metrics[name] rtol=2e-9 atol=2e-11
    end
    @test v.profile≈r.profile rtol=2e-9 atol=2e-11
    @test v.current≈r.moments.current rtol=2e-9 atol=1e-5
    @test v.J≈r.metrics.current_mean rtol=2e-9 atol=1e-5
    @test v.power==v.balance.fresh
    @test v.power≈r.moments.balance.fresh rtol=2e-9 atol=1e-7
    @test keys(v.channels)==q.op.channels
    for channel in q.op.channels
        @test v.channels[channel]≈r.channels[channel].power rtol=2e-9 atol=1e-7
    end
    grid = nodes(q,r)
    @test sum(grid.charge)≈v.I rtol=2e-9 atol=2e-11
    @test sum(grid.current)≈v.J rtol=2e-9 atol=1e-5
    a = v.peak
    i = CartesianIndex(a.e,a.k)
    @test a.energy==grid.en[a.e] && a.radius==grid.radii[a.k]
    @test abs(a.I)≈maximum(abs,grid.charge) rtol=2e-9 atol=2e-11
    @test a.I≈grid.charge[i] rtol=2e-9 atol=2e-11
    @test a.J≈grid.current[i] rtol=2e-9 atol=1e-5
    return grid
end

function check_difference(d,row,ref,X,Y)
    @test d.dI==row.I-ref.I && d.dJ==row.J-ref.J && d.dpower==row.power-ref.power
    @test d.dprofile==row.profile-ref.profile && d.dcurrent==row.current-ref.current
    @test d.dwn==row.wn-ref.wn && d.dwp==row.wp-ref.wp && d.dwidth==row.width-ref.width
    @test d.sum_dI≈d.dI atol=256eps(Float64)*(abs(row.I)+abs(ref.I))
    a = d.peak
    i = CartesianIndex(a.e,a.k)
    change = X.charge-Y.charge
    @test a.energy==X.en[a.e] && a.reference_energy==Y.en[a.e] && a.radius==X.radii[a.k]
    @test abs(a.dI)≈maximum(abs,change) rtol=2e-9 atol=2e-11
    @test a.dI≈change[i] rtol=2e-9 atol=2e-11
    @test a.dJ≈X.current[i]-Y.current[i] rtol=2e-9 atol=1e-5
end

function compact(x)
    x isa NamedTuple && return all(compact,values(x))
    x isa AbstractVector{<:Real} && return all(isfinite,x)
    return x isa Real && isfinite(x)
end

@testset "Поочерёдные изменения квадратуры, окна, источников, пересборки и U на +h" begin
    c = joint_grid()
    for id in (:M5,:M8)
        q = problem(c,id)
        x = sample(q)
        saved = deepcopy((x,q.op.en,q.line.z))
        r = LT.linked_modular_step(q,x;audit=false)
        old = LT.linked_modular_offset(q,r)
        report = LT.linked_modular_cell_probe(q,x)
        @test compact(report) && report.fraction==.25
        @test q.storage.required_bytes<report.required_bytes<=q.max_bytes
        a = report.A
        baseline = check_row(a,q,r)
        @test a.I==old.original.I && a.J==old.original.current_mean
        for side in (:minus,:plus)
            obs,prior = report[side],old[side]
            offset = side===:minus ? -.25 : .25
            @test obs.offset==offset
            moved = LT._modular_offset_problem(q,offset)
            b = within(q,moved,x,offset)
            cstep = LT.linked_modular_step(moved,x;audit=false)
            d = LT.linked_modular_step(moved,transported(x,offset);audit=false)
            e = LT.linked_modular_step(moved,(;d.fresh...,U=x.U);audit=false)
            f = LT.linked_modular_step(moved,d.fresh;audit=false)
            @test e.used.U==x.U && f.used.U==d.fresh.U && f.used.U!=x.U
            @test e.used.n===f.used.n && e.used.p===f.used.p
            previous,prevgrid = a,baseline
            for (name,result) in zip((:B,:C,:D,:E,:F),(b,cstep,d,e,f))
                v = obs[name]
                grid = check_row(v,moved,result)
                check_difference(v.previous,v,previous,grid,prevgrid)
                check_difference(v.original,v,a,grid,baseline)
                previous,prevgrid = v,grid
            end
            # D воспроизводит смещённую точку с обоими определениями
            # невязки. Максимум |dI| ищем отдельно по полной таблице.
            @test obs.D.I==prior.I && obs.D.J==prior.current_mean
            @test obs.D.profile==prior.profile && obs.D.current==prior.current
            @test obs.D.balance==prior.balance && obs.D.original.dI==prior.dI
            for name in (:wn,:wp,:width)
                @test obs.D[name]==prior.shifted_residual[name]
                @test obs.D.transferred[name]==prior[name]
            end
            changes = nodes(moved,d).charge-baseline.charge
            peak = obs.D.original.peak
            @test CartesianIndex(peak.e,peak.k)==argmax(abs.(changes))
            @test peak.dI≈changes[peak.e,peak.k] rtol=2e-11 atol=2e-14
            @test norm(obs.C.previous.dprofile)>0 && norm(obs.D.previous.dprofile)>0
        end
        @test isequal(saved,(x,q.op.en,q.line.z))
    end
end

@testset "Ограничения полевой пробы" begin
    c = joint_grid()
    q = problem(c,:M5)
    x = sample(q)
    probe = LT.linked_modular_cell_probe
    for fraction in (0.,-.25,.5,.75,Inf,NaN,true)
        @test_throws ArgumentError probe(q,x;fraction)
    end
    @test_throws ArgumentError probe(problem(c,:M5;shift=0),x)
    @test_throws ArgumentError probe(q,(;x...,mu=Inf))
    @test_throws ArgumentError probe((;q...,max_bytes=LT._modular_cell_probe_bytes(q)-1),x)
end
end
