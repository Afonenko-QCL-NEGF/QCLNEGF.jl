module LinkedModularOffsetTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    geo,_ = LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    chain = LT.linked_bdd_chain(phys,n,s,g,profiles,geo;periods=3)
    return (;phys,n,s,g,profiles,chain)
end

function sample(c,shift;id=:M10,dispersion=:causal)
    model = LT.linked_modular_model(id)
    q = LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,workers=1,max_bytes=2^27,phases=9,dispersion,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    U = collect(range(-.014,.018;length=q.op.nz))
    x = LT.linked_modular_seed(q;width=.04,mu=.031,potential=U)
    # Независимые неравновесные компоненты. В нуле это также отрицательный
    # контроль для переноса пары без восстановления KMS.
    for e in 1:q.op.ne,k in 1:q.op.nk
        a = [.013cis(.15*e+.71*j) for j in 1:q.op.nz]
        x.n[:,:,e,k] .*= 1.2+.11sin(.34*e)
        x.p[:,:,e,k] .*= .91+.04cos(.57*e)
        x.n[:,:,e,k] .+= a*a'
    end
    return q,LT.linked_modular_step(q,x;audit=false)
end

# Прямая опора строится на новой оси без вызовов функций проверки.
# Интерполяция выполняется одной матрицей с ненулевой соседней диагональю.
function carry(q,x,offset,energy)
    op = q.op
    d = signbit(offset) ? -1 : 1
    f = abs(offset)
    W = diagm(0=>fill(1-f,op.ne),d=>fill(f,op.ne-1))
    transfer(A) = permutedims(reshape(W*reshape(permutedims(A,(3,1,2,4)),op.ne,:),
        op.ne,op.nz,op.nz,op.nk),(2,3,1,4))
    n,p = transfer(x.n),transfer(x.p)
    if iszero(q.line.shift)
        width = n+p
        F = reshape(1 ./ (1 .+ exp.((energy .- x.mu)./op.kT)),1,1,:,1)
        n,p = F .* width,(1 .- F) .* width
    end
    return (;n,p)
end

function direct(c,q,r,offset)
    (;op) = q
    en = op.en .+ offset*op.step
    x = carry(q,r.used,offset,en)
    y = carry(q,r.fresh,offset,en)
    sigma = LT.linked_modular_sigma(x.n,x.p;pad=q.pad,workers=1,max_bytes=q.max_bytes)
    line = LT.linked_modular_line(c.chain,en,op.step,q.line.shift;
        modes=0,periods=3,tails=0,phases=9,backend=:direct,workers=1,max_bytes=q.max_bytes)
    data = LT.linked_modular_green(line,r.used.U,sigma,x.n,x.p)
    # Сдвиги LA и LO определяются разностями энергий. Менять их при
    # сдвиге всей электронной сетки нельзя.
    fresh = LT.linked_modular_scatter(op,data.L,data.P;workers=1)
    return (;x,y,data,fresh,en)
end

function discrepancy(op,a,b,rows)
    function ratio(X,Y)
        r(A) = sum(op.wk[k]*sum(abs2,A[:,:,rows,k]) for k in 1:op.nk)
        return sqrt(r(X-Y)/max(r(X),r(Y),floatmin(Float64)))
    end
    return (;wn=ratio(a.n,b.n),wp=ratio(a.p,b.p),width=ratio(a.n+a.p,b.n+b.p))
end

function observables(q,data,rows)
    (;op,units) = q
    profile,current = zeros(op.nz),zeros(op.nz+1)
    for k in 1:op.nk,e in rows
        w = op.step*units.spin*op.wk[k]/(2π)
        profile .+= (w/units.target_dimless).*real.(diag(data.L[:,:,e,k]))
        current .+= (w*units.current_scale).*data.face_current[:,e,k]
    end
    return (;profile,current,I=sum(profile))
end

function compare_errors(a,b)
    for k in (:wn,:wp,:width)
        @test getproperty(a,k) ≈ getproperty(b,k) rtol=2e-8 atol=2e-11
    end
end

function scalar_report(x)
    x isa NamedTuple && return all(scalar_report,values(x))
    x isa AbstractVector{<:Real} && return all(isfinite,x)
    return x isa AbstractString || (x isa Real && isfinite(x))
end

@testset "Пересчёт между узлами при неизменных торцах и передачах LA/LO" begin
    c = fixture()
    for shift in (-4,0,4)
        q,r = sample(c,shift)
        op = q.op
        initial = deepcopy((r.used,r.fresh,op.en,q.line.z,r.profile,r.moments.current))
        test = LT.linked_modular_offset(q,r)
        @test scalar_report(test)
        @test test.fraction==.25 && q.storage.required_bytes<test.required_bytes<=q.max_bytes
        @test test.interpolation==(iszero(shift) ? "linear_width_kms" : "linear_pair")
        compare_errors(test.original,r.metrics)
        @test test.original.I==r.metrics.I && test.original.current==r.moments.current
        for (off,obs) in ((-.25,test.minus),(.25,test.plus))
            ref = direct(c,q,r,off)
            e,lost,inside = off<0 ? (1,op.ne,2:op.ne) : (op.ne,1,1:op.ne-1)
            @test obs.offset==off && obs.delta_energy==off*op.step
            @test obs.window.first==first(ref.en) && obs.window.last==last(ref.en)
            @test obs.edge.index==e && obs.edge.removed_index==lost
            @test obs.edge.missing_index==(off<0 ? 0 : op.ne+1)
            @test obs.interior.first_index==first(inside) && obs.interior.last_index==last(inside)
            @test obs.kms.checked==iszero(shift)
            if iszero(shift)
                @test obs.kms.original>1e-5 && obs.kms.value<1e-10
            end
            moved = LT._modular_offset_problem(q,off)
            @test moved.op.terms===op.terms && moved.op.shifts===op.shifts
            @test moved.line.spaces===q.line.spaces && moved.line.voltage==q.line.voltage
            @test moved.op.en==moved.line.z==ref.en && moved.pad==q.pad
            x = LT._modular_offset_state(moved,r.used,off)
            @test x.U===r.used.U && x.mu==r.used.mu
            @test x.n≈ref.x.n && x.p≈ref.x.p
            @test x.n[:,:,e,:]+x.p[:,:,e,:] ≈ .75 .* (r.used.n[:,:,e,:]+r.used.p[:,:,e,:])
            for X in (x.n,x.p),A in eachslice(X;dims=(3,4))
                @test eigmin(Hermitian(A))>=-1e-12
            end
            compare_errors(obs,discrepancy(op,ref.fresh,ref.y,1:op.ne))
            compare_errors(obs.shifted_residual,discrepancy(op,ref.fresh,ref.x,1:op.ne))
            compare_errors(obs.interior,discrepancy(op,ref.fresh,ref.y,inside))
            compare_errors(obs.edge,discrepancy(op,ref.fresh,ref.y,e:e))
            @test abs(obs.wn-obs.shifted_residual.wn)>1e-6
            whole = observables(q,ref.data,1:op.ne)
            edge = observables(q,ref.data,e:e)
            removed = observables(q,r.data,lost:lost)
            @test obs.profile≈whole.profile rtol=2e-9 atol=2e-11
            @test obs.current≈whole.current rtol=2e-9 atol=1e-5
            @test obs.I≈whole.I rtol=2e-9
            @test obs.edge.I≈edge.I rtol=2e-9
            @test obs.edge.removed.I≈.25removed.I rtol=2e-12
            @test obs.edge.removed.current≈.25removed.current rtol=2e-10 atol=1e-5
            @test obs.dprofile≈whole.profile-r.profile rtol=2e-9 atol=2e-11
            @test obs.dcurrent≈whole.current-r.moments.current rtol=2e-9 atol=1e-5
            @test obs.dI≈obs.interior.dI+obs.edge.dI-obs.edge.removed.I atol=2e-12
            @test obs.dcurrent≈obs.interior.dcurrent+obs.edge.dcurrent-obs.edge.removed.current atol=1e-5
            @test obs.dcurrent_mean≈obs.current_mean-r.metrics.current_mean atol=1e-5
        end
        @test isequal(initial,(r.used,r.fresh,op.en,q.line.z,r.profile,r.moments.current))
    end
end

@testset "Сдвиг окна W5, память и отклонение повреждённого входа" begin
    c = fixture()
    q,r = sample(c,2;id=:E0,dispersion=:truncated)
    probe = LT.linked_modular_offset(q,r;fraction=.5)
    @test scalar_report(probe)
    @test probe.plus.window.lower≈probe.minus.window.lower+q.op.step
    @test probe.plus.edge.missing_weight==probe.minus.edge.missing_weight==.5
    @test q.pad==0 && LT._modular_offset_problem(q,.5).pad==0
    for fraction in (0.,-.25,.51,NaN,Inf)
        @test_throws ArgumentError LT.linked_modular_offset(q,r;fraction)
    end
    @test_throws ArgumentError LT.linked_modular_offset((;q...,max_bytes=probe.required_bytes-1),r)
    @test_throws ArgumentError LT.linked_modular_offset((;q...,line=(;q.line...,z=reverse(q.line.z))),r)
    @test_throws ArgumentError LT.linked_modular_offset(q,(;r...,fresh=(;r.fresh...,mu=NaN)))
    @test_throws DimensionMismatch LT.linked_modular_offset(q,(;r...,profile=r.profile[1:end-1]))
end
end
