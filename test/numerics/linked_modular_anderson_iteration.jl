module LinkedModularAndersonIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const CENTRES = (;quadrature=:centres,accelerator=:none,radial_rule=:original)
const METHODS = (:joint,:joint_floor)
const BLOCKS = (:width,:n,:p)

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return (;phys,n,s,g)
end

# Примеси выключены в M5. Для коррекций задаём известное число на
# замороженном спектре, затем обе истории получают одну и ту же задачу.
function problem(c,shift;target=nothing,history=2)
    (;phys,n,s,g) = c
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(c.phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    return LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift,history,periods=3,workers=1,max_bytes=2^28,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

seed(q) = LT.linked_modular_seed(q;width=.075,mu=.031,potential=[-.014,.002,.018])
occupation(q,mu) = reshape(1 ./ (1 .+ exp.((q.op.en .- mu)./q.op.kT)),1,1,:,1)

function sheet(q,L)
    (;op,units) = q
    return [units.spin*op.step/(2π)*sum(op.wk[k]*real(L[i,i,e,k])
        for e in 1:op.ne,k in 1:op.nk) for i in 1:op.nz]
end

# Входная плотность по потоку на физических гранях, включая шов.
function input_profile(q,x)
    (;profiles,grids,scales) = q.el
    dz = grids.wˣ
    input = dz.*profiles.Nᴰ
    for i in eachindex(dz)
        j = mod1(i+1,length(dz))
        c = 2/(dz[i]/profiles.εᵣ[i]+dz[j]/profiles.εᵣ[j])
        flux = c*(x.U[i]-x.U[j])/scales.λ_P
        input[i] += flux
        input[j] -= flux
    end
    return input/q.units.target_dimless
end

# Восстанавливаем всё текущее окно из последних столбцов журнала.
# После выталкивания первой пробы масштаб каждой группы ищем заново.
function check_window(q,x,rows,method,first_free)
    (;nz,kT) = q.op
    floors = method===:joint_floor ? [(1.e-10*kT)^2,(1.e-10/sqrt(nz))^2,(1.e-11)^2] : zeros(3)
    U,probes = x.U,Vector{Float64}[]
    for (i,row) in pairs(rows)
        info = row.mixing
        j = info.joint
        d = min(q.storage.history,i)
        @test all(key->length(j[key])==d,BLOCKS) && length(info.coeff)==d
        @test length(j.dU)==length(j.profile)==nz
        @test j.number==get(row.metrics,:before,row.metrics.I)-1
        window = [rows[a].mixing.joint for a in i-d+1:i]
        raw = zeros(d,d,6)
        for b in 1:d, a in 1:b
            x,y = window[a],window[b]
            for (g,key) in pairs(BLOCKS)
                raw[a,b,g] = y[key][end-(b-a)]
            end
            raw[a,b,4] = dot(x.dU,y.dU)
            raw[a,b,5] = dot(x.profile,y.profile)
            raw[a,b,6] = x.number*y.number
            raw[b,a,:] = raw[a,b,:]
        end
        den = [maximum(diag(raw[:,:,g])) for g in 1:6]
        @test j.limited==(floors .> den[4:6])
        den[4:6] = max.(floors,den[4:6])
        @test j.denominators==den
        G = zeros(d,d)
        for g in 1:6
            iszero(den[g]) || (G .+= raw[:,:,g]./den[g])
        end
        ridge = max(1.e-42,minimum(diag(G))*1.e-12)
        @test j.ridge≈ridge rtol=2.e-14
        coeff = (G+ridge*I)\ones(d)
        coeff ./= sum(coeff)
        @test info.peak≈maximum(abs,coeff) rtol=2.e-11
        if maximum(abs,coeff)>50
            fill!(coeff,0.)
            coeff[end] = 1.
        end
        @test info.coeff≈coeff rtol=2.e-11
        push!(probes,U+.5j.dU)
        U = sum(coeff[a]*probes[i-d+a] for a in 1:d)
    end
    @test first_free.U≈U rtol=2.e-11 atol=2.e-13
end

function series(q,x,method,measure=CENTRES;prepare=:damped,steps=1)
    saved,seen,indices = NamedTuple[],NamedTuple[],Int[]
    function save(i,r)
        push!(indices,i)
        push!(saved,r)
    end
    start = deepcopy(x)
    opts = isnothing(method) ? measure : (;measure...,anderson=method)
    t = LT.linked_modular_iterate(q,x;opts...,prepare,steps,blend=.5,free=2,
        observe=row->push!(seen,row),save_step=save)
    @test x==start && t.steps==steps+2 && length(t.preparation)==steps
    @test isequal(seen,[t.preparation;t.checks])
    @test indices==[1,2] && length(t.checks)==2 && t.result===last(saved)
    @test saved[1].fresh===saved[2].used
    if method in METHODS
        check_window(q,x,t.preparation,method,first(saved).used)
    else
        @test all(r->!hasproperty(r.mixing,:joint),t.preparation)
    end
    tail = 0
    for (i,r) in pairs(saved)
        check = t.checks[i]
        @test check.step==steps+i && check.mode===:free && !hasproperty(check,:mixing)
        @test check.metrics==r.metrics && check.profile==r.profile && check.current==r.moments.current
        failures = LT.linked_modular_failures(r.metrics,q.line.shift)
        if measure.quadrature===:adaptive
            @test !check.cell.compact && check.cell===r.cells.info
            append!(failures,r.cells.info.gates)
        elseif measure.radial_rule===:gauss
            @test check.radial===r.radial.info
            append!(failures,r.radial.info.gates)
        end
        tail = isempty(failures) ? tail+1 : 0
        @test check.failures==failures && check.tail==tail
    end
    @test t.tail==tail
    # После любой коррекции первая свободная подстановка воспроизводима
    # непосредственно из сохранённого состояния без истории и подбора μ.
    r = first(saved)
    direct = LT.linked_modular_step(q,r.used;measure...)
    for key in (:fresh,:metrics,:moments,:profile,:channels)
        @test isequal(r[key],direct[key])
    end
    return (;t...,first_free=r.used)
end

function same_path(a,b)
    @test isequal(a.preparation,b.preparation) && isequal(a.checks,b.checks)
    @test a.first_free==b.first_free
    for key in (:used,:fresh,:metrics,:moments,:profile,:channels)
        @test isequal(a.result[key],b.result[key])
    end
end

function check_budget(q,x,measure,steps)
    (;nz,ne,nk) = q.op
    history = LT.linked_modular_anderson_plan(nz,ne,nk,q.storage.history,steps,:joint_floor)
    @test history.method===:joint_floor && history.steps==steps
    @test 0<history.log_bytes<history.extra_bytes
    extra = if measure.quadrature===:adaptive
        LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;
            level=measure.cell_level,measure.guard_order).extra_bytes
    elseif measure.radial_rule===:gauss
        modes = first(q.line.spaces).plan.modes
        LT.linked_modular_radial_plan(nz,ne,nk,modes,2q.line.h+1,q.line.shift;
            measure.radial_rule,measure.radial_order,measure.radial_nodes).extra_bytes
    else
        0
    end
    bytes = q.storage.required_bytes+history.extra_bytes+extra
    @test bytes<=q.max_bytes
    short = (;q...,max_bytes=bytes-1)
    @test_throws ArgumentError LT.linked_modular_iterate(short,x;measure...,steps,
        prepare=:damped,anderson=:joint_floor)
end

# Первые две пробы известны из двух прямых подстановок, первая
# комбинация имеет единичный коэффициент. Суммируем полные матрицы.
function check_damped(q,x,measure,rows)
    deltas = NamedTuple[]
    for row in rows[1:2]
        r = LT.linked_modular_step(q,x;measure...)
        y,j = r.fresh,row.mixing.joint
        # Компактный путь готовит диагонали, в прямом контроле измерены
        # полные матрицы. Допуски сравнения те же, что в тесте фаз.
        @test j.dU≈y.U-x.U rtol=2.e-9 atol=2.e-11
        @test j.profile≈r.profile-input_profile(q,x) rtol=2.e-9 atol=2.e-11
        @test j.number≈r.metrics.I-1 rtol=2.e-9 atol=2.e-11
        delta = (;width=(y.n+y.p)-(x.n+x.p),n=y.n-x.n,p=y.p-x.p)
        push!(deltas,delta)
        for key in BLOCKS
            col = [sum(q.op.wk[k]*real(dot(z[key][:,:,:,k],delta[key][:,:,:,k]))
                for k in 1:q.op.nk) for z in deltas]
            @test j[key]≈col rtol=2.e-9
        end
        if length(deltas)==1
            @test row.mixing.clipped==0
            x = (;n=x.n+.5delta.n,p=x.p+.5delta.p,U=x.U+.5j.dU,x.mu)
        end
    end
end

@testset "Совместная история в общей итерации" begin
    c = fixture()
    base = problem(c,4)
    x = seed(base)
    @testset "Прежний путь и отсутствие подготовки" begin
        previous = series(base,x,nothing;steps=2)
        fixed = series(base,x,:fixed;steps=2)
        same_path(previous,fixed)
        raw = series(base,x,nothing;prepare=:none,steps=0)
        for method in METHODS
            same_path(series(base,x,method;prepare=:none,steps=0),raw)
            for h in (0,1)
                q = problem(c,4;history=h)
                @test_throws ArgumentError LT.linked_modular_iterate(q,x;anderson=method,
                    prepare=:damped,steps=1)
            end
        end
        @test_throws ArgumentError LT.linked_modular_iterate(base,x;anderson=:other)
    end

    @testset "Одна мера для истории и свободной серии, $name" for name in
            (:centres,:offgrid,:adaptive,:radial)
        q = name===:offgrid ? LT.linked_modular_offgrid(base,3) : base
        start = seed(q)
        measure = name===:adaptive ?
            (;CENTRES...,quadrature=:adaptive,cell_level=2,guard_order=2,accelerator=:diagonal) :
            name===:radial ? (;CENTRES...,radial_rule=:gauss,radial_order=2,radial_nodes=8) : CENTRES
        steps = name===:centres ? 3 : 2
        check_budget(q,start,measure,steps)
        a,b = map(method->series(q,start,method,measure;steps),METHODS)
        if name===:adaptive
            @test all(r->r.cell.compact && r.cell.level==2,a.preparation)
        elseif name===:radial
            @test all(r->hasproperty(r,:radial),a.preparation)
        end
        check_damped(q,start,measure,a.preparation)
        @test all(r->!any(r.mixing.joint.limited),b.preparation)
        same_path(a,b)
    end

    @testset "Число до подбора μ и тепловая связь" begin
        zero_field = problem(c,0)
        start = seed(zero_field)
        raw = LT.linked_modular_step(zero_field,start)
        N = sum(sheet(zero_field,raw.data.L))
        for fraction in (1.,.75)
            q = problem(c,0;target=fraction*N)
            a,b = map(method->series(q,start,method;prepare=:thermal),METHODS)
            @test isequal(a.first_free,b.first_free) && isequal(a.checks,b.checks)
            f = occupation(q,a.first_free.mu)
            spectrum = raw.data.L+raw.data.P
            L = f.*spectrum
            src = LT.linked_modular_scatter(q.op,L,(1 .- f).*spectrum;channels=false,workers=1)
            width = (start.n+start.p+src.n+src.p)/2
            for t in (a,b)
                row = only(t.preparation)
                j = row.mixing.joint
                @test row.metrics.before≈1/fraction atol=2.e-12
                @test row.metrics.I≈1 atol=1.e-10
                @test j.number==row.metrics.before-1
                used = t.first_free
                @test used.mu==row.mu
                @test used.n≈f.*width rtol=2.e-11
                @test used.p≈(1 .- f).*width rtol=2.e-11
                @test j.profile≈sheet(q,L)/q.units.target_dimless-input_profile(q,start) rtol=2.e-11
            end
            # Как в 9195, число может быть нейтрально с первого шага.
            @test only(b.preparation).mixing.joint.limited[3]==(fraction==1.)
        end
    end

    @testset "Избыток и перенос при сдвиге $shift" for shift in (-4,4)
        field = problem(c,shift)
        start = seed(field)
        (;L,P) = LT.linked_modular_step(field,start).data
        f = occupation(field,start.mu)
        S = LT.linked_modular_sigma(start.n,start.p;field.pad,field.workers,field.max_bytes)
        D = LT.linked_modular_green(field.line,start.U,S,f.*start.p,(1 .- f).*start.p).L
        for mode in (:charge,:transfer)
            corrected = mode===:charge ? .8L : L+D+.2*(P-D)
            target = sum(sheet(field,corrected))
            q = problem(c,shift;target)
            a,b = map(method->series(q,start,method;prepare=mode),METHODS)
            @test isequal(a.first_free,b.first_free) && isequal(a.checks,b.checks)
            src = LT.linked_modular_scatter(q.op,corrected,L+P-corrected;channels=false,workers=1)
            for t in (a,b)
                row = only(t.preparation)
                m,j = row.metrics,row.mixing.joint
                @test row.mu==t.first_free.mu==start.mu
                @test t.first_free.n≈(start.n+src.n)/2 rtol=2.e-11
                @test t.first_free.p≈(start.p+src.p)/2 rtol=2.e-11
                @test m.I≈sum(sheet(q,L))/target atol=2.e-12
                @test m.after≈1 atol=1.e-10
                @test m.amount≈(mode===:charge ? .2 : -1.) atol=2.e-12
                @test m.extension≈(mode===:charge ? 0. : .2) atol=2.e-12
                @test j.number==m.I-1
                @test j.profile≈sheet(q,corrected)/target-input_profile(q,start) rtol=2.e-11
            end
        end
    end
end

end
