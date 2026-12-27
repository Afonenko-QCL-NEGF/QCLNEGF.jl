module LinkedModularOffgridScatterTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(c,id,shift)
    model = id===:E0 ? LT.linked_modular_model(id;representation=:bdd_coordinates) :
        LT.linked_modular_model(id)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,workers=1,max_bytes=2^26,phases=9,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
end

centres(op,s) = [E+(a/s)*op.step for E in op.en for a in -(s÷2):s÷2]

# Независимые положительные линии. Даже у соседних подузлов одной ячейки
# различаются и заполнение, и внедиагональные элементы в координатах.
function populations(op)
    L = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    P = similar(L)
    for k in 1:op.nk, j in 1:op.ne
        u = [cis(.71j),.5k+.3im,.6sin(.49j-k)]
        v = [.5cos(.87j+k),cis(.45j),.6im*k]
        L[:,:,j,k] .= .25I+u*u'
        P[:,:,j,k] .= .15I+v*v'
    end
    return L,P
end

function measure(q,op,L,P,parts)
    (;current_scale,energy_scale_eV,spin) = q.units
    return LT.linked_modular_power(op,L,P,parts;
        current_scale,energy_scale_eV,spin,q.line.voltage,check_pairs=true)
end

# Каждый самостоятельный расчёт имеет прежний полный шаг. У вкладов
# на общей оси шаг в s раз меньше, также при проверке одной фазы.
function check_power(q,value,references,s)
    emax = q.units.energy_scale_eV*(maximum(abs,q.op.en)+q.op.step+abs(q.line.voltage))
    for (name,y) in pairs(value)
        expected(f) = sum(f(x[name]) for x in references)/s
        tol = 2.e-11*expected(x->x.gain+x.loss)
        @test tol>0
        @test abs(y.collision)<=tol
        @test abs(y.power-y.pairs.power)<=tol*emax
        for key in (:collision,:gain,:loss,:collision_L1,:power,:power_L1)
            scale = key in (:power,:power_L1) ? emax : 1.
            @test abs(y[key]-expected(x->x[key]))<=tol*scale
        end
        for key in (:elastic,:emission,:absorption,:emission_power,:absorption_power,:power)
            scale = key in (:elastic,:emission,:absorption) ? 1. : emax
            @test abs(y.pairs[key]-expected(x->x.pairs[key]))<=tol*scale
        end
    end
end

function check_phases(q,s)
    op = q.op
    en = centres(op,s)
    fine = LT._modular_offgrid_scatter(op,s,en)
    @test fine.en===en && fine.ne==s*op.ne && fine.step==op.step/s
    @test fine.en[1+s÷2:s:end]==op.en
    @test fine.stride==s*op.stride && fine.shifts==s.*op.shifts
    @test fine.la_opened_pairs===op.la_opened_pairs
    @test fine.channels==op.channels && fine.wk===op.wk && fine.kT==op.kT
    for (old,new) in zip(op.terms,fine.terms)
        @test new.channel==old.channel && new.shifts==s.*old.shifts
        @test new.covariance===old.covariance && new.probes===old.probes
        @test new.emission===old.emission && new.absorption===old.absorption
        @test new.rings===old.rings
    end
    # Энергетические классы рассеяния и полевого шва распадаются на
    # s копий прежнего графа. Общая дисперсия и U здесь не участвуют.
    shift = q.line.shift*s
    plan = LT._field_energy_groups(fine.ne,shift,fine.shifts,trues(length(fine.shifts)))
    g,support = LT._modular_group_graph(fine,shift,plan)
    @test g.plan_matches && g.groups==s*q.groups.groups
    @test g.period==s*q.groups.period
    @test all(r->iszero(r.shift%s) && r.thermal_error<1.e-12,support)

    L,P = populations(fine)
    out = LT.linked_modular_scatter(fine,L,P)
    all_phases = measure(q,fine,L,P,out.by_channel)
    # Маски обнуляют только внешнюю меру наблюдаемого. Обе инжекции
    # берём из полной подстановки, чтобы обнаружить примесь соседней фазы.
    masked_L,masked_P = zero(L),zero(P)
    refs = map(1:s) do a
        rows = a:s:fine.ne
        phase = (a-1-s÷2)/s
        old = LT._modular_cell_problem(q,phase).op
        @test old.en≈fine.en[rows] rtol=8eps()
        l,p = L[:,:,rows,:],P[:,:,rows,:]
        raw = LT.linked_modular_scatter(old,l,p)
        @test out.n[:,:,rows,:]==raw.n && out.p[:,:,rows,:]==raw.p
        for (channel,item) in pairs(raw.by_channel)
            full = out.by_channel[channel]
            @test full.n[:,:,rows,:]==item.n && full.p[:,:,rows,:]==item.p
        end
        ref = measure(q,old,l,p,raw.by_channel)
        fill!(masked_L,0)
        fill!(masked_P,0)
        masked_L[:,:,rows,:] .= l
        masked_P[:,:,rows,:] .= p
        y = measure(q,fine,masked_L,masked_P,out.by_channel)
        check_power(q,y,(ref,),s)
        return ref
    end
    check_power(q,all_phases,refs,s)

    # Спектральное заполнение по фактической энергии каждой подъячеки.
    f = reshape(inv.(1 .+ exp.((fine.en.-.017)./fine.kT)),1,1,:,1)
    b = 1 .- f
    equilibrium = LT.linked_modular_scatter(fine,f.*L,b.*L)
    for item in equilibrium.by_channel
        @test b.*item.n≈f.*item.p rtol=2.e-11
    end
    return fine
end

function one_transition(q,fine,s)
    low,high = s,s+s*q.op.stride
    L = zeros(ComplexF64,fine.nz,fine.nz,fine.ne,fine.nk)
    P = zero(L)
    L[1,1,high,1] = .7
    P[1,1,low,2] = .3
    parts = LT.linked_modular_scatter(fine,L,P).by_channel
    lo = measure(q,fine,L,P,parts).LO
    @test lo.pairs.emission>0 && iszero(lo.pairs.absorption)
    @test lo.power≈-lo.pairs.emission*(q.op.stride*q.op.step)*q.units.energy_scale_eV rtol=2.e-11
    # Сдвиг лишь одного конца на один подузел через старую грань.
    # Состояния теперь в разных фазах. Ни один канал не должен их связать.
    P[1,1,low,2],P[1,1,low+1,2] = 0.,.3
    other = LT.linked_modular_scatter(fine,L,P).by_channel
    for y in measure(q,fine,L,P,other)
        @test iszero(y.gain) && iszero(y.loss) && iszero(y.power)
        @test iszero(y.pairs.emission) && iszero(y.pairs.absorption) && iszero(y.pairs.elastic)
    end
end

@testset "Исходная мера LO и LA, общая фаза партнёров" begin
    c = joint_grid()
    faces = [c.g.x .- c.g.wˣ/2;last(c.g.x)+last(c.g.wˣ)/2] .* (1e9*c.s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps()*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",c.phys.interfaces))<=16eps()*10
    for (id,shift,s) in ((:E0,0,3),(:M3,-8,3),(:M5,4,3),(:M8,-5,5),(:M10,0,5))
        @testset "$id, сдвиг $shift, дробление $s" begin
            q = problem(c,id,shift)
            fine = check_phases(q,s)
            id===:M10 && one_transition(q,fine,s)
        end
    end
end

@testset "Отказ при смене энергии, границ или разбиения" begin
    op = problem(joint_grid(),:M5,1).op
    en = centres(op,3)
    build(s,axis) = LT._modular_offgrid_scatter(op,s,axis)
    for s in (-3,0,1,2,4,typemax(Int))
        @test_throws ArgumentError build(s,en)
    end
    @test_throws DimensionMismatch build(3,en[2:end])
    @test_throws DimensionMismatch build(3,reshape(en,3,:))
    @test_throws ArgumentError build(3,en.+op.step/10)
    for (j,v) in ((1,NaN),(length(en),Inf),(2,nextfloat(en[2])),
            (7,en[7]+op.step/50),(9,en[8]),(length(en),last(en)+op.step/8))
        bad = copy(en)
        bad[j] = v
        @test_throws ArgumentError build(3,bad)
    end
end
end
