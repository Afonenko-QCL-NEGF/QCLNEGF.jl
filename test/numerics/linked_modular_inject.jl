module LinkedModularInjectTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Сравниваем только две инжекции при заданных, независимых L и P.
# Поле задаёт смещение периодов, а не формулу столкновений. Здесь нет
# решения Дайсона, дисперсии, Пуассона или проверки стационарности.
const budget = 2^23
const tol = 2.e-11

function inputs(op)
    L = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    P = similar(L)
    for k in 1:op.nk, e in 1:op.ne
        x = [cis(.17*e),.7+.3im*k,.12sin(.35*e-k)]
        y = [.17k,.35im,cis(.23*e)]
        L[:,:,e,k] .= .21I+x*x'
        P[:,:,e,k] .= .13I+y*y'
    end
    return L,P
end

function extend(X,w,outer)
    A = zeros(ComplexF64,size(X,1),size(X,2),length(w.lower),size(X,4))
    A[:,:,w.centre,:] .= X
    if outer
        # Соседние внешние строки намеренно ненулевые. Для paired=true
        # их исходные значения не должны попасть в результат или измениться.
        A[:,:,first(w.centre)-1,:] .= 2 .* X[:,:,end,:]
        A[:,:,last(w.centre)+1,:] .= 3 .* X[:,:,1,:]
    end
    return (;green=A)
end

# На прежнем пути меняем один уже собранный вклад. Оставляем сетку,
# индексы сдвигов и размер запаса, чтобы сравнить именно вершины.
function old_without(op,channel)
    channel===:alloy && return (;op...,alloy=zero(op.alloy))
    channel===:IFR && return (;op...,interfaces=zero(op.interfaces))
    C = copy(op.covariance)
    if channel===:acoustic
        C[:,:,1:end-2,:] .= 0
    elseif channel===:LO
        C[:,:,end-1,:] .= 0
    elseif channel===:impurity
        C[:,:,end,:] .= 0
    else
        error("неизвестный канал")
    end
    return (;op...,covariance=C)
end

@testset "M10 и прежняя полевая карта инжекций на одном входе" begin
    c = joint_problem(;coordinates=true,interface=:local_product)
    (;p,phys,s,g,profiles,args) = c
    kT,mu = args.thermal_energy,.013
    old = LT._matsubara_scattering(p,args.phonon_energy,kT)
    # Отдельная сборка физических ядер без извлечения ковариаций из old.
    op = LT.linked_modular_kernels(phys,s,g,profiles;
        max_bytes=budget,lo=true,la=:inelastic_paired,impurity=true,alloy=true,ifr=true,
        lo_groups=p.nk,other_groups=p.nk,covariance=:full,
        reference_options=(;interface=:local_product,lo_longitudinal=:continuum),
        la_options=(;cutoff=3.5u"meV",vertex=:cell,nangle=8,order=20,phase_limit=6.))
    @test old.frame==I && p.v.la.vertex===:cell && old.interface===:local_product
    @test op.channels==LT.COLLISION_CHANNELS
    @test op.en==p.en && op.wk==old.wk==p.wk && op.widths==p.v.la.widths
    @test op.kT≈kT rtol=64eps(Float64)
    @test op.shifts.*op.step≈old.shifts rtol=64eps(Float64)
    @test all(iszero,op.la_opened_pairs)
    L,P = inputs(op)
    result = LT.linked_modular_scatter(op,L,P;workers=2)
    @test all(x->norm(x.n)>0 && norm(x.p)>0,result.by_channel)

    # В этой задаче центральная сетка содержит нуль. Абсолютное начало
    # восстанавливается в единицах шага, без сдвига на половину ячейки.
    pad = maximum(op.shifts)
    first_index = round(Int,first(p.en)/op.step)
    rule = (;length=p.ne,pad,step=op.step,first=first_index,phase=0.,y=.7,tau=kT,cut=-.1)
    w = LT._field_split_weights(rule,mu,kT,3)
    @test w.centre==(pad+1:pad+p.ne)
    @test maximum(abs,w.lower[w.centre].-p.en)<=32eps(Float64)*maximum(abs,p.en)
    silent = (;kinetics=map(X->extend(X,w,false),(L,P)))
    probes = (;kinetics=map(X->extend(X,w,true),(L,P)))
    saved = deepcopy(probes)
    paired = LT._field_energy_inject(old,w,rule,mu,kT,probes,2;paired=true)
    @test probes==saved
    @test paired.n≈result.n rtol=tol
    @test paired.p≈result.p rtol=tol

    # Прямой вызов с нулевым продолжением и неполным последним участком.
    plan = LT._field_scatter_plan(old,rule,w.lower,mu,kT;tile=13)
    for (tag,source) in zip((:n,:p),silent.kinetics)
        raw = LT._field_scatter(plan,old,source.green,nothing,tag,1)
        @test raw≈result[tag] rtol=tol
        @test raw≈paired[tag] rtol=tol
        for e in (1,op.ne)
            @test raw[:,:,e,:]≈result[tag][:,:,e,:] rtol=tol
        end
    end

    @testset "Удаление одного механизма" begin
        for name in op.channels
            ref = LT._field_energy_inject(old_without(old,name),w,rule,mu,kT,probes,1;paired=true)
            changed = LT.linked_modular_kernels(p.v;max_bytes=budget,
                lo=name!==:LO,la=name===:acoustic ? :off : :inelastic_paired,
                impurity=name!==:impurity,alloy=name!==:alloy,ifr=name!==:IFR)
            without = LT.linked_modular_scatter(changed,L,P;channels=false)
            @test !(name in changed.channels) && length(changed.channels)==4
            for tag in (:n,:p)
                @test without[tag]≈ref[tag] rtol=tol
                removed = paired[tag]-ref[tag]
                target = result.by_channel[name][tag]
                # При вычитании полных сумм нижняя граница точности
                # определяется их масштабом, даже для слабой вершины.
                scale = norm(paired[tag])+norm(ref[tag])
                @test norm(removed)>64eps(Float64)*scale
                @test norm(removed-target)<=tol*norm(target)+64eps(Float64)*scale
            end
        end
    end

    @testset "Граница применимости обратных пар" begin
        leaking = LT._field_energy_inject(old,w,rule,mu,kT,probes,1;paired=false)
        interior = pad+1:op.ne-pad
        for tag in (:n,:p)
            @test leaking[tag][:,:,interior,:]≈result[tag][:,:,interior,:] rtol=tol
            @test norm(leaking[tag]-paired[tag])>tol*norm(paired[tag])
        end
        @test_throws ArgumentError LT._field_scatter_plan(old,
            (;rule...,step=1.01op.step),w.lower,mu,kT)
    end
end
end
