module LinkedAnnularContactsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Комплексные несимметричные элементы и разные N,P различают сопряжение
# и транспонирование. Сдвиг вдоль цепи даёт разные плечи в поле.
function contact_case(;periods=33,hop=-.065,stride=0)
    κ = [0.,1.]
    chain = (;frame=Matrix{Float64}(I,2,2),diagonal=[.1 .85;.2 1.1],
        links=[-.047],x=[.25,.75],periods,hop,left=-.1,right=-.06)
    n = 41
    w = (;lower=complex.(.01 .* collect(0:n-1)),step=.01,centre=1:n,stride,
        voltage=.01stride)
    p = (;wk=[.25,.75]./(4π),spin_degeneracy=2.,target_dimless=.02,
        current_scale=1.e3,energy_scale_eV=.1,nz=2,nk=2,r=2)
    rep(A) = repeat(complex.(A),1,1,n,2)
    X = (;r=rep([0. .013im;-.013im .001]),n=rep([.04 .012im;-.012im .035]),
        p=rep([.015 -.007;-.007 .05]),U=[.001,-.002])
    return (;p,chain,w),X,κ
end

@testset "Интеграл по энергии, два стыка и первый момент мощности" begin
    rule = LT.gauss_rule(96)
    missed = Float64[]
    for stride in (-1,0,1)
        ctx,X,κ = contact_case(;stride)
        # Изменяем заполнение в соседних периодах, оставляя Γ положительной.
        for i in axes(X.n,3)
            X.n[:,:,i,:] .*= .35+.03i
            X.p[:,:,i,:] .*= 1.65-.03i
        end
        k,j = 1,21
        cell = LT._annular_cell(ctx,X,k,j,κ,:energy)
        ref = LT.linked_annular_reference(ctx,X,k,j;κ,axis=:energy)
        a = LT.linked_annular_contacts(ctx,X,k,j;κ,axis=:energy,orders=(22,26,30,31))
        @test a.accepted && a.physical_validation===:pending
        @test a.method===:contacts
        @test a.lo≈cell.energy-ctx.w.step/2 && a.hi≈cell.energy+ctx.w.step/2
        @test (a.lo,a.hi)==(ref.lo,ref.hi)
        @test maximum(imag,ref.poles)<0
        @test a.error.sampled.power<1.e-10
        # Полная положительная квадратура с разными E в весе мощности.
        area = mapreduce(LT._resonance_add,eachindex(rule.nodes)) do i
            h = ctx.w.step
            t = .5h*(1-rule.nodes[i])
            LT._resonance_scale(LT._annular_sample(cell,t),.5h*rule.weights[i])
        end
        for key in keys(area)
            @test norm(area[key]-a.value[key])<=LT._CONTACT_LIMITS[key]
            @test area[key]≈ref.value[key] rtol=1.e-10 atol=1.e-12
        end
        @test a.value.power≈area.power rtol=1.e-8 atol=1.e-12
        for name in (:G,:L,:P)
            exact = sum(eachindex(rule.nodes)) do i
                t = .5ctx.w.step*(1-rule.nodes[i])
                (.5rule.weights[i]).*LT._annular_port_point(cell,t)[name]
            end
            @test a.matrices[name]≈exact rtol=1.e-8
        end
        # Подстановка E из середины нарушает проверяемый первый момент.
        (;G,L,P) = a.matrices
        A(X) = X[2:end-1,2:end-1]
        middle = LT._annular_observables(cell,A(G),A(L),A(P),(0.,0.),cell.energy)
        push!(missed,abs(area.power-ctx.w.step*middle.power))
    end
    @test maximum(missed)>1.e-12
    ctx,X,κ = contact_case(;periods=3,stride=-1)
    b = LT.linked_annular_contacts(ctx,X,2,1;κ,axis=:energy)
    @test b.accepted && b.method===:full && b.lo<0<b.hi
    @test_throws ArgumentError LT.linked_annular_contacts(ctx,X,1,1;κ,axis=:wrong)
    @test_throws ArgumentError LT.linked_annular_reference(ctx,X,1,1;κ,axis=:wrong)
end

@testset "Оба контакта, интеграл и прямая подстановка" begin
    for stride in (-1,0,1)
        ctx,X,κ = contact_case(;stride)
        k,j = 1,21
        cell = LT._annular_cell(ctx,X,k,j,κ,:k2)
        ref = LT._annular_full(cell)
        a = LT.linked_annular_contacts(ctx,X,k,j;κ,orders=(22,26,30,31))
        @test a.accepted && a.physical_validation===:pending
        @test a.method===:contacts && a.reason===:tolerance
        @test a.loss.method===:rates
        @test ref.loss.method===:rates
        old = LT.linked_annular_contacts(ctx,X,k,j;κ,orders=(22,26,30,31),width=:eigen)
        @test old.accepted && old.loss.method===:eigen
        @test old.value.current≈a.value.current atol=1.e-8
        @test a.closure<1.e-10
        for key in (:G,:L,:P)
            @test size(a.matrices[key])==(4,4)
            @test a.matrices[key]≈ref.matrices[key] rtol=1.e-8
        end
        for key in keys(a.value)
            @test norm(a.value[key]-ref.value[key])<=LT._CONTACT_LIMITS[key]
        end
        @test !isnothing(a.error) && a.error.sampled.current<1.e-6
        @test minimum(eigvals(Hermitian(a.matrices.L))) > -1.e-12
        @test minimum(eigvals(Hermitian(a.matrices.P))) > -1.e-12
        # Альтернативная прямая квадратура не использует спектральные множители.
        rule = LT.gauss_rule(96)
        v = mapreduce(LT._resonance_add,eachindex(rule.nodes)) do i
            h = cell.hi-cell.lo
            t = cell.lo+.5h*(1+rule.nodes[i])
            LT._resonance_scale(LT._annular_sample(cell,t),.25h*rule.weights[i])
        end
        @test v.current≈a.value.current atol=1.e-8
        @test v.profile≈a.value.profile atol=1.e-10
        @test v.spectrum≈a.value.spectrum atol=1.e-10
    end
end

@testset "Две внешние строки и независимые источники" begin
    for stride in (-1,0,1), hop in (-.065,0.)
        ctx,X,κ = contact_case(;periods=5,hop,stride)
        cell = LT._annular_cell(ctx,X,1,21,κ,:k2)
        rows = 4:7
        # Прямые 10 строк без исключения. Несимметричная запаздывающая
        # матрица отличает решение строки от решения столбца.
        M,N,P = ntuple(_->zeros(ComplexF64,10,10),3)
        for i in 1:5
            k = 2i-1:2i
            M[k,k] = cell.blocks[i]
            N[k,k],P[k,k] = cell.rates[i]
            if i>1
                M[2i-2,2i-1] = M[2i-1,2i-2] = -hop
            end
        end
        for t in (cell.lo,.076,cell.hi)
            g = inv(M-t*Diagonal(repeat(cell.d,5)))[rows,:]
            a = LT._annular_port_point(cell,t)
            @test a.G≈g[:,rows] rtol=2e-13
            @test a.L≈g*N*g' rtol=2e-13
            @test a.P≈g*P*g' rtol=2e-13
        end
        ref = LT._annular_full(cell)
        pos = LT._annular_positive(cell,ref,LT._CONTACT_LIMITS,1.e-8)
        @test !isnothing(pos)
        if !isnothing(pos)
            @test pos.error.skew<1.e-12
            @test maximum(map(LT._annular_distance,pos.a.matrices,ref.matrices))<1.e-8
        end
    end
end

@testset "Почти пустая кинетика" begin
    ctx,X,κ = contact_case(;periods=3)
    X.p .*= 1.e-12
    cell = LT._annular_cell(ctx,X,1,1,κ,:k2)
    ref = LT._annular_full(cell)
    p = copy(ref.matrices.P)
    p[2,2] += 1.e-4im*norm(p)
    bad = (;ref...,matrices=(;ref.matrices...,P=p))
    @test LT._annular_skew(cell,bad)>1.e-8
    @test norm(p-ref.matrices.P)<1.e-10
    guard(a) = LT._annular_contact_guard(cell,a,ref,
        map(LT._annular_distance,a.matrices,ref.matrices),1.e-8)
    @test guard(bad)
    @test !guard((;bad...,matrices=(;bad.matrices...,G=ref.matrices.G+I)))
    @test !guard((;bad...,matrices=(;bad.matrices...,L=ref.matrices.L+I)))
    # Две эрмитовы матрицы с разными нормами не являются
    # основанием обходить проверку кинетик двух порядков.
    @test !guard((;ref...,matrices=(;ref.matrices...,P=2*ref.matrices.P)))
    q = LT._annular_positive(cell,bad,LT._CONTACT_LIMITS,1.e-8)
    @test !isnothing(q)
    if !isnothing(q)
        @test q.a.matrices.P≈ref.matrices.P rtol=1.e-10
        @test LT._annular_skew(cell,q.a)<1.e-12
    end
    wrong = (;ref...,matrices=(;ref.matrices...,G=ref.matrices.G+I))
    @test isnothing(LT._annular_positive(cell,wrong,LT._CONTACT_LIMITS,1.e-8))
    # Дополнительная узкая мода с нулевым весом в центре. Только
    # разбиение меняется, контроль обеих кинетик сохраняется.
    poles = [filter(z->cell.lo<=real(z)<=cell.hi,ref.poles); .135+2.e-10im]
    panels(r) = LT._annular_positive_orders(cell,r,LT._CONTACT_LIMITS,1.e-8,poles,:panels,(12,16,32))
    u = panels(bad)
    @test !isnothing(u)
    if !isnothing(u)
        @test u.error.method===:panels && u.error.calls>u.n
        @test maximum(map(LT._annular_distance,u.a.matrices,ref.matrices))<1.e-8
    end
    @test isnothing(panels(wrong))
end

@testset "Отказ короткой проекции и предел прямой опоры" begin
    ctx,X,κ = contact_case(;stride=1)
    probe(;kwargs...) = LT.linked_annular_contacts(ctx,X,1,21;κ,kwargs...)
    short = probe(;orders=(1,2),max_dimension=6)
    @test !short.accepted && short.reason===:order && short.fallback===:dimension
    @test short.error.diff.current>1.e-6
    @test short.closure<1.e-10
    a = probe(;orders=(1,2))
    @test a.accepted && a.method===:full && a.fallback===:order
    ref = LT.linked_annular_reference(ctx,X,1,21;κ)
    @test ref.loss.method===:rates
    @test LT.linked_annular_reference(ctx,X,1,21;κ,width=:eigen).loss.method===:eigen
    @test_throws ArgumentError probe(;width=:unknown)
    @test a.value.current≈ref.value.current
    @test norm(short.value.current-ref.value.current,Inf)>1.e-5
    b = probe(;max_dimension=3)
    @test !b.accepted && isnothing(b.value) && b.reason===:dimension
    for args in ((;orders=(2,2)),(;orders=(2,1)),(;orders=(0,2)),
            (;atol=-1.),(;matrix_rtol=0.),(;max_dimension=0))
        @test_throws ArgumentError probe(;args...)
    end
    u,x,q = contact_case(;periods=3)
    @test LT.linked_annular_contacts(u,x,1,21;κ=q).fallback===:small
    u,x,q = contact_case(;hop=0.)
    h = LT.linked_annular_contacts(u,x,1,21;κ=q)
    @test h.accepted && h.fallback===:breakdown && h.method===:full
    @test iszero(h.value.current[1]) && iszero(h.value.current[end])
end
end
