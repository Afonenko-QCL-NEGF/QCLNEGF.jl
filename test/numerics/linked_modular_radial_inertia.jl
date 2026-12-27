module LinkedModularRadialInertiaTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Разные массы, неодинаковые торцы, две некоммутирующие инжекции.
# При |shift|=2 из пяти энергий получаются классы длины 3 и 2,
# каждый с дополнительным периодом с обеих сторон.
function fixture(shift;backend=:band,modes=0,margin=0)
    widths,centres = [.25,.375,.375],[.125,.4375,.8125]
    nodes,weights = [0.,1.],[.25,.75]./(4π)
    base,slope = [.44,.73,1.08],[.58,.91,1.23]
    radial = (;nodes,weights,base,slope,faces=[0.,.25,1.])
    diagonal = base .+ slope .* transpose(nodes.^2)
    chain = (;diagonal,links=[-.12,-.18],hop=-.13,left=.03125,right=.046875,periods=3,
        x=centres,radial,spatial=(;widths,centres))
    step = .125
    en = collect(.75:step:1.25)
    line = LT.linked_modular_line(chain,en,step,shift;modes,backend,margin,phases=9)
    pad = abs(shift)
    q = (;line,pad,radial,max_bytes=2^24)
    n = zeros(ComplexF64,3,3,length(en),length(nodes))
    p = zero(n)
    for k in eachindex(nodes),e in eachindex(en)
        a = [.09cis(.25i+.11*e) for i in 1:3]
        b = [.13cis(.43i-.23*e) for i in 1:3]
        n[:,:,e,k] .= a*a'+(.04+.012k+.006*e)*I
        p[:,:,e,k] .= b*b'+(.09+.014k-.003*e)*I
    end
    x = (;n,p,U=[.015,-.023,.041],mu=0.)
    return chain,q,x,LT.linked_modular_sigma(n,p;pad)
end

# Независимая сборка по первому физическому индексу каждой цепи,
# без _modular_class, _modular_class_sources и полосных операторов.
# В Ванье для опоры используем полную ортонормированную раму.
function reference(chain,q,x,sigma,k)
    (;line,pad) = q
    (;shift,voltage,h,M,margin) = line
    (;base,slope) = chain.radial
    n = length(base)
    d = iszero(shift) ? M : abs(shift)
    modes = first(line.spaces).plan.modes
    return map(1:d) do r
        indices = r:d:M
        start = shift<0 ? last(indices) : first(indices)
        periods = length(indices)+2h
        blocks = 1:periods
        diag = [line.z[start]-base[i]-x.U[i]+voltage*(j-1-h+chain.x[i]-.5)
            for j in blocks for i in 1:n]
        diag[1] -= chain.left
        diag[end] -= chain.right
        off = -repeat([chain.links;chain.hop],periods)[1:end-1]
        A = Matrix{ComplexF64}(SymTridiagonal(diag,off))
        D = Matrix{ComplexF64}(Diagonal(repeat(slope,periods)))
        for j in blocks
            row = start-margin+(j-h-1)*shift+pad
            row in axes(sigma,3) || continue
            rows = (j-1)*n+1:j*n
            A[rows,rows] .-= sigma[:,:,row,k]
        end
        if modes>0
            W = LT.linked_modular_space(chain;modes,periods,phases=9,tails=1).W
            A,D = W'*A*W,W'*D*W
        end
        H = .5 .* (A+A')
        positive(t) = count(>(0),eigvals(Hermitian(H-t*D)))
        low,high = positive(q.radial.faces[k]),positive(q.radial.faces[k+1])
        return (;low,high,count=low-high)
    end
end

function compare(chain,q,x,S,k;zero_width=false)
    expected = reference(chain,q,x,S,k)
    # БДД не зависит от предела плотного ранга.
    limit = iszero(first(q.line.spaces).plan.modes) ? 1 : 64
    result = LT._modular_radial_inertia(q,x,S,k;max_rank=limit)
    @test length(result)==q.line.d==length(expected)
    for (row,v) in zip(result,expected)
        @test keys(row)==(:reason,:low,:high,:count,:zero)
        @test row==(;reason=:ok,v.low,v.high,v.count,zero=zero_width)
    end
    return result
end

# Явная рама полосной цепи до QR. Индексы концов обрезаются линейно.
function frame(space)
    hasproperty(space,:W) && return space.W
    (;modes,width,tails,rank,nz,periods) = space.plan
    iszero(modes) && return Matrix{ComplexF64}(I,rank,rank)
    R = zeros(ComplexF64,nz*periods,rank)
    for i in 1:periods, j in max(1,i-tails):min(periods,i+tails)
        cols = (j-1)*width+1:j*width
        start = (j-i+tails)*width
        R[(i-1)*nz+1:i*nz,cols] .= space.kernel[:,start+1:start+width]
    end
    return R
end

@testset "Две грани t и полная проекция D, включая швы и торцы" begin
    for shift in (-2,0,2), modes in (0,2), backend in (:band,:direct)
        c,q,x,S = fixture(shift;modes,backend)
        (;line,radial) = q
        original = copy(S)
        empty = (;x...,n=zero(x.n),p=zero(x.p))
        for k in 1:2
            compare(c,q,x,S,k)
            compare(c,q,empty,zero(S),k;zero_width=true)
        end
        @test S==original
        for space in line.spaces
            (;nz,periods) = space
            R = frame(space)
            blocks = S[:,:,1:periods,1]
            voltage,energy = line.voltage,line.z[3]
            A,D = LT._modular_radial_pencil(space,radial,x.U,voltage,energy,blocks)
            @test D ≈ R'*Diagonal(repeat(radial.slope,periods))*R rtol=2.e-13
            for t in radial.faces
                diagonal = [energy-(radial.base[i]+t*radial.slope[i])-x.U[i]+
                    voltage*(m+c.x[i]-.5) for m in space.offsets for i in 1:nz]
                diagonal[1] -= c.left
                diagonal[end] -= c.right
                off = -repeat([c.links;c.hop],periods)[1:end-1]
                whole = Matrix{ComplexF64}(SymTridiagonal(diagonal,off))
                for j in 1:periods
                    rows = (j-1)*nz+1:j*nz
                    whole[rows,rows] .-= blocks[:,:,j]
                end
                @test A-t*D ≈ R'*whole*R atol=2.e-13 rtol=2.e-13
            end
        end
    end
end

@testset "Свежие U и Σ, фаза и внешние периоды" begin
    for modes in (0,2)
        c,q,x,S = fixture(-2;modes,margin=1)
        initial = compare(c,q,x,S,1)
        lifted = (;x...,U=x.U .+ 4.)
        moved = compare(c,q,lifted,S,1)
        @test moved!=initial && all(v->v.low==v.high==0,moved)
        fresh = (;x...,n=copy(x.n))
        fresh.n[2,2,2,1] += .15
        @test_throws ArgumentError LT._modular_radial_inertia(q,fresh,S,1;max_rank=1)
        updated = LT.linked_modular_sigma(fresh.n,fresh.p;q.pad)
        compare(c,q,fresh,updated,1)
        phase = .27
        line = (;q.line...,z=q.line.z .+ phase*q.line.step)
        shifted = (;q...,line,dispersion=:causal)
        sigma = LT._modular_sigma(x.n,x.p;q.pad,phase)
        compare(c,shifted,x,sigma,2)
        cropped = S[:,:,q.pad+1:end-q.pad,:]
        compare(c,(;q...,pad=0,dispersion=:truncated),x,cropped,1)
        @test_throws ArgumentError LT._modular_radial_inertia(
            (;q...,pad=0,dispersion=:causal),x,cropped,1;max_rank=64)
    end
end

@testset "Вложенные W5 и W8 с известным числом корней" begin
    # При t=0 даже с поправками торцов все строки A строго
    # диагонально преобладают с положительным знаком. При t=.25
    # все знаки уже отрицательны. Конгруэнция сохраняет этот факт.
    c,source,_,_ = fixture(2)
    nz = 8
    widths = fill(1/nz,nz)
    centres = [(i-.5)/nz for i in 1:nz]
    base = [.021*(i-1) for i in 1:nz]
    slope = [10. + .17i for i in 1:nz]
    radial = (;c.radial...,base,slope)
    diagonal = base .+ slope .* transpose(radial.nodes.^2)
    chain = (;c...,diagonal,links=fill(-.002,nz-1),hop=-.003,radial,
        x=centres,spatial=(;centres,widths))
    n = zeros(ComplexF64,nz,nz,5,2)
    x = (;n,p=zero(n),U=zeros(nz),mu=0.)
    S = zeros(ComplexF64,nz,nz,9,2)
    for shift in (-2,2), modes in (5,8)
        line = LT.linked_modular_line(chain,source.line.z,source.line.step,shift;modes,phases=9)
        rows = compare(chain,(;source...,line,radial),x,S,1;zero_width=true)
        @test [v.low for v in rows]==[5modes,4modes]
        @test all(v->v.high==0,rows)
    end
end

@testset "Ширина в исходных координатах, отказ на границе и предел ранга" begin
    for modes in (0,2)
        c,q,x,S = fixture(2;modes)
        empty = (;x...,n=zero(x.n),p=zero(x.p))
        thin = (;empty...,n=copy(empty.n))
        # У Γ ранг 1 и мнимая связь. После вычитания H вещественные
        # элементы −iΓ/2 близки к последнему разряду пространственной связи.
        a = ComplexF64[1,im,0]
        for e in 2:2:4
            thin.n[:,:,e,1] .= (1.5eps(.12)) .* (a*a')
        end
        tiny = LT.linked_modular_sigma(thin.n,thin.p;q.pad)
        rows = LT._modular_radial_inertia(q,thin,tiny,1;max_rank=10)
        @test rows[1].zero && !rows[2].zero
        for (row,v) in zip(rows,reference(c,q,thin,tiny,1))
            @test row.reason===:ok && (row.low,row.high,row.count)==(v.low,v.high,v.count)
        end
        # Та же пара и та же Σ с физически неверным знаком Γ.
        wrong = (;thin...,n=-thin.n)
        bad = LT._modular_radial_inertia(q,wrong,-tiny,1;max_rank=10)
        @test bad[2]==(;reason=:noncausal,low=-1,high=-1,count=-1,zero=false)
        if modes>0
            rank = LT._modular_radial_inertia(q,thin,tiny,1;max_rank=8)
            @test rank[1]==(;reason=:rank,low=-1,high=-1,count=-1,zero=true)
            @test rank[2]==rows[2]
            broad = LT._modular_radial_inertia(q,x,S,1;max_rank=7)
            @test all(v->v.reason===:rank && !v.zero,broad)
        end
    end
    c,q,x,S = fixture(0)
    # Первая координата почти изолирована и лежит на правой грани.
    isolated = (;c...,links=fill(-eps(Float64)^2,2),hop=-eps(Float64)^2)
    line = LT.linked_modular_line(isolated,q.line.z,q.line.step,0)
    U = [line.z[3]-q.radial.base[1]-q.radial.faces[2]*q.radial.slope[1]-c.left,0.,0.]
    x0 = (;x...,n=zero(x.n),p=zero(x.p),U)
    edge = LT._modular_radial_inertia((;q...,line),x0,zero(S),1;max_rank=0)
    @test edge[3]==(;reason=:ambiguous,low=-1,high=-1,count=-1,zero=true)
end

@testset "Контроль осей, инжекций и полезной памяти" begin
    c,q,x,S = fixture(2;modes=2)
    (;line,radial) = q
    op = (;line.nz,line.nk,ne=line.N,en=line.z,line.step,radii=radial.nodes,
        wk=radial.weights,c.spatial.widths)
    base = (;q...,op,dispersion=:causal)
    call(q,x,S,k=1) = LT._modular_radial_inertia(q,x,S,k;max_rank=8)
    @test_throws ArgumentError call(base,x,S,0)
    @test_throws DimensionMismatch call(base,x,S[:,:,2:end-1,:])
    @test_throws DimensionMismatch call(base,(;x...,p=x.p[:,:,:,1:1]),S)
    @test_throws ArgumentError call((;base...,op=(;op...,en=op.en .+ .001)),x,S)
    @test_throws ArgumentError call((;base...,op=(;op...,widths=reverse(op.widths))),x,S)
    @test_throws ArgumentError call((;base...,line=(;line...,voltage=-line.voltage)),x,S)
    @test_throws ArgumentError call((;base...,radial=(;radial...,slope=2radial.slope)),x,S)
    outer = copy(S)
    outer[1,1,1,1] -= .1im
    @test_throws ArgumentError call(base,x,outer)
    bytes = LT._modular_radial_inertia_bytes(3,2,5,2,8)
    @test bytes isa BigInt
    @test bytes>LT._modular_radial_inertia_bytes(3,2,5,2,7)
    @test LT._modular_radial_inertia_bytes(typemax(Int),0,3,1,1)>typemax(Int)
    @test LT._modular_radial_inertia_bytes(3,0,10,1,1) <
        2 * LT._modular_radial_inertia_bytes(3,0,5,1,64)
    held = 1234
    budget = (;base...,storage=(;required_bytes=held),max_bytes=held+Int(bytes))
    @test call(budget,x,S)==call(base,x,S)
    @test_throws ArgumentError call((;budget...,max_bytes=budget.max_bytes-1),x,S)
end

end
