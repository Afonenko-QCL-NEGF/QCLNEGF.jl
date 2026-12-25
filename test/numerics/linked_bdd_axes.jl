module LinkedBDDAxesTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Пределы входа в свободный участок Мацубары" begin
    limits = LT.linked_matsubara_tolerances
    @test limits(1e-8,1e-5)==(;tolerance=1e-12,poisson_tolerance=1e-7)
    @test limits(1e-13,1e-5)==(;tolerance=1e-13,poisson_tolerance=1e-7)
    @test limits(1e-8,1e-9)==(;tolerance=1e-12,poisson_tolerance=1e-9)
    for bad in (0,-1.,NaN,Inf,true)
        @test_throws ArgumentError limits(bad,1e-7)
        @test_throws ArgumentError limits(1e-12,bad)
    end
end

@testset "Независимые границы исходной оси и рабочего окна" begin
    Ω,kT = 36.7,4.31 # мэВ в одном масштабе
    grid = LT.linked_contour_grid(64,Ω,kT)
    window(μ;kwargs...) = LT.linked_bdd_window(grid,Ω,μ;periods=21,stride=27,kwargs...)
    w = window(0.)
    @test length(w.working.nodes)==960
    @test length(w.working.left)==length(w.working.right)==64
    @test first(w.working.edges) ≈ -7Ω
    @test last(w.working.edges) ≈ 8Ω
    @test w.working.nodes==w.lines[1].nodes
    @test w.working.height==0 && w.lines[1].height==5.75Ω/64 && w.lines[2].height==5.25Ω/64
    @test w.working.nodes.-w.lines[2].nodes ≈ fill(Ω/128,960)
    @test w.mass.nodes[1+w.guard:end-w.guard]==w.working.nodes
    @test w.guard==448
    @test window(prevfloat(Ω)).working==w.working
    @test window(Ω).working.nodes≈w.working.nodes.+Ω
    @test window(-.01).working.nodes≈w.working.nodes.-Ω
    @test_throws ArgumentError window(Inf)
    @test_throws ArgumentError window(0.;periods=4)
    @test_throws ArgumentError window(0.;stride=960)
    fine = LT.linked_contour_grid(128,Ω,kT)
    @test LT.linked_bdd_window(fine,Ω,0.;periods=21,stride=54).shift*fine.step==w.shift*grid.step
end

@testset "Расширение окна БДД при неизменном шаге" begin
    Ω = 36.7
    for (T,lo,span,wide,count) in ((200,38,23,27,2090),(50,64,7,8,1088))
        kT = .08617333262T
        grid(s=nothing) = LT.linked_contour_grid(lo,Ω,kT;contour_span=s)
        a,b = grid(),grid(wide)
        @test a==grid(span)==LT.linked_contour_grid(lo,Ω,kT)
        @test a.span==span && b.span==wide && b.length==count
        @test a.stride==b.stride==1 && a.pad==b.pad==lo && a.step==b.step
        window(g) = LT.linked_bdd_window(g,Ω,-.1;periods=3,stride=27)
        x,y = window(a),window(b)
        extra = (wide-span)*lo
        @test x.shift==y.shift && x.guard==y.guard
        for (u,v) in zip((x.working,x.lines...,x.mass),(y.working,y.lines...,y.mass))
            @test u.nodes==v.nodes[1+extra:end-extra] && u.height==v.height
        end
        for bad in (span-1,0,-1,true,Float64(wide),Int32(wide))
            @test_throws ArgumentError grid(bad)
        end
        @test_throws OverflowError grid(typemax(Int))
        @test_throws OverflowError LT.linked_bdd_window(b,Ω,0.;periods=typemax(Int),stride=27)
    end
    # Центральная длина ещё представима, два запаса уже нет.
    @test_throws OverflowError LT.linked_contour_grid(64,Ω,4.31;contour_span=typemax(Int)÷128)
end

@testset "Ширина обеих линий при чтении опоры БДД" begin
    Ω,kT = 36.7,17.234666524
    en = collect(range(-Ω,Ω;length=77))
    t = LT._thermal_transfers(en,Ω)
    frame = ones(1,1)
    v = (;coordinate_frame=frame,lo_plus=t.plus,lo_minus=t.minus,
        bose=inv(expm1(Ω/kT)),la=nothing)
    p = (;v,en,we=t.weights,geo=(;voltage=0.),const_by_channel=zeros(1,1,1,1),
        wk=[1.],nz=1,nk=1,r=1,target_dimless=1.)
    chain = (;frame,diagonal=zeros(1,1))
    el = (;grids=(;wᵏ=p.wk,wˣ=[1.]),profiles=(;Nᴰ=[1.]))
    grid = LT.linked_contour_grid(38,Ω,kT;contour_span=27)
    line(i,used) = (;report=(;LT._contour_rule(grid,0.,Ω,i)...,passed=true,free_count=8),used)
    H = zeros(ComplexF64,1,1,2090,1)
    data(a,b) = (;status=:converged,potential=[0.],mu=0.,contour=(;passed=true,rules=(a,b)))
    read_pair(x) = LT._field_contour(x,p,chain,el,kT,Ω,1)
    x = data(line(1,H),line(2,nothing))
    @test_throws ArgumentError read_pair(x)
    @test_throws ArgumentError read_pair((;x...,contour_span=26))
    @test_throws ArgumentError read_pair((;x...,contour_span=22))
    rule,shift,h = read_pair((;x...,contour_span=27))
    @test rule.length==2090 && shift==1 && h===H
    y = line(2,H)
    changed = (;y...,report=(;y.report...,length=1786))
    @test_throws ArgumentError read_pair((;data(line(1,H),changed)...,contour_span=27))
    small = H[:,:,1:1786,:]
    for pair in ((small,H),(H,small))
        d = data(line(1,pair[1]),line(2,pair[2]))
        @test_throws DimensionMismatch read_pair((;d...,contour_span=27))
    end
end
end
