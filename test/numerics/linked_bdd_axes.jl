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
end
