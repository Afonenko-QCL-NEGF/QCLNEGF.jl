module LinkedFieldMassTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Изолированная цепь без рассеяния. На верхней линии смещения
# контактов действуют и при H=0. Текст измерения не обещает полноту A.
function example(stride)
    rule = (;first=-2,length=5,step=.1,pad=1,phase=.5,y=1.5,cut=-.27,tau=.3)
    frame = reshape([1.,0.,0.],3,1)
    chain = (;frame,diagonal=reshape([.2,1.7,.1],3,1),links=[-.32,-.27],
        periods=3,x=[.15,.42,.8],hop=-.22,left=.07,right=-.06)
    p = (;nz=3,r=1,nk=1,wk=[1.],spin_degeneracy=2,target_dimless=1.)
    op = (;p.wk,frame,shifts=[0.,.1],covariance=zeros(3,3,3,1),
        alloy=zeros(3),interfaces=zeros(1,1),probes=zeros(0,1))
    thermal = (;mu=.03,omega=[.75,2.1],potential=zeros(3),
        moment=[.1,.4],G=zeros(ComplexF64,1,1,2,1))
    S = zeros(ComplexF64,1,1,rule.length,1)
    ctx = LT._field_context(p,chain,thermal,op,rule,.2,stride,S,S,1)
    (;basis,w) = ctx
    used = LT._field_initial(S,S,zeros(3),w)
    lo = LT._field_chain(chain,basis,w.lower,S,used.U,.1,stride,1;
        sources=LT._field_sources(used,w))
    hi = LT._field_chain(chain,basis,w.upper,S,used.U,.1,stride,1)
    data = LT._field_data(ctx,used,lo,hi)
    # Отдельная проверка неизменности данной нормировки профиля.
    state = (;used,data,charge=(;by_ring=reshape([.25,.25,.5],3,1)))
    return ctx,state
end

@testset "Продолжение верхней линии на том же входе" begin
    for m in (-1,1)
        ctx,state = example(m)
        baseline = copy(state.used.h)
        rows = Any[]
        out = LT._field_spectral_mass(ctx,state,.2;observe=q->push!(rows,q))
        @test out.report.status===:conditional && out.report.source=="used"
        @test out.report.guard==13 && out.report.first==-15 && out.report.length==31
        @test out.report.free_count>=8 && out.report.thermal_free>=8
        @test out.report.profile_L1<=1e-12
        @test size(out.h)==(1,1,31,1) && iszero(out.h)
        @test last(rows).stage===:mass_check
        Y0 = sum(imag,state.data.Y)*(-ctx.w.step/π)
        @test real(only(out.Y0)) ≈ Y0 atol=1e-13
        @test state.used.h==baseline
        bad = (;state...,charge=(;by_ring=zeros(3,1)))
        fail = LT._field_spectral_mass(ctx,bad,.2)
        @test fail.report.status===:unresolved && fail.report.reason===:density
        @test isnothing(fail.h) && isnothing(fail.Y0)
        @test LT._field_mass_check((;out.report...,r_inner=1e-5))===:inner
        @test LT._field_mass_check((;out.report...,minimum_psd=-1e-6))===:psd
        @test LT._field_mass_check((;out.report...,jump_error=.1))===:jump
        @test_throws ArgumentError LT._field_mass_rule((;ctx...,rule=(;ctx.rule...,pad=0)))
    end
end
end
