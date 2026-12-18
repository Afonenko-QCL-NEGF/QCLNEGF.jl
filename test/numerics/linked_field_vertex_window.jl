module LinkedFieldVertexWindowTests
import QCLNEGF.LinkedTransport as LT
using Test, LinearAlgebra

# Детерминированная подстановка восьми проверочных состояний. Изменяем
# только промежуточный поток, последние измерения совпадают.
mutable struct WindowReplay
    states::Vector{NamedTuple}
    index::Int
end
function LT._field_map(ctx,X,example::WindowReplay;fit,audit)
    @test !fit && !audit
    example.index += 1
    state = example.states[example.index]
    @test X===state.used
    return state
end

function check_window(stride;pole=false)
    rule = (;first=-2,length=5,step=.1,pad=1,phase=.5,y=1.5,cut=-.27,tau=.3)
    μ = .03
    w = LT._field_split_weights(rule,μ,.2,stride)
    frame = reshape([1.,0.,0.],3,1)
    chain = (;frame,diagonal=reshape([.2,pole ? .2 : 1.7,.1],3,1),links=[-.32,-.27],
        periods=3,x=[.15,.42,.8],hop=-.22,left=.07,right=-.06)
    basis = LT._field_frame(chain)
    p = (;nz=3,r=1,nk=1,wk=[1.],spin_degeneracy=2,current_scale=1e-14,energy_scale_eV=.1)
    pairs = [(i,j) for j=1:3 for i=1:j]
    work = zeros(ComplexF64,length(w.lower),1,length(pairs))
    scatter = (;Q=complex.(frame),P=zeros(ComplexF64,0,1),C=zeros(2,1,length(pairs)),
        pairs,work,odd=similar(work),plus=zeros(5,2),shifts=[0,1],t=[0.,tanh(.5)])
    op = (;p.wk,interfaces=zeros(1,1))
    block(x) = fill(ComplexF64(x),1,1,5,1)
    U = zeros(3)
    used = (;r=block(.02),n=block(.12),p=block(.18),h=block(.02-.15im),U)
    S = LT._field_full_sigma(used)
    G = LT._field_chain(chain,basis,w.lower,S,U,w.step,0,1).green
    Y = LT._field_chain(chain,basis,w.upper,used.h,U,w.step,0,1).green
    c = (;p,w,chain,basis,rule,workers=1,scatter,op,G,Y,S0=S,H0=used.h)
    omega = [.75,2.1]
    SM = zeros(ComplexF64,1,1,2,1,5)
    M = LT._field_vertex_rows(c,used,1,μ .+ im.*omega,SM[:,:,:,:,1],U,0;reference=true).G
    thermal = (;potential=U,mu=μ,G=reshape(M[1,:,:],1,1,2,1),omega,moment=[.13,.21],used=SM)
    ctx = (;c...,thermal)
    lo = LT._field_chain(chain,basis,w.lower,S,U,w.step,stride,1;
        sources=LT._field_sources(used,w),monitor=true)
    hi = LT._field_chain(chain,basis,w.upper,used.h,U,w.step,stride,1;monitor=true)
    @test isnothing(LT._field_chain(chain,basis,w.upper,used.h,U,w.step,stride,1).tap)
    data = LT._field_data(ctx,used,lo,hi)
    balance = (;used=0.,fresh=0.,field_plus_used=0.,field_plus_fresh=0.,collision_used=0.,
        collision_fresh=0.,seam_L1=0.,continuity_L1=0.,seam_power=0.,energy_continuity=0.)
    currents = (;current=zeros(4),flux=zeros(4),balance)
    state = (;used,fresh=used,data,currents,transfer=(;amount=0.),check=(;r_identity=0.))
    function sample(n;peak=0.,mismatch=false,steps=8)
        a = LT._FieldWindow()
        states = NamedTuple[]
        for i in 1:n
            δ = i==3 ? peak : 0.
            flux = [0.,δ,0.,0.]
            x = (;state...,currents=(;currents...,flux))
            LT._field_window_capture!(a,ctx,x,lo,hi)
            push!(states,x)
        end
        mismatch && (a.signatures[3][1][1] ⊻= 0x01)
        replay = WindowReplay(states,0)
        obs = LT._field_window_measure(ctx,a,replay,(;status=:unbalanced,state),steps)
        @test isnothing(a.seed) && isnothing(a.trace)
        @test all(x->x isa Union{Number,Symbol},values(obs.vertex_window))
        return obs.vertex_window,replay.index
    end
    b,k = sample(8)
    if pole
        @test b.status===:direct && b.reason===:pole && b.passed && b.direct_count==8 && k==7
        return
    end
    @test b.status===:bounded && b.passed && b.count==8 && b.direct_count==1 && k==0
    @test b.guard_J==1e-6 && b.guard_E==1e-9
    # Внутренняя ошибка БДД не меняет ни один шов и ни один интеграл.
    d,k = sample(8;peak=.001)
    @test d.status===:direct && d.reason===:bdd && !d.passed && d.direct_count==8 && k==7
    @test d.L1_E>.0019 && d.flux_change≈.001
    u,k = sample(8;peak=.001,mismatch=true)
    @test u.status===:unknown && u.reason===:mismatch && k==3
    @test first(sample(7)).reason===:incomplete
    @test first(sample(9;steps=9)).count==9
    @test first(sample(8;peak=2.49998e-5)).reason===:guard
    @test first(sample(8;peak=2.e-6)).passed
end

@testset "Ток и энергия на всём свободном участке" begin
    check_window(1)
    check_window(-1)
    check_window(1;pole=true)
end
end
