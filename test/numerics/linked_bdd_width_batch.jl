module LinkedBDDWidthBatchTests
using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

const rule=(;first=-1,length=3,pad=1,phase=.5,step=.008,y=11.5,tau=.05,cut=-.5)
const kT=.06
const mu=.014
const previous_mu=.011

function pair(q)
    n=Array{ComplexF64}(undef,2,2,q*rule.length)
    p=similar(n)
    for j in axes(n,3)
        n[:,:,j].=(.27+.1sin(j)).*[1 .1+.2im;.1-.2im .5]
        p[:,:,j].=(.41+.1cos(j)).*[.8 -.1im;.1im 1.]
    end
    return n,p
end

# Прямой контроль по полным линиям и двум заполнениям всей позиции.
function reference(n,p,refine)
    W=n+p
    q=refine ? 24 : 48
    N=q*rule.length
    g=LT._area_lattice([(;phase=0.,weight=1.)],7)
    fft=LT._area_lattice_fft(g,N)
    (;D,F)=LT._area_derivatives(W,g;limiter=:continuous)
    nodes=LT.linked_bdd_causal_nodes(24;area_rule=:midpoint)
    output=NamedTuple{(:n,:p,:r,:h)}(ntuple(_->zeros(ComplexF64,2,2,rule.length,48),4))
    changed=false
    ring(A)=reshape(A,size(A)...,1)
    for (s,d) in pairs(refine ? (-.25,.25) : (0.,))
        K=refine ? LT._area_shift_kernel(N,q*rule.y,d) : LT._area_lattice_kernel(g,N,q*rule.y)
        B,C=LT._area_transform(W,D,F,g,K,fft,1)
        G=similar(W)
        LT._area_width!(G,W,D,F,d)
        for j in 1:q
            pos=refine ? 2(j-1)+s : j
            span=j:q:N
            part=(;rule...,phase=rule.phase+nodes[pos].phase)
            new=LT._field_split_weights(part,mu,kT,0)
            a,b=n[:,:,span],p[:,:,span]
            width=G[:,:,span]
            if refine
                old=LT._field_split_weights(part,previous_mu,kT,0)
                LT._bdd_occupy!(ring(a),ring(b),ring(width),old)
                LT._bdd_occupy!(ring(a),ring(b),ring(a+b),new)
            end
            direct=similar(a)
            LT._bdd_occupy!(ring(direct),ring(similar(b)),ring(width),new)
            changed|=direct!=a
            output.n[:,:,:,pos].=a
            output.p[:,:,:,pos].=b
            output.r[:,:,:,pos].=B[:,:,span]
            output.h[:,:,:,pos].=C[:,:,span]
        end
    end
    @test changed
    return output
end

@testset "Упаковка суммы двух комплексных инжекций" begin
    a,b=pair(24)
    x,y=copy(a),copy(b)
    dest=similar(a,Float64)
    @test LT.linked_bdd_pack_width!(dest,a,b)===dest
    @test isequal(dest,LT.linked_bdd_pack!(similar(dest),a+b))
    @test LT.linked_bdd_unpack!(similar(a),dest)==a+b
    @test a==x && b==y
    @test_throws DimensionMismatch LT.linked_bdd_pack_width!(dest,a,b[:,:,1:2])
    a[1,2,1]+=.01im
    b[1,2,1]-=.01im
    @test_throws ArgumentError LT.linked_bdd_pack_width!(dest,a,b)
end

@testset "Удвоение и свободный шаг с пакетами, разделяющими пару" begin
    for refine in (true,false)
        q=refine ? 24 : 48
        n,p=pair(q)
        W=n+p
        ref=reference(n,p,refine)
        # Упаковка каждой позиции пишет в своё сечение общей лестницы.
        packed=Matrix{Float64}(undef,4,size(W,3))
        for j in 1:q
            span=j:q:size(W,3)
            dest=reshape(view(packed,:,span),2,2,rule.length)
            LT.linked_bdd_pack_width!(dest,n[:,:,span],p[:,:,span])
        end
        @test isequal(packed,reshape(LT.linked_bdd_pack!(similar(W,Float64),W),4,:))
        original=copy(packed)
        entries=[(1,1),(1,2),(2,2)]
        function load!(out,t,cols)
            for (c,a) in enumerate(cols)
                i,j=entries[a]
                out[:,c].=i==j ? packed[i,t] : complex.(packed[3,t],packed[4,t])
            end
        end
        input=(;rank=2,length=size(W,3),read! = load!)
        calls=Tuple{Symbol,Int}[]
        buf=similar(n,2,2,rule.length)
        function getblock(name,j)
            push!(calls,(name,j))
            src=name===:fresh_n ? n : p
            copyto!(buf,view(src,:,:,j:q:size(W,3)))
        end
        kwargs=(;kT,mu,previous_mu=refine ? previous_mu : mu,refine,
            injections=refine ? nothing : getblock,workers=2)
        for pos in (1:1,2:17,18:48)
            result=LT.linked_bdd_width_batch(input,rule,pos;kwargs...)
            @test keys(result)==(:n,:p,:r,:h)
            for key in keys(result)
                @test isequal(result[key],ref[key][:,:,:,pos])
            end
        end
        expected=[(k,j) for j in 1:48 for k in (:fresh_n,:fresh_p)]
        @test refine ? isempty(calls) : calls==expected
        @test packed==original
        @test W==n+p
    end
end

@testset "Неверная мера, смена μ и подмена инжекций" begin
    n,p=pair(48)
    W=n+p
    getblock(name,j)=(name===:fresh_n ? n : p)[:,:,j:48:end]
    run(pos=2:3;kwargs...)=LT.linked_bdd_width_batch(W,rule,pos;
        kT,mu,previous_mu=mu,refine=false,injections=getblock,kwargs...)
    for pos in (1:0,0:3,2:49,1:2:5)
        @test_throws ArgumentError run(pos)
    end
    @test_throws ArgumentError run(;previous_mu)
    @test_throws ArgumentError run(;injections=nothing)
    @test_throws ArgumentError run(;refine=true)
    @test_throws DimensionMismatch run(;refine=true,injections=nothing)
    @test_throws ArgumentError run(;injections=(k,j)->zeros(ComplexF64,2,2,1))
    n[1,1,2]+=1e-12
    @test_throws ArgumentError run()
end
end
