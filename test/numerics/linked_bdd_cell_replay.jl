module LinkedBDDCellReplayTests
using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT
include("../support/field_shared.jl")

# Отдельный расчёт разности логарифмов на каждой ячейке. На оси
# берём предел с положительной стороны, включая скачок внутри ячейки.
function sigma(W,j,y,k)
    sum(axes(W,3)) do i
        d = complex(Float64(j-i),y)
        ((log(d+.5)-log(d-.5))/(2π))*W[:,:,i,k]
    end
end

# Прямое обращение в физических координатах не использует таблицу Σ,
# кэш торцов, редукцию рамы или рекурсию по классу энергий.
function central(ctx,U,W,e,k,shared)
    (;chain,w,rule) = ctx
    (;diagonal,x,links,frame,hop,left,right,periods) = chain
    s,m,nz = w.stride,length(w.upper),length(x)
    a = b = periods÷2
    if shared
        a += div(s>0 ? e-1 : m-e,abs(s))
        b += div(s>0 ? m-e : e-1,abs(s))
    end
    H = SymTridiagonal(diagonal[:,k]+U+w.voltage*(.5 .- x),links)
    dim = nz*(a+1+b)
    A = zeros(ComplexF64,dim,dim)
    for l in -a:b
        j = e+l*s-rule.pad
        rows = (1:nz) .+ nz*(l+a)
        z = w.upper[e]+l*w.voltage
        A[rows,rows] .= z*I-H-frame*sigma(W,j,rule.y,k)*frame'
        q = last(rows)
        q<dim && (A[q,q+1] = A[q+1,q] = -hop)
    end
    A[1,1] -= left
    A[end,end] -= right
    core = (1:nz) .+ nz*a
    return inv(A)[core,core]
end

function pair_minimum(A,B,y)
    z1,z2 = complex(0.,y),complex(1.,y)
    C = y*(A-B')/(conj(z2)-z1)
    return eigmin(Hermitian([.5im*(A-A') C; C' .5im*(B-B')]))
end

@testset "Продолжение к обоим торцам на той же мере Γ" begin
    for s in (-2,0,2)
        ctx,X = fixture(s)
        (;chain,basis,w,rule) = ctx
        (;n,p,U) = X
        W = n+p
        depth = rule.pad+abs(s)*(chain.periods÷2)
        (;r,h,upper) = LT._bdd_cell_lines(n,p,rule.y,depth,2)
        @test size(upper)==(2,2,rule.length+2depth,2)
        @test upper[:,:,depth+1:depth+rule.length,:]==h
        for k in axes(W,4)
            for j in 1-depth:rule.length+depth
                @test upper[:,:,j+depth,k] ≈ sigma(W,j,rule.y,k) atol=2.e-15
            end
            for j in axes(W,3)
                @test ishermitian(r[:,:,j,k])
                @test r[:,:,j,k]-.5im*W[:,:,j,k] ≈ sigma(W,j,0.,k) atol=2.e-15
            end
            for i in (depth,depth+rule.length)
                A,B = upper[:,:,i,k],upper[:,:,i+1,k]
                @test pair_minimum(A,B,rule.y)>=-1.e-14
                @test pair_minimum(zero(A),B,rule.y)<-1.e-6
                @test pair_minimum(A,zero(B),rule.y)<-1.e-6
            end
        end
        for shared in (false,true)
            shared && iszero(s) && continue
            run(S;grid=w.upper,kw...) = LT._field_chain(chain,basis,grid,S,U,w.step,s,2;
                shared_contacts=shared,complete_upper=true,kw...)
            out = run(upper)
            for k in axes(W,4), e in eachindex(w.upper)
                G = central(ctx,U,W,e,k,shared)
                @test out.green[:,:,e,k] ≈ chain.frame'*G*chain.frame rtol=1.e-11
                @test out.diagonal[:,e,k] ≈ diag(G) rtol=1.e-11
                @test out.anti[:,e,k] ≈ diag(G,1)-diag(G,-1) atol=1.e-11
            end
            @test isempty(out.kinetics)
            @test_throws DimensionMismatch run(upper[:,:,2:end-1,:])
            @test_throws DimensionMismatch run(cat(upper,upper[:,:,1:2,:];dims=3))
            @test_throws ArgumentError run(upper;grid=w.lower)
            @test_throws ArgumentError run(upper;grid=[w.upper[1]+eps()*im;w.upper[2:end]])
            @test_throws ArgumentError run(upper;sources=(;n,p))
            @test_throws ArgumentError run(upper;fit=true)
            @test_throws ArgumentError run(upper;monitor=true)
            @test_throws ArgumentError run(upper;complete_upper=1)
            bad = copy(upper)
            bad[1] = NaN
            @test_throws ArgumentError run(bad)
            if !iszero(s)
                @test_throws DimensionMismatch run(upper;complete_upper=false)
                clipped = run(upper[:,:,depth:end-depth+1,:];complete_upper=false)
                for e in (1,length(w.upper))
                    @test norm(out.green[:,:,e,:]-clipped.green[:,:,e,:])>1.e-6
                end
            end
        end
    end
    ctx,X = fixture(2)
    lines(n=X.n,p=X.p;y=ctx.rule.y,d=3) = LT._bdd_cell_lines(n,p,y,d,1)
    @test_throws DimensionMismatch lines(X.n,X.p[:,:,2:end,:])
    @test_throws ArgumentError lines(-X.n)
    @test_throws ArgumentError lines(im*X.n)
    @test_throws ArgumentError lines(;y=0.)
    @test_throws ArgumentError lines(;d=-1)
    @test_throws OverflowError lines(;d=typemax(Int))
end
end
