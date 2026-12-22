module LinkedFieldChainTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Синтетическая асимметричная цепь. Один торец принадлежит раме,
# второй нет. Четвёртое направление приподнято над окном.
const chain = (;diagonal=[.19 .23;.12 .13;.48 .49;3.75 4.81;.15 .21],
    links=[-.042,-.13,-.09,-.11],hop=-.077,left=.025,right=-.018,
    frame=[1. 0.;0. .60;0. .80;0. 0.;0. 0.],periods=5,x=[.07,.26,.44,.74,.92])
const step = .051
const z = complex.(step.*(-2:8) .+ .013)
const U = [.02,-.019,.05,.01,-.015]
const f = collect(.9:-.1:.3)
const n = [.026 -.013im; .013im .040] .* reshape(1.:14.,1,1,7,2) ./ 9
const p = [.056 .013; .013 .114] .* reshape(16.:-1.:3.,1,1,7,2) ./ 9
const σ = [.016 .013+.006im; .013-.006im .044] .- .5im .* (n .+ p)
const src = (;n,p,f,fb=1 .- f)

@testset "Большой полюс торца и слабый второй контакт" begin
    T = ComplexF64[1 0 .6 .8;0 1 .8 -.6]
    B = ComplexF64[.8+.01im -.19-.03im;-.19+.03im .35+.03im]
    for t in (0im,1.e-24-.2e-24im,.35-.11im,2.0-.1im)
        tails = (2.1e10-3.1e7im,ComplexF64(t))
        exact = setprecision(256) do
            C = Complex{BigFloat}.(T[:,3:4])
            D = Diagonal(Complex{BigFloat}.(collect(tails)))
            ComplexF64.(inv(Complex{BigFloat}.(B)-C*D*transpose(C)))
        end
        direct = inv(B-T[:,3:4]*Diagonal(collect(tails))*transpose(T[:,3:4]))
        @test norm(direct-exact)>1.e-9
        G = LT._field_attach!((;B=copy(B)),T,2,tails)
        @test isapprox(G,exact;rtol=2.e-14)
    end
end

function reference(grid,k,e,stride)
    (;diagonal,links,left,right,hop,frame,x) = chain
    H = zeros(ComplexF64,25,25)
    S = [zero(H) for _ in 1:4]
    for m in -2:2
        q = e+m*stride-2
        rows = (1:5) .+ 5*(m+2)
        H[rows,rows] .= SymTridiagonal(diagonal[:,k]+U-step*stride*(m .+ x .- .5),links)
        j = last(rows)
        j<25 && (H[j,j+1] = H[j+1,j] = hop)
        if q in axes(n,3)
            H[rows,rows] .+= frame*σ[:,:,q,k]*frame'
            S[1][rows,rows] .= frame*n[:,:,q,k]*frame'
            S[2][rows,rows] .= frame*p[:,:,q,k]*frame'
            S[3][rows,rows] .= (1-f[q])*S[1][rows,rows]
            S[4][rows,rows] .= f[q]*S[2][rows,rows]
        end
    end
    H[1,1] += left
    H[25,25] += right
    G = inv(grid[e]*I-H)
    return G[11:15,11:15],[G*B*G' for B in S]
end

@testset "Сдвиг всех периодов, обе инжекции и их производные" begin
    basis = LT._field_frame(chain)
    for stride in (-2,0,1), y in (0.,.057)
        grid = z .+ im*y
        input = iszero(y) ? src : nothing
        # Исполнителей больше, чем колец. Границы интервалов не совпадают
        # с границами колец, знаки и нулевой сдвиг проверяем прямой матрицей.
        out = LT._field_chain(chain,basis,grid,σ,U,step,stride,3;
            sources=input,fit=iszero(y))
        projected = LT._field_chain(chain,basis,grid,σ,U,step,stride,1;
            sources=input,fit=iszero(y),projected_only=true)
        @test projected.green==out.green && isnothing(projected.diagonal) && isnothing(projected.anti)
        @test map(x->x.green,projected.kinetics)==map(x->x.green,out.kinetics)
        @test length(out.kinetics)==(iszero(y) ? 4 : 0)
        for k in 1:2, e in eachindex(grid)
            G,S = reference(grid,k,e,stride)
            @test isapprox(out.green[:,:,e,k],chain.frame'*G*chain.frame;rtol=3e-11)
            @test isapprox(out.diagonal[:,e,k],diag(G);rtol=3e-11)
            @test isapprox(out.anti[:,e,k],diag(G,1)-diag(G,-1);rtol=3e-11,atol=5e-11)
            for (p,kin) in enumerate(out.kinetics)
                A = S[p][11:15,11:15]
                flux = imag.([chain.hop*S[p][11,10];diag(A,1);chain.hop*S[p][15,16]])
                @test isapprox(kin.green[:,:,e,k],chain.frame'*A*chain.frame;rtol=3e-11,atol=2e-12)
                @test isapprox(kin.density[:,e,k],real.(diag(A));rtol=3e-11,atol=2e-12)
                @test isapprox(kin.flow[:,e,k],flux;rtol=3e-11,atol=2e-12)
            end
        end
    end
    @test_throws ArgumentError LT._field_chain(chain,basis,z,σ,U,step,1,0)
    bad = copy(σ)
    bad[1] = NaN
    @test_throws ArgumentError LT._field_chain(chain,basis,z,bad,U,step,1,1)
    @test_throws ArgumentError LT._field_frame((;chain...,periods=4))
    @test_throws ArgumentError LT._field_frame((;chain...,x=reverse(chain.x)))
    @test_throws ArgumentError LT._field_chain(chain,basis,reverse(z),σ,U,step,1,1)
    @test_throws DimensionMismatch LT._field_chain(chain,basis,z[2:end],σ,U,step,1,1)
    @test_throws DimensionMismatch LT._field_chain(chain,basis,z .+ .1im,σ,U,step,1,1;sources=src)
    @test_throws DimensionMismatch LT._field_chain(chain,basis,z,σ,U,step,1,1;sources=(;src...,f=[.5]))
end

@testset "Симметричная самоэнергия и комплексный момент" begin
    S = σ .+ permutedims(σ,(2,1,3,4))
    out = LT._field_chain(chain,LT._field_frame(chain),z .+ .057im,S,U,step,1,1)
    @test all(iszero,out.anti)
    # Одна энергия. Обе прямые кинетики нулевые. Im(Fy*anti) ≠ 0,
    # поэтому умножение только на Re(z) даёт заведомо неверный ответ.
    prob = (;nz=2,nk=1,spin_degeneracy=2,wk=[.3],current_scale=3.,energy_scale_eV=.1)
    grid = (;centre=1:1,step=.05,stride=1,voltage=.05,lower=[.24+0im],
        upper=[.24+.12im],F=[.5],B=[0.],fb=[.5],Fy=[.32+.6im])
    k = (;flow=zeros(3,1,1),green=zeros(ComplexF64,1,1,1,1))
    hi = (;anti=fill(1. + 3im,1,1,1))
    source = (;n=k.green,p=k.green)
    moments = LT._field_moments(prob,grid,(;links=[-.14]),(;kinetics=(k,k)),hi,source,source)
    a = 2*2*.3*.05*3*(-.14)/(2π)
    T = grid.Fy[1]*hi.anti[1]
    @test moments.current ≈ [0.,a*real(T),0.]
    @test moments.flux ≈ [0.,a*.1*real((grid.upper[1]-.025)*T),0.]
    @test abs(moments.flux[2]-moments.current[2]*(.24-.025)*.1)>1.e-5
    @test moments.balance.seam_power==moments.balance.energy_continuity==0.
end
end
