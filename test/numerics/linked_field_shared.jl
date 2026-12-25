module LinkedFieldSharedTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Три источника с Γ=2 и по одному пустому узлу за концами.
# Здесь обе строки контакта и проекция относятся к одной орбитали.
function orbital(profile,shared)
    c = (;periods=3,hop=1.,left=0.,right=0.)
    cache = [inv(complex(e-2,1<=e<=3 ? 1 : 0)) for i in 1:2,j in 1:3,e in 0:4,k in 1:1]
    n = reshape(complex.(2 .* profile),1,1,3,1)
    src = (;n,p=2 .- n,f=profile,fb=1 .- profile)
    F = LT._field_shared_contacts(c,cache,3,1,0,src,2,2)
    result = zeros(3)
    for e in 1:3
        if shared
            tails,feeds = F.tails[:,e,1],F.feeds[:,:,e,1]
        else
            v = (;n=src.n[:,:,:,1],p=src.p[:,:,:,1],src.f,src.fb)
            feeds = zeros(2,2)
            tails = [LT._field_feeds!(view(feeds,:,i),v,c,view(cache,:,:,:,1),e,1,0,i,
                zeros(ComplexF64,1)) for i in 1:2]
        end
        a,b = real(src.n[1,1,e,1]),real(src.p[1,1,e,1])
        g = inv(e-2+im-sum(tails))
        L = abs2(g)*(a+sum(feeds[1,:]))
        P = abs2(g)*(b+sum(feeds[2,:]))
        result[e] = a*P-b*L
    end
    return result
end

@testset "Точный трёхузловой контроль двух проходов" begin
    choices = ([1.,0,0],[0.,1,0],[0.,0,1],[.75,.50,.25])
    for f in choices
        a,b = orbital(f,false),orbital(f,true)
        @test sum(a) ≈ (15/34)*(f[1]-2f[2]+f[3]) atol=2e-15
        @test abs(sum(b)) < 2e-15
        if f==first(choices)
            @test a ≈ [16/17,-1/2,0] atol=2e-15
            @test b ≈ [144/169,-80/169,-64/169] atol=2e-15
        end
    end
end

# Независимое обращение всей физической группы один раз, с обеими
# внешними стенками. Рама не содержит второй торец. Энергии в единицах E₀.
const chain = (;diagonal=[.105 .118;.145 .157;.203 .231],
    links=[-.088,-.109],hop=-.084,left=.032,right=-.018,
    frame=[1. 0.;0. .8;0. .6],periods=3,x=[.08,.44,.88])
const basis = LT._field_frame(chain)
const U = [.012,-.019,.05]
const step = .041
const z = complex.(step.*(-2:4) .+ .064)
const f = collect(.92:-.18:.20)
const n = [.026 -.013im; .013im .040] .* reshape(1.:10.,1,1,5,2) ./ 7
const p = [.056+.0im .013; .013 .114] .* reshape(12.:-1.:3.,1,1,5,2) ./ 7
const σ = [.016 .013+.006im; .013-.006im .044] .- .5im .* (n .+ p)
const src = (;n,p,f,fb=1 .- f)

function reference(grid,k,idx,s)
    (;diagonal,links,left,right,hop,frame,x) = chain
    lane = first(idx)-s:s:last(idx)+s
    nz,h = length(x),step*s
    dim = length(lane)*nz
    A = zeros(ComplexF64,dim,dim)
    B = [zero(A) for _ in 1:4]
    for (j,e) in enumerate(lane)
        rows = (1:nz) .+ nz*(j-1)
        H = SymTridiagonal(diagonal[:,k]+U-h*(x.-.5),links)
        A[rows,rows] .= (first(grid)+(e-1)*step)*I-H
        i = last(rows)
        i<dim && (A[i,i+1] = A[i+1,i] = -hop)
        q = e-1
        if q in axes(n,3)
            A[rows,rows] .-= frame*σ[:,:,q,k]*frame'
            B[1][rows,rows] .= frame*n[:,:,q,k]*frame'
            B[2][rows,rows] .= frame*p[:,:,q,k]*frame'
            B[3][rows,rows] .= (1-f[q])*B[1][rows,rows]
            B[4][rows,rows] .= f[q]*B[2][rows,rows]
        end
    end
    A[1,1] -= left
    A[end,end] -= right
    G = inv(A)
    return G,[G*Y*G' for Y in B]
end

solve(s;input=src,shared=true,workers=2,grid=z,projected=false) =
    LT._field_chain(chain,basis,grid,σ,U,step,s,workers;sources=input,
        fit=!isnothing(input),shared_contacts=shared,projected_only=projected)

@testset "Общая цепь, оба знака поля и неодинаковая длина классов" begin
    for s in (-2,2,5), y in (0.,.057)
        grid = z .+ im*y
        input = iszero(y) ? src : nothing
        a = solve(s;input,grid)
        for k in axes(σ,4), t in 1:abs(s)
            idx = s>0 ? (t:s:length(z)) : (length(z)-t+1:s:1)
            G,B = reference(grid,k,idx,s)
            for (j,e) in enumerate(idx)
                rows = (1:3) .+ 3j
                M = G[rows,rows]
                @test a.green[:,:,e,k] ≈ chain.frame'*M*chain.frame rtol=3e-11 atol=2e-12
                @test a.diagonal[:,e,k] ≈ diag(M) rtol=3e-11 atol=2e-12
                @test a.anti[:,e,k] ≈ diag(M,1)-diag(M,-1) rtol=3e-11 atol=5e-12
                for (u,kin) in enumerate(a.kinetics)
                    L = B[u][rows,rows]
                    l,r = first(rows),last(rows)
                    flux = imag.([chain.hop*B[u][l,l-1];diag(L,1);chain.hop*B[u][r,r+1]])
                    @test kin.green[:,:,e,k] ≈ chain.frame'*L*chain.frame rtol=3e-11 atol=2e-12
                    @test kin.density[:,e,k] ≈ real.(diag(L)) rtol=3e-11 atol=2e-12
                    @test kin.flow[:,e,k] ≈ flux rtol=3e-11 atol=2e-12
                    if j<length(idx)
                        @test abs(kin.flow[end,e,k]+kin.flow[1,e+s,k]) < 2e-12
                    end
                end
            end
        end
    end
    a = solve(-2)
    b = solve(-2;workers=1,projected=true)
    @test a.green==b.green
    @test map(x->x.green,a.kinetics)==map(x->x.green,b.kinetics)
    @test solve(0)==solve(0;shared=false)
    @test_throws ArgumentError LT._field_chain(chain,basis,z,σ,U,step,2,1;shared_contacts=1)
    @test_throws ArgumentError LT._field_chain(chain,basis,z,σ,U,step,2,1;shared_contacts=true,monitor=true)
end

# Парная линейная свёртка на двух соседних энергиях. Коэффициенты
# испускания и поглощения меняются местами у обратного перехода.
function pair(Y,a,b)
    out = zero(Y)
    for e in 1:size(Y,3)-1
        @views out[:,:,e,:] .+= a .* Y[:,:,e+1,:]
        @views out[:,:,e+1,:] .+= b .* Y[:,:,e,:]
    end
    return out
end

function profile(A,B)
    return dropdims(real.(sum(conj.(A).*B;dims=(1,2)));dims=(1,2))
end

function tangent(input)
    out = LT._field_chain(chain,basis,z,σ,U,step,2,1;sources=input,shared_contacts=true)
    L,P = map(x->x.green[:,:,2:6,:],out.kinetics)
    rn,rp = pair(L,.013,.007)-input.n,pair(P,.007,.013)-input.p
    u = profile(rn,P)-profile(rp,L)
    I = vec(sum(out.kinetics[1].density[:,2:6,:];dims=(1,2)))
    return (;L,P,rn,rp,u,I)
end

@testset "Производная с изменением функционала и отклик прямого числа" begin
    base = tangent(src)
    dn = (n+p).*reshape([.8,.7,.21,.4,.6,.35,.2,.3,.85,.77],1,1,5,2)
    d = tangent((;src...,n=dn,p=-dn))
    # При неизменной Γ резольвента одна. Обе кинетики линейны по источникам.
    frozen = profile(d.rn,base.P)-profile(d.rp,base.L)
    moving = profile(base.rn,d.P)-profile(base.rp,d.L)
    @test maximum(abs,base.u)>1e-4
    @test maximum(abs,sum(base.u;dims=1))<2e-12
    @test maximum(abs,sum(frozen;dims=1))>1e-4
    @test maximum(abs,sum(frozen+moving;dims=1))<2e-12
    @test d.P ≈ -d.L atol=2e-12
    for h in (.01,.001,.0001)
        plus = tangent((;src...,n=n+h*dn,p=p-h*dn))
        minus = tangent((;src...,n=n-h*dn,p=p+h*dn))
        @test (plus.u-minus.u)/(2h) ≈ frozen+moving rtol=2e-10
        @test (plus.I-minus.I)/(2h) ≈ d.I rtol=2e-10
    end
end

@testset "Границы источников и совместимость повтора" begin
    check=LT._bdd_drive_boundary
    @test isnothing(check(:window,false,false,nothing))
    @test_throws ArgumentError check(:bad,true,true,nothing)
    @test_throws ArgumentError check(:shared,false,true,nothing)
    @test_throws ArgumentError check(:shared,true,false,nothing)
    @test_throws ArgumentError check(:shared,true,true,(;drive_shift=2))
    @test_throws ArgumentError check(:window,true,true,(;drive_shift=2,drive_boundary=:shared))
    @test_throws ArgumentError check(:shared,true,true,(;drive_boundary=:shared))
    for mode in (:window,:shared,:window_paired,:shared_paired)
        prev = (;drive_shift=-2,drive_boundary=mode)
        @test isnothing(check(mode,true,true,prev))
        @test LT._field_shared(prev)==(mode in (:shared,:shared_paired))
        @test LT._field_paired(prev)==(mode in (:window_paired,:shared_paired))
    end
    W = copy(n)
    @test LT._field_rate_input(W,2:4,false)===W
    trimmed = LT._field_rate_input(W,2:4,true)
    @test W==n && trimmed[:,:,2:4,:]==W[:,:,2:4,:]
    @test all(iszero,trimmed[:,:,[1,5],:])
end

end
