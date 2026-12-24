module LinkedBDDThermalRadialTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")
include("../support/bdd_area.jl")

# Эталон на трёх периодах без исключения соседей. Скачок G проверяет
# независимо и профиль, и треугольник, полученный в подготовке из GΓG†.
function reference(ctx,sub,nodes,U,store)
    (;p,chain)=ctx
    r,n,q=p.r,p.nz,length(nodes)
    A=zeros(n,sub.length*q)
    packed=zeros(size(A,2),r*(r+1)÷2,p.nk)
    for (j,u) in enumerate(nodes)
        R=store.get(:r,j,0)
        Γ=store.get(:n,j,0)+store.get(:p,j,0)
        for (c,weight) in zip(ctx.radial.blocks,ctx.radial.weights),k in 1:p.nk,i in 1:sub.length
            a=q*(i-1)+j
            energy=(sub.first+i-1+sub.phase+u.phase)*sub.step
            Σ=R[:,:,i,k]-.5im*Γ[:,:,i,k]
            block=SymTridiagonal(c.diagonal[:,k]+U,c.links)+c.frame*Σ*c.frame'
            H=kron(Matrix{Float64}(I,3,3),block)
            for b in (n,2n)
                H[b,b+1]=H[b+1,b]=chain.hop
            end
            H[1,1]+=chain.left
            H[end,end]+=chain.right
            G=inv(energy*I-H)[n+1:2n,n+1:2n]
            spectrum=-2imag.(G)
            A[:,a].+=weight*u.weight*p.spin_degeneracy*p.wk[k]*sub.step/
                (2π*p.target_dimless).*diag(spectrum)
            Z=c.frame'*spectrum*c.frame
            packed[a,:,k].+=weight.*[Z[l,h] for h in 1:r for l in 1:h]
        end
    end
    return A,packed
end

@testset "Одна радиальная мера для Γ и общего μ на площади" begin
    (;p,chain,args,g)=joint_problem()
    c=LT._field_centres(chain,g)
    kT,Ω=args.thermal_energy,args.phonon_energy
    op=LT._matsubara_scattering(p,Ω,kT)
    grid=LT.linked_contour_grid(LT._thermal_stride(p,kT,Ω),Ω,kT)
    sub=(;grid.step,grid.pad,first=-grid.pad,length=6grid.pad,phase=.5,y=2.,cut=-.1,tau=kT)
    nodes=LT.linked_bdd_causal_nodes(2;area_rule=:midpoint)
    q=length(nodes)
    raw=(;U=zeros(p.nz),mu=.1)
    store,data=area_buffer(p.r,sub.length,p.nk,q)
    # Заданная причинная Σ(z)=D/(z+i) в E₀ на обеих линиях.
    D=Diagonal([.04,.05,.06])
    for (j,u) in enumerate(nodes)
        w=LT._field_split_weights((;sub...,phase=sub.phase+u.phase),raw.mu,kT,0)
        for (i,e) in enumerate(w.centre),k in 1:p.nk
            S=D/(w.lower[e]+im)
            data[:r][:,:,i,k,j].=real.(S)
            data[:h][:,:,i,k,j].=D/(w.upper[e]+im)
            data[:n][:,:,i,k,j].=-2w.f[e].*imag.(S)
            data[:p][:,:,i,k,j].=-2w.fb[e].*imag.(S)
        end
    end
    for order in (2,3)
        radial=LT._field_annular_rule(c,g.κ,p.wk,order)
        ctx=(;p,chain=c,basis=LT._field_frame(c),el=args.electrostatics,radial)
        @test_throws ArgumentError LT._area_radial_samples((;ctx...,radial=(;radial...,weights=[1.])))
        root=LT._area_neutral(ctx,sub,kT,store,raw,nodes,1)
        expected,packed=reference(ctx,sub,nodes,root.U,store)
        buf=LT._width_prepare_plan(p,op,sub,nodes,kT,raw.mu,7)
        R=similar(packed)
        state=(;width=similar(R),root.U,raw.mu)
        for j in 1:q,k in 1:p.nk
            LT._width_compress!(R,k,j,q,store.get(:r,j,k))
            LT._width_compress!(state.width,k,j,q,store.get(:n,j,k)+store.get(:p,j,k))
        end
        nodal=zeros(size(expected))
        for j in 1:q
            LT._width_source_pass!(ctx,buf,state,R,j,1)
            LT._area_diagonals!(nodal,similar(buf.energy),(;ctx...,radial=nothing),
                sub,kT,root.U,raw.mu,store,nodes,j,1)
        end
        @test buf.M≈expected rtol=1e-11
        @test R≈packed rtol=1e-11
        f=1 ./ (1 .+ exp.((buf.energy.-root.mu)./kT))
        @test abs(sum(expected*f)-1)<=1e-10
        @test norm(expected*f-root.profile,1)<=1e-10
        @test abs(sum(nodal*f)-1)>1e-6
    end
end
end
