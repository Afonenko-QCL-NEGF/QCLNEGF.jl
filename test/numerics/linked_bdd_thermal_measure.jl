module LinkedBDDThermalMeasureTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")
include("../support/bdd_area.jl")

@testset "Границы GL и исходные швы" begin
    old=LT.linked_bdd_causal_nodes(2;area_rule=:midpoint)
    rules=LT._thermal_measure_rules(old,(6,8),(8,10))
    @test rules.node.nodes==old
    @test rules.coarse.edges==collect(0:8)./8
    @test rules.fine.edges==[0.,1/16,1/8,1/4,3/8,1/2,5/8,3/4,7/8,15/16,1.]
    for rule in (rules.coarse,rules.fine)
        @test all(x->x.weight>0 && -.5<x.phase<.5,rule.nodes)
        for k in 0:2rule.order-1
            @test sum(u.weight*(u.phase+.5)^k for u in rule.nodes)≈1/(k+1) atol=5e-14
        end
    end
    @test_throws ArgumentError LT._thermal_measure_rules(old,(6,8),(8,8))
    @test_throws ArgumentError LT._thermal_measure_rules(old,(8,8),(6,10))
    @test_throws ArgumentError LT._thermal_measure_rules(old,(0,1),(8,10))
    @test_throws ArgumentError LT._thermal_measure_rules(old,(3,1),(8,10))
    @test_throws ArgumentError LT._thermal_measure_rules(old,(2,0),(8,10))
    @test_throws ArgumentError LT._thermal_measure_rules(old,(2,1),[8,10])
end

# Прежний путь полного сдвига БПФ на каждом узле, в том числе через
# левый и правый торцы. В примере существенна мнимая часть вне диагонали.
@testset "Сложение полиномиальных ветвей на сетке положительных весов" begin
    for (q,m) in ((4,3),(8,5))
        n=q*m
        W=cat([ComplexF64[1+.02i (.01-.03im);(.01+.03im) 1-.01i] for i=1:n]...;dims=3)
        g=LT._area_lattice([(;phase=0.,weight=1.)],7)
        (;D,F)=LT._area_derivatives(W,g;limiter=:continuous)
        B=LT._thermal_measure_fft(W,D,F,q)
        fft=LT._area_lattice_fft(g,n;block=2)
        R0=Array{ComplexF64}(undef,2,2,m)
        G0=similar(R0)
        G=similar(W)
        for x in (.0049,.107,.223,.384,.913,.991)
            phase=x-.5
            z=q*(phase+.5)
            j=1+floor(Int,z)
            δ=z-(j-.5)
            K=LT._area_shift_kernel(n,4.,δ)
            R,_=LT._area_transform(W,D,F,g,K,fft,1)
            LT._area_width!(G,W,D,F,δ)
            LT._thermal_measure_pv!(R0,B,phase)
            LT._thermal_measure_width!(G0,W,D,F,q,phase)
            @test norm(R[:,:,j:q:n]-R0)<2.e-12
            @test G[:,:,j:q:n]==G0
        end
        @test_throws ArgumentError LT._thermal_measure_pv!(R0,B,.5/q-.5)
    end
end

# Эталон на трёх периодах. Без исключения торцов, с отдельными
# инжекциями обоих соседей и полным скачком в центральном блоке.
function dense(p,chain,radial,U,rule,kT,mu,nodes,lookup)
    r,n=p.r,p.nz
    M=zeros(ComplexF64,r,r,p.nk)
    occupied=zeros(n,p.nk)
    spectral=similar(occupied)
    fill!(spectral,0.)
    for (j,u) in enumerate(nodes),k in 1:p.nk
        (;a,b,R)=lookup(j,k,u)
        for (c,w) in zip(radial.blocks,radial.weights),e in 1:rule.length
            E=(rule.first+e-1+(.5+u.phase))*rule.step
            f=inv(1+exp((E-mu)/kT))
            sigma=R[:,:,e]-.5im*(a[:,:,e]+b[:,:,e])
            H=SymTridiagonal(c.diagonal[:,k]+U,c.links)+c.frame*sigma*c.frame'
            A=kron(Matrix{Float64}(I,3,3),H)
            A[1,1]+=chain.left
            A[end,end]+=chain.right
            for cut in (n,2n)
                A[cut,cut+1]=A[cut+1,cut]=chain.hop
            end
            full=inv(E*I-A)[n+1:2n,:]
            G=full[:,n+1:2n]
            Y=im*(G-G')
            inj=kron(Matrix{Float64}(I,3,3),c.frame*a[:,:,e]*c.frame')
            d=w*rule.step*u.weight/(2π)
            M[:,:,k].+=d.*(c.frame'*Y*c.frame)
            c0=d*p.spin_degeneracy*p.wk[k]/p.target_dimless
            occupied[:,k].+=c0.*real.(diag(full*inj*full'))
            spectral[:,k].+=c0*f.*real.(diag(Y))
        end
    end
    return (;M,occupied,spectral)
end

function shifted(W,rule,kT,mu,q,u)
    g=LT._area_lattice([(;phase=0.,weight=1.)],7)
    n=size(W,3)
    x=q*(.5+u.phase)
    j=1+floor(Int,x)
    δ=x-(j-.5)
    K=LT._area_shift_kernel(n,q*rule.y,δ)
    fft=LT._area_lattice_fft(g,n;block=2)
    (;D,F)=LT._area_derivatives(W,g;limiter=:continuous)
    R,_=LT._area_transform(W,D,F,g,K,fft,1)
    G=similar(W)
    LT._area_width!(G,W,D,F,δ)
    E=(collect(rule.first:rule.first+rule.length-1).+(.5+u.phase)).*rule.step
    f=reshape(1 ./ (1 .+exp.((E.-mu)./kT)),1,1,:)
    Γ=G[:,:,j:q:n]
    return (;a=f.*Γ,b=(1 .-f).*Γ,R=R[:,:,j:q:n])
end

@testset "Измерение не меняет ни состояние, ни кинетическое I" begin
    (;p,chain,args,g)=joint_problem()
    kT=args.thermal_energy
    el=args.electrostatics
    q=4
    rule=(;step=.15,pad=1,first=-1,length=3,phase=.5,y=1.,cut=-.1,tau=.1)
    nodes=LT.linked_bdd_causal_nodes(q÷2;area_rule=:midpoint)
    U=[-.015,0.,.015]
    mu=.15
    radial=LT._field_annular_rule(chain,g.κ,p.wk,2)
    measure=LT._radial_signature(radial)
    store,A=area_buffer(p.r,rule.length,p.nk,q)
    for (j,u) in enumerate(nodes),e in 1:rule.length,k in 1:p.nk
        E=(rule.first+e-1+.5+u.phase)*rule.step
        f=inv(1+exp((E-mu)/kT))
        Γ=Diagonal([.37,.64,.21].*(1+.1cos(j+e)+.1k))
        A[:fresh_n][:,:,e,k,j].=(f+1.e-11).*Γ
        A[:fresh_p][:,:,e,k,j].=(1-f-1.e-11).*Γ
    end
    restart=(;store.get,U=copy(U),mu,order=2,area_rule=:midpoint,area_stencil=7,
        limiter=:continuous,radial=measure)
    LT._area_repeat!(store,(;p),rule,restart,nodes,1,:midpoint,7;limiter=:continuous)
    raw(j,k,u)=(;a=store.get(:n,j,k),b=store.get(:p,j,k),R=store.get(:r,j,k))
    ref=dense(p,chain,radial,U,rule,kT,mu,nodes,raw)
    result=(;used=(;U),used_mu=mu,rule,nodes,limiter=:continuous,radial=measure,
        data=(;I=ref.occupied),metrics=(;roots=0),transfer=(;correction=false,stride=0,passed=true))
    before=deepcopy((result,A,restart.U))
    run(;r=result,prior=restart,c=chain,storage=store,workers=1)=LT.linked_bdd_thermal_measure(
        p,c,r,storage,kT;restart=prior,area_stencil=7,electrostatics=el,
        coarse=(2,2),fine=(2,5),workers)
    a=run(;workers=2)
    @test a.report.status===:measured && a.report.radial_order==2
    @test a.report.rows[1].kms_n>0 && a.report.rows[1].kms_p>0
    @test a.profiles.direct≈ref.occupied atol=1e-12
    @test a.profiles.node≈ref.spectral atol=1e-12
    @test a.report.thermal_error>1e-15
    @test a.matrices.node≈ref.M atol=1e-12
    widths=map(1:p.nk) do k
        W=zeros(ComplexF64,p.r,p.r,q*rule.length)
        for j in 1:q
            W[:,:,j:q:end].=store.get(:n,j,k)+store.get(:p,j,k)
        end
        W
    end
    query(j,k,u)=shifted(widths[k],rule,kT,mu,q,u)
    for key in (:coarse,:fine)
        z=dense(p,chain,radial,U,rule,kT,mu,a.report.rules[key].nodes,query)
        @test a.profiles[key]≈z.spectral atol=1e-11
        @test a.matrices[key]≈z.M atol=1e-11
    end
    @test size(a.factors)==(q*rule.length,p.nk)
    @test all(x->0<=x<=1,a.factors)
    @test a.report.profile_error≈sum(abs,a.profiles.fine-a.profiles.coarse)
    for key in keys(a.profiles)
        v=vec(sum(a.profiles[key];dims=2))
        u,poisson=LT._field_poisson(el,U,p.target_dimless,v)
        @test a.potentials[key]==u
        @test a.report[key]==(;number=sum(v),rP=poisson.r_P,poisson.mean,dU=poisson.delta_U)
    end
    b=run()
    @test a.profiles==b.profiles && a.matrices==b.matrices
    @test isequal((result,A,restart.U),before)
    @test_throws ArgumentError run(;prior=(;restart...,mu=nextfloat(mu)))
    @test_throws ArgumentError run(;prior=(;restart...,area_stencil=5))
    @test_throws ArgumentError run(;prior=(;restart...,U=U.+1e-6))
    @test_throws ArgumentError run(;prior=(;restart...,radial=nothing))
    @test_throws ArgumentError run(;r=(;result...,drive_shift=-1))
    @test_throws ArgumentError run(;r=(;result...,drive_shift=1))
    @test_throws ArgumentError run(;r=(;result...,metrics=(;roots=1)))
    @test_throws ArgumentError run(;r=(;result...,preparation=(;)))
    @test_throws ArgumentError run(;r=(;result...,source_preparation=(;)))
    @test_throws ArgumentError run(;r=(;result...,width_mix=.75))
    @test_throws ArgumentError run(;r=(;result...,thermal_scattering=:real))
    for changed in ((;correction=true),(;passed=false),(;stride=1),
            (;charge=(;)),(;kinetic=(;)),(;constrained=(;)))
        @test_throws ArgumentError run(;r=(;result...,transfer=(;result.transfer...,changed...)))
    end
    @test_throws ArgumentError run(;r=(;result...,transfer=(;stride=0,correction=false)))
    @test_throws ArgumentError run(;r=(;result...,area_refine=true))
    @test_throws ArgumentError run(;r=(;result...,nodes=reverse(nodes)))
    @test_throws ArgumentError run(;r=(;result...,data=(;I=ref.occupied.+.01)))
    @test_throws ArgumentError run(;c=(;chain...,spatial=(;chain.spatial...,widths=g.wˣ.+.1)))
    @test_throws ArgumentError run(;workers=0)
    for key in (:n,:p,:r,:h)
        getblock=(name,j,k)->begin
            v=store.get(name,j,k)
            name===key && (v[1,1,1]+=.001)
            v
        end
        @test_throws ArgumentError run(;storage=(;get=getblock))
    end
    @test isequal((result,A,restart.U),before)
end
end
