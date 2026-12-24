module LinkedBDDCausalMassTests
using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

function fixture(;refine=false)
    diagonal=refine ? reshape([-2.,2.],2,1) : [-2. 0.;2. 2.]
    p=(;r=2,nz=2,nk=size(diagonal,2))
    x=[.25,.75]
    chain=(;frame=Matrix{Float64}(I,2,2),diagonal,links=[.4],periods=3,x,
        hop=refine ? 0. : .09,left=.04,right=-.07,spatial=(;centres=x,widths=[.5,.5]))
    rule=(;first=-1,length=2,phase=.5,step=1.,y=1.5)
    order=refine ? 12 : 2
    nodes=LT.linked_bdd_causal_nodes(refine ? 2order : order;area_rule=:midpoint)
    result=(;rule,nodes,used=(;U=zeros(2)),used_mu=0.,limiter=:continuous,area_refine=refine)
    restart=(;order,area_rule=:midpoint,area_stencil=7)
    storage=(;get=(name,j,k)->zeros(ComplexF64,2,2,2))
    return (;p,chain,result,storage,restart)
end

@testset "Собственные вычеты слева и справа, отдельно неразрешённый полюс в окне" begin
    (;p,chain,result,storage,restart)=fixture()
    run(args...;kwargs...)=LT.linked_bdd_causal_mass(args...;area_stencil=7,workers=2,kwargs...)
    (;report,matrices)=run(p,chain,result,storage;restart)
    @test report.status===:unresolved && report.reason===:spectral
    @test report.rows[1].reason===:ok && report.rows[1].window≈1.
    @test report.rows[2].spectral>.6
    # Две ориентации обратной матрицы имеют независимое округление.
    @test norm(matrices.node)<4eps(Float64)
    for k=1:p.nk
        diagonal=repeat(chain.diagonal[:,k],3)
        diagonal[1]+=chain.left
        diagonal[end]+=chain.right
        H=SymTridiagonal(diagonal,[.4,.09,.4,.09,.4])
        d,Q=eigen(H)
        for (name,selection) in ((:left,d.< -1),(:right,d.>1),(:inner,abs.(d).<1))
            B=Q[3:4,selection]
            @test matrices[name][:,:,k]≈B*B' atol=1e-12
            @test matrices[Symbol(:coarse_,name)][:,:,k]≈B*B' atol=1e-11
        end
        @test report.rows[k].radius>=maximum(abs,d)
        @test report.rows[k].closure<1e-12
    end
    @test_throws ArgumentError run(p,chain,result,storage)
    @test_throws ArgumentError run(p,chain,result,(;);restart)
    @test_throws ArgumentError run(p,chain,(;result...,rule=(;)),storage;restart)
    @test_throws ArgumentError run(p,chain,(;result...,nodes=reverse(result.nodes)),storage;restart)
    @test_throws ArgumentError run(p,chain,(;result...,area_refine=true),storage;restart)
end

@testset "Удвоение 24→48 на исходной комплексной ширине" begin
    (;p,chain,result,restart)=fixture(;refine=true)
    q=2restart.order
    n=q*result.rule.length
    W=zeros(ComplexF64,2,2,n)
    for j in 1:n
        W[:,:,j].=(.02+.003cos(j)).*[1 .1im;-.1im .8]
    end
    g=LT._area_lattice([(;phase=0.,weight=1.)],7)
    fft=LT._area_lattice_fft(g,n;block=1)
    (;D,F)=LT._area_derivatives(W,g;limiter=:continuous)
    A=similar(W,2,2,2n)
    R=similar(A)
    for (s,δ) in pairs((-.25,.25))
        K=LT._area_shift_kernel(n,q*result.rule.y,δ)
        S,_=LT._area_transform(W,D,F,g,K,fft,1)
        R[:,:,s:2:end].=S
        G=similar(W)
        LT._area_width!(G,W,D,F,δ)
        A[:,:,s:2:end].=G
    end
    storage=(;get=(name,j,k)->name===:r ? R[:,:,j:2q:end] : .5A[:,:,j:2q:end])
    raw=copy(W)
    parent=(;restart...,get=(name,j,k)->.5W[:,:,j:q:end])
    run()=LT.linked_bdd_causal_mass(p,chain,result,storage;restart=parent,area_stencil=7,workers=1)
    @test_throws ArgumentError LT.linked_bdd_causal_mass(p,chain,result,storage;restart,area_stencil=7)
    @test_throws ArgumentError LT.linked_bdd_causal_mass(p,chain,result,storage;
        restart=(;parent...,get=(name,j,k)->nothing),area_stencil=7,workers=1)
    out=run()
    @test W==raw
    @test out.report.source_positions==24 && out.report.positions==48
    @test out.report.status===:conditional && out.report.reason===:ok
    row=only(out.report.rows)
    @test row.mismatch<1e-12 && row.closure<1e-10
    H=Matrix(SymTridiagonal(chain.diagonal[:,1],chain.links))
    X=sum(inv((-1+(j-.5)/n)*I-H-R[:,:,j]+.5im*A[:,:,j]) for j=1:2n)/(2π*n)
    @test out.matrices.node[:,:,1]≈im*(X-X') atol=1e-13
    @test abs(imag(out.matrices.node[1,2,1]))>1e-7
    R[1,1,1]+=.001
    @test run().report.reason===:operator
    R[1,1,1]-=.001
    W[:,:,1].*=1.1
    @test run().report.reason===:operator
end

@testset "Панели ядра Коши и прямые суммы по узлам" begin
    n=1024
    W,D,F=ntuple(m->reshape(ComplexF64[cis(.01j*m) for j=1:4n],2,2,n),3)
    plan=LT._area_mass_plan(n,-1.,2/n,5.,3,3,22)
    @test plan.l<n && any(p->!isnothing(p.C),plan.panels)
    packed=LT._area_mass_pack(plan,W,D,F)
    table=LT._smooth_table(60)
    for z in (.1im,n+.3im,.43n+im*n/16,2n+2im)
        kernel(x)=LT._smooth_kernel(z-x,table)
        reduced=reduce(vcat,(a.knots for a in plan.panels))
        coeff=reduce(vcat,([kernel(x)[d] for x in reduced] for d=1:3))
        value=reshape(packed*coeff,2,2)
        direct=zeros(ComplexF64,2,2)
        for i in 1:n
            a,b,c=kernel(i-.5)
            @views direct .+= a.*W[:,:,i].+b.*D[:,:,i].+c.*F[:,:,i]
        end
        @test norm(value-direct)<1e-12
    end
end

@testset "Масса GL2 на двух независимых диагоналях" begin
    (;p,chain,result,storage,restart)=fixture()
    geometry=(;base=[-2.,2.],slope=[.1,.2],faces=[0.,.5,1.],
        nodes=[0.,1.],weights=fill(1/(8π),2))
    H=(;chain...,diagonal=[-2. -1.9;2. 2.2],radial=geometry)
    radial=LT.linked_bdd_radial_rule(H,geometry.nodes,geometry.weights,2)
    run(x,y,z)=LT.linked_bdd_causal_mass(p,x,y,storage;restart=z,area_stencil=7,workers=1)
    actual=run(H,(;result...,radial),(;restart...,radial))
    @test_throws ArgumentError run(H,(;result...,radial),restart)
    wrong=(;radial...,weights=[.2,.8])
    @test_throws ArgumentError run(H,(;result...,radial=wrong),(;restart...,radial=wrong))
    refs=map((-1,1)) do sign
        t=[.25,.75].+sign/(4sqrt(3.))
        d=geometry.base .+ geometry.slope .* transpose(t)
        run((;chain...,diagonal=d),result,restart)
    end
    for name in (:node,:left,:right,:inner)
        @test actual.matrices[name]≈(refs[1].matrices[name]+refs[2].matrices[name])/2 atol=1e-10
    end
end
end
