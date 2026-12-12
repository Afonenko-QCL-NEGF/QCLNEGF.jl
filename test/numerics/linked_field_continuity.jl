module LinkedFieldContinuityTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")
const tol=1e-10

function dimer(;partial=false)
    s=ScaleSystem()
    layout=(;layers=[(;d=9u"nm"),(;d=9u"nm")],interfaces=[0u"nm",9u"nm"])
    ref=QCLNEGF.QCLReferenceOperators
    faces,_,tolerance=ref._required_spatial_faces(layout,s)
    ref._check_spatial_grid_faces([.45,1.35],[.9,.9],(;faces,tolerance))
    @test maximum(abs,faces-[0.,.9,1.8])<tolerance
    t=-QCLNEGF._C̄(s)/(.067*.9^2)
    edge=repeat([2t+.024,2t-.024],3)
    v=.02
    H=QCLNEGF.build_bdd_hamiltonian(edge,fill(.067,6),fill(.9,6),QCLNEGF._C̄(s);
        U=-v.*collect(-1.25:.5:1.25))
    @test maximum(abs,diag(H,1).-t)<1e-14
    @test maximum(abs,diag(H).-repeat([.024,-.024],3).+v.*collect(-1.25:.5:1.25))<1e-14
    Q=partial ? reshape(ComplexF64[1,im],2,1)./sqrt(2) : Matrix{ComplexF64}(I,2,2)
    W=partial ? complex.(kron(Matrix(I,3,3),reshape([.8,.6],2,1))) : Matrix{ComplexF64}(I,6,6)
    r=size(Q,2)
    h=reshape(W'*H*W,3r,3r,1)
    E=collect(-40:40).*.01
    trf=LT._thermal_transfers(E,.2)
    kernel=LT.LocalCollisionKernels(Q,[.1],[.02,.02],[.005,.005],Matrix(I,2,2),fill(.005,1,1),
        zeros(ComplexF64,2,2,1,1),zeros(2,2,1,1),trf.plus,trf.minus,0.)
    problem=LT.LinkedProblem(E,trf.weights,[.1],W,r,[-1,0,1],v,1,h,fill(t,3,1),
        zeros(ComplexF64,r,r,1,5),kernel;spin_degeneracy=2.,current_scale=ustrip(u"A/cm^2",s.J₀),
        density_scale=1e12,target_dimless=.2)
    source=zeros(r^2,2,length(E),1,5)
    for (i,e) in enumerate(E), z in 1:r
        n=1/(1+exp(e/.1+.4z))
        source[z,1,i,1,2]=.04n
        source[z,2,i,1,2]=.04*(1-n)
    end
    return problem,source,[H]
end

# Восстанавливаем эрмитовы источники в физических координатах.
function coordinates(p,src)
    q=p.v.coordinate_frame
    s=zeros(ComplexF64,p.nz,p.nz,2,p.ne,p.nk)
    for k in 1:p.nk,i in 1:p.ne, c in 1:2
        y=vec(sum(src[:,c,i,k,:];dims=2))
        a=diagm(complex.(y[1:p.r]))
        cursor=p.r
        for b in 2:p.r,j in 1:b-1
            a[j,b]=complex(y[cursor+1],y[cursor+2])
            a[b,j]=conj(a[j,b])
            cursor+=2
        end
        s[:,:,c,i,k].=q*a*q'
    end
    return s
end

const fields=(:divergence,:collision,:redistribution,:transport,:split_error,:residual,:numerical,:unexplained)
function direct(p,S,H)
    totals=zeros(p.nz,8,4)
    center=p.nz+1:2p.nz
    W=p.geo.modes
    stride=round(Int,p.geo.voltage/.01)
    for k in 1:p.nk
        @test norm(W'*H[k]*W-p.h[:,:,k])<tol
        ext=1-abs(stride):p.ne+abs(stride)
        disp=Dict(i=>sum(pv(i-l).*(S[:,:,1,l,k]+S[:,:,2,l,k]) for l in 1:p.ne) for i in ext)
        for e in 1:p.ne
            sn=zeros(ComplexF64,size(H[k]))
            sp=zeros(ComplexF64,size(H[k]))
            B=zeros(ComplexF64,size(H[k]))
            for j in -1:1
                row=e+j*stride
                block=center.+j*p.nz
                B[block,block].=disp[row]
                if 1≤row≤p.ne
                    sn[block,block].=S[:,:,1,row,k]
                    sp[block,block].=S[:,:,2,row,k]
                end
            end
            ret=B-.5im.*(sn+sp)
            A=p.en[e]*I-H[k]-ret
            R=W*inv(W'*A*W)*W'
            L=R*sn*R'
            U=R*sp*R'
            J=[-2p.hops[z,k]*imag(L[p.nz+z,p.nz+z-1]) for z in 1:p.nz+1]
            C=real.(diag(sn*U-sp*L)[center])
            K=(R+R')/2
            D=real.(diag(-im.*(B*L-L*B+sn*K-K*sn))[center])
            T=2imag.(diag(ret*L+sn*R')[center])
            rest=2imag.(diag(A*L-sn*R')[center])
            if maximum(abs,p.hops[:,k].-diag(H[k],1)[p.nz:2p.nz])<tol
                @test maximum(abs,rest-(diff(J)-T))<tol
            end
            values=hcat(diff(J),C,D,T,T-C-D,diff(J)-T,zeros(p.nz),diff(J)-T)
            w=p.weights[e,k]
            totals[:,:,1].+=w.*values
            totals[:,:,2].+=w.*abs.(values)
            totals[:,:,3].+=w*p.en[e].*values
            totals[:,:,4].+=w*abs(p.en[e]).*abs.(values)
        end
    end
    return totals
end

function check(p,src,H,name;redistribution=false,defect=false)
    run(enabled)=LT.linked_field_step(p,src;phonon_energy=.2,workers=1,cell_balance=enabled)
    a=run(false)
    b=run(true)
    @test a.source==b.source && a.occupation==b.occupation
    @test !hasproperty(a.report,:cell_balance)
    @test all(isequal(getproperty(a.report,key),getproperty(b.report,key)) for key in keys(a.report))
    m=b.report.cell_balance
    J=p.current_scale
    P=J*p.energy_scale_eV
    ref=direct(p,coordinates(p,src),H)
    errs=zeros(8)
    for (i,f) in enumerate(fields)
        observed=getproperty(m,f)
        realdata=hcat(observed.signed_A_cm2/J,observed.L1_A_cm2/J,observed.signed_W_cm2/P,observed.L1_W_cm2/P)
        errs[i]=maximum(abs,realdata-ref[:,i,:])
    end
    @test maximum(errs)<tol
    @test maximum(abs,m.divergence.signed_A_cm2-diff(b.report.current_A_cm2))/J<tol
    @test maximum(abs,m.divergence.signed_W_cm2-diff(b.report.energy_flux_W_cm2))/P<tol
    @test abs(sum(m.collision.signed_A_cm2)-sum(b.report.used.collision_A_cm2))/J<tol
    @test abs(sum(m.collision.signed_W_cm2)-sum(b.report.used.power_to_electrons_W_cm2))/P<tol
    @test m.collision_trace_error_L1_A_cm2/J<tol && m.redistribution_trace_L1_A_cm2/J<tol
    @test maximum(m.split_error.L1_A_cm2)/J<tol
    @test maximum(m.numerical.L1_A_cm2)/J<tol
    @test m.max_unexplained_cell==argmax(m.unexplained.L1_A_cm2)
    residual=maximum(m.unexplained.L1_A_cm2)/J
    spread=maximum(m.redistribution.L1_A_cm2)/J
    @show name residual spread errs
    @test defect ? residual>1e-8 : residual<tol
    @test redistribution ? spread>1e-8 : spread<tol
    data=Dict{String,Any}("errors"=>errs,"J0"=>J,"P0"=>P,
        "max_cell"=>m.max_unexplained_cell,"trace_D_L1"=>m.redistribution_trace_L1_A_cm2,
        "trace_C_error_L1"=>m.collision_trace_error_L1_A_cm2)
    for f in fields
        data[string(f)]=Dict(string(k)=>v for (k,v) in pairs(getproperty(m,f)))
    end
    Report[name]=data
    return b.source
end

@testset "Локальный баланс использованных источников" begin
    p,src,H=dimer()
    check(p,src,H,"dimer")
    broken=deepcopy(p)
    broken.hops[2,1]*= -1
    check(broken,src,H,"wrong_hop";defect=true)
    reduced,src1,H1=dimer(;partial=true)
    check(reduced,src1,H1,"partial_QW";defect=true,redistribution=true)

    x=prepare(;bias=.02,Tlo=200.)
    p=x.field.problem
    Hm=[first(hamiltonian(.02,k)) for k in 1:2]
    next=check(p,packed(x,injection(x)),Hm,"material_seed";redistribution=true)
    check(p,next,Hm,"material_LO_LA";redistribution=true)
    cols=[1,2,4,5,7,8]
    cut=LT._linked_problem(Val(:centers),p.en,p.we,p.wk,x.W[:,cols],2,p.geo.offsets,
        p.geo.voltage,p.geo.reach,p.h[cols,cols,:],p.hops,p.const_by_channel,p.v;
        p.spin_degeneracy,p.current_scale,p.density_scale,p.target_dimless,p.energy_scale_eV)
    check(cut,next,Hm,"material_cut";defect=true,redistribution=true)
end
end
