module LinkedFieldAdaptiveTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

@testset "Выбор по невязкам до ускорения" begin
    sample(x) = (;r_sigma=x,r_n=0.,r_p=.1x,r_width=.5x)
    @test !LT._field_joint(sample(.002),fill(sample(.06),10))
    @test !LT._field_full_transfer((;skipped=:unresolved))
    @test !LT._field_full_transfer((;peak=.3011424044127415))
    @test !LT._field_full_transfer((;peak=1.))
    @test LT._field_full_transfer((;peak=nextfloat(1.)))
    @test LT._field_full_transfer((;peak=5.1))
    @test LT._field_joint(sample(.4),fill(sample(.06),10))
    @test LT._field_joint(sample(.001),fill(sample(.001),30))
    @test !LT._field_joint(sample(.001),[sample(.1*.8^i) for i in 1:32])
    b = (;spread=.06,seam_L1=0.,continuity_L1=0.,collision_used=0.,collision_fresh=0.,
        energy_continuity=0.,seam_power=0.,field_plus_used=0.,field_plus_fresh=0.)
    state = (;transfer=(;before=1e-14,amount=0.),charge=(;number=1.),
        check=(;r_K_n=1e-12,r_K_p=1e-11,r_identity=1e-12,minimum_psd=[0.]),
        gauss=(;mean=0.,delta_U=1e-12,r_P=1e-11),errors=sample(1e-10),currents=(;balance=b))
    @test LT._field_numerical(state)
    @test !LT._field_equations(state)
    @test LT._field_equations((;state...,currents=(;balance=(;b...,spread=.05))))
    @test !LT._field_numerical((;state...,charge=(;number=1+2e-10)))
end

# Самостоятельно построенная нелинейная задача с комплексным
# недиагональным контактом и межкольцевым упругим рассеянием.
function manufactured()
    a = [.019 .005;.003 .012]
    b = [.002 .004;.003 .001]
    v = [1.,-.6]
    P = v*v'
    kernel = (;Q=Matrix{ComplexF64}(I,2,2),P=complex.(reshape(v,1,2)),
        weight=[a[l,k] for i in 1:2,j in 1:2,l in 1:2,k in 1:2],
        probe=reshape(b,1,2,2))
    K(H) = cat((sum(a[l,k]*H[:,:,l]+b[l,k]*(P*H[:,:,l]*P) for l in 1:2)
        for k in 1:2)...;dims=3)
    r = [.09 .02-.01im;.02+.01im .08].*reshape([1.,.5],1,1,2)
    n = [.12 .03+.02im;.03-.02im .16].*reshape([.8,.7],1,1,2)
    p = [.14 -.015im;.015im .21].*reshape([1.2,.9],1,1,2)
    function direct(r,n,p)
        S = r-.5im*(n+p)
        C = [.08 .02im;-.02im .09]
        G = cat((inv([.63k -.1+.17im;-.1-.17im -.84]+.5im*C-S[:,:,k]) for k in 1:2)...;dims=3)
        source(x) = cat((G[:,:,k]*(x[:,:,k]+.5C)*G[:,:,k]' for k in 1:2)...;dims=3)
        return (;G,S,L=source(n),P=source(p))
    end
    u = (;r=.66r,n=.88n,p=1.3p)
    d = direct(u.r,u.n,u.p)
    fixed = direct(r,n,p)
    Z = fixed.S-K(fixed.G-d.G)
    F = (;r=.5*(Z+permutedims(conj.(Z),(2,1,3))),
        n=n-K(fixed.L-d.L),p=p-K(fixed.P-d.P))
    layer(A) = map(x->reshape(x,2,2,1,2),A)
    state = (;data=layer(d),used=layer(u),fresh=layer(F),errors=(;r_sigma=.1,r_n=.08,r_p=.06))
    return kernel,state,(;r,n,p),K
end
@testset "Дайсон, две кинетики и полный блок из двух колец" begin
    kernel,s,best,K = manufactured()
    G = s.data.G[:,:,1,:]
    @test norm(G-permutedims(G,(2,1,3)))>.1
    @test LT._field_elastic_action(kernel,G,1:2)≈K(G)
    x = LT._field_local_solution(kernel,s,1,1:2;tol=2e-14)
    @test x.error<2e-13 && x.psd>0 && x.steps>0 && x.inner>0
    for key in (:r,:n,:p)
        @test norm(getproperty(x,key)-getproperty(best,key))<3e-13
    end
    Y = deepcopy(s.fresh)
    z = LT._field_blocks!(Y,(;p=(;nk=2),workers=1),s,kernel)
    @test z.count==z.accepted==1
    @test norm(Y.n[:,:,1,:]-best.n)<1e-8
    @test norm(s.fresh.n-Y.n)>1e-6
    @test LT._field_candidates(s)==[1]
    # Разные числа внутренних шагов при равных весах. Из 37 энергий
    # остаются те же 32 независимо от порядка их завершения.
    tile(t) = map(x->repeat(x,1,1,37,1),t)
    sample = (;s...,used=tile(s.used),fresh=tile(s.fresh),data=tile(s.data))
    for i in 1:4:37, key in (:r,:n,:p)
        getproperty(sample.fresh,key)[:,:,i,:] .= getproperty(sample.used,key)[:,:,i,:]
    end
    @test LT._field_candidates(sample,3)==LT._field_candidates(sample)
    function trial(workers)
        v = deepcopy(sample.fresh)
        info = LT._field_blocks!(v,(;p=(;nk=2),workers),sample,kernel)
        @test info.count==info.accepted==32 && info.inner>0 && info.steps>0
        return v,info
    end
    @test trial(3)==trial(1)
    @test_throws ArgumentError LT._field_local_linear(identity,G,0.,0)
end
end
