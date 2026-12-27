module LinkedModularDirectTangentTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem()
    (;phys,n,s,g,profiles) = joint_grid()
    # Все три ячейки совпадают с физическими слоями.
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    q = LT.linked_modular_problem(phys,n,s,g,profiles,LT.linked_modular_model(:M8);
        shift=-8,periods=3,workers=1,max_bytes=2^26,backend=:band,dispersion=:causal,
        la_options=(;cutoff=3.5u"meV",order=16,phase_limit=6.,nangle=8))
    @test q.groups.groups==1 && q.pad==8
    return q
end

# Исходная карта F в единицах E₀. Считываем диагонали из полных матриц
# независимо от упаковки, число берём на входе свободного шага.
function measured(q,x)
    (;op,units) = q
    (;nz,ne,nk) = op
    r = LT.linked_modular_step(q,LT._modular_expand(x);audit=true,check_pairs=true)
    diagonal(A) = [real(A[i,i,e,k]) for i in 1:nz,e in 1:ne,k in 1:nk]
    F = (;n=diagonal(r.fresh.n),p=diagonal(r.fresh.p),U=r.fresh.U,mu=r.fresh.mu)
    @test LT._modular_expand(F)==r.fresh
    L,P = diagonal(r.data.L),diagonal(r.data.P)
    factor = units.spin*op.step/(2π*units.target_dimless)
    profile = [factor*sum(op.wk[k]*L[i,e,k] for k in 1:nk,e in 1:ne) for i in 1:nz]
    @test r.profile≈profile rtol=2e-13
    @test r.metrics.I≈sum(profile) rtol=2e-13
    return (;F...,L,P,r.profile,I=r.metrics.I,r.metrics)
end

# Невязка (x−F, I−1) в координатах линейной задачи. Замораживаем
# масштабы обеих линий и потенциала на исходном x при всех сдвигах.
function residual(q,scales,x,y)
    (;op,units) = q
    measure = reshape(sqrt.(op.wk .* (units.spin*op.step/(2π))),1,1,:)
    z = sqrt.(op.widths ./ sum(op.widths))
    n = measure .* (x.n-y.n) ./ scales.n
    p = measure .* (x.p-y.p) ./ scales.p
    U = z .* (x.U-y.U) ./ scales.U
    return [vec(n);vec(p);U;y.I-1]
end

@testset "Прямой F и действие якобиана в поле M8" begin
    q = problem()
    (;nz,ne,nk) = q.op
    n = [.029+.0006i+.003sin(.21*e+.17k) for i in 1:nz,e in 1:ne,k in 1:nk]
    p = [.044+.001k+.002cos(.11*e+.27i) for i in 1:nz,e in 1:ne,k in 1:nk]
    x = (;n,p,U=[.006,-.013,.003],mu=.019)
    saved = deepcopy(x)
    y = measured(q,x)
    F,m,score = LT._modular_newton_eval(q,x,:direct)
    profile = similar(x.U)
    compact,raw = LT._modular_damped(q,x,x.n;capture=profile)
    for k in (:n,:p,:U)
        @test F[k]≈y[k] rtol=2e-13
        @test compact[k]≈y[k] rtol=3e-10
    end
    @test F.mu==compact.mu==y.mu==x.mu
    @test profile≈y.profile rtol=3e-10
    for k in (:I,:wn,:wp,:width,:rP,:dU,:mean)
        @test score.metrics[k]==m[k]
        @test m[k]≈y.metrics[k] rtol=2e-13
        @test raw[k]≈y.metrics[k] rtol=3e-10
    end

    # Независимые вариации n и p меняют и дисперсию на обоих торцах.
    dn = [.002+.00067sin(.14*e+.6i-.3k) for i in 1:nz,e in 1:ne,k in 1:nk]
    dp = [-.0024+.0013cos(.31*e-.4i+.5k) for i in 1:nz,e in 1:ne,k in 1:nk]
    v = (;n=dn,p=dp,U=[.0015,-.002,.007])
    a = LT._modular_diagonal_tangent(q,x,v)
    kinetic = LT._modular_diagonal_tangent_green(q,x,v)
    metric = LT._modular_newton_metric(q,x,F)
    pack(w) = LT._modular_newton_pack(metric,w)
    B = [pack(v)-pack(a);a.I]
    function shifted(t)
        z = (;n=x.n+t*v.n,p=x.p+t*v.p,U=x.U+t*v.U,x.mu)
        @test min(minimum(z.n),minimum(z.p))>0
        f = measured(q,z)
        return (;f...,B=residual(q,metric.scales,z,f))
    end
    h = 2.0^-8
    plus,minus,half,back = shifted(h),shifted(-h),shifted(h/2),shifted(-h/2)
    for (k,expected) in pairs((;a...,kinetic...,B))
        coarse = (plus[k]-minus[k])/(2h)
        fine = (half[k]-back[k])/h
        # Как в проверке компактного Jv, учитываем вычитание двух откликов.
        @test norm((4fine-coarse)/3-expected)<=3e-8*norm(expected)+2e-10*norm(plus[k])
    end
    @test x==saved

    @testset "Односторонняя производная после ограничения знака" begin
        z = deepcopy(x)
        j = CartesianIndex(2,cld(ne,2),1)
        z.n[j] = 0.
        f0 = measured(q,z)
        # При dn<0, dp=−dn до проекции Γ сохраняется. Внешнее направление
        # после проекции имеет dn=0, dp>0 и уже меняет Γ.
        u = (;n=zero(n),p=zero(p),U=zeros(nz))
        u.n[j],u.p[j] = -.002,.002
        right = (;u...,n=zero(n))
        outward = (;u...,p=zero(p))
        flat,clip = LT._modular_newton_trial(z,outward,h)
        @test flat==z && clip.clipped==1
        @test !iszero(LT._modular_diagonal_tangent(q,z,outward).n)
        free = LT._modular_diagonal_tangent(q,z,u)
        projected = LT._modular_diagonal_tangent(q,z,right)
        @test free.I<0 && !isapprox(free.n,projected.n)
        function forward(t)
            probe,info = LT._modular_newton_trial(z,u,t)
            @test info.clipped==1 && info.clip_max==t*abs(u.n[j])
            @test probe.n==z.n && probe.p==z.p+t*right.p
            return measured(q,probe)
        end
        full,mid,quarter = forward(h),forward(h/2),forward(h/4)
        for k in keys(projected)
            # Элиминация членов порядка h и h² по трём правым разностям.
            slope = (32*(quarter[k]-f0[k])-12*(mid[k]-f0[k])+(full[k]-f0[k]))/(3h)
            @test norm(slope-projected[k])<=3e-8*norm(projected[k])+2e-10*norm(f0[k])
        end
    end
end
end
