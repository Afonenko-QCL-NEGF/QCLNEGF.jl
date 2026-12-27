module LinkedModularDiagonalTangentTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture(c,shift;id=:M5,dispersion=:causal)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=5,workers=2,max_bytes=2^26,backend=:band,dispersion,
        la_options=(;cutoff=3.5u"meV",order=20,phase_limit=6.,nangle=8))
end

function directions(q)
    (;nz,ne,nk) = q.op
    n = [.029+.0006i+.003sin(.21*e+.17k) for i in 1:nz,e in 1:ne,k in 1:nk]
    p = [.044+.001k+.002cos(.11*e+.27i) for i in 1:nz,e in 1:ne,k in 1:nk]
    x = (;n,p,U=[.006,-.013,.003],mu=.019)
    dn = [.002+.00067sin(.14*e+.6i-.3k) for i in 1:nz,e in 1:ne,k in 1:nk]
    dp = [-.0024+.0013cos(.31*e-.4i+.5k) for i in 1:nz,e in 1:ne,k in 1:nk]
    fixed = (;n=dn,p=-dn,U=zeros(nz))
    general = (;n=dn,p=dp,U=[.0015,-.002,.007])
    return x,fixed,general
end

function raw(q,x,v,h)
    y = (;n=x.n+h*v.n,p=x.p+h*v.p,U=x.U+h*v.U,x.mu)
    fresh,m = LT._modular_damped(q,y,y.n)
    # _modular_damped возвращает только интеграл профиля.
    sigma = LT._modular_prepare_sigma(q,y)
    data = LT._modular_diagonal_green(q,sigma,y.n,y.p,y.U)
    profile = LT._modular_charge(q,data.L)
    return (;fresh.n,fresh.p,fresh.U,profile,m.I)
end

function check_difference(q,x,v)
    initial = deepcopy((x,v))
    y = LT._modular_diagonal_tangent(q,x,v)
    @test keys(y)==(:n,:p,:U,:profile,:I)
    @test y.I==sum(y.profile)
    @test (x,v)==initial
    h = 2.0^-8
    a,b = raw(q,x,v,h),raw(q,x,v,-h)
    c,d = raw(q,x,v,h/2),raw(q,x,v,-h/2)
    for k in keys(y)
        coarse = (a[k]-b[k])/(2h)
        fine = (c[k]-d[k])/h
        est = (4fine-coarse)/3
        # Учитываем округление при вычитании полных выходов шага.
        @test norm(est-y[k])<=3e-8*norm(y[k])+2e-10*norm(a[k])
    end
    # Вариация нулевой моды плотности не входит в потенциал.
    (;profiles,grids,scales) = q.el
    w = grids.wˣ
    L = LT.RefOps.build_poisson_matrix(profiles,grids)
    rho = scales.λ_P*q.units.target_dimless .* (y.profile./w)
    @test norm(L*y.U-(rho .- dot(w,rho)/sum(w)))<=2e-11*norm(rho)
    @test abs(dot(w,y.U))<=2e-12*norm(w)*norm(y.U)
    return y
end

# Прямая дисперсия через аналитические интегралы всех исходных ячеек.
# За окном у Γ нет скачка. В усечённом варианте там нет и дисперсии.
function cauchy(q,x,i,e,k)
    1-q.pad<=e<=q.op.ne+q.pad || return 0.0im
    s = 0.0im
    for j in 1:q.op.ne
        m = e-j
        c = iszero(m) ? -.5im : log(abs((m+.5)/(m-.5)))/(2π)
        s += c*(x.n[i,j,k]+x.p[i,j,k])
    end
    return s
end

# Полная матрица открытой цепи в физических координатах. Индексы
# строятся от первого рабочего узла, без _modular_class и рекурсии торцов.
# Для Z=E-H-Σ имеем dG=G(dU+dΣ)G и три слагаемых у d(G n G†).
function dense(q,x,v)
    (;nz,ne,nk,en) = q.op
    (;shift,h,voltage) = q.line
    g = first(q.line.spaces).geometry
    stride = iszero(shift) ? ne : abs(shift)
    L,P = zero(x.n),zero(x.p)
    for k in 1:nk, start in 1:stride
        rows = collect(start:stride:ne)
        shift<0 && reverse!(rows)
        count = length(rows)+2h
        len = count*nz
        Z = zeros(ComplexF64,len,len)
        dH = zeros(ComplexF64,len)
        n,p,dn,dp = ntuple(_->zeros(len),4)
        for j in 1:count, i in 1:nz
            row = (j-1)*nz+i
            e = first(rows)+(j-1-h)*shift
            E = en[first(rows)]+(j-1-h)*voltage
            Z[row,row] = E-g.diagonal[i,k]-x.U[i]-voltage*(.5-g.x[i])-cauchy(q,x,i,e,k)
            if row<len
                Z[row,row+1] = Z[row+1,row] = -(i==nz ? g.hop : g.links[i])
            end
            dH[row] = v.U[i]+cauchy(q,v,i,e,k)
            if 1<=e<=ne
                n[row],p[row] = x.n[i,e,k],x.p[i,e,k]
                dn[row],dp[row] = v.n[i,e,k],v.p[i,e,k]
            end
        end
        Z[1,1] -= g.left
        Z[end,end] -= g.right
        G = inv(Z)
        dG = G*Diagonal(dH)*G
        for (out,b,db) in ((L,n,dn),(P,p,dp))
            term = dG*Diagonal(b)*G'
            dy = real.(diag(term+term'+G*Diagonal(db)*G'))
            for (j,e) in enumerate(rows), i in 1:nz
                out[i,e,k] = dy[(j-1+h)*nz+i]
            end
        end
    end
    return (;L,P)
end

@testset "Якобиан сырого диагонального шага на общей дискретизации" begin
    c = joint_grid()
    for (shift,id,dispersion) in ((0,:M3,:causal),(8,:M5,:causal),
            (-8,:M8,:causal),(-8,:M5,:truncated))
        q = fixture(c,shift;id,dispersion)
        x,fixed,v = directions(q)
        a = check_difference(q,x,fixed)
        b = check_difference(q,x,v)
        @test !iszero(b.U) && !iszero(b.I)
        # При dn=-dp и dU=0 меняются обе кинетики при том же Gᴿ.
        S = LT._modular_prepare_sigma(q,x)
        linear = LT._modular_diagonal_green(q,S,fixed.n,fixed.p,x.U)
        first_order = LT._modular_diagonal_tangent_green(q,x,fixed)
        @test first_order.L≈linear.L rtol=2e-12
        @test first_order.P≈linear.P rtol=2e-12
        @test iszero(first_order.L+first_order.P)
        @test a.profile≈LT._modular_charge(q,linear.L) rtol=2e-12
        # Для произвольной пары проверяем внешние периоды и знак dΣ
        # через независимое обращение, включая крайние узлы обоих знаков.
        expected = dense(q,x,v)
        actual = LT._modular_diagonal_tangent_green(q,x,v)
        for k in (:L,:P)
            @test actual[k]≈expected[k] rtol=3e-10
            @test actual[k][:,[1,end],:]≈expected[k][:,[1,end],:] rtol=3e-10
        end
    end
end

@testset "Независимые входы, нулевое направление и отказы" begin
    q = fixture(joint_grid(),-8)
    x,_,v = directions(q)
    tangent = LT._modular_diagonal_tangent
    z = (;n=zero(v.n),p=zero(v.p),U=zero(v.U))
    @test all(iszero,tangent(q,x,z))
    full = tangent(q,x,v)
    @test tangent(q,x,(;v...,mu=7.))==full
    parts = (tangent(q,x,(;z...,v.n)),tangent(q,x,(;z...,v.p)),tangent(q,x,(;z...,v.U)))
    for k in keys(full)
        @test norm(sum(y->y[k],parts)-full[k])<=2e-11*sum(y->norm(y[k]),parts)
    end
    @test_throws ArgumentError tangent((;q...,max_bytes=1),x,v)
    @test_throws ArgumentError tangent(q,(;x...,n=-x.n),v)
    @test_throws ArgumentError tangent(q,x,(;n=v.n,p=v.p))
    @test_throws DimensionMismatch tangent(q,x,(;v...,U=v.U[1:2]))
    @test_throws DimensionMismatch tangent(q,x,(;v...,p=v.p[:,2:end,:]))
    bad = copy(v.n)
    bad[1,1,1] = NaN
    @test_throws ArgumentError tangent(q,x,(;v...,n=bad))
    @test_throws ArgumentError LT._modular_diagonal_sigma(v.n,v.p)
    @test_throws ArgumentError LT._modular_diagonal_sigma(bad,v.p;signed=true)
end

@testset "Полюс полуцепи и производная конечного двухузлового отклика" begin
    J = LT._ModularDiagonalJet
    free = LT._MODULAR_DIAGONAL_FREE
    t = -.21
    a = ComplexF64[0.,.35+.051im]
    da = ComplexF64[.01+.003im,-.02-.005im]
    n,p = [.035,.014],[.021,.067]
    dn,dp = [.005,-.002],[-.001,.004]
    surface(i) = LT._modular_diagonal_extend(free,J(a[i],da[i]),0.,
        J(n[i],dn[i]),J(p[i],dp[i]))
    left,right = surface(1),surface(2)
    @test iszero(left.value.v)
    dl,dpair = LT._modular_diagonal_join(left,right,t^2)
    G = inv(ComplexF64[a[1] -t; -t a[2]])
    dG = -G*Diagonal(da)*G
    for (answer,b,db) in ((dl,n,dn),(dpair,p,dp))
        y = dG*Diagonal(b)*G'
        @test answer≈real((y+y'+G*Diagonal(db)*G')[1,1]) rtol=2e-12
    end
end
end
