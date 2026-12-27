module LinkedModularPreparationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Синтетическая задача, не подбор параметров прибора. В M5 донорный
# профиль задаёт цель и правую часть Пуассона, а примеси ещё выключены.
# Это позволяет задать заранее известный корень на фиксированном спектре.
const tol = 3.e-10
function problem(c,shift;target=nothing)
    (;phys,s,n,g) = c
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(c.phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    profiles = build_profiles(phys,n,s,g)
    model = LT.linked_modular_model(:M5)
    return LT.linked_modular_problem(phys,n,s,g,profiles,model;shift,periods=3,
        backend=:band,max_bytes=2^26,workers=1,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function initial(q)
    x = LT.linked_modular_seed(q;width=.08,mu=.071,potential=[.017,-.003,-.013])
    # Изменяем обе кинетики независимо, сохраняя положительность.
    for e in 1:q.op.ne, k in 1:q.op.nk
        u = [cis(.17*e),.7+.3im*k,.12sin(.35*e-k)]
        v = [.45k,.3im,cis(.23*e)]
        x.n[:,:,e,k] .+= .02 .* (u*u')
        x.p[:,:,e,k] .+= .03 .* (v*v')
    end
    return x
end

fermi(E,mu,kT) = inv(1+exp((E-mu)/kT))

# Полная матрица каждой независимой цепи в физической сетке. Задаём
# энергию каждого периода явно, без переносов Solver и полосной прогонки.
# Третья кинетика нужна для направления заполнения из свободных состояний.
@views function dense_response(q,x)
    (;op,line,pad) = q
    (;nz,ne,nk,en,step,kT) = op
    (;shift,h,voltage) = line
    geom = first(line.spaces).geometry
    width = x.n+x.p
    S = zeros(ComplexF64,nz,nz,ne+2pad,nk)
    LT._bdd_cell_segment!(S,width,-pad,0.,1)
    S[:,:,pad+1:pad+ne,:] .-= .5im .* width
    A,L,P,D = ntuple(_->zero(width),4)
    d = iszero(shift) ? ne : abs(shift)
    for k in 1:nk, start in 1:d
        indices = collect(start:d:ne)
        shift<0 && reverse!(indices)
        count = length(indices)+2h
        size_full = nz*count
        B,N,H,T = ntuple(_->zeros(ComplexF64,size_full,size_full),4)
        diagonal = geom.diagonal[:,k] .+ x.U .+ voltage .* (.5 .- geom.x)
        cell = Matrix(SymTridiagonal(diagonal,geom.links))
        for j in 1:count
            rows = (j-1)*nz+1:j*nz
            e = first(indices)+(j-1-h)*shift
            E = first(en)+(e-1)*step
            B[rows,rows] .= E*I-cell-S[:,:,e+pad,k]
            if j>1
                i = first(rows)
                B[i,i-1] = B[i-1,i] = -geom.hop
            end
            if 1<=e<=ne
                N[rows,rows] .= x.n[:,:,e,k]
                H[rows,rows] .= x.p[:,:,e,k]
                T[rows,rows] .= fermi(E,x.mu,kT) .* x.p[:,:,e,k]
            end
        end
        B[1,1] -= geom.left
        B[end,end] -= geom.right
        G = inv(B)
        X,Y,Z = map(R->G*R*G',(N,H,T))
        for (j,e) in enumerate(indices)
            rows = (j+h-1)*nz+1:(j+h)*nz
            R = G[rows,rows]
            A[:,:,e,k] .= im .* (R-R')
            for (dest,src) in ((L,X),(P,Y),(D,Z))
                M = src[rows,rows]
                dest[:,:,e,k] .= (M+M')/2
            end
        end
    end
    @test A≈L+P rtol=tol
    return (;A,L,P,D)
end

# Абсолютный профиль на период, без деления на целевое число.
function sheet(q,L)
    (;op,units) = q
    return [units.spin*op.step/(2π)*sum(op.wk[k]*real(L[i,i,e,k])
        for e in 1:op.ne,k in 1:op.nk) for i in 1:op.nz]
end

# Независимый контроль по потоку на физических гранях, включая шов.
function check_fresh(q,x,y,m,L,P)
    source = LT.linked_modular_scatter(q.op,L,P;channels=false)
    @test y.n≈source.n rtol=tol
    @test y.p≈source.p rtol=tol
    (;scales,profiles,grids) = q.el
    dz = grids.wˣ
    rhs = scales.λ_P .* (sheet(q,L) .- dz .* profiles.Nᴰ)
    K = zeros(q.op.nz,q.op.nz)
    for i in eachindex(dz)
        j = mod1(i+1,length(dz))
        conductance = 2/(dz[i]/profiles.εᵣ[i]+dz[j]/profiles.εᵣ[j])
        K[i,i] += conductance
        K[j,j] += conductance
        K[i,j] -= conductance
        K[j,i] -= conductance
    end
    @test norm(K*y.U-rhs)<=tol*norm(rhs)
    @test abs(dot(dz,y.U))<=tol*norm(dz)*norm(y.U)
    # Невязка должна относиться к входному, а не только что найденному U.
    residual = norm((K*x.U-rhs)./dz)/(norm(rhs./dz)+scales.λ_P*1e-14)
    @test m.rP≈residual rtol=tol
    @test m.dU≈norm(y.U-x.U,Inf) rtol=tol
end

@testset "Подготовка на замороженной ширине" begin
    c = joint_grid()
    @testset "Известное тепловое число и восстановление KMS" begin
        base = problem(c,0)
        x = initial(base)
        saved = deepcopy(x)
        (;A) = dense_response(base,x)
        mu = .1247
        f = reshape(fermi.(base.op.en,mu,base.op.kT),1,1,:,1)
        L,P = f.*A,(1 .- f).*A
        target = sum(sheet(base,L))
        q = problem(c,0;target)
        y,m = LT._modular_thermal(q,x)
        @test x==saved
        @test y.mu≈mu atol=tol
        @test m.I≈1. atol=tol
        @test m.dmu≈abs(mu-x.mu) atol=tol
        @test (1 .- f).*y.n≈f.*y.p rtol=tol
        check_fresh(q,x,y,m,L,P)
        # Смена разделения входной ширины при нулевом поле не меняет корень.
        swapped = (;n=x.p,p=x.n,x.U,mu=-.17)
        z,_ = LT._modular_thermal(q,swapped)
        @test z.mu≈y.mu atol=tol
        @test z.n≈y.n rtol=tol
        @test z.p≈y.p rtol=tol
        @test z.U≈y.U rtol=tol
        # После смешивания именно новая ширина разделяется по найденному μ.
        blend = .37
        trial,_,_ = LT._modular_trial(q,x,y,nothing,blend,true)
        width = (1-blend).*(x.n+x.p) .+ blend.*(y.n+y.p)
        @test trial.n≈f.*width rtol=tol
        @test trial.p≈(1 .- f).*width rtol=tol
        @test trial.U ≈ (1-blend) .* x.U .+ blend .* y.U rtol=tol
        @test trial.mu==y.mu
        too_many = problem(c,0;target=1.1sum(sheet(base,A)))
        @test_throws ArgumentError LT._modular_thermal(too_many,x)
        @test_throws ArgumentError LT._modular_charge_trial(q,x)
    end

    @testset "Направление коррекции при сдвиге $shift" for shift in (-9,9)
        base = problem(c,shift)
        x = initial(base)
        saved = deepcopy(x)
        (;A,L,P,D) = dense_response(base,x)
        before,delta = sum(sheet(base,L)),sum(sheet(base,D))
        @test before>0 && delta>0
        # Ферми-вес ставится на входе в каждом периоде. Вынесение его
        # после решения на центральный блок было бы другой коррекцией.
        f = reshape(fermi.(base.op.en,x.mu,base.op.kT),1,1,:,1)
        @test norm(D-f.*P)>tol*norm(D)
        for amount in (.24,-.43,0.)
            target = amount>=0 ? before*(1-amount) : before-amount*delta
            q = problem(c,shift;target)
            y,m = LT._modular_charge_trial(q,x)
            @test x==saved && y.mu==x.mu
            @test m.I≈before/target atol=tol
            @test m.after≈1. atol=tol
            @test m.amount≈amount atol=tol
            # При избытке убирается часть всех занятых источников.
            # При дефиците добавляется доля фермиевской части незанятых.
            change = amount>=0 ? -amount.*L : -amount.*D
            corrected,empty = L+change,P-change
            @test corrected+empty≈A rtol=tol
            check_fresh(q,x,y,m,corrected,empty)
            trial,_,_ = LT._modular_trial(q,x,y,nothing,.4,false)
            @test trial.n ≈ .6 .* x.n .+ .4 .* y.n rtol=tol
            @test trial.p ≈ .6 .* x.p .+ .4 .* y.p rtol=tol
            @test trial.mu==x.mu
        end
        unavailable = problem(c,shift;target=before+1.2delta)
        @test_throws ArgumentError LT._modular_charge_trial(unavailable,x)
        capacity = sum(sheet(base,P-D))
        extended = problem(c,shift;target=before+delta+.13capacity)
        y,m = LT._modular_charge_trial(extended,x;extend=true)
        @test m.amount==-1. && y.mu==x.mu
        @test m.extension≈.13 atol=tol
        @test m.after≈1. atol=tol
        check_fresh(extended,x,y,m,L+D+0.13 .* (P-D),0.87 .* (P-D))
        impossible = problem(c,shift;target=before+delta+1.1capacity)
        @test_throws ArgumentError LT._modular_charge_trial(impossible,x;extend=true)
        raw = LT.linked_modular_iterate(extended,x;prepare=:transfer,steps=1,free=2)
        @test raw.preparation[1].metrics.extension≈.13 atol=tol
        @test length(raw.checks)==2 && all(row->row.mu==x.mu,raw.checks)
        @test_throws ArgumentError LT._modular_thermal(base,x)
        @test x==saved
    end
end
end
