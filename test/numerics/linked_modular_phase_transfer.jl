module LinkedModularPhaseTransferTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(id,shift)
    cells = [1,1,1]
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    model = LT.linked_modular_model(id)
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;
        shift,periods=3,workers=1,max_bytes=2^28,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    return q
end

function sources(q)
    (;nz,ne,nk) = q.op
    n = zeros(ComplexF64,nz,nz,ne,nk)
    p = zero(n)
    for k in 1:nk,e in 1:ne,i in 1:nz
        n[i,i,e,k] = (32+3i+e+5k)/1024
        p[i,i,e,k] = (65+i+2*e+3k)/1024
    end
    # Для ветвей с копированием существенно и сохранение знака нуля.
    n[2,1,1,1] = complex(-0.,0.)
    p[1,2,1,1] = complex(0.,-0.)
    return (;n,p,U=[.017,-.003,-.014],mu=.031)
end

function repeated_mean(A,s)
    nz,_,ne,nk = size(A)
    m = sum(reshape(A,nz,nz,s,ne÷s,nk);dims=3) ./ s
    return reshape(repeat(m;inner=(1,1,s,1,1)),size(A))
end

function relative(A,B,w)
    total(X) = sum(w[k]*norm(X[:,:,:,k])^2 for k in eachindex(w))
    return sqrt(total(A-B)/max(total(A),total(B),floatmin(Float64)))
end

const transfer = LT.linked_modular_phase_start
const modes = (:resolved,:mean,:mean_n,:mean_p)

@testset "Перенос свежих n,p на прежних осях и с прежним U" begin
    for (id,shift,s) in ((:M3,-4,3),(:M5,4,5),(:M8,1,3))
        q = LT.linked_modular_offgrid(problem(id,shift),s)
        x = sources(q)
        saved = deepcopy(x)
        n0,p0 = repeated_mean(x.n,s),repeated_mean(x.p,s)
        for mode in modes
            (;state,changes) = transfer(q,x;mode)
            use_n = mode in (:mean,:mean_n)
            use_p = mode in (:mean,:mean_p)
            @test state.n==(use_n ? n0 : x.n)
            @test state.p==(use_p ? p0 : x.p)
            @test use_n || isequal(state.n,x.n)
            @test use_p || isequal(state.p,x.p)
            @test isequal(state.U,x.U) && isequal(state.mu,x.mu)
            @test keys(changes)==(:n,:p,:width)
            @test changes.n≈relative(x.n,state.n,q.op.wk) rtol=2.e-13
            @test changes.p≈relative(x.p,state.p,q.op.wk) rtol=2.e-13
            @test changes.width≈relative(x.n+x.p,state.n+state.p,q.op.wk) rtol=2.e-13
            @test (changes.n>0)==use_n && (changes.p>0)==use_p
            @test (changes.width>0)==(mode!==:resolved)
            for (A,B) in ((x.n,state.n),(x.p,state.p),(x.n+x.p,state.n+state.p))
                @test repeated_mean(A,s)==repeated_mean(B,s)
            end
            state.n[1] = 100
            state.p[1] = 200
            state.U[1] = -1.
            @test isequal(x,saved)
        end
    end
end

# Прямая первообразная кусочно-постоянной Γ. Ветвь с +i0 даёт скачок
# −iΓ/2 на своём интервале и ненулевую эрмитову часть в обоих хвостах.
# Индекс e отсчитываем в исходных шагах, поэтому ΔE сокращается.
function direct_sigma(x,pad,phase)
    nz,_,ne,nk = size(x.n)
    width = x.n+x.p
    result = zeros(ComplexF64,nz,nz,ne+2pad,nk)
    for e in 1-pad:ne+pad,j in 1:ne
        d = (e-j)+phase
        c = (log(complex(d+.5,0.))-log(complex(d-.5,0.)))/(2π)
        for k in 1:nk,i in 1:nz
            result[i,i,e+pad,k] += c*width[i,i,j,k]
        end
    end
    return result
end

@testset "Единая дисперсия всех фаз и обе внешние полосы" begin
    for (id,shift,s) in ((:M5,4,3),(:M8,-4,5))
        base = problem(id,shift)
        q = LT.linked_modular_offgrid(base,s)
        old = sources(base)
        expand(A) = repeat(A;inner=(1,1,s,1))
        flat = (;n=expand(old.n),p=expand(old.p),old.U,old.mu)
        start = transfer(q,flat;mode=:mean)
        @test start.state==flat
        @test all(iszero,start.changes)
        S = LT.linked_modular_sigma(flat.n,flat.p;pad=q.pad)
        r = LT.linked_modular_step(q,start.state;check_pairs=true)
        for j in 1:s
            phase = (j-s÷2-1)/s
            reference = direct_sigma(old,base.pad,phase)
            @test S[:,:,j:s:end,:]≈reference rtol=2.e-12
            for edge in (1:base.pad,size(reference,3)-base.pad+1:size(reference,3))
                tail = S[:,:,j:s:end,:][:,:,edge,:]
                @test iszero(imag.(tail)) && !iszero(tail)
                @test tail≈reference[:,:,edge,:] rtol=2.e-12
            end
            direct = LT.linked_modular_cell_phase(base,old,phase;balance=true)
            for key in (:G,:L,:P)
                @test r.data[key][:,:,j:s:end,:]≈direct[key] rtol=2.e-10
            end
            @test r.data.face_current[:,j:s:end,:]≈direct.face_current rtol=2.e-10 atol=2.e-11
        end

        # Входом всех четырёх вариантов служит одна реальная свежая
        # пара. На первом шаге U неизменен, по новой Γ нужна своя Σ.
        fresh = r.fresh
        parent = LT.linked_modular_step(q,fresh;check_pairs=true)
        for mode in modes
            next = transfer(q,fresh;mode).state
            @test next.U==fresh.U && next.mu==fresh.mu
            @test next.n≈(mode in (:mean,:mean_n) ? repeated_mean(fresh.n,s) : fresh.n)
            @test next.p≈(mode in (:mean,:mean_p) ? repeated_mean(fresh.p,s) : fresh.p)
            reply = LT.linked_modular_step(q,next;check_pairs=true)
            if mode===:resolved
                @test reply.data.G≈parent.data.G rtol=2.e-12
                @test reply.data.L≈parent.data.L rtol=2.e-12
                @test reply.data.P≈parent.data.P rtol=2.e-12
                @test reply.moments.current≈parent.moments.current rtol=2.e-12
                @test reply.profile≈parent.profile rtol=2.e-12
                @test reply.fresh.U≈parent.fresh.U rtol=2.e-12
                @test reply.fresh.n≈parent.fresh.n rtol=2.e-12
                @test reply.fresh.p≈parent.fresh.p rtol=2.e-12
            else
                # Прямая сверка по новой Γ на общей оси, включая хвосты.
                sigma = direct_sigma(next,q.pad,0.)
                @test LT.linked_modular_sigma(next.n,next.p;pad=q.pad)≈sigma rtol=2.e-12
                direct = LT.linked_modular_green(q.line,next.U,sigma,next.n,next.p;balance=true)
                for key in (:G,:L,:P)
                    @test reply.data[key]≈direct[key] rtol=2.e-10
                end
            end
        end
    end
end

@testset "Перестановка при прежних суммах и центре" begin
    q = LT.linked_modular_offgrid(problem(:M5,4),3)
    x = sources(q)
    y = deepcopy(x)
    a,b = x.n[1,1,1,1],x.n[1,1,3,1]
    y.n[1,1,1,1],y.n[1,1,3,1] = b,a
    @test transfer(q,x;mode=:mean).state==transfer(q,y;mode=:mean).state
    @test transfer(q,x;mode=:mean_n).state==transfer(q,y;mode=:mean_n).state
    for mode in (:resolved,:mean_p)
        v = transfer(q,x;mode).state
        w = transfer(q,y;mode).state
        @test v.n!=w.n && v.p==w.p && v.n[:,:,2:3:end,:]==w.n[:,:,2:3:end,:]
        S = LT.linked_modular_sigma(v.n,v.p;pad=q.pad)
        T = LT.linked_modular_sigma(w.n,w.p;pad=q.pad)
        @test T[1,1,q.pad+2,1]-S[1,1,q.pad+2,1]≈(b-a)*log(3)/π rtol=2.e-12
        G = LT.linked_modular_step(q,v;check_pairs=true).data.G
        H = LT.linked_modular_step(q,w;check_pairs=true).data.G
        @test norm(G[:,:,2,1]-H[:,:,2,1])>0
        @test G[:,:,:,2]≈H[:,:,:,2] rtol=2.e-12
    end
end

@testset "До переноса проверяются подузлы, знаки, швы и бюджет" begin
    base = problem(:M5,4)
    q = LT.linked_modular_offgrid(base,3)
    x = sources(q)
    (;nz,ne,nk) = q.op
    budget = q.storage.required_bytes+LT.linked_modular_phase_plan(nz,ne,nk,3).extra_bytes
    @test transfer((;q...,max_bytes=budget),x;mode=:resolved).state==x
    @test_throws ArgumentError transfer((;q...,max_bytes=budget-1),x;mode=:mean)
    @test_throws ArgumentError transfer(base,sources(base);mode=:resolved)
    @test_throws ArgumentError transfer(q,x;mode=:unknown)
    @test_throws ArgumentError transfer(q,(;x...,mu=Inf);mode=:mean)
    @test_throws ArgumentError transfer(q,(;x...,U=fill(NaN,nz));mode=:mean)
    @test_throws ArgumentError transfer(q,(;x...,n=x.n[:,:,1:3:end,:]);mode=:mean)
    @test_throws ArgumentError transfer(q,(;x...,p=x.p[:,:,:,1:1]);mode=:resolved)
    for (i,j,v) in ((1,1,-1.e-30),(1,1,1.e-15im),(1,1,NaN),(1,2,1.e-30),(1,1,Inf))
        y = deepcopy(x)
        y.p[i,j,1,1] = v
        @test_throws ArgumentError transfer(q,y;mode=:mean_p)
    end
    y = deepcopy(x)
    y.n[1] = y.p[1] = floatmax(Float64)
    @test_throws ArgumentError transfer(q,y;mode=:resolved)
    empty_pair = (;x...,n=zero(x.n),p=zero(x.p))
    @test all(iszero,transfer(q,empty_pair;mode=:mean).changes)

    for bad in ((;q...,dispersion=:truncated),(;q...,pad=q.pad+1),
                (;q...,model=LT.linked_modular_model(:M9)),
                (;q...,offgrid=(;q.offgrid...,factor=2)),
                (;q...,offgrid=(;q.offgrid...,shift=-base.line.shift)),
                (;q...,line=(;q.line...,backend=:direct)),
                (;q...,line=(;q.line...,shift=0)),
                (;q...,line=(;q.line...,z=reverse(q.line.z))))
        @test_throws ArgumentError transfer(bad,x;mode=:resolved)
    end
    bad = deepcopy(q)
    bad.el.grids.wᴱ[1] *= 2
    @test_throws ArgumentError transfer(bad,x;mode=:resolved)
    bad = deepcopy(q)
    bad.el.grids.trusted_energy[1] = !bad.el.grids.trusted_energy[1]
    @test_throws ArgumentError transfer(bad,x;mode=:resolved)
    bad = deepcopy(q)
    bad.op.en[1] += .1*bad.op.step
    @test_throws ArgumentError transfer(bad,x;mode=:resolved)
    for channel in (:LO,:acoustic)
        bad = deepcopy(q)
        term = only(t for t in bad.op.terms if t.channel===channel)
        term.shifts[end] += 1
        @test_throws ArgumentError transfer(bad,x;mode=:mean)
    end
    # Компенсация между ячейками не считается сохранением интеграла.
    u = ones(nz,ne,nk)
    v = copy(u)
    v[1,1,1] += .5
    v[1,4,1] -= .5
    @test sum(u)==sum(v)
    @test_throws ArgumentError LT._modular_phase_change(u,v,q.op.wk,3)
end

end
