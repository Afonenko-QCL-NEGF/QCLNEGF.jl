module LinkedModularOffgridLineTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    geo,_ = LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    return LT.linked_bdd_chain(phys,n,s,g,profiles,geo;periods=3)
end

# ΔE=15/128 в E₀ и грани всех подъячеек точно представимы для s=3,5.
# Ось строим от нижней грани, не от центра родительской ячейки.
const step = 15/128
const centres = collect(-2:4).*step
subcells(s) = [first(centres)-step/2+(j-.5)*(step/s) for j in 1:s*length(centres)]

function sources(chain,s,pad)
    nz,nk = size(chain.diagonal)
    U = collect(range(-.016,.031;length=nz))
    n = zeros(ComplexF64,nz,nz,s*length(centres),nk)
    p = similar(n)
    for k in 1:nk,e in axes(n,3)
        a = [.033cis(.7i+.13*e)+.006k for i in 1:nz]
        b = [.023cis(.2i-.4*e)-.004im*k for i in 1:nz]
        n[:,:,e,k] .= a*a'+(.026+.001*e+.005k)*I
        p[:,:,e,k] .= b*b'+(.084-.001*e+.003k)*I
    end
    # Общая свёртка на уточнённой оси. Пофазная опора использует
    # готовые срезы Σ, включая дальние строки за обеими границами.
    sigma = LT.linked_modular_sigma(n,p;pad=s*pad)
    return (;U,sigma,n,p)
end

function check_shape(original,fine,s,en)
    (;nz,nk,M) = original
    @test fine.spaces===original.spaces && fine.counts===original.counts
    @test fine.N==s*original.N && fine.M==s*M && fine.margin==s*original.margin
    @test fine.d==s*original.d && fine.shift==s*original.shift
    @test fine.step==original.step/s && fine.voltage==original.voltage
    @test fine.z[1+s÷2:s:end]==original.z
    @test fine.z[fine.margin+1:end-fine.margin]==en
    @test fine.margin>0 || fine.z===en
    @test first(fine.z)-fine.step/2==first(original.z)-original.step/2
    @test last(fine.z)+fine.step/2==last(original.z)+original.step/2
    @test fine.h==original.h && fine.slots==original.slots && fine.backend===original.backend
    @test fine.required_bytes-original.required_bytes==
        (s-1)*M*(48nz^2*nk+8nk*(4nz+7)+32)
    for lane in 1:original.d,r in 1:s
        coarse = LT._modular_class(M,original.shift,lane)
        moved = LT._modular_class(fine.M,fine.shift,(lane-1)*s+r)
        @test moved.centres==coarse.centres
        @test moved.origin==(coarse.origin-1)*s+r
    end
end

function compare(chain,modes,shift,s,margin)
    en = subcells(s)
    pad = margin+abs(shift)*(chain.periods÷2)
    src = sources(chain,s,pad)
    (;U,sigma,n,p) = src
    saved = deepcopy((src,en))
    # При фиксированной Σ каждая фаза имеет собственную полную
    # цепь в исходных единицах шага и сдвига, с новым QR для Ванье.
    ref = map(1:s) do r
        nodes = centres .+ (r-1-s÷2)*(step/s)
        line = LT.linked_modular_line(chain,nodes,step,shift;modes,margin,backend=:direct)
        @test line.z==[first(nodes)+(i-1)*step for i in 1-margin:length(nodes)+margin]
        LT.linked_modular_green(line,U,sigma[:,:,r:s:end,:],
            n[:,:,r:s:end,:],p[:,:,r:s:end,:];balance=true)
    end
    for backend in (:band,:direct)
        parent = LT.linked_modular_line(chain,centres,step,shift;modes,margin,backend,workers=2)
        initial = deepcopy(parent)
        fine = LT._modular_offgrid_line(parent,s,en)
        check_shape(parent,fine,s,en)
        y = LT.linked_modular_green(fine,U,sigma,n,p;balance=true)
        @test maximum(y.residual)<1.e-9
        for r in 1:s
            @test maximum(ref[r].residual)<1.e-9
            for key in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
                data = y[key]
                part = selectdim(data,ndims(data)-1,r:s:fine.M)
                @test part ≈ ref[r][key] rtol=2e-9 atol=2e-10
            end
        end
        @test isequal(parent,initial) && isequal((src,en),saved)
    end
end

@testset "Подцентры на всех фазах совпадают с независимыми цепями" begin
    chain = fixture()
    for modes in (0,5,8), shift in (-2,0,2)
        compare(chain,modes,shift,shift<0 ? 5 : 3,0)
    end
    # Измеряемая кайма и дополнительная полоса дисперсии независимы.
    compare(chain,0,-2,3,1)
    compare(chain,5,2,5,1)
end


@testset "Крайние партнёры общих торцов и отсутствие внешней инжекции" begin
    chain = fixture()
    s = 3
    for shift in (-2,2)
        original = LT.linked_modular_line(chain,centres,step,shift)
        q = LT._modular_offgrid_line(original,s,subcells(s))
        pad = abs(q.shift)*q.h
        (;sigma,n,p) = sources(chain,s,pad÷s)
        for e in (1,q.N)
            lane = mod1(e,q.d)
            c = LT._modular_class(q.M,q.shift,lane)
            space = only(x for x in q.spaces if x.periods==length(c.centres)+2q.h)
            edge = (e==1)==(shift>0) ? 1 : space.periods
            j = e==1 ? 1 : q.N+2pad
            @test c.origin+space.offsets[edge]*q.shift+pad==j
            A,B,C = LT._modular_class_sources(q,space,c.origin,1,sigma,n,p,pad)
            @test !iszero(A[:,:,edge]) && A[:,:,edge]==sigma[:,:,j,1]
            @test ishermitian(A[:,:,edge]) && iszero(B[:,:,edge]) && iszero(C[:,:,edge])
            # Если передать прежний запас, эта строка ошибочно исчезает.
            rows = pad-pad÷s+1:q.N+pad+pad÷s
            cut,_,_ = LT._modular_class_sources(q,space,c.origin,1,sigma[:,:,rows,:],n,p,pad÷s)
            @test iszero(cut[:,:,edge])
        end
    end
end

@testset "Неизменные центры, проверка физического шага и памяти" begin
    chain = fixture()
    s = 5
    en = subcells(s)
    old = LT.linked_modular_line(chain,centres,step,-2;modes=5)
    line = LT._modular_offgrid_line
    limit = line(old,s,en).required_bytes
    @test line((;old...,max_bytes=limit),s,en).required_bytes==limit
    @test_throws ArgumentError line((;old...,max_bytes=limit-1),s,en)
    @test_throws ArgumentError line((;old...,required_bytes=old.required_bytes-1),s,en)
    @test_throws ArgumentError line((;old...,voltage=-old.voltage),s,en)
    @test_throws ArgumentError line((;old...,spaces=reverse(old.spaces)),s,en)
    @test_throws DimensionMismatch line(old,s,en[2:end])
    for n in (-3,0,1,2,4,typemax(Int))
        @test_throws ArgumentError line(old,n,en)
    end
    for i in (1+s÷2,length(en)-s÷2)
        altered = copy(en)
        altered[i] = nextfloat(en[i])
        @test_throws ArgumentError line(old,s,altered)
    end
    for value in (NaN,Inf,en[2],en[1]+step/(10s))
        altered = copy(en)
        altered[1] = value
        @test_throws ArgumentError line(old,s,altered)
    end
    @test_throws ArgumentError line(old,s,reverse(en))

    # При недвоичном шаге пересчёт V допускает только округление.
    h = .017
    coarse = collect(-2:4).*h
    new = [e+j*(h/7) for e in coarse for j in -3:3]
    b = LT.linked_modular_line(chain,coarse,h,3)
    y = line(b,7,new)
    @test y.voltage==y.step*y.shift && y.shift==21
    @test y.voltage ≈ b.voltage rtol=8eps(Float64)
    @test y.z[4:7:end]==coarse
end
end
