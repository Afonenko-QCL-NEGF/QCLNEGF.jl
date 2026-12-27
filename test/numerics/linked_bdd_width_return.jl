module LinkedBDDWidthReturnTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Прямой вход пяти каналов. Исходные инжекции нижней опоры служат
# проверочным состоянием, сходимость свободного шага не предполагается.
@testset "Прямая подстановка из предвычисленных блоков" begin
    (;p,chain,thermal,lower,state,args)=joint_input()
    U,mu=state.U,thermal.mu
    @testset "Полный блок сдвига, физические границы и короткий остаток" begin
        kT=args.thermal_energy
        base,_,_=LT._field_contour(thermal,p,chain,args.electrostatics,kT,args.phonon_energy,1)
        op=LT._matsubara_scattering(p,args.phonon_energy,kT)
        rule=(;base...,length=320)
        w=LT._field_split_weights(rule,mu,kT,0)
        @test LT._bdd_strip_aligned(rule)
        @test !LT._bdd_strip_aligned((;rule...,length=319))
        dims=(p.r,p.r,length(w.lower),p.nk)
        G=reshape([cis(0.37i)*exp(-i/3000) for i in 1:prod(dims)],dims)
        direct=LT._field_scatter_plan(op,rule,w.lower,mu,kT;tile=256)
        for key in (:n,:p)
            ref=LT._field_scatter(direct,op,G,nothing,key,1)
            for width in (57,64,127,255,256)
                m=LT._bdd_workrows(rule,width)
                @test m%32==0 && width<=m<=min(256,width+62)
                plan=LT._field_scatter_plan(op,rule,w.lower,mu,kT;tile=m)
                fill!(plan.work,complex(NaN,NaN))
                got=LT._bdd_transfer_scatter(plan,op,rule,G,key,1,width)
                @test isequal(got,ref)
            end
        end
    end
    @testset "Смешанные участки прямой свёртки" begin
        # Вторая часть из 63 или 65 энергий имеет и целый блок
        # из 32 строк, и хвост. Оба используют динамический сдвиг.
        kT=args.thermal_energy
        base,_,_=LT._field_contour(thermal,p,chain,args.electrostatics,kT,args.phonon_energy,1)
        op=LT._matsubara_scattering(p,args.phonon_energy,kT)
        for n in (319,321)
            rule=(;base...,length=n)
            w=LT._field_split_weights(rule,mu,kT,0)
            step=LT._field_radial_tile(n,rule.pad)
            @test step==256
            dims=(p.r,p.r,length(w.lower),p.nk)
            G=reshape([cis(0.37i)*exp(-i/3000) for i in 1:prod(dims)],dims)
            direct=LT._field_scatter_plan(op,rule,w.lower,mu,kT;tile=step)
            for key in (:n,:p)
                ref=LT._field_scatter(direct,op,G,nothing,key,1)
                for tile in (32,57,255,n-1)
                    m=LT._bdd_workrows(rule,tile)
                    @test min(tile,step)<=m<=min(step,tile+62)
                    plan=LT._field_scatter_plan(op,rule,w.lower,mu,kT;tile=m)
                    fill!(plan.work,complex(NaN,NaN))
                    @test isequal(LT._bdd_transfer_scatter(plan,op,rule,G,key,1,tile),ref)
                end
            end
        end
        # Участок длины 258 начинается со своей фазы. Первый блок
        # следующего участка также сохраняет динамическую реализацию.
        @test LT._bdd_strip_block(520,258,257,300,64)==(;head=0,m=2,span=2,fixed=false)
        @test LT._bdd_strip_block(520,258,259,290,64)==(;head=0,m=32,span=32,fixed=false)
        @test LT._bdd_strip_block(319,256,1,7,32)==(;head=0,m=7,span=32,fixed=true)
        @test LT._bdd_strip_block(319,256,257,288,32)==(;head=0,m=32,span=32,fixed=false)
        @test LT._bdd_strip_block(319,256,317,319,32)==(;head=28,m=3,span=31,fixed=false)
        @test_throws ArgumentError LT._bdd_strip_block(319,256,32,63,31)
    end
    options=(;args...,stride=1,workers=1)
    function source(name,j,k)
        name in (:fresh_n,:fresh_p) && 1<=j<=48 && 1<=k<=p.nk || error("неверный вход")
        A=name===:fresh_n ? state.n : state.p
        return A[:,:,:,k]
    end
    raw=(;get=source,U,mu,order=24,area_rule=:midpoint,area_stencil=7,limiter=:continuous)
    dims=(size(state.n)...,48)
    data=Dict(name=>Array{ComplexF64}(undef,dims) for name in (:n,:p,:r,:h,:fresh_n,:fresh_p))
    function put(name,j,k,A)
        if k==0
            data[name][:,:,:,:,j].=A
        else
            data[name][:,:,:,k,j].=A
        end
    end
    function readblock(name,j,k)
        k==0 && name in (:n,:p,:r,:h) || error("неверное чтение")
        return data[name][:,:,:,:,j]
    end
    full=LT.linked_bdd_causal_step(p,chain,thermal,lower;options...,mode=:free,
        interpolation=:hermite5,area_order=24,area_rule=:midpoint,area_stencil=7,
        storage=(;get=readblock,put),restart=raw,limiter=:continuous)
    calls=Tuple{Symbol,Int}[]
    function check(name,j,k,A)
        k==0 && name in (:fresh_n,:fresh_p) || error("запись поверх старого поколения")
        @test isequal(A,view(data[name],:,:,:,:,j))
        push!(calls,(name,j))
    end
    store=(;get=readblock,put=check)
    function replay(rule=full.rule,lo=lower)
        LT.linked_bdd_width_return(p,chain,thermal,lo,store,rule,U,mu;options...,verify_transfer=true)
    end
    result=replay()
    @test calls==[(name,j) for j=1:48 for name in (:fresh_n,:fresh_p)]
    @test result.metrics.roots==0 && length(result.transfer.rows)==48
    @test result.transfer.stride==0 && !result.transfer.correction
    for key in (:data,:metrics,:currents,:nodes,:used,:used_mu,:rule)
        @test isequal(result[key],full[key])
    end
    @test result.fresh.U==full.fresh.U && result.fresh.mu==mu
    @test_throws ArgumentError replay((;full.rule...,step=nextfloat(full.rule.step)))
    @test_throws ArgumentError replay(full.rule,(;lower...,free_count=7))
    @test length(calls)==96

    # Эталон отдаёт только текущую полосу одного кольца. Проверяем
    # обе границы, неполный хвост, повтор и отказ при подмене поколения.
    emitted=Tuple{Int,UnitRange{Int}}[]
    reference(j,rows,k)=(;n=data[:fresh_n][:,:,rows,k,j],p=data[:fresh_p][:,:,rows,k,j])
    function emit(j,rows,x,optical)
        @test isequal(x.n,data[:fresh_n][:,:,rows,:,j])
        @test isequal(x.p,data[:fresh_p][:,:,rows,:,j])
        @test isfinite(optical.identity) && isfinite(optical.replay)
        push!(emitted,(j,rows))
    end
    function rolling(strip;ref=reference)
        io=(;get=readblock,reference=ref,emit)
        LT.linked_bdd_width_return(p,chain,thermal,lower,io,full.rule,U,mu;
            options...,verify_transfer=true,strip)
    end
    n=full.rule.length
    tile=max(1,n÷3-1)
    streamed=rolling(tile)
    @test isequal(streamed,result)
    @test emitted==[(j,i:min(n,i+tile-1)) for j in 1:48 for i in 1:tile:n]
    @test_throws ArgumentError rolling(n)
    @test_throws ArgumentError rolling(true)
    function wrong(j,rows,k)
        pair=reference(j,rows,k)
        pair.n[1]+=1
        return pair
    end
    @test_throws ArgumentError rolling(tile;ref=wrong)

    # Текущая пара создаётся первым проходом. Повтор с новой границей
    # должен только читать её. Чтение будущих строк запрещено.
    pair=(;n=similar(state.n),p=similar(state.p))
    expected=Ref((1,1))
    function capture(j,rows,x)
        (j,first(rows))==expected[] || error("повторная запись")
        for key in (:n,:p)
            copyto!(view(pair[key],:,:,rows,:),x[key])
        end
        expected[]=last(rows)==n ? (j+1,1) : (j,last(rows)+1)
    end
    function generated(j,rows,k)
        (j,last(rows))<expected[] || error("чтение до записи")
        return (;n=pair.n[:,:,rows,k],p=pair.p[:,:,rows,k])
    end
    io=(;get=readblock,reference=generated,capture,emit)
    saved=LT.linked_bdd_width_return(p,chain,thermal,lower,io,full.rule,U,mu;
        options...,verify_transfer=true,strip=tile)
    @test expected[]==(49,1)
    @test isequal(saved,result)

    # На том же входе сравниваем применение полной и скользящей мер.
    g=args.electrostatics.grids
    radial=LT.linked_bdd_radial_rule(chain,g.κ,g.wᵏ,2)
    function integrated(prev)
        LT.linked_bdd_causal_step(p,chain,thermal,lower;options...,mode=:free,radial_order=2,
            interpolation=:hermite5,area_order=24,area_rule=:midpoint,area_stencil=7,
            storage=(;get=readblock,put),restart=prev,limiter=:continuous,verify_transfer=true)
    end
    @test_throws ArgumentError integrated(raw)
    gl=integrated((;raw...,radial))
    @test gl.radial==radial && gl.metrics.I!=full.metrics.I
    @test gl.transfer.passed
    glstrips=LT.linked_bdd_width_return(p,chain,thermal,lower,(;get=readblock,reference,emit),
        full.rule,U,mu;options...,verify_transfer=true,strip=tile,radial_order=2)
    for key in (:data,:metrics,:currents,:nodes,:used,:used_mu,:rule,:radial,:transfer)
        @test isequal(glstrips[key],gl[key])
    end
end
end
