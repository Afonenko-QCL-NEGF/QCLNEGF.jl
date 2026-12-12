module LinkedFieldStepTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_chain.jl")

const RTOL = 1e-11
const ATOL = 1e-11 # В единицах J₀, N₀ и P₀.
rel(x,y) = norm(x-y)/norm(y)
step(p,src;kwargs...) = LT.linked_field_step(p,src;phonon_energy=0.2,kwargs...)

@testset "Свободный шаг при нулевом поле без проекции числа" begin
    for (sites,transformed) in ((1,false),(2,true))
        p = field_chain(;sites,transformed)
        src = field_input(p)
        original = copy(src)
        ref = LT.linked_free_step(p,src;chemical_potential=0.,thermal_energy=0.1,
            phonon_energy=0.2,eta=0.)
        x = step(p,src;workers=1)
        a,b = x.report,ref.report
        @test src == original
        @test a.voltage_cells==0 && a.lo_cells==8
        @test rel(x.occupation,ref.occupation)<RTOL
        @test rel(x.source,ref.source)<RTOL
        @test rel(a.profile,b.profile)<RTOL
        @test rel(a.r_sigma_R_L_U,b.r_sigma_R_L_U)<RTOL
        @test a.r_K ≈ b.r_K rtol=RTOL
        @test a.r_number ≈ b.r_number rtol=RTOL
        @test a.raw_sheet_cm2 ≈ b.raw_sheet_cm2 rtol=RTOL
        @test a.projected_sheet_cm2 ≈ b.projected_sheet_cm2 rtol=RTOL
        @test abs(a.r_identity-b.r_identity)<ATOL
        @test a.r_dyson < ATOL
        @test maximum(abs,a.current_A_cm2-b.current_A_cm2)/p.current_scale < ATOL
        @test maximum(abs,a.current_A_cm2)/p.current_scale < ATOL
        @test maximum(abs,a.spectral_error_by_ring-b.spectral_error_by_ring)<ATOL
        @test minimum(a.min_psd_relative_L_U_A)>-ATOL
        for (u,v) in ((a.used,b.used),(a.fresh,b.fresh))
            @test !hasproperty(u,:kms_relative)
            @test maximum(abs,u.collision_A_cm2-v.collision_A_cm2)/p.current_scale<ATOL
            @test maximum(abs,u.power_to_electrons_W_cm2-v.power_to_electrons_W_cm2)/
                (p.current_scale*p.energy_scale_eV)<ATOL
        end
        shifted = field_chain(;sites,transformed,target=0.07)
        z = step(shifted,src;workers=2)
        @test z.source == x.source
        @test z.occupation == x.occupation
        @test z.report.r_number != a.r_number
        @test z.report.raw_sheet_cm2 == a.raw_sheet_cm2
    end
    p = field_chain()
    src = field_input(p)
    @test_throws ArgumentError LT.linked_field_step(p,src;phonon_energy=0.175)
    @test_throws ArgumentError step(field_chain(;wrong_measure=true),src)
    @test_throws ArgumentError step(p,src;workers=0)
    @test_throws ArgumentError step(p,src;potential=[0.,0.])
    @test_throws ArgumentError step(p,src;potential=[NaN])
    @test_throws DimensionMismatch step(p,src[:,:,:,:,1:4])
    src[1]=NaN
    @test_throws ArgumentError step(p,src)
end
@testset "Коррекция числа меняет отображение уже при нулевом поле" begin
    p = field_chain()
    src = field_input(p)
    x = step(p,src)
    # Старая проекция требует половинных крайних весов.
    @test_throws ArgumentError LT.linked_fresh_map(p,src;workers=1)
    old = LT.linked_fresh_map(p,src;projector=nothing,workers=1)
    raw = old.summary["input"]
    proj = old.summary["input_pair_projection"]
    @test raw["raw_sheet_cm2"] ≈ x.report.raw_sheet_cm2 rtol=RTOL
    @test 0 < proj["a"] < 1 && iszero(proj["c"])
    @test rel(old.source,x.source)>0.3
    target = sum(x.report.profile)
    matching = LT.linked_fresh_map(field_chain(;target),src;projector=nothing,workers=1)
    @test rel(matching.source,x.source)<RTOL
    @test matching.summary["weighted_rK"] ≈ x.report.r_K rtol=RTOL
end

function check_direct(v,sites,transformed;potential=zeros(sites))
    p = field_chain(v;sites,transformed)
    src = field_input(p)
    ref = chain_reference(p,src,v;potential)
    W = p.geo.modes
    errors = zeros(4,p.ne)
    function sink(e,k,R,L,U,A)
        for (c,direct) in enumerate(ref.modes[e])
            errors[c,e] = rel(W*(R,L,U,A)[c]*W',direct)
        end
    end
    x = step(p,src;potential,mode_sink=sink)
    a = x.report
    J₀ = p.current_scale
    P₀ = J₀*p.energy_scale_eV
    @test a.voltage_cells == sign(v)*2
    @test a.lo_cells == 8
    @test maximum(errors)<RTOL
    @test rel(a.current_A_cm2,ref.current)<RTOL
    @test rel(a.energy_flux_W_cm2,ref.flux)<RTOL
    @test rel(a.seam_bins_A_cm2,ref.seam)<RTOL
    @test rel(a.profile,ref.profile)<RTOL
    @test a.raw_sheet_cm2 ≈ sum(ref.profile)*1e12 rtol=RTOL
    @test a.r_identity<ATOL
    @test a.r_dyson<ATOL
    @test minimum(a.min_psd_relative_L_U_A)>-ATOL
    @test abs(a.balance.continuity_A_cm2)/J₀<ATOL
    @test abs(a.balance.energy_continuity_W_cm2)/P₀<ATOL
    @test maximum(abs,a.fresh.collision_A_cm2)/J₀<ATOL
    @test maximum(abs,a.fresh.power_to_electrons_W_cm2[2:end])/P₀<ATOL
    @test a.balance.field_W_cm2 ≈ v*0.1*first(ref.current) rtol=RTOL
    @test a.balance.seam_unpaired_L1_A_cm2 ≥ 0
    @test a.balance.seam_L1_A_cm2 > a.balance.seam_unpaired_L1_A_cm2
    @test abs(a.balance.seam_energy_defect_W_cm2-a.balance.field_plus_used_W_cm2)/P₀<ATOL
    if sites==1
        direct = chain_scatter(ref)
        @test rel(x.source,direct)<RTOL
        for c in 1:5
            old = chain_component(src,c,p.en)
            new = chain_component(direct,c,p.en)
            @test rel(a.r_sigma_R_L_U[:,c],[rel(old[i],new[i])
                for i in 1:3]) < RTOL
        end
        # На той же R независимо применяем новый входящий источник.
        sn = vec(sum(direct[1,1,:,1,:];dims=2))
        shift = round(Int,v*40)
        predicted = map(1:p.ne) do e
            R = ref.modes[e].R
            injection = [1≤i≤p.ne ? sn[i] : 0. for i in (e-shift,e,e+shift)]
            real((R*Diagonal(injection)*R')[2,2])
        end
        @test a.r_K ≈ rel(predicted,x.occupation[1,1,:,1]) rtol=RTOL
        wrong = step(field_chain(v;offset_sign=-1),src)
        @test rel(wrong.report.current_A_cm2,a.current_A_cm2)>0.1
    end
    return x
end

@testset "Обе полярности и независимая координатная цепь" begin
    for v in (0.031,-0.031,1e-17,2.025,-2.025)
        p = field_chain(v)
        @test_throws ArgumentError step(p,field_input(p))
    end
    for sign in (-1,1)
        p = field_chain(sign*0.05)
        # На общей части токи согласованы, на краях заведомо нет.
        seam = zeros(p.ne,2)
        seam[3,1] = seam[3-2sign,2] = 4.
        seam[sign>0 ? 1 : p.ne,1] = 1.
        seam[sign>0 ? p.ne : 1,2] = -2.
        moments = (;collision_A_cm2=[0.],power_to_electrons_W_cm2=[0.])
        b = LT._field_balance(p,[0.,0.],[0.,0.],seam,2sign,moments,moments)
        @test b.seam_unpaired_L1_A_cm2==b.seam_L1_A_cm2==3.
    end
    for (sites,transformed) in ((1,false),(2,true))
        x = check_direct(0.05,sites,transformed).report
        y = check_direct(-0.05,sites,transformed).report
        @test rel(x.current_A_cm2,-reverse(y.current_A_cm2))<RTOL
        @test rel(x.energy_flux_W_cm2,-reverse(y.energy_flux_W_cm2))<RTOL
        @test rel(x.profile,reverse(y.profile))<RTOL
        @test x.raw_sheet_cm2 ≈ y.raw_sheet_cm2 rtol=RTOL
        @test first(x.current_A_cm2)>0
    end
    check_direct(0.05,2,true;potential=[0.01,-0.01])
end

# Физические единицы проверяем на одном однородном слое без интерфейсов.
function field_inputs(v)
    s = ScaleSystem()
    layer = Layer(;d=10.0u"nm",material=:GaAs,x_Al=0.,Eᶜ=0.01u"eV",mᶻᵣ=0.067,
        m_parallelᵣ=0.067,εᵣ=12.9,doped=true)
    defaults = reference_parameters()
    override = (;layers=[layer],z₀=5u"nm",F_bias=(1e7*v)*u"V/m",ħωᴸᴼ=0.02u"eV",
        interfaces=empty(defaults.interfaces))
    physical = PhysicalParameters((get(override,n,getproperty(defaults,n))
        for n in fieldnames(PhysicalParameters))...)
    voltage = QCLNEGF.scaled_value(physical.F_bias,s,:field)*
        QCLNEGF.scaled_value(layer.d,s,:length)
    bose = inv(expm1(ustrip(u"J",physical.ħωᴸᴼ)/ustrip(u"J",QCLNEGF.QCLDomain.CODATA.kᴮ*physical.Tᴸᴼ)))
    p = field_chain(voltage;bose)
    geo = (;modes=p.geo.modes,local_frame=p.v.coordinate_frame,block_width=p.nb,
        offsets=p.geo.offsets,voltage,reach=p.geo.reach,hamiltonian=p.h,hops=p.hops)
    return (geo,physical,s,(;ε=p.en,wᵏ=p.wk,x=[0.5],wˣ=[1.]),p.v,p.const_by_channel)
end

@testset "Мера центров и размерный вход" begin
    args = field_inputs(0.)
    field = LT.linked_field_problem(args...)
    thermal = LT.linked_equilibrium_problem(args...)
    @test field.problem.weights==thermal.problem.weights
    @test field.problem.v.lo_plus==thermal.problem.v.lo_plus
    @test field.problem.v.lo_minus==thermal.problem.v.lo_minus
    @test field.phonon_energy==thermal.phonon_energy
    @test field.energy_eV==thermal.energy_eV==0.1
    args = field_inputs(0.05)
    field = LT.linked_field_problem(args...)
    @test field.problem.geo.voltage ≈ 0.05
    @test 0.45<field.problem.v.bose<0.46
    @test_throws ArgumentError LT.linked_field_problem(args[1:4]...,field_chain().v,args[6])
    missing = (;ε=args[4].ε,wᵏ=args[4].wᵏ)
    @test_throws ArgumentError LT.linked_field_problem(args[1:3]...,missing,args[5:6]...)
    half = Layer(;d=5u"nm",material=:GaAs,x_Al=0.,Eᶜ=0.01u"eV",mᶻᵣ=0.067,
        m_parallelᵣ=0.067,εᵣ=12.9,doped=true)
    bad = PhysicalParameters((k===:layers ? [half,half] : getproperty(args[2],k)
        for k in fieldnames(PhysicalParameters))...)
    @test_throws ArgumentError LT.linked_field_problem(args[1],bad,args[3:6]...)
    @test_throws DimensionMismatch LT.linked_field_problem(args[1],bad,args[3],
        merge(args[4],(;x=[.25,.75],wˣ=[.5,.5])),args[5:6]...)
    @test LT.linked_field_step(field.problem,field_input(field.problem);
        phonon_energy=field.phonon_energy).report.voltage_cells==2
    @test_throws ArgumentError LT.linked_equilibrium_problem(args...)
    @test_throws ArgumentError LT.linked_field_problem(field_inputs(0.031)...)
    @test_throws ArgumentError LT.linked_field_problem(merge(first(args),(;voltage=0.)),args[2:end]...)
end

@testset "Спектральная метрика и минимум PSD" begin
    p = field_chain()
    src = field_input(p)
    @test step(p,src).report.min_psd_relative_L_U_A == ones(3)
    src[:,1,:,:,:] .= 0
    @test step(p,src).report.min_psd_relative_L_U_A == [0.,1.,1.]

    geo,physical,s,grids,old,_ = field_inputs(0.)
    # Нетривиальные глобальные моды. Центральная мода видна только
    # через вторую координату, которую Q=e₁ не наблюдает.
    W = Matrix{ComplexF64}(I,6,6)[:,[1,4,5]]
    @test W'*W == I
    grids2 = merge(grids,(;x=[.25,.75],wˣ=[.5,.5]))
    function configure(q)
        r = size(q,2)
        geometry = merge(geo,(;modes=W,local_frame=q,hops=fill(-.07,3,1)))
        kernel = LT.LocalCollisionKernels(q,old.weights_k,fill(.02,2),zeros(2),
            Matrix(I,2,2),zeros(1,1),zeros(ComplexF64,2,2,1,1),zeros(2,2,1,1),
            old.lo_plus,old.lo_minus,old.bose)
        return (geometry,physical,s,grids2,kernel,zeros(ComplexF64,r,r,1,5))
    end
    args = configure(reshape(ComplexF64[1,0],2,1))
    @test_throws ArgumentError LT.linked_field_problem(args...)
    bad = LT._linked_cell_problem(args...).problem
    @test iszero(norm(LT.spectral_completeness(bad.geo)))
    visited = Ref(false)
    @test_throws ArgumentError step(bad,field_input(bad);mode_sink=(args...)->(visited[]=true))
    @test !visited[]

    # При Q=I одна видимая мода даёт ненулевую вырожденную метрику.
    good = LT.linked_field_problem(configure(Matrix{ComplexF64}(I,2,2))...).problem
    @test rank(LT.spectral_completeness(good.geo))==1
    @test all(isfinite,step(good,field_input(good)).report.spectral_error_by_ring)
end

@testset "После смены сетки мера центров собирается заново" begin
    args = field_inputs(0.05)
    original = LT.linked_field_problem(args...).problem
    ref = step(original,field_input(original))
    for ne in (81,161)
        energy = collect(range(-1.,1.;length=ne))
        trap = LT.regrid_linked_energy(original,energy,0.2)
        @test trap.v.interface_probes===original.v.interface_probes
        @test_throws ArgumentError step(trap,field_input(trap))
        grids = merge(args[4],(;ε=energy))
        centers = LT.linked_field_problem(args[1:3]...,grids,trap.v,args[6]).problem
        @test centers.v.interface_probes===original.v.interface_probes
        @test centers.v.lo_plus!=trap.v.lo_plus
        @test all(==(2/(ne-1)),centers.we)
        y = step(centers,field_input(centers))
        @test y.report.lo_cells==(ne-1)÷10
        @test y.report.voltage_cells==(ne-1)÷40
        if ne==81
            @test y.source==ref.source
            @test y.occupation==ref.occupation
        end
    end
end

@testset "Разбиение одного кольца и независимость от порядка рабочих потоков" begin
    p = field_chain(0.05;sites=2,transformed=true)
    src = field_input(p)
    v = p.v
    wk = [0.04,0.06]
    ker = LT.LocalCollisionKernels(v.coordinate_frame,wk,v.acoustic,v.alloy,
        v.interface_probes,repeat(v.interface_pair,2,2),repeat(v.lo_covariance,1,1,2,2),
        repeat(v.impurity_covariance,1,1,2,2),v.lo_plus,v.lo_minus,v.bose;
        projected_interface_probes=true)
    q = LT.LinkedProblem(p.en,p.we,wk,p.geo.modes,p.nb,p.geo.offsets,p.geo.voltage,p.geo.reach,
        repeat(p.h,1,1,2),repeat(p.hops,1,2),repeat(p.const_by_channel,1,1,2,1),ker;
        spin_degeneracy=p.spin_degeneracy,current_scale=p.current_scale,density_scale=p.density_scale,
        target_dimless=p.target_dimless,energy_scale_eV=p.energy_scale_eV)
    base = step(p,src)
    two = repeat(src,1,1,1,2,1)
    direct = step(q,two;workers=1)
    parallel = step(q,two;workers=2)
    @test direct.source==parallel.source
    @test direct.occupation==parallel.occupation
    @test direct.report==parallel.report
    @test rel(parallel.source,repeat(base.source,1,1,1,2,1))<RTOL
    @test rel(parallel.report.current_A_cm2,base.report.current_A_cm2)<RTOL
    @test rel(parallel.report.r_sigma_R_L_U,base.report.r_sigma_R_L_U)<RTOL
    @test parallel.report.r_K ≈ base.report.r_K rtol=RTOL
    @test parallel.report.raw_sheet_cm2 ≈ base.report.raw_sheet_cm2 rtol=RTOL
end
@testset "Периодическая добавка не может выйти за полосу блоков" begin
    base = field_chain(.05)
    W = zeros(ComplexF64,9,3)
    W[1,1]=W[7,3]=inv(sqrt(2))
    W[4,2]=1.
    W[5:6,1].=[.5,.5]
    W[5:6,3].=[.5,-.5]
    frame = reshape(ComplexF64[1,0,0],3,1)
    cov=zeros(3,3,1,1)
    kernel=LT.LocalCollisionKernels(frame,base.wk,zeros(3),zeros(3),zeros(0,3),
        zeros(1,1),complex.(cov),cov,base.v.lo_plus,base.v.lo_minus,0.)
    small=LT.LinkedProblem(base.en,base.we,base.wk,W,1,[-1,0,1],.05,1,
        base.h,fill(-.07,4,1),base.const_by_channel,kernel;
        spin_degeneracy=2,current_scale=base.current_scale,density_scale=base.density_scale,
        target_dimless=base.target_dimless)
    δ=[0.,.04,-.04]
    @test (W' * Diagonal(repeat(δ,3)) * W)[1,3] ≈ .02
    @test_throws r"Hartree" step(small,field_input(small);potential=δ)
end
end
