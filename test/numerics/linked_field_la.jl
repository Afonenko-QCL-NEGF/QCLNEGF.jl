module LinkedFieldLATests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

const TOL=1e-10
relative(x,y)=norm(x-y)/norm(y)
runstep(p,input;kw...)=LT.linked_field_step(p,input;phonon_energy=.2,kw...)

function check_material(x,C,Clo)
    la=x.la
    @test x.g.wᵏ ≈ [1.,3.]./(4π) rtol=1e-13
    @test la.stride==20 && la.vertex===:cell
    @test length(la.emission)==length(la.absorption)==5
    @test la.emission./la.absorption ≈ exp.((0:4).*ΔE./la.kT) rtol=1e-13
    # q=0, z=z', точечная вершина, последняя полупанель от 3h до 3,5h.
    point=LT.linked_inelastic_la(x.phys,x.s,x.g,x.Q;cutoff=cap,vertex=:point,max_bytes=2^23)
    m=material(x.phys)
    expected=(m.strength*ΔE/(m.hv*π)).*[.5,1.,1.,.875,.125]
    coefficients=point.covariance[1,1,:,1]
    area=maximum(abs,coefficients./expected.-1)
    @test area<1e-12
    # Первая разность ветвей даёт линейный момент, независимо от T.
    expected_difference=(m.strength*ΔE/(m.hv*π))*(ΔE/(2m.kT))*(3.5^2/2)
    @test dot(coefficients,point.emission-point.absorption) ≈ expected_difference rtol=1e-12
    ref_error=0.
    for ki in 1:2,ko in 1:2
        pair=ki==ko ? 2ki-1 : 2
        actual=la.covariance[:,:,:,pair]
        ref_error=max(ref_error,relative(actual,C[:,:,:,ki,ko]))
    end
    lo_error=relative(x.kernels.lo_covariance,Clo)
    @test ref_error<TOL
    @test lo_error<TOL
    @test maximum(abs,C[1,2,:,:,:])>0
    @test all(eigmin(Symmetric(A))≥-TOL*norm(A) for A in eachslice(la.covariance;dims=(3,4)))
    Report["weights"]=Dict("point_area"=>area,"LA"=>ref_error,"LO"=>lo_error)
end

function check_direct(x,C,Clo,v)
    p=v<0 ? reversed_problem(x) : x.field.problem
    @test p.geo.voltage ≈ v atol=1e-14
    @test norm(x.W'*x.W-I)>0.1
    for k in 1:2
        H,t=hamiltonian(v,k)
        @test relative(p.h[:,:,k],x.W'*H*x.W)<1e-12
        @test maximum(abs,p.hops[:,k].-t)<1e-12
        @test H[2,2]-H[5,5] ≈ v atol=1e-14
        @test H[5,5]-H[8,8] ≈ v atol=1e-14
    end
    S=injection(x)
    src=packed(x,S)
    original=copy(src)
    G=resolvents(x,S,v)
    next,heat,activity=phonon_pairs(x,G,C,Clo)
    ref=observations(x,G,next,v)
    residual=reference_residual(x,S,next)
    errors=zeros(4,count_E,2)
    seen=zeros(Int,count_E,2)
    function sink(e,k,R,L,U,A)
        seen[e,k]+=1
        for (c,op) in enumerate((R,L,U,A))
            errors[c,e,k]=relative(x.W*op*x.W',G[:,:,c,e,k])
        end
    end
    y=runstep(p,src;workers=2,mode_sink=sink)
    serial=runstep(p,src;workers=1)
    @test src==original
    @test y==serial
    @test all(==(1),seen)
    r=y.report
    J₀=p.current_scale
    P₀=J₀*p.energy_scale_eV
    @test r.voltage_cells==round(Int,v/ΔE)
    @test r.la.stationary_lattice_K==140. && r.la.max_shift==4
    @test r.la.cutoff_meV ≈ 3.5
    @test minimum(r.la.lower_L_U_cm2)>0 && minimum(r.la.upper_L_U_cm2)>0
    @test maximum(errors)<TOL
    @test r.r_identity<TOL && r.r_dyson<TOL
    @test minimum(r.min_psd_relative_L_U_A)>-TOL
    occ=relative(y.occupation,ref.occ)
    calc=packed(x,next)
    src_err=[relative(y.source[:,:,:,:,c],calc[:,:,:,:,c]) for c in 1:2]
    power=r.fresh.power_to_electrons_W_cm2[1:2]./P₀
    pow_err=abs.(power-heat)./activity
    @test all(iszero,y.source[:,:,:,:,3:5])
    @test occ<TOL && maximum(src_err)<TOL
    @test maximum(pow_err)<TOL
    @test maximum(r.fresh.collision_relative[1:2])<TOL
    @test abs(r.r_K-ref.rK)<TOL
    sig=relative(r.r_sigma_R_L_U[:,1:2],residual)
    @test sig<TOL
    jerr=maximum(abs,r.current_A_cm2./J₀-ref.J)
    ferr=maximum(abs,r.energy_flux_W_cm2./P₀-ref.flux)
    @test max(jerr,ferr)<TOL
    # В каждом отсчёте шва суммируются оба кольца при данной энергии.
    @test maximum(abs,vec(sum(ref.bins;dims=1))-ref.J[[1,4]])<TOL
    @test maximum(abs,vec(sum(r.seam_bins_A_cm2;dims=1))-r.current_A_cm2[[1,4]])/J₀<TOL
    seam_error=maximum(abs,r.seam_bins_A_cm2./J₀-ref.bins)
    @test seam_error<TOL
    @test relative(r.profile,ref.profile)<TOL
    @test abs(r.raw_sheet_cm2-r.projected_sheet_cm2)/p.density_scale<TOL
    @test abs(r.balance.continuity_A_cm2)/J₀<TOL
    @test abs(r.balance.energy_continuity_W_cm2)/P₀<TOL
    @test abs(r.balance.field_W_cm2/P₀-v*ref.J[1])<TOL
    @test abs(r.balance.field_plus_fresh_W_cm2/P₀-v*ref.J[1]-sum(heat))<TOL
    @test abs(heat[2])>1e-5*activity[2]
    minsource=minimum(eigmin(Hermitian(M))/norm(M) for M in eachslice(next;dims=(3,4,5,6)))
    @test minsource>-TOL
    if !iszero(v)
        wrong=resolvents(x,S,-v)
        @test relative(G,wrong)>1e-3
    else
        refzero=LT.linked_free_step(p,src;chemical_potential=0.,thermal_energy=x.la.kT,phonon_energy=.2)
        @test relative(y.occupation,refzero.occupation)<TOL
        @test relative(y.source,refzero.source)<TOL
        @test abs(r.r_K-refzero.report.r_K)<TOL
        # Общее заполнение только при инициализации дополнительного нулевого контроля.
        thermal=packed(x,injection(x;thermal=true))
        s=runstep(p,thermal)
        f=1 ./ (1 .+exp.(p.en./x.la.kT))
        g=1 ./ (1 .+exp.(-p.en./x.la.kT))
        kms=map(1:2) do c
            L=s.source[:,1,:,:,c]
            U=s.source[:,2,:,:,c]
            norm(L.*reshape(g,1,:,1)-U.*reshape(f,1,:,1))/norm(L)
        end
        @test maximum(kms)<TOL
        Report["KMS_zero"]=kms
    end
    key=iszero(v) ? "zero" : v>0 ? "plus" : "minus"
    Report[key]=Dict("max_R_L_U_A"=>[maximum(errors[i,:,:]) for i in 1:4],
        "relative_occ"=>occ,"relative_source"=>src_err,"power_error_over_activity"=>pow_err,
        "max_seam_error_J0"=>seam_error,"max_current_error_J0"=>jerr,"max_flux_error_P0"=>ferr,
        "r_K_error"=>abs(r.r_K-ref.rK),"r_sigma_error"=>sig,
        "min_source_PSD"=>minsource,"LA_power_W_cm2"=>power[2]*P₀,
        "current_A_cm2"=>r.current_A_cm2,"used_continuity_A_cm2"=>r.balance.continuity_A_cm2,
        "fresh_charge_relative"=>r.fresh.collision_relative[1:2],
        "r_K"=>r.r_K,"seam_A_cm2"=>r.balance.seam_L1_A_cm2)
end

function invalid_route(x)
    p=x.field.problem
    kl=x.kernels
    src=packed(x,injection(x))
    geometry,phys,s,g=x.geom,x.phys,x.s,x.g
    @test_throws ArgumentError LT.linked_reference_problem(geometry,phys,s,g,kl,x.anchor)
    @test_throws ArgumentError LT.LinkedProblem(p.en,p.we,p.wk,p.geo.modes,p.nb,
        p.geo.offsets,p.geo.voltage,p.geo.reach,p.h,p.hops,p.const_by_channel,p.v;
        p.spin_degeneracy,p.current_scale,p.density_scale,p.target_dimless,p.energy_scale_eV)
    @test_throws ArgumentError LT.linked_fresh_map(p,src;projector=nothing)
    @test_throws ArgumentError LT.advance_linked(p,src;mixing=.5)
    @test_throws ArgumentError LT.linked_spatial_probe(p,src,[0.,1.,2.,3.])
    @test_throws ArgumentError LT.transfer_linked_spatial_source(p,p,src,[0.],[0.];
        interfaces_nm=[],loss_tolerance=.1)
    @test_throws ArgumentError LT.transfer_linked_radial_source(p,p,src,g.κ,g.κ)
    @test_throws ArgumentError LT.regrid_linked_energy(p,p.en,.2)
    @test_throws ArgumentError LT.linked_free_step(p,src;chemical_potential=0.,
        thermal_energy=x.la.kT,phonon_energy=.2)
    @test_throws ArgumentError LT.with_inelastic_la(x.lo,x.la)
    @test_throws ArgumentError LT.with_inelastic_la(x.lo,x.la;lo_thermal_energy=-1.)
    @test_throws ArgumentError LT.linked_equilibrium_problem(geometry,phys,s,g,kl,x.anchor)
    for wrong in (physical_at(.02;Tlo=141.),physical_at(.02;T=145.,Tlo=200.))
        @test_throws ArgumentError LT.linked_field_problem(geometry,wrong,s,g,kl,x.anchor)
    end
    subset=(;x=g.x,wˣ=g.wˣ,κ=g.κ,wᵏ=g.wᵏ,ε=g.ε)
    for patch in ((;x=g.x.+.01),(;κ=[0.,1.]),(;wᵏ=g.wᵏ.*1.01),
            (;ε=g.ε.+.01),(;ε=g.ε.+collect(1:count_E).^2 .*1e-6))
        @test_throws ArgumentError LT.linked_field_problem(geometry,phys,s,merge(subset,patch),kl,x.anchor)
    end
    δ=deepcopy(kl)
    δ.lo_plus[1,21]=.5
    @test_throws ArgumentError LT.linked_field_problem(geometry,phys,s,g,δ,x.anchor)
    for modify in (a->(a.en[7]+=.001),a->(a.we[1]/=2),a->(a.weights[3,1]*=.5),
            a->(a.v.la.absorption[3]*=.9),a->(a.v.la.energy[5]+=.01),
            a->(a.v.lo_minus[21,1]=.9),a->(a.v.acoustic[2]=.02))
        bad=deepcopy(p)
        modify(bad)
        @test_throws ArgumentError runstep(bad,src)
    end
end

@testset "Поле с объёмной неупругой акустикой на общей мере центров" begin
    zero=prepare(;bias=0.)
    plus=prepare(;bias=.02,Tlo=200.)
    @test zero.kernels.bose!=plus.kernels.bose
    @test zero.la.covariance==plus.la.covariance
    C=acoustic_integral(plus)
    Clo=optical_integral(plus)
    @testset "Аналитические площади и отдельная интеграция по волновым числам" check_material(plus,C,Clo)
    @testset "Запрещённые маршруты и нарушенные паспорта" invalid_route(plus)
    @testset "Координатное сравнение при v=$v" for v in (0.,.02,-.02)
        check_direct(iszero(v) ? zero : plus,C,Clo,v)
    end
end
end
