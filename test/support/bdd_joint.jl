# Трёхслойная задача с пятью ненулевыми каналами при общей температуре.
function joint_grid()
    base = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K",Ω₀=.045u"nm^3",ΔV_alloy=.6u"eV")
    barrier = Layer(;d=3u"nm",material=:AlGaAs,x_Al=.01,Eᶜ=.011u"eV",
        mᶻᵣ=.067,m_parallelᵣ=.067,εᵣ=12.9)
    well = Layer(;d=4u"nm",material=:GaAs,x_Al=0.,Eᶜ=.01u"eV",
        mᶻᵣ=.067,m_parallelᵣ=.067,εᵣ=12.9,doped=true)
    changes = (;layers=[barrier,well,barrier],interfaces=[3u"nm",7u"nm"],
        z₀=5u"nm",ħωᴸᴼ=.02u"eV")
    phys = PhysicalParameters((get(changes,k,getproperty(base,k))
        for k in fieldnames(PhysicalParameters))...)
    s = ScaleSystem()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=81,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    @test [0.;cumsum(g.wˣ)] ≈ [0.,.3,.7,1.] atol=16eps()
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function joint_problem(;coordinates=false,interface=:amplitude)
    (;phys,n,s,g,profiles) = joint_grid()
    geo,_ = LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=3,projection_tolerance=1e-12,coordinates)
    chain = LT.linked_bdd_chain(phys,n,s,g,profiles,geo;periods=3)
    Q = ComplexF64.(chain.frame)
    opt = ScatteringOptions(;LO=true,acoustic=false,impurity=true,IFR=true,alloy=true)
    data = LT.linked_reference_kernels(phys,s,g,profiles,Q,opt;lo_longitudinal=:continuum,interface)
    lo = data.kernel
    la = LT.linked_inelastic_la(phys,s,g,Q;max_bytes=2^23,cutoff=3.5u"meV",order=20,
        phase_limit=6.,nangle=8,workers=1)
    @test all(x->!iszero(x),(lo.lo_covariance,lo.impurity_covariance,lo.interface_pair,
        data.interface_sites,lo.alloy,la.covariance))
    a = LT.linked_equilibrium_problem((;geo...,local_frame=Q),phys,s,g,
        LT.with_inelastic_la(lo,la),zeros(ComplexF64,3,3,2,5))
    p = a.problem
    args = (;a.thermal_energy,a.phonon_energy,electrostatics=(;profiles,grids=g,scales=s))
    return (;p,chain,args,phys,n,s,g,profiles,geo,opt,data.interface_sites)
end

function joint_input(;kwargs...)
    (;p,chain,args,g) = joint_problem(;kwargs...)
    thermal = LT.linked_matsubara_equilibrium(p,chain;args...,workers=1,contour=true)
    @test thermal.status===:converged && thermal.contour.passed
    rule,shift,H = LT._field_contour(thermal,p,chain,args.electrostatics,
        args.thermal_energy,args.phonon_energy,1)
    op = LT._matsubara_scattering(p,args.phonon_energy,args.thermal_energy)
    c = LT._field_centres(chain,g)
    lower = LT._field_zero_real(p,c,thermal,op,rule,args.thermal_energy,.005,210,1)
    @test lower.passed
    w = LT._field_split_weights(rule,thermal.mu,args.thermal_energy,shift)
    state = LT._field_initial(lower.used,H,thermal.potential,w)
    return (;p,chain,thermal,lower,state,args)
end
