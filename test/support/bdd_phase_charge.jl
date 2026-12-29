function problem(target=nothing)
    (;phys,s) = joint_grid()
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps()*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps()*10
    la_options = (;cutoff=6.5u"meV",vertex=:cell,nangle=8,order=16,phase_limit=6.)
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift=1,periods=3,workers=1,max_bytes=2^28,la_options)
    return LT.linked_modular_resolved_la(LT.linked_modular_offgrid(base,3),phys;la_options)
end
