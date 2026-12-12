using QCLNEGF
using Unitful
import QCLNEGF.LinkedTransport as LT

# Малый пример одного свободного шага. Синтетический период длиной 10 нм.
# 2 мВ на период дают два сдвига по 1 мэВ. Квант LO выбран равным 20 мэВ.
function example_linked_field()
    defaults = reference_parameters(; Tᴸ=140u"K", Tᴸᴼ=140u"K")
    layer = Layer(; d=10u"nm", material=:GaAs, x_Al=0., Eᶜ=.01u"eV", mᶻᵣ=.067,
        m_parallelᵣ=.067, εᵣ=12.9, doped=true)
    overrides = (; layers=[layer], z₀=5u"nm", F_bias=2e5u"V/m", ħωᴸᴼ=20u"meV",
        interfaces=empty(defaults.interfaces))
    p = PhysicalParameters((get(overrides,k,getproperty(defaults,k))
        for k in fieldnames(PhysicalParameters))...)
    s = ScaleSystem()
    n = NumericalParameters(; N_z=3, N_b=3, P_basis=1, N_E=81,
        E_min=-40u"meV", E_max=40u"meV", M_E=20u"meV", N_k=2, k_max=.2u"nm^-1",
        N_φ=8, N_qz=9, qz_max=1u"nm^-1", η_seed=1u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ./2; last(g.x)+last(g.wˣ)/2]
    @assert maximum(abs,faces .- collect(0:3)./3) < 16eps()
    profiles = build_profiles(p,n,s,g)
    geometry, _ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z, projection_tolerance=1e-12)

    # Упругая акустика отключена, используется один оператор неупругой LA.
    q = geometry.local_frame
    channels = ScatteringOptions(; LO=true, acoustic=false, impurity=false, IFR=false, alloy=false)
    lo = LT.linked_reference_kernels(p,s,g,profiles,q,channels; lo_longitudinal=:continuum)
    la = LT.linked_inelastic_la(p,s,g,q; max_bytes=8*2^20, cutoff=3.5u"meV",
        order=20, phase_limit=6., nangle=8, workers=1)
    kernels = LT.with_inelastic_la(lo.kernel,la)
    r = size(q,2)
    nchannels = length(LT.COLLISION_CHANNELS)
    anchor = zeros(ComplexF64,r,r,n.N_k,nchannels)
    point = LT.linked_field_problem(geometry,p,s,g,kernels,anchor)

    # Независимые неотрицательные диагонали Sⁿ и Sᵖ в единицах E₀.
    # Первые r строк каждого упакованного блока содержат его диагональ.
    src = zeros(r^2,2,n.N_E,n.N_k,nchannels)
    for k in 1:n.N_k, (i,E) in enumerate(g.ε), j in 1:r
        src[j,1,i,k,1] = .02/(1+exp(4*E-.35*k))
        src[j,2,i,k,1] = .03/(1+exp(-3*E+.2*k))
    end
    return LT.linked_field_step(point.problem,src; phonon_energy=point.phonon_energy,
        workers=1, cell_balance=true)
end

if abspath(PROGRAM_FILE) == @__FILE__
    result = example_linked_field()
    r = result.report
    @show r.voltage_cells r.lo_cells r.current_A_cm2 r.balance.seam_L1_A_cm2
    @show r.r_number r.r_K r.cell_balance.redistribution.signed_A_cm2
    @show r.cell_balance.unexplained.L1_A_cm2
    # Для следующего шага доступен result.source. Здесь не проверялась
    # стационарность, достаточность периода, шагов и энергетического окна.
end
