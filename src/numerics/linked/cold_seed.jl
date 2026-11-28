"""
    linked_fermi_seed(problem; broadening, thermal_energy)

Generate a new cold mixed source from the finite-chain one-electron Fermi
spectrum. Energies are dimensionless. The lesser and greater components share
the same spectral measure. The chemical potential is fitted to the declared
sheet charge before applying the existing collision operator. The declared
causal constant in `problem` is preserved for subsequent Dyson steps.
"""
function linked_fermi_seed(p::LinkedProblem; broadening::Real, thermal_energy::Real)
    all(x->isfinite(x) && x>0,(broadening,thermal_energy)) ||
        throw(ArgumentError("linked seed broadening and thermal energy must be finite and positive"))
    metric = Hermitian(p.geo.metric)
    central = centered_basis(p.geo)
    spectra = map(1:p.nk) do k
        modes = eigen(Hermitian(view(p.h,:,:,k)),metric)
        local_modes = central * modes.vectors
        traces = vec(sum(abs2,local_modes;dims=1))
        return (;energies=modes.values,local_modes,traces)
    end
    line_shape(energy, spectrum) =
        2broadening ./ ((energy .- spectrum.energies).^2 .+ broadening^2)
    weights = [sum(p.weights[e,k]*dot(spectra[k].traces,line_shape(p.en[e],spectra[k]))
        for k in 1:p.nk) for e in 1:p.ne]
    charge(μ) = N._seed_number_from_weights(μ,p.en,weights,thermal_energy)
    lower = first(p.en)-50thermal_energy
    upper = last(p.en)+50thermal_energy
    charge(lower) < p.target_dimless < charge(upper) ||
        throw(ArgumentError("linked seed charge lies outside the represented band capacity"))
    μ = find_zero(x->charge(x)-p.target_dimless,(lower,upper),Bisection())
    occupation = Array{Float64}(undef,p.r^2,2,p.ne,p.nk)
    for k in 1:p.nk, e in 1:p.ne
        spectrum = spectra[k]
        A = spectrum.local_modes * Diagonal(line_shape(p.en[e],spectrum)) * spectrum.local_modes'
        f = N._fermi(p.en[e],μ,thermal_energy)
        pack_hermitian!(view(occupation,:,1,e,k),f .* A)
        pack_hermitian!(view(occupation,:,2,e,k),(1-f) .* A)
    end
    seed = Array{Float64}(undef,p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS))
    scatter_packed!(seed,occupation,p.v)
    return (;seed,chemical_potential=μ,sheet_density_cm2=charge(μ)*p.density_scale,
        hole_density_cm2=(sum(weights)-charge(μ))*p.density_scale)
end
