"""
    model_capabilities(problem, algorithms)

Машиночитаемое описание области применимости модели. Численная сходимость
подтверждает неподвижную точку заданных дискретных уравнений. Адекватность
физической модели оценивается отдельно. Уведомления описывают предположения
и не входят в проверку сходимости.
"""
function model_capabilities(problem::NEGFProblem, algorithms::AlgorithmOptions)
    limits = Dict{String,Any}[]
    note(code, message) = push!(limits, Dict("code"=>code, "message"=>message))
    localization = problem.basis.localization
    checks = problem.kernels.assembly_checks
    if checks !== nothing && !checks["all_accepted"]
        note("KERNEL_LOOKUP_NOT_ACCEPTED",
            "A lookup table missed its declared tolerance and was used with strict=false.")
    end
    if localization in (:pzp,)
        note(
            "BASIS_CELL_CLIPPING",
            "Multi-period states are clipped and reorthogonalized in one cell; inspect independent full-window and BDD dispersion references.",
        )
    elseif localization === :none
        note(
            "TRUNCATED_CELL_EIGENSTATES",
            "A finite cell eigenstate subspace is used; omitted states require an independent basis convergence study.",
        )
    end
    note(
        "FINITE_SPATIAL_GRID",
        "The real-space BDD grid and energy/momentum windows require separate refinement studies.",
    )
    if algorithms.embedding === :full_cell_resolvent
        note(
            "BULK_GREEN_FEEDBACK",
            "The legacy neighbouring bulk Green feedback is not an exact surface or cavity self-energy.",
        )
    elseif algorithms.embedding === :periodic_surface
        note(
            "PERIODIC_SURFACE",
            "Infinite periodic chain at zero field with local sources and resolved decaying modes. No implicit damping or filling.",
        )
    else
        note(
            "FINITE_OPEN_CHAIN",
            "Cavity elimination is exact for the finite local-self-energy chain; increase neighbours per side and energy window to test truncation.",
        )
    end
    note(
        "LOCAL_SCATTERING_VERTICES",
        "Scattering self-energies are local to a cell; full-window reference bases are not a completed nonlocal transport implementation.",
    )
    if problem.scattering.LO
        note(
            "LO_LEGACY_REGULATOR",
            "LO uses the existing 1/(Q^2+qs^2) regulator, not the distinct statically screened Frohlich factor Q^2/(Q^2+qs^2)^2.",
        )
        note(
            "LO_QUADRATURE_UNCERTIFIED",
            "LO angular and longitudinal quadratures require their own convergence study.",
        )
    end
    if problem.scattering.impurity && !(problem.kernels.kernel_build in (:adaptive_direct,:adaptive_all_angles))
        note(
            "IMPURITY_ANGLE_FINITE",
            "Finite-angle agreement or zero interpolation error does not certify the continuum forward-scattering integral.",
        )
    end
    if algorithms.hilbert in (:direct, :fft)
        note(
            "LEGACY_HILBERT_DISCRETIZATION",
            "The omitted-diagonal Hilbert sum is retained as a comparison discretization; compare product integration and enlarge the energy window.",
        )
    end
    if problem.models.electron_electron.mode === :none
        note("NO_ELECTRON_ELECTRON", "Electron-electron scattering is not included.")
    else
        note(
            "PRESCRIBED_SPPA_BATH",
            "Single-q SPPA exchanges energy with a prescribed plasmon bath; it is not a self-consistent conserving GW electron interaction.",
        )
    end
    if algorithms.occupation_normalization === :unconstrained
        note(
            "UNCONSTRAINED_OCCUPATION",
            "Diagnostic raw Keldysh step. Charge can drift, and the uncorrected number ratio must still pass the original tolerance.",
        )
    elseif algorithms.occupation_normalization === :scalar_lesser
        note(
            "LEGACY_LESSER_NORMALIZATION",
            "Unilateral lesser normalization is retained only as a controlled legacy comparison; it can violate empty-state positivity before convergence.",
        )
    end
    note(
        "BARE_BUBBLE_OPTICS",
        "Optical response has no conserving vertex correction and is not a certified absolute experimental gain prediction.",
    )
    models = problem.models
    active = problem.kernels.enabled
    hot = :LO in active && models.lo_population === :rate_balance
    density_screening = models.screening === :density_temperature
    elastic = any(name -> name in (:acoustic, :impurity, :IFR, :alloy), active)
    reconstruct = algorithms.retarded_real_part !== :drop
    uses_hilbert = reconstruct && (
        (elastic && algorithms.elastic_retarded === :hilbert) ||
        :LO in active || :electron_electron in active
    )
    return Dict{String,Any}(
        "schema"=>"qcl-negf-model-capabilities-v1",
        "localization"=>String(localization),
        "embedding"=>String(algorithms.embedding),
        "embedding_neighbours_per_side"=>algorithms.embedding === :finite_chain ?
            algorithms.embedding_periods : nothing,
        "energy_shift"=>String(algorithms.energy_shift),
        "hilbert"=>String(algorithms.hilbert),
        "kernel_build"=>String(problem.kernels.kernel_build),
        "kernel_checks"=>deepcopy(checks),
        "parameter_applicability"=>Dict(
            "embedding_periods"=>algorithms.embedding === :finite_chain,
            "screening_temperature_K"=>density_screening,
            "screening_mass_ratio"=>density_screening,
            "nonparabolicity_per_eV"=>models.dispersion === :kane_inplane,
            "lo_fixed_occupation"=>:LO in active && models.lo_population === :fixed_occupation,
            "lo_decay_ps"=>hot,
            "lo_mode_density_per_m3"=>hot,
            "elastic_retarded"=>elastic && reconstruct,
            "hilbert"=>uses_hilbert,
            "transverse_momentum"=>!isempty(active),
            "include_exchange"=>:electron_electron in active,
        ),
        "transverse_momentum"=>String(algorithms.transverse_momentum),
        "scattering_self_energy_averaged_over_k"=>
            !isempty(active) && algorithms.transverse_momentum === :averaged,
        "retarded_real_part"=>String(algorithms.retarded_real_part),
        "sppa_exchange_retained"=>
            :electron_electron in active && models.electron_electron.include_exchange,
        "occupation_normalization"=>String(algorithms.occupation_normalization),
        "quantitative_physics_certified"=>false,
        "reference_only_bases"=>["pzp_tails", "bloch_wannier", "wannier_stark"],
        "known_limitations"=>limits,
    )
end
