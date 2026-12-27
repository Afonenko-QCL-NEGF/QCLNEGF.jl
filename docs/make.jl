using QCLNEGF, Documenter

DocMeta.setdocmeta!(QCLNEGF, :DocTestSetup, :(using QCLNEGF, Unitful, LinearAlgebra); recursive = true)
makedocs(
    modules = [QCLNEGF],
    remotes = nothing,
    sitename = "QCLNEGF",
    format = Documenter.HTML(
        prettyurls = false,
        edit_link = nothing,
        lang = "ru",
        footer = "Собрано с помощью [Documenter.jl](https://documenter.juliadocs.org/) и [Julia](https://julialang.org/).",
        repolink = "https://github.com/Afonenko-QCL-NEGF/QCLNEGF.jl",
    ),
    pages = [
        "Главная" => "index.md",
        "Расчёт и проверка" => [
            "Задача и решатель" => "theory/17_implementation_plan.md",
            "Контракт входов" => "theory/16_input_contract.md",
            "user/convergence.md",
            "physics/numerical-policy.md",
            "Границы применимости" => "theory/15_limitations.md",
        ],
        "Физическая модель" => [
            "theory/01_model.md",
            "theory/02_reference2019.md",
            "theory/03_arrays.md",
            "theory/04_scaling.md",
            "theory/05_basis.md",
            "theory/06_periodicity.md",
            "theory/07_greens.md",
            "theory/08_kernels.md",
            "theory/09_scba.md",
            "theory/10_poisson.md",
            "theory/11_observables.md",
            "theory/12_validation.md",
            "theory/18_optical_response.md",
            "physics/models.md",
        ],
        "Иллюстрации" => [
            "tutorials/localization.md",
            "tutorials/physical-atlas.md",
            "theory/13_visualization.md",
        ],
        "API" => [
            "api/public.md",
            "api/operators.md",
            "api/solvers.md",
            "api/linked.md",
            "api/modular_space.md",
            "api/modular_scatter.md",
            "api/modular_sigma.md",
            "api/modular_power.md",
            "api/modular.md",
            "api/bdd_basis.md",
            "api/bdd_joint.md",
            "api/bdd_quadrature.md",
            "api/bdd_tails.md",
            "api/resonance.md",
            "api/extensions.md",
        ],
        "Реализация" => [
            "developer/architecture.md",
            "developer/physics_operators.md",
            "developer/traceability.md",
            "theory/14_cost.md",
            "theory/19_production.md",
            "theory/20_optimization_decision_tree.md",
        ],
        "Справочные материалы" => [
            "glossary.md",
            "references.md",
            "references_optimization.md",
        ],
    ],
    doctest = true,
    checkdocs = :exports,
    warnonly = false,
)

include("localize_html.jl")
localize_documenter!(joinpath(@__DIR__, "build"))
