export LinkedKineticPlan, scatter_linked_kinetics!

function _kinetic_transfers(p,phonon)
    t = _thermal_transfers(p.en,phonon)
    isnothing(p.v.la) || _check_la_cells(p.v,p.en,p.we,p.wk,p.geo.voltage,p.support,p.energy_scale_eV)
    length(p.wk)==p.nk && p.wk==p.v.weights_k && all(w->isfinite(w) && w>0,p.wk) &&
        size(p.weights)==(p.ne,p.nk) && all(k->all(e->isapprox(p.weights[e,k],
        t.weights[e]*p.wk[k]*(p.spin_degeneracy/(2π));rtol=64eps(Float64)),1:p.ne),1:p.nk) ||
        throw(ArgumentError("transport and collision measures differ"))
    p.v.lo_plus == t.plus && p.v.lo_minus == t.minus &&
        all(isapprox.(p.we,t.weights;rtol=64eps(Float64))) &&
        p.support == tapered_support(p.en) ||
        throw(ArgumentError("expected equal cells, one-cell taper and exact reciprocal LO shifts"))
    return t
end

"""
    LinkedKineticPlan(p; phonon_energy, workers=Threads.nthreads(:default))

Подготовить проекции LO и примесей для повторных шагов с независимыми L и U.
Энергия LO задана в единицах E₀ и соответствует целому числу равных ячеек.
Ковариации должны быть симметричны по входному и выходному кольцам.

План хранит копии исходных данных проекции, чтобы обнаружить и изменения
на месте. Его можно применять при другом поле с теми же Q, ковариациями,
сеткой энергии, сдвигами LO и радиальной мерой. Свойства ванн, вершины LA,
IFR и сплава берутся из текущей задачи. Массивы плана доступны только для
чтения. Число рабочих потоков задаётся отдельно при каждом применении.
"""
struct LinkedKineticPlan{V,LO,IMP}
    vertices::V
    frame::Matrix{ComplexF64}
    lo_covariance::LO
    impurity_covariance::IMP
    energy::Vector{Float64}
    weights_k::Vector{Float64}
    phonon_energy::Float64
    stride::Int

    function LinkedKineticPlan(p::LinkedProblem;phonon_energy,workers::Int=Threads.nthreads(:default))
        t = _kinetic_transfers(p,phonon_energy)
        vertices = _packed_spatial_kernels(p.v;workers)
        lo,imp = copy(p.v.lo_covariance),copy(p.v.impurity_covariance)
        return new{typeof(vertices),typeof(lo),typeof(imp)}(vertices,copy(p.v.coordinate_frame),
            lo,imp,copy(p.en),copy(p.wk),phonon_energy,t.n)
    end
end

function _check_kinetic_plan(plan,p,stride)
    plan.stride==stride && plan.energy==p.en && plan.weights_k==p.wk &&
        plan.frame==p.v.coordinate_frame && plan.lo_covariance==p.v.lo_covariance &&
        plan.impurity_covariance==p.v.impurity_covariance ||
        throw(ArgumentError("kinetic plan differs from the current kernels or grid"))
    return nothing
end

"""
    scatter_linked_kinetics!(dest, occupation, p, plan; workers=Threads.nthreads(:default))
    scatter_linked_kinetics!(dest, occupation, p, plan, workspace; workers=Threads.nthreads(:default), audit=false)

Записать в `dest` все пять источников в порядке `COLLISION_CHANNELS`.
Вход `occupation` размера rank² × 2 × E × k содержит независимые эрмитовы
L и U. У выхода добавлена пятая ось каналов, память с входом не разделяется.
Мера по кольцам равна κ dκ/(2π). За окном энергии вклад сдвига равен нулю.
При наличии неупругой LA её сдвиги действуют отдельно от сдвига LO.
По умолчанию LA вычисляется прямой суммой. Пятый аргумент из
[`field_la_workspace`](@ref) включает проверяемую БПФ только для LA.
Для итогового шага укажите `audit=true` и проверьте `workspace.last`
(режим `:freeze` или `:direct`).
"""
function scatter_linked_kinetics!(dest::AbstractArray{Float64,5},occupation::AbstractArray{Float64,4},
        p::LinkedProblem,plan::LinkedKineticPlan;workers::Int=Threads.nthreads(:default))
    return _apply_kinetics!(dest,occupation,p,plan,scatter_la_packed!,workers)
end

function _apply_kinetics!(dest,occupation,p,plan,acoustic!,workers)
    t = _kinetic_transfers(p,plan.phonon_energy)
    _check_kinetic_plan(plan,p,t.n)
    all(isfinite,occupation) || throw(ArgumentError("nonfinite kinetic occupation"))
    return _scatter_kinetic_pair!(dest,occupation,p.v,plan.vertices,t.n,acoustic!;workers)
end
