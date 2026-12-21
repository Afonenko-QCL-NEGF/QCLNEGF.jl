export linked_bdd_refinement

function _bdd_cell_counts(n,nz,cells)
    changes = (;N_z=nz,spatial_layer_cells=cells)
    return N.NumericalParameters(;
        (k=>get(changes,k,getproperty(n,k)) for k in fieldnames(N.NumericalParameters))...)
end

# Цель на внутренней грани помечает две соседние ячейки. У шва обе
# стороны принадлежат одному периодическому профилю.
function _bdd_mark_cells!(split,faces,z,tol)
    if abs(z-first(faces)) <= tol || abs(z-last(faces)) <= tol
        split[1] = split[end] = true
    else
        lo = searchsortedfirst(faces,z-tol)-1
        hi = searchsortedlast(faces,z+tol)
        1 <= lo <= hi <= length(split) ||
            throw(ArgumentError("цель сгущения вне периода"))
        split[lo:hi] .= true
    end
end

function _bdd_bisect(faces,split,tol,max_cells)
    n = length(split)
    m = count(split)
    m <= max_cells-n ||
        throw(ArgumentError("лимит $max_cells ячеек БДД, к $n нужно добавить $m"))
    out = Vector{Float64}(undef,n+m+1)
    out[1] = first(faces)
    j = 1
    for i in eachindex(split)
        a,b = faces[i],faces[i+1]
        if split[i]
            b-a > 4tol || throw(ArgumentError("сгущение БДД достигло точности координаты"))
            j += 1
            out[j] = a+(b-a)/2
        end
        j += 1
        out[j] = b
    end
    return out
end

"""
    linked_bdd_refinement(p,n,s; max_cells, uniform_levels=0, interface_levels=0,
                          donor_levels=0, donor_center=nothing, donor_profile=:sheet)

Сгустить исходную сетку `build_grids(p,n,s)` вложенным делением пополам.
После общего деления на каждом локальном уровне делятся ячейки, касающиеся
одного из `p.interfaces` или содержащие точку `donor_center` с единицей длины.
На общей грани делятся обе ячейки, на шве также учитывается соседний период.
Общая ячейка двух целей делится один раз за уровень.

По умолчанию заданный центр относится к донорному листу. Для
`donor_profile=:layer` он задаёт центр тяжести объёмного распределения
из `build_profiles`. В этом случае сгущение меняет ширины ячеек,
сохраняя постоянную концентрацию внутри легированных слоёв.

Результат содержит новые `n` и `g`, грани `faces_nm` в нм, индекс исходной
ячейки `parent` от единицы и рецепт `refinement` для [`linked_bdd_chain`](@ref).
Параметры мод и все остальные оси сохраняются. Пересоберите донорный
профиль, базис и операторы на новых ячейках. Превышение `max_cells`
останавливает деление до выделения следующей сетки.
"""
function linked_bdd_refinement(p,n,s; max_cells::Int, uniform_levels::Int=0,
        interface_levels::Int=0, donor_levels::Int=0, donor_center=nothing,
        donor_profile::Symbol=:sheet)
    donor_profile in (:sheet,:layer) ||
        throw(ArgumentError("неизвестный профиль доноров"))
    n.N_z <= max_cells && min(uniform_levels,interface_levels,donor_levels) >= 0 ||
        throw(ArgumentError("нужны неотрицательные уровни и лимит не меньше $(n.N_z) ячеек"))
    interface_levels > 0 && isempty(p.interfaces) &&
        throw(ArgumentError("нет заданных интерфейсов для сгущения БДД"))
    donor_levels > 0 && isnothing(donor_center) &&
        throw(ArgumentError("для сгущения у доноров укажите центр листа"))
    donor_center_nm = isnothing(donor_center) ? nothing : Float64(ustrip(u"nm",donor_center))
    refinement = (;base_nz=n.N_z,base_cells=deepcopy(n.spatial_layer_cells),
        uniform_levels,interface_levels,donor_levels,donor_center_nm)
    g = RefOps.build_grids(p,n,s)
    layout = RefOps._spatial_layout(p,n,s)
    tol = layout.tolerance
    unit_nm = 1e9s.L₀_m
    original = [g.x .- g.wˣ./2; last(g.x)+last(g.wˣ)/2]
    faces = copy(original)
    # Исключаем накопление ошибок при повторении разбиения у стыка слоёв.
    for z in layout.faces
        faces[_linked_matching_face(faces,z,tol)] = z
    end
    for _ in 1:uniform_levels
        faces = _bdd_bisect(faces,trues(length(faces)-1),tol,max_cells)
    end
    for level in 1:max(interface_levels,donor_levels)
        split = falses(length(faces)-1)
        if level <= interface_levels
            for site in p.interfaces
                _bdd_mark_cells!(split,faces,N.scaled_value(site,s,:length),tol)
            end
        end
        if level <= donor_levels
            _bdd_mark_cells!(split,faces,donor_center_nm/unit_nm,tol)
        end
        faces = _bdd_bisect(faces,split,tol,max_cells)
    end
    faces_nm = faces .* unit_nm
    if length(faces) > length(original)
        parent,_ = _linked_spatial_cell_embedding(original .* unit_nm,faces_nm,layout.faces .* unit_nm)
        ends = [searchsortedfirst(faces,layout.faces[i+1])-1 for i in layout.layer_ends]
        n = _bdd_cell_counts(n,length(parent),diff([0;ends]))
        w = diff(faces)
        x = faces[1:end-1] .+ w./2
        g = N.ModelGrids(x,w,g.ε,g.wᴱ,g.trusted_energy,g.κ,g.wᵏ,g.qᶻ,g.wᑫᶻ,g.φ)
    else
        parent = collect(1:n.N_z)
    end
    _check_linked_period(p,s,g,n.N_z)
    if donor_profile===:layer
        refinement = (;refinement...,donor_profile)
        if !isnothing(donor_center_nm)
            dose = g.wˣ .* RefOps.build_profiles(p,n,s,g).Nᴰ
            abs(unit_nm*dot(g.x,dose)/sum(dose)-donor_center_nm) <= 16eps(Float64)*last(faces_nm) ||
                throw(ArgumentError("центр объёмного распределения доноров не совпадает с заданным"))
        end
    elseif !isnothing(donor_center_nm)
        linked_sheet_profiles(p,n,s,g,donor_center_nm*u"nm")
    end
    return (;n,g,refinement,faces_nm,parent)
end

function _bdd_rebuild_grid(p,n,s,profiles,refinement)
    isnothing(refinement) && return RefOps.build_grids(p,n,s)
    (;base_nz,base_cells,uniform_levels,interface_levels,donor_levels,donor_center_nm) = refinement
    coarse = _bdd_cell_counts(n,base_nz,base_cells)
    donor_center = isnothing(donor_center_nm) ? nothing : donor_center_nm*u"nm"
    donor_profile = get(refinement,:donor_profile,:sheet)
    target = linked_bdd_refinement(p,coarse,s; max_cells=n.N_z,
        uniform_levels,interface_levels,donor_levels,donor_center,donor_profile)
    target.n.N_z == n.N_z && target.n.spatial_layer_cells == n.spatial_layer_cells ||
        throw(ArgumentError("число ячеек по слоям не соответствует сгущению БДД"))
    if donor_profile===:layer || !isnothing(donor_center)
        expected = donor_profile===:layer ? RefOps.build_profiles(p,n,s,target.g) :
            linked_sheet_profiles(p,n,s,target.g,donor_center)
        isapprox(expected.Nᴰ,profiles.Nᴰ;rtol=64eps(Float64)) ||
            throw(ArgumentError("профиль доноров не соответствует рецепту сгущения БДД"))
    end
    return target.g
end
