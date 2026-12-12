export linked_sheet_profiles

"""
    linked_sheet_profiles(physical, numerical, scales, grids, donor_center)

Размещает весь ионизованный донорный лист в точке `donor_center`.
Задайте координату как длину с единицей измерения. В структуре должен быть
ровно один легированный слой. Два ближайших центра внутри него получают
неотрицательные линейные веса, которые сохраняют дозу и положение центра
тяжести на неравномерной сетке. Если координата совпадает с центром ячейки,
весь лист попадает в неё. Используйте один профиль для расчёта примесного
рассеяния и периодической задачи Пуассона.
"""
function linked_sheet_profiles(p,n,s,grids,donor_center)
    count(layer->layer.doped,p.layers)==1 ||
        throw(ArgumentError("one donor sheet requires exactly one doped layer"))
    length(grids.x)==length(grids.wˣ)==n.N_z ||
        throw(DimensionMismatch("spatial grid does not match the device"))
    layout = RefOps._spatial_layout(p,n,s)
    RefOps._check_spatial_grid_faces(grids.x,grids.wˣ,layout)
    base = RefOps.build_profiles(p,n,s,grids)
    z = N.scaled_value(donor_center,s,:length)
    isfinite(z) && first(grids.x) ≤ z ≤ last(grids.x) ||
        throw(ArgumentError("donor centre lies outside the available grid centres"))
    right = searchsortedfirst(grids.x,z)
    left = grids.x[right] == z ? right : right-1
    all(i->p.layers[base.layer_index[i]].doped,left:right) ||
        throw(ArgumentError("donor sheet must be resolved inside the doped layer"))
    fraction = left==right ? 0. : (z-grids.x[left])/(grids.x[right]-grids.x[left])
    target = N._scaled_physics(p,s).Nᴰ²ᴰ
    donor = zeros(n.N_z)
    donor[left] = (1-fraction)*target/grids.wˣ[left]
    donor[right] += fraction*target/grids.wˣ[right]
    charge = grids.wˣ.*donor
    isapprox(sum(charge),target;rtol=16eps(Float64)) &&
        isapprox(dot(grids.x,charge),z*target;rtol=16eps(Float64)) ||
        error("donor sheet does not preserve charge and centroid")
    return N.MaterialProfiles(base.Eᶜ,base.mᶻᵣ,base.m_parallelᵣ,base.εᵣ,
        donor,base.x_Al,base.layer_index)
end
