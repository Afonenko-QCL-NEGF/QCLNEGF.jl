export linked_bdd_field_probe

"""
    linked_bdd_field_probe(zero, first, role)

Вход диагностического второго шага с раздельной заменой пары инжекций
и потенциала. `zero` содержит свежий выход свободного нуля Z, `first` —
свежий выход A в поле, вычисленный непосредственно из Z. Каждый содержит
`get(name,j,k)` для чтения свежих блоков квадратуры, `mu`, `U` и меру.
Проверка происхождения и совпадения осей исходных файлов лежит на вызывающем.

При `role=:pair` вернётся пара из A и потенциал из Z (B). При
`role=:potential` вернётся пара из Z и потенциал из A (D).
Обе подстановки используют смещение A. Передать результат как `restart`
для одного прямого шага [`linked_bdd_causal_step`](@ref) с `mode=:driven`,
`drive_boundary=:shared_paired` и `verify_transfer=true`. Вещественная
часть и ширина перестраиваются из выбранной пары. Контроль C получается
непосредственно из A. B и D исключаются из истории свободной итерации.
"""
function linked_bdd_field_probe(zero,first,role)
    role isa Symbol && role in (:pair,:potential) ||
        throw(ArgumentError("неизвестная подстановка второго шага"))
    for s in (zero,first)
        s isa NamedTuple && all(k->hasproperty(s,k),(:get,:U,:mu,:order)) &&
            s.U isa AbstractVector{Float64} && !isempty(s.U) && all(isfinite,s.U) &&
            s.mu isa Float64 && isfinite(s.mu) && s.order isa Int && s.order>0 &&
            get(s,:area_rule,nothing)===:midpoint && get(s,:area_stencil,5) in (5,7) &&
            get(s,:limiter,nothing)===:continuous && !get(s,:contour_charge,false) &&
            applicable(s.get,:fresh_n,1,0) ||
            throw(ArgumentError("нужен прямой шаг БДД с равномерной квадратурой"))
    end
    axes(first.U)==axes(zero.U) && first.mu===zero.mu && first.order===zero.order &&
        get(first,:area_stencil,5)===get(zero,:area_stencil,5) &&
        !hasproperty(zero,:drive_shift) && !hasproperty(zero,:drive_boundary) &&
        get(first,:drive_boundary,nothing)===:shared_paired &&
        get(first,:drive_shift,nothing) isa Int && !iszero(first.drive_shift) ||
        throw(ArgumentError("несовместимые состояния нуля и поля"))
    source,potential = role===:pair ? (first,zero) : (zero,first)
    return (;first...,get=source.get,U=copy(potential.U))
end
