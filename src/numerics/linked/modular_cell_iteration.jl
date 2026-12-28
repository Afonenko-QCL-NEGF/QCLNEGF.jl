# Оператор на выбранной мере линеен по направлению при данной Γ.
# Подстановка вспомогательных n,p в дисперсию изменила бы сам оператор.
function _modular_cell_direction(q,x,n,p,rule;cache=nothing)
    out = (;L=zero(n),P=zero(p))
    for (phase,weight) in zip(rule.nodes,rule.weights)
        if !isnothing(cache)
            value = _modular_cell_reuse!(cache,phase,n,p)
        elseif ndims(n)==3
            sigma = _modular_cell_diagonal_sigma(q,x,phase)
            value = _modular_cell_diagonal(q,(;n,p,x.U,x.mu),phase;sigma)
        else
            sigma = _modular_sigma(x.n,x.p;q.pad,q.workers,q.max_bytes,phase)
            shifted = _modular_cell_problem(q,phase)
            value = linked_modular_green(shifted.line,x.U,sigma,n,p)
        end
        _modular_cell_add!(out,value,weight)
    end
    return out
end

function _modular_cell_prepare(q,x,mode,plan;capture=nothing)
    (;high,witness,cache) = _modular_cell_quadrature(q,x,plan)
    response = high.data
    if mode===:thermal
        fresh,m = _modular_thermal(q,x;response=response,capture)
    elseif mode in (:charge,:transfer)
        direction(n,p) = _modular_cell_direction(q,x,n,p,high.rule;cache)
        fresh,m = _modular_charge_trial(q,x;extend=mode===:transfer,response,direction,capture)
    else
        fresh,m = _modular_damped_response(q,x,response;capture)
    end
    return fresh,m,witness
end

function _modular_cell_selection(q,quadrature,level,order,cell_rule=:fejer2,cell_moments=false,
        cell_support=:none;cell_candidate_limit::Int=4096)
    if quadrature===:centres
        isnothing(level) && isnothing(order) ||
            throw(ArgumentError("cell_level и guard_order требуют quadrature=:adaptive"))
        !cell_moments && cell_rule===:fejer2 && cell_support===:none && cell_candidate_limit==4096 ||
            throw(ArgumentError("правило фаз требует адаптивной меры"))
        return nothing
    end
    quadrature===:adaptive || throw(ArgumentError("неизвестная энергетическая квадратура"))
    return _modular_cell_admission(q,something(level,4),something(order,8),cell_rule,cell_moments,cell_support;
        cell_candidate_limit)
end
