# Ветвь выбирается только по невязкам неизменённого отображения.
# Для широкого шага замороженная производная заполнения выходит за
# принятый радиус 0.15. Отдельно обнаруживаем потерю сокращения за
# две полные истории после включения производной.
_field_singular(e) = e isa LinearAlgebra.SingularException ||
    (e isa LinearAlgebra.LAPACKException && e.info>0)
_field_defect(x) = max(x.r_sigma,x.r_n,x.r_p,x.r_width)

# Поправка меняет две доли одной ширины с противоположными знаками.
# Пока ширина заморожена, заполнение может пройти от нуля до единицы.
# Выход линейного прогноза за весь этот интервал требует совместного
# пересчёта спектра и кинетик до применения экстраполяции.
_field_full_transfer(q) = !haskey(q,:skipped) && q.peak>1.

function _field_joint(errors,history)
    _field_defect(errors)>=.15 && return true
    n = length(history)
    n>=30 || return false
    earlier = minimum(_field_defect,view(history,n-19:n-10))
    recent = minimum(_field_defect,view(history,n-9:n))
    return earlier>2e-10 && min(recent,_field_defect(errors))>=.90earlier
end

@views function _field_candidate_norm!(tmp,x,y,i)
    tmp .= x[:,:,i,:] .- y[:,:,i,:]
    return norm(tmp)
end

function _field_candidates(state,workers=1)
    (;fresh,used) = state
    n = size(used.n,3)
    weights = zeros(n)
    slots = _matsubara_resolvent_workers(workers,n)
    N._production_worker_ranges!(n,slots;nested=true) do _,lo,hi
        r = size(used.n,1)
        tmp = similar(used.n,r,r,size(used.n,4))
        for i in lo:hi
            weights[i] = hypot(_field_candidate_norm!(tmp,fresh.r,used.r,i),
                _field_candidate_norm!(tmp,fresh.n,used.n,i),
                _field_candidate_norm!(tmp,fresh.p,used.p,i))
        end
    end
    # Ограничиваем только работу над предложением. Во всех нормах, в
    # кинетическом блоке и на следующем шаге сохраняется полное окно.
    return partialsortperm(weights,1:min(32,n);rev=true)
end

function _field_blocks!(Y,ctx,state,kernel)
    indices = _field_candidates(state,ctx.workers)
    ks = 1:ctx.p.nk
    e = state.errors
    tol = clamp(1e-5*max(e.r_sigma,e.r_n,e.r_p),1e-14,1e-8)
    n = length(indices)
    accepted,steps,inner,worst = zeros(Int,n),zeros(Int,n),zeros(Int,n),zeros(n)
    # Число шагов Дайсона и GMRES различается по энергиям. Следующий
    # блок берёт освободившаяся задача. Результаты пишутся по рангу z.
    slots = _matsubara_resolvent_workers(ctx.workers,n)
    cursor = Threads.Atomic{Int}(1)
    N._production_worker_ranges!(slots,slots;nested=true) do _,_,_
        work = _field_elastic_workspace(kernel,length(ks))
        while true
            z = Threads.atomic_add!(cursor,1)
            z>n && break
            t = indices[z]
            q = try
                _field_local_solution(kernel,state,t,ks;tol,work)
            catch err
                _field_singular(err) || rethrow()
                continue
            end
            steps[z],inner[z] = q.steps,q.inner
            # При отказе локального решения остаётся исходная подстановка.
            q.error<max(2e-11,50tol) && q.psd>=-1e-12 || continue
            accepted[z] = 1
            worst[z] = q.error
            @views for f in (:r,:n,:p)
                getproperty(Y,f)[:,:,t,:] .= getproperty(q,f)
            end
        end
    end
    return (;count=n,accepted=sum(accepted),steps=sum(steps),inner=sum(inner),worst=maximum(worst))
end

function _field_propose(ctx,state,pre,kernel)
    f = state.fresh
    joint = !isnothing(kernel)
    Y = (;f...,r=copy(f.r),n=copy(f.n),p=copy(f.p))
    blocks = joint ? _field_blocks!(Y,ctx,state,kernel) : nothing
    quality = isnothing(pre.kinetic) ? (;skipped=:singular) :
        _field_kinetic_update!(Y,ctx,state,pre.kinetic;joint)
    peak = joint || haskey(quality,:skipped) || _field_full_transfer(quality) ? 0. :
        _field_spectral_update!(Y,ctx,state,pre.spectral)
    return (;Y,quality,peak,blocks)
end
