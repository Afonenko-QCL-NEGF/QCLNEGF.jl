# В контроле исходный узел — это срез фактического входа последней
# подстановки. Потенциал, химический потенциал, торцы и ядра общие.
function _modular_offgrid_pair(q,x)
    (;op,line) = q
    s = q.offgrid.factor
    rows = (s÷2+1):s:op.ne
    coarse = (;n=x.n[:,:,rows,:],p=x.p[:,:,rows,:],x.U,x.mu)
    n,p = similar(x.n),similar(x.p)
    for e in 1:op.ne
        j = cld(e,s)
        a,b = _thermal_pair(op.en[e],x.mu,op.kT)
        for k in 1:op.nk,v in 1:op.nz,u in 1:op.nz
            l,r = coarse.n[u,v,j,k],coarse.p[u,v,j,k]
            if iszero(line.shift)
                width = l+r
                n[u,v,e,k],p[u,v,e,k] = a*width,b*width
            else
                n[u,v,e,k],p[u,v,e,k] = l,r
            end
        end
    end
    return coarse,(;n,p,x.U,x.mu)
end

# Нормировка плотности включает dz в ортонормированных координатах.
# Разность считается до суммирования по кольцам, энергии и координате.
# Если a — результат на исходных центрах, повторяем его s раз с мерой h/s.
function _modular_offgrid_gap(q,a,b,s)
    (;op,units) = q
    function distance(A,B)
        x = y = d = 0.
        for k in 1:op.nk,e in 1:op.ne
            z = cld(e,s)
            w = op.wk[k]
            for j in 1:op.nz,i in 1:op.nz
                v,r = A[i,j,z,k],B[i,j,e,k]
                x += w*abs2(v)
                y += w*abs2(r)
                d += w*abs2(v-r)
            end
        end
        return sqrt(d/max(x,y,floatmin(Float64)))
    end
    local_l1 = 0.
    for k in 1:op.nk,e in 1:op.ne,i in 1:op.nz
        local_l1 += op.wk[k]*abs(real(a.data.L[i,i,cld(e,s),k]-b.data.L[i,i,e,k]))
    end
    profile = local_l1*op.step*units.spin/(2π*units.target_dimless)
    return (;number=b.metrics.I-a.metrics.I,profile,
        current=norm(b.moments.current-a.moments.current,Inf),
        potential=norm(b.fresh.U-a.fresh.U,Inf),
        power=abs(b.metrics.fresh-a.metrics.fresh),
        G=distance(a.data.G,b.data.G),L=distance(a.data.L,b.data.L),
        P=distance(a.data.P,b.data.P),used_n=distance(a.used.n,b.used.n),
        used_p=distance(a.used.p,b.used.p),fresh_n=distance(a.fresh.n,b.fresh.n),
        fresh_p=distance(a.fresh.p,b.fresh.p))
end

function _modular_offgrid_dispersion(q,x)
    s = linked_modular_sigma(x.n,x.p;q.pad,q.workers,q.max_bytes)
    # Отделяем эрмитову часть Σ, в том числе в причинных хвостах.
    for k in 1:q.op.nk,e in 1:q.op.ne,j in 1:q.op.nz,i in 1:q.op.nz
        s[i,j,e+q.pad,k] += .5im*(x.n[i,j,e,k]+x.p[i,j,e,k])
    end
    return s
end

"""
    linked_modular_offgrid_control(base, q, result; check_pairs=true)

Сопоставить прямой шаг на исходных центрах, его кусочно-постоянный
перенос на подцентры и самосогласованную карту на тех же подцентрах.
В нуле переносится Γ с тепловым разделением при каждой энергии, в поле
переносятся n и p отдельно. После каждого переноса заново решаются
обе кинетики, пересобираются обе инжекции и пересчитывается Пуассон.
Разность `integral` показывает эффект смены меры для фиксированного
продолжения. `sources` сравнивает перенос и прямой вход в одной мере.
Ни одна из разностей сама по себе не является оценкой хвоста за окном.
"""
function linked_modular_offgrid_control(base,q,result;check_pairs::Bool=true)
    hasproperty(q,:offgrid) && !hasproperty(base,:offgrid) ||
        throw(ArgumentError("нужны исходная и уточнённая задачи"))
    a,b = base.op,q.op
    d = q.offgrid
    s = d.factor
    d.ne==a.ne && d.step==a.step && d.pad==base.pad && d.shift==base.line.shift &&
        d.matrix==base.storage.matrix && q.pad==s*base.pad && q.line.shift==s*d.shift &&
        q.model==base.model && q.units==base.units && q.dispersion===base.dispersion===:causal &&
        q.line.spaces===base.line.spaces && a.wk==b.wk && a.channels==b.channels &&
        a.x==b.x && a.widths==b.widths && a.radii==b.radii &&
        a.en==b.en[s÷2+1:s:end] && a.en==base.line.z && b.en==q.line.z &&
        length(a.terms)==length(b.terms) &&
        all(t->t[1].shifts==s .* t[2].shifts && t[1].covariance===t[2].covariance &&
            t[1].emission==t[2].emission && t[1].absorption==t[2].absorption,zip(b.terms,a.terms)) ||
        throw(ArgumentError("изменены оси, рама или параметры задачи"))
    _modular_validate_state(q,result.used)
    _modular_validate_state(q,result.fresh)
    !hasproperty(result,:cells) && !hasproperty(result,:radial) && !isnothing(result.window) &&
        q.storage.required_bytes<=q.max_bytes ||
        throw(ArgumentError("нужен полный прямой шаг в пределах памяти"))
    x,y = _modular_offgrid_pair(q,result.used)
    centres = linked_modular_step(base,x;check_pairs)
    transfer = linked_modular_step(q,y;check_pairs)
    integral = _modular_offgrid_gap(q,centres,transfer,s)
    sources = _modular_offgrid_gap(q,transfer,result,1)
    dispersion = _field_norm_ratio(_modular_offgrid_dispersion(q,y),
        _modular_offgrid_dispersion(q,result.used),b.wk)
    all(isfinite,integral) && all(isfinite,sources) && isfinite(dispersion) ||
        error("неконечная ошибка интеграла или переноса")
    info = (;integral,sources,dispersion)
    return (;centres,transfer,info)
end
