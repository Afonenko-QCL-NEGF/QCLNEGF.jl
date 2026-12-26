export linked_bdd_joint_plan, linked_bdd_joint

# Максимальная длина с запасами берётся на объединении двух фаз.
# Вершины общие для всех четырёх вариантов. На GL держим один узел
# и аккумулятор, между подстановками — предыдущие G, Y, L, P.
function _bdd_joint_bytes(p,chain,rule,shift,grid,order,workers,max_dress)
    z,r,k,n,h,d = big.((p.nz,p.r,p.nk,rule.length,rule.pad,abs(shift)))
    g = big(length(p.v.la.emission))+1
    m,b = 2(n+2h),z*(z+1)÷2
    span = m+4d*(chain.periods÷2)
    slots = _matsubara_resolvent_workers(workers,typemax(Int))
    # Обе линии, история опор, новые источники и пересчёт кинетик.
    field = 16k*m*(40r^2+20z+16)+32k*span*(r+2)+512slots*(z+r)^2
    # Ковариации, перенос на обеих границах и рабочие треугольники.
    scattering = 8z^2*(g+1)*k*(k+1)÷2+32g*k^2*b+16k*m*4b+64g*m
    # Рабочие полосы FFT и перенос с мнимой оси.
    basis = _matsubara_grid(grid,false)
    l = big(length(basis.indices))
    contour = 64m*(12+min(32,r^2)*(4slots+1))+32m*l+
        16l^2*g+8l*(32length(basis.x)+16_384+8l)
    report = 16order*k*(z+2)+8*8*(z*k+10z+8m+256)+256big(max_dress)
    bytes = field+scattering+contour+report
    bytes<=typemax(Int) || throw(ArgumentError("переполнение бюджета совместной проверки"))
    return (;field=Int(field),scattering=Int(scattering),contour=Int(contour),
        report=Int(report),required_bytes=Int(bytes))
end

"""
    linked_bdd_joint_plan(p,chain,thermal; thermal_energy,phonon_energy,
        electrostatics,stride,max_bytes,order=2,max_steps=8,max_dress=210,max_upper=72,
        workers=Threads.nthreads(:default),grid=:standard)

Размеры и лимиты четырёх вариантов совместной проверки БДД.
`required_bytes` оценивает основные дополнительные массивы Solver,
без входа, JIT, библиотек и хранения матриц наблюдателем. На полную
проверку нужны восемь подстановок, независимо от порядка GL. Для каждой
из двух дополнительных опор предусмотрен собственный предел итераций.
"""
function linked_bdd_joint_plan(p::LinkedProblem,chain,thermal;thermal_energy,phonon_energy,
        electrostatics,stride,max_bytes,order=2,max_steps=8,max_dress=210,max_upper=72,
        workers=Threads.nthreads(:default),grid=:standard)
    order isa Int && 2<=order<=128 && max_steps isa Int && max_steps>=0 &&
        max_bytes isa Int && max_bytes>=0 && max_dress isa Int && max_dress>0 &&
        max_upper isa Int && max_upper>0 && workers isa Int && workers>0 && !isnothing(p.v.la) ||
        throw(ArgumentError("неверный бюджет, порядок или отсутствует неупругая LA"))
    kT,Ω = _matsubara_real_input.((thermal_energy,phonon_energy))
    rule,shift,_ = _field_contour(thermal,p,chain,electrostatics,kT,Ω,stride)
    rule.phase==.5 && p.v.la.weights_k==p.v.weights_k==p.wk &&
        p.v.la.radii==electrostatics.grids.κ && p.v.lo_plus==transpose(p.v.lo_minus) ||
        throw(ArgumentError("нарушена общая мера или сопряжение переходов БДД"))
    bytes = _bdd_joint_bytes(p,chain,rule,shift,grid,order,workers,max_dress)
    return (;method=:paired_phases,order,workers,grid,max_steps,max_dress,
        max_upper,max_bytes,bytes,bytes.required_bytes,
        fits=bytes.required_bytes<=max_bytes,steps=8,samples=4*(1+order),
        rule,shift,voltage=rule.step*shift)
end

# У двух фаз все фононные и межпериодные сдвиги кратны двум
# полуинтервалам. Проверяем оба конца, включая запас на краях.
function _bdd_joint_axes(ctx,plan,q)
    (;w,scatter,rule,op) = ctx
    shift,step = plan.shift*q,plan.rule.step/q
    offsets = round.(Int,op.shifts./plan.rule.step)
    rule.phase==(q==1 ? .5 : 0.) && rule.y*w.step==plan.rule.y*plan.rule.step &&
        rule.pad==q*plan.rule.pad && w.stride==shift && w.voltage==plan.voltage &&
        w.step==step && length(w.centre)==q*plan.rule.length &&
        scatter.shifts==q.*offsets && op.wk==ctx.p.wk ||
        throw(ArgumentError("изменились оси, сдвиги или высота линии БДД"))
    for (a,δ) in zip([scatter.shifts;shift],[op.shifts;w.voltage]), z in (w.lower,w.upper)
        i = max(1,1-a):min(length(z),length(z)-a)
        err = maximum(j->abs(z[j+a]-z[j]-δ),i)
        err<=128eps(Float64)*max(1.,maximum(abs,z)) ||
            throw(ArgumentError("не согласованы концы сдвинутого перехода"))
    end
    n = length(w.centre)
    energy_groups = _field_energy_groups(n,shift,scatter.shifts,_field_scatter_support(op,scatter))
    return (;q,n,rule.phase,rule.first,rule.pad,rule.y,step,shift,
        w.voltage,offsets=copy(scatter.shifts),shifts=copy(op.shifts),wk=copy(op.wk),energy_groups)
end
