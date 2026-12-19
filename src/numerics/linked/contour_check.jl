# Для всех колец и всех энергий используем тот же центральный блок БДД,
# что на мнимой оси. Внешняя полоса свободна от Σ, обе её стороны
# участвуют в каждом фононном сдвиге.
function _contour_green!(G,D,ctx,z,S,pad,workers)
    nk = length(ctx.cells)
    nz,r = size(ctx.frame)
    ne = length(z)
    count = ne*nk
    slots = _matsubara_resolvent_workers(workers,count)
    lower = fill(Inf,slots)
    N._production_worker_ranges!(count,slots;nested=true) do slot,lo,hi
        w = _matsubara_resolvent_buffers(nz,r)
        floor = Inf
        for a in lo:hi
            e,k = mod1(a,ne),cld(a,ne)
            σ = pad<e<=ne-pad ? view(S,:,:,e-pad,k) : nothing
            g = view(G,:,:,e,k)
            _matsubara_cell!(w,ctx.cells[k],z[e])
            _matsubara_centre!(w,ctx,view(D,:,e,k),σ)
            g .= view(w.X,1:r,1:r)
            _,loss = _matsubara_reciprocity!(w.loss,g)
            floor = min(floor,loss)
        end
        lower[slot] = floor
    end
    return minimum(lower)
end

# Доза и оба множителя меры те же, что для мнимой оси. Левая функция
# окна относится только к интегралу. В уравнении рассеяния остаётся f.
function _contour_density(D,z,rule,μ,kT,weights)
    by_ring = zeros(size(D,1),size(D,3))
    for k in axes(D,3), i in axes(D,1)
        mass = compensation = 0.
        for j in rule.pad+1:length(z)-rule.pad
            f = _contour_fermi((z[j]-μ)/kT)
            window = _contour_fermi((rule.cut-z[j])/rule.tau)
            add = imag(f*window*D[i,j,k])-compensation
            total = mass+add
            compensation = (total-mass)-add
            mass = total
        end
        by_ring[i,k] = -rule.step*weights[k]*mass/π
    end
    all(isfinite,by_ring) || error("нечисловая контурная плотность")
    profile = vec(sum(by_ring;dims=2))
    return (;by_ring=vec(by_ring),profile,number=sum(profile))
end

function _contour_result(rule,ctx,p,thermal,weights,kT,op,electrostatics,workers,observe;
        spectral_plan=nothing)
    (;pad,step,first,phase,y) = rule
    μ = thermal.mu
    n,nk,r = rule.length,p.nk,p.r
    z = [complex(j+phase,y)*step for j in first-pad:first+n+pad-1]
    max(y*step,0.)<π*min(rule.tau,kT) || throw(ArgumentError("пересечение полюса Ферми"))
    plan = _contour_plan(op,rule,z,μ,kT)
    regular = _contour_regular(thermal.G,μ,thermal.omega,thermal.moment,z)
    used = zeros(ComplexF64,r,r,n,nk)
    fixed = _contour_scatter!(similar(used),plan,op,regular,true,workers)
    G = regular
    D = Array{ComplexF64}(undef,p.nz,length(z),nk)
    inner = view(G,:,:,pad+1:pad+n,:)
    fresh,previous = similar(used),similar(used)
    history = NamedTuple[]
    free_count = 0
    last_min = 0.
    # Без смешивания. Восемь прямых подстановок после первого состояния.
    for i in 1:72
        min_G = _contour_green!(G,D,ctx,z,used,pad,workers)
        _contour_scatter!(fresh,plan,op,G,false,workers)
        fresh .+= fixed
        r_sigma = _matsubara_relative(fresh,used)
        r_green = i==1 ? 1. : _matsubara_relative(inner,previous)
        next_min = _matsubara_minimum(fresh)
        min_S = min(last_min,next_min)
        min(min_S,min_G)>=-1e-10 || error("потеря диссипации на контуре")
        free_count = i>1 && max(r_sigma,r_green)<=1e-8 ? free_count+1 : 0
        row = (;step=i,free_count,r_sigma,r_green,min_S,min_G)
        push!(history,row)
        observe(row)
        (free_count>=8 && max(r_sigma,r_green)<=1e-12 || i==72) && break
        copyto!(previous,inner)
        used,fresh = fresh,used
        last_min = next_min
    end
    charge = _contour_density(D,z,rule,μ,kT,weights)
    profile_L1 = norm(charge.profile-thermal.profile,1)
    gauss = _thermal_gauss(electrostatics,thermal.potential,p.target_dimless*charge.profile)
    neutral = abs(charge.number-1)<=1e-10
    update = if neutral
        paired = (;charge.profile,raw_profile=charge.profile)
        state = _matsubara_poisson(electrostatics,thermal.potential,p.target_dimless,paired)
        (;state.delta_U)
    else
        (;)
    end
    passed = free_count>=8 && neutral && profile_L1<=1e-10 &&
        gauss.r_P<=1e-9 && abs(gauss.mean)<=1e-10 && update.delta_U<=1e-7
    report = (;rule...,free_count,history,charge...,profile_L1,gauss.r_P,mean_U=gauss.mean,
        update...,passed)
    result = (;report,used,fresh,previous)
    isnothing(spectral_plan) && return result
    spectrum = -imag.(view(D,:,pad+1:pad+n,:))
    partial = _spectral_line(spectral_plan,rule.y==spectral_plan.low.y,spectrum,weights)
    return (;result...,partial)
end

function _contour_pair(p,ctx,op,thermal,kT,Ω,electrostatics,weights,workers,observe;
        spectral_charge=false)
    grid = linked_contour_grid(_thermal_stride(p,kT,Ω),Ω,kT)
    nodes = ntuple(i->_contour_rule(grid,thermal.mu,Ω,i),2)
    spectral_plan = spectral_charge ? _spectral_rules(nodes[2],nodes[1],thermal.mu,kT) : nothing
    rules = map(1:2) do index
        _contour_result(nodes[index],ctx,p,thermal,weights,kT,op,electrostatics,workers,
            row->observe((;index,row...));spectral_plan)
    end
    profile_L1 = norm(rules[1].report.by_ring-rules[2].report.by_ring,1)
    passed = all(x->x.report.passed,rules) && profile_L1<=1e-10
    pair = (;rules,profile_L1,passed)
    spectral_charge || return pair
    spectral = _spectral_sum(rules[2].partial,rules[1].partial)
    gauss = _thermal_gauss(electrostatics,thermal.potential,p.target_dimless*spectral.profile)
    reference_L1 = [norm(vec(spectral.by_ring)-line.report.by_ring,1) for line in rules]
    imaginary_L1 = norm(spectral.profile-thermal.profile,1)
    consistent = passed && abs(spectral.number-1)<=1e-10 && maximum(reference_L1)<=1e-10 &&
        imaginary_L1<=1e-10 && _thermal_gauss_passed(gauss)
    audit = (;spectral...,reference_L1,imaginary_L1,gauss,consistent)
    return (;pair...,spectral=audit)
end
