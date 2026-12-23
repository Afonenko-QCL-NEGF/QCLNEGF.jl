# Плотность в долях донорного листа и матрица спектральной массы
# интегрируются отдельно по каждому кольцу. Для токов (А/см²) и потока
# энергии (Вт/см²) сохраняем скалярные вклады, чтобы воспроизвести порядок
# (кольцо, энергия) из _field_moments при произвольной ширине полосы.
function _bdd_strip_moments(p,w)
    iszero(w.stride) && iszero(w.voltage) && !isempty(w.centre) ||
        throw(ArgumentError("полосы наблюдаемых требуют меру нулевого поля"))
    n=length(w.centre)
    T,D,direct,FA=ntuple(_->zeros(p.nz,p.nk),4)
    mass=zeros(ComplexF64,p.r,p.r,p.nk)
    current,bare=ntuple(_->Array{Float64}(undef,p.nz+1,n,p.nk),2)
    upper=Array{Float64}(undef,p.nz-1,n,p.nk)
    rates=Array{Float64}(undef,2,n,p.nk)
    return (;T,D,direct,FA,mass,current,bare,upper,rates,next=Ref(1))
end

function _bdd_strip_observe!(acc,p,w,chain,rows,lo,hi,used,fresh)
    rows isa AbstractUnitRange{Int} && !isempty(rows) && first(rows)==acc.next[] &&
        last(rows)<=length(w.centre)==size(acc.rates,2) && iszero(w.stride) &&
        iszero(w.voltage) || throw(ArgumentError("нарушен порядок полос нулевого поля"))
    n,h=lo.kinetics[1],lo.kinetics[2]
    m=length(rows)
    all(x->size(x)==(p.r,p.r,m,p.nk),
        (lo.green,n.green,h.green,used.n,used.p,fresh.n,fresh.p)) &&
        size(lo.diagonal)==size(hi.diagonal)==size(n.density)==size(h.density)==(p.nz,m,p.nk) &&
        size(n.flow)==size(h.flow)==(p.nz+1,m,p.nk) && size(hi.anti)==(p.nz-1,m,p.nk) ||
        throw(DimensionMismatch("ожидались только центральные строки полосы"))
    for k in 1:p.nk
        weight=p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        a=p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        A=view(acc.mass,:,:,k)
        for (u,j) in enumerate(rows)
            e=w.centre[j]
            v=view(lo.green,:,:,u,k)
            A .+= (im*w.step/(2π)) .* (v .- v')
            for i in 1:p.nz
                acc.T[i,k] -= 2weight*imag(w.Fy[e]*hi.diagonal[i,u,k])
                acc.D[i,k] += weight*((w.fb[e]+w.B[e])*n.density[i,u,k]-w.F[e]*h.density[i,u,k])
                acc.direct[i,k] += weight*n.density[i,u,k]
                acc.FA[i,k] -= 2weight*w.F[e]*imag(lo.diagonal[i,u,k])
            end
            for i in 1:p.nz+1
                L=n.flow[i,u,k]
                if i==1 || i==p.nz+1
                    d=i==1 ? -2a*L : 2a*L
                    acc.bare[i,j,k]=acc.current[i,j,k]=d
                else
                    factor=2a*chain.links[i-1]
                    T=w.Fy[e]*hi.anti[i-1,u,k]
                    acc.bare[i,j,k]=factor*L
                    acc.current[i,j,k]=factor*((w.fb[e]+w.B[e])*L-w.F[e]*h.flow[i,u,k]+real(T))
                    acc.upper[i-1,j,k]=factor*p.energy_scale_eV*imag(w.upper[e])*imag(T)
                end
            end
            for (t,S) in enumerate((used,fresh))
                acc.rates[t,j,k]=real(dot(view(S.n,:,:,u,k),view(h.green,:,:,u,k))-
                    dot(view(S.p,:,:,u,k),view(n.green,:,:,u,k)))
            end
        end
    end
    acc.next[]=last(rows)+1
    return nothing
end

function _bdd_strip_totals(acc,p,w,chain)
    n=length(w.centre)
    acc.next[]==n+1 && n==size(acc.rates,2) && iszero(w.stride) && iszero(w.voltage) ||
        throw(ArgumentError("неполная мера полос нулевого поля"))
    (;T,D,FA)=acc
    by_ring=T+D
    charge=(;profile=vec(sum(by_ring;dims=2)),by_ring,number=sum(by_ring),
        thermal=sum(T),correction=sum(D),direct_number=sum(acc.direct),
        direct_difference=norm(by_ring-acc.direct,1),
        zero_measure=(;T=vec(T),D=vec(D),I=vec(acc.direct),FA=vec(FA)))
    spec=[norm(view(acc.mass,:,:,k)-I)/sqrt(p.r) for k in 1:p.nk]
    current,direct,flux=ntuple(_->zeros(p.nz+1),3)
    seam,collision=zeros(n,2),zeros(n,2)
    power=zeros(2)
    for k in 1:p.nk, (j,e) in enumerate(w.centre)
        a=p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        energy=(real(w.lower[e])-w.voltage/2)*p.energy_scale_eV
        seam[j,1] += acc.bare[1,j,k]
        seam[j,2] += acc.bare[end,j,k]
        for i in 1:p.nz+1
            current[i] += acc.current[i,j,k]
            direct[i] += acc.bare[i,j,k]
            # В прямом ходе два отдельных округления. На швах нет
            # поправки от мнимой части энергии верхней линии.
            if 1<i<p.nz+1
                flux[i] -= acc.upper[i-1,j,k]
            end
            flux[i] += acc.current[i,j,k]*energy
        end
        for t in 1:2
            b=acc.rates[t,j,k]
            collision[j,t] += a*b
            power[t] += a*energy*b
        end
    end
    mismatch=sum(abs(seam[j,2]-seam[j,1]) for j in 1:n)
    defect=seam[:,2]-seam[:,1]-collision[:,1]
    field=w.voltage*p.energy_scale_eV*current[1]
    balance=(;spread=maximum(current)-minimum(current),seam_L1=mismatch,
        continuity_L1=norm(defect,1),collision_used=sum(collision[:,1]),
        collision_fresh=sum(collision[:,2]),energy_continuity=flux[end]-flux[1]-power[1],
        seam_power=field+flux[end]-flux[1],field,used=power[1],fresh=power[2],
        field_plus_used=field+power[1],field_plus_fresh=field+power[2])
    flow=(;current,direct,flux,seam,collision,balance)
    return (;charge,flow,spec)
end
