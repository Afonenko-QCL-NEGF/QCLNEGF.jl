# В единицах шага прежней равномерной лестницы центры двух дочерних
# участков лежат в ±1/4. Внутри интервала главное значение берём
# аналитически. На верхней линии сохраняем физическую высоту контура.
function _area_shift_kernel(n,y,δ)
    table=_smooth_table(60)
    K=zeros(ComplexF64,3,3,2n)
    for lag in 1-n:n-1
        e=mod1(lag+1,2n)
        a=_smooth_kernel(complex(lag+δ),table)
        b=_smooth_kernel(complex(lag+δ,y),table)
        for i in 1:3
            K[1,i,e]=real(a[i])
            K[2,i,e]=real(b[i])
            K[3,i,e]=imag(b[i])
        end
    end
    N.FFTW.fft!(K,3)
    K ./= 2n
    return K
end

function _area_refine!(store,ctx,sub,kT,raw,nodes,workers,stencil;limiter)
    q=2raw.order
    n=q*sub.length
    g=_area_lattice([(;phase=0.,weight=1.)],stencil)
    fft=_area_lattice_fft(g,n)
    shifts=(-.25,.25)
    kernels=map(δ->_area_shift_kernel(n,q*sub.y,δ),shifts)
    weights=[_field_split_weights((;sub...,phase=sub.phase+node.phase),raw.mu,kT,0)
             for node in nodes]
    W=zeros(ComplexF64,ctx.p.r,ctx.p.r,n)
    G=similar(W)
    ring(x)=reshape(x,size(x)...,1)
    for k in 1:ctx.p.nk
        for j in 1:q
            a=_area_read(raw.get,:fresh_n,j,k,ctx,sub)
            b=_area_read(raw.get,:fresh_p,j,k,ctx,sub)
            _field_injection_axes(ring(a),ring(b),sub.y,workers)
            @views W[:,:,j:q:end].=a.+b
        end
        (;D,F)=_area_derivatives(W,g;limiter)
        for (s,δ) in pairs(shifts)
            _area_width!(G,W,D,F,δ)
            R,H=_area_transform(W,D,F,g,kernels[s],fft,workers)
            for j in 1:q
                pos=2(j-1)+s
                width=G[:,:,j:q:end]
                a,b=similar(width),similar(width)
                _bdd_occupy!(ring(a),ring(b),ring(width),weights[pos])
                store.put(:n,pos,k,a)
                store.put(:p,pos,k,b)
                store.put(:r,pos,k,R[:,:,j:q:end])
                store.put(:h,pos,k,H[:,:,j:q:end])
            end
        end
    end
    return nothing
end
