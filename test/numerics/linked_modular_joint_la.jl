module LinkedModularJointLATests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const compare = LT.linked_modular_joint_control
const estimate = LT.linked_modular_joint_plan

function fixture(id,shift,factor)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [0.;cumsum(g.wˣ)] .* (1e9s.L₀_m)
    @test faces≈[0.,3.,7.,10.] atol=16eps(Float64)*10
    @test faces[2:3]≈ustrip.(u"nm",phys.interfaces) atol=16eps(Float64)*10
    model = LT.linked_modular_model(id)
    la_options = (;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.,vertex=:cell)
    max_bytes = 2^28
    args = (;shift,la_options,workers=1,periods=3,max_bytes)
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;args...)
    inherited = LT.linked_modular_offgrid(base,factor)
    q = LT.linked_modular_resolved_la(inherited,phys;la_options)
    parent = LT.linked_modular_plan(phys,n,s,g,model;args...)
    fine = LT.linked_modular_offgrid_plan(parent,model,factor;max_bytes)
    cell_moments = id===:M8
    cell = LT.linked_modular_cell_plan(fine.nz,fine.ne,fine.nk,fine.pad,1;level=2,guard_order=2,cell_moments)
    la_sampling = LT.linked_modular_resolved_la_plan(fine,model,phys,s,g;la_options,max_bytes)
    plan = (;fine...,cell,la_sampling,required_bytes=fine.required_bytes+cell.extra_bytes)
    x = LT.linked_modular_seed(q;width=.09,mu=.071,potential=[.017,-.003,-.014])
    for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
        common = 1+.17sin(.27*e+.53i+.21k)
        split = iszero(shift) ? 0. : .09cos(.42*e-.2i)
        x.n[i,i,e,k] *= common+split
        x.p[i,i,e,k] *= common-split
    end
    step = (;quadrature=:adaptive,cell_level=2,guard_order=2,cell_moments,check_pairs=true,
        accelerator=id===:M8 ? :none : :diagonal)
    r = LT.linked_modular_step(q,x;step...)
    return (;base,inherited,q,plan,step,r)
end

# Прямая сумма по ячейкам и кольцам без обращения к готовым метрикам.
# Масштаб для вычитания мощностей включает оба встречных потока.
function check_gap(q,g,a,b)
    (;op,line,units) = q
    number = profile = power = qscale = pscale = 0.
    current,scale = zeros(op.nz+1),zeros(op.nz+1)
    for k in 1:op.nk,e in 1:op.ne
        w = op.wk[k]*op.step*units.spin/(2π)
        j = w*units.current_scale
        v = j*(op.en[e]-line.voltage/2)*units.energy_scale_eV
        for z in 1:op.nz+1
            u,t = a.data.face_current[z,e,k],b.data.face_current[z,e,k]
            current[z] += j*(t-u)
            scale[z] += j*(abs(u)+abs(t))
        end
        for z in 1:op.nz
            i = CartesianIndex(z,z,e,k)
            u,t = real(a.data.L[i]),real(b.data.L[i])
            number += w*(t-u)/units.target_dimless
            profile += w*abs(t-u)/units.target_dimless
            qscale += w*(abs(t)+abs(u))/units.target_dimless
            for (sign,y) in ((-1,a),(1,b))
                gain = real(y.fresh.n[i]*y.data.P[i])
                loss = real(y.fresh.p[i]*y.data.L[i])
                power += sign*v*(gain-loss)
                pscale += abs(v)*(abs(gain)+abs(loss))
            end
        end
    end
    tol = 32eps(Float64)*op.nz*op.ne*op.nk
    @test abs(g.number-number)<=tol*qscale
    @test abs(g.profile-profile)<=tol*qscale
    @test abs(g.current-norm(current,Inf))<=tol*maximum(scale)
    @test abs(g.power-abs(power))<=tol*pscale
    @test g.potential==maximum(abs,a.fresh.U-b.fresh.U)
    @test g.used_n==g.used_p==0.
    weight(X) = sum(op.wk[k]*norm(X[:,:,:,k])^2 for k in 1:op.nk)
    distance(A,B) = sqrt(weight(A-B)/max(weight(A),weight(B),floatmin(Float64)))
    for key in (:G,:L,:P)
        @test g[key]≈distance(a.data[key],b.data[key]) rtol=2.e-12
    end
    @test g.fresh_n≈distance(a.fresh.n,b.fresh.n) rtol=2.e-12
    @test g.fresh_p≈distance(a.fresh.p,b.fresh.p) rtol=2.e-12
    return (;power,rounding=tol*pscale)
end

function check_plan(t)
    (;base,inherited,q,plan,r) = t
    saved = deepcopy(plan)
    price = estimate(plan)
    @test plan==saved
    @test price==(;version=1,extra_bytes=12*16*plan.nz^2*plan.ne*plan.nk+2^20)
    @test plan.la_sampling==q.la_plan && plan.offgrid==q.offgrid
    nominal = plan.required_bytes+plan.la_sampling.extra_bytes+price.extra_bytes
    @test estimate(plan;max_bytes=nominal)==price
    @test_throws ArgumentError estimate(plan;max_bytes=nominal-1)
    @test_throws ArgumentError estimate((;plan...,required_bytes=typemax(Int)))
    @test_throws ArgumentError estimate((;plan...,matrix=plan.offgrid.matrix))
    @test_throws ArgumentError estimate((;plan...,offgrid=(;plan.offgrid...,factor=7)))
    @test_throws ArgumentError estimate((;plan...,la_sampling=(;plan.la_sampling...,extra_bytes=1)))
    @test_throws ArgumentError estimate(Base.structdiff(plan,(;cell=nothing)))
    actual = q.storage.required_bytes+plan.cell.extra_bytes+q.la_plan.extra_bytes+price.extra_bytes
    @test actual<=nominal
    limited(y,n) = (;y...,max_bytes=n)
    @test LT._modular_joint_admit(base,limited(inherited,actual),limited(q,actual),r,true)==price
    @test_throws ArgumentError compare(base,limited(inherited,actual-1),limited(q,actual-1),r)
end

function reject_changes(t,a)
    (;base,inherited,q,r) = t
    c = r.cells
    d = c.direct
    adopt(step) = (;r...,cells=(;c...,direct=step))
    @test_throws ArgumentError compare(base,inherited,q,r;check_pairs=false)
    @test_throws ArgumentError compare(base,inherited,inherited,r)
    @test_throws ArgumentError compare(base,q,q,r)
    @test_throws ArgumentError compare(base,inherited,q,d)
    @test_throws ArgumentError compare(base,inherited,q,(;d...,cells=c))
    @test_throws ArgumentError compare(base,inherited,q,adopt(a.retained))
    @test_throws ArgumentError compare(base,inherited,q,(;a.held...,cells=c))
    @test_throws ArgumentError compare(base,inherited,q,adopt((;d...,used=(;d.used...,n=2d.used.n))))
    @test_throws ArgumentError compare(base,inherited,q,(;r...,fresh=(;r.fresh...,p=2r.fresh.p)))
    changed = (;r.metrics...,fresh=nextfloat(r.metrics.fresh))
    @test_throws ArgumentError compare(base,inherited,q,(;r...,metrics=changed))
    unchecked = (;r.channels...,acoustic=(;r.channels.acoustic...,pairs=nothing))
    @test_throws ArgumentError compare(base,inherited,q,(;r...,channels=unchecked))
end

@testset "LA на подцентрах и интегрирование внутри каждой подъячейки" begin
    for (model,shift,s) in ((:M5,1,3),(:M8,-1,3),(:M5,0,5))
        t = fixture(model,shift,s)
        (;base,inherited,q,step,r) = t
        check_plan(t)
        before = deepcopy(r)
        a = compare(base,inherited,q,r)
        (;retained,held,info) = a
        d = r.cells.direct
        old = LT.linked_modular_resolved_control(base,inherited,q,d)
        @test keys(a)==(:centres,:transfer,:rebuilt,:retained,:held,:info)
        @test keys(info)==(keys(old.info)...,:within,:within_inherited,:exchange_integrated)
        @test all(k->info[k]==old.info[k],keys(old.info))
        @test all(k->a[k]==old[k],(:centres,:transfer,:rebuilt,:retained))
        # Уровень фиксирован. Полный независимый повтор со старой LA
        # содержит те же центры и те же усреднённые электронные матрицы.
        legacy = LT.linked_modular_step(inherited,r.used;step...)
        @test retained==legacy.cells.direct && retained.data===d.data
        @test held==Base.structdiff(legacy,(;cells=nothing))
        @test held.data===r.data && held.used===r.used
        @test held.fresh.U==r.fresh.U && held.fresh.mu==r.fresh.mu
        @test held.metrics.fresh==legacy.metrics.fresh
        @test all(k->k===:acoustic || held.channels[k]==r.channels[k],q.op.channels)
        @test min(info.exchange_integrated.fresh_n,info.exchange_integrated.fresh_p)>0.
        @test all(k->iszero(info.exchange_integrated[k]),(:G,:L,:P,:number,:profile,:current,:potential))
        check_gap(q,info.within,d,r)
        check_gap(inherited,info.within_inherited,retained,held)
        change = check_gap(q,info.exchange_integrated,held,r)
        @test abs(change.power-(r.channels.acoustic.power-held.channels.acoustic.power))<=change.rounding
        @test info.within.power==abs(r.metrics.fresh-d.metrics.fresh)
        products = [row.weight*row.balance.fresh for row in r.cells.info.rows]
        @test abs(r.cells.info.energy.balance.fresh-sum(products))<=16eps(Float64)*sum(abs,products)
        shift==1 && reject_changes(t,a)
        @test before==r
    end
end

end
