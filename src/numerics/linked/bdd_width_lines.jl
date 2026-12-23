# Пара (i,j) проходит всю полосу. D,F живут только в первых n
# отсчётах входа БПФ, до преобразования из них восстанавливаем две
# ширины при удвоении меры. Вторая половина БПФ всегда нулевая.
function _width_column_load!(X,widths,columns,source,control,g,shifts)
    (;W,n,entries,io)=source
    (;factors,seals)=control
    count=length(columns)
    raw=view(first(widths),:,1:count)
    _width_column_read!(raw,W,1:n,columns,entries,io)
    fill!(X,0.)
    for (c,a) in enumerate(columns)
        for seal in seals
            data=reinterpret(UInt8,view(raw,seal.energies,c))
            sha256(data)==seal.hashes[a] ||
                throw(ArgumentError("изменилась Γ между подбором ограничителя и БПФ"))
        end
        @inbounds for e in 1:n
            d,f=_width_column_pair(raw,e,c,g.diff)
            X[1,c,e]=raw[e,c]
            X[2,c,e]=factors[e]*d
            X[3,c,e]=factors[e]*f
        end
    end
    if length(shifts)==2
        WDF=ntuple(i->view(X,i:i,1:count,1:n),3)
        for s in eachindex(shifts)
            dst=reshape(transpose(view(widths[s],:,1:count)),1,count,n)
            _area_width!(dst,WDF...,shifts[s])
        end
    end
    return nothing
end

function _width_column_output!(R,H,Hji,Y,entries)
    for (c,(i,j)) in enumerate(entries)
        @inbounds for e in axes(R,1)
            a,x,y=Y[1,c,e],Y[2,c,e],Y[3,c,e]
            if i==j
                R[e,c]=real(a)
                H[e,c]=Hji[e,c]=complex(real(x),real(y))
            else
                R[e,c]=a
                H[e,c]=x+im*y
                Hji[e,c]=conj(x)+im*conj(y)
            end
        end
    end
    return nothing
end

function _width_column_pass(emit,source,control,g,shifts,kernels,fft,workers)
    (;entries,n,io)=source
    (;forward,backward,block)=fft
    groups=cld(length(entries),block)
    N._production_worker_ranges!(groups,min(groups,workers);nested=true) do _,lo,hi
        X=Array{ComplexF64}(undef,3,block,2n)
        Y=similar(X)
        widths=map(_->Matrix{ComplexF64}(undef,n,block),shifts)
        buffers=ntuple(_->similar(first(widths)),3)
        for t in lo:hi
            cols=(t-1)*block+1:min(t*block,length(entries))
            pairs=view(entries,cols)
            R,H,Hji=map(a->view(a,:,1:length(cols)),buffers)
            _width_column_load!(X,widths,cols,source,control,g,shifts)
            forward*X
            for s in eachindex(shifts)
                K=kernels[s]
                @views for e in 1:2n
                    mul!(Y[:,:,e],K[:,:,e],X[:,:,e])
                end
                backward*Y
                _width_column_output!(R,H,Hji,Y,pairs)
                width=view(widths[s],:,1:length(cols))
                all(a->all(isfinite,a),(width,R,H,Hji)) ||
                    throw(ArgumentError("нечисловая линия Коши"))
                lock(io) do
                    emit((;columns=cols,entries=pairs,shift=shifts[s],width,R,H,Hji))
                end
            end
        end
    end
    return nothing
end

"""
    linked_bdd_width_lines(emit, W, height; area_stencil=7, limiter=:continuous,
        refine=false, block=2, workers=1)

Экспериментальная выдача двух дисперсионных линий одного кольца по
блокам пар индексов. Поддержана равномерная мера `:midpoint` после
объединения q позиций каждой энергетической ячейки. Узел позиции j
ячейки e имеет номер `q*(e-1)+j`. Для n исходных узлов укажите
`height=q*y` в единицах расстояния между этими узлами.

Ширина Γ задаётся в E₀ одним из трёх способов.

* Эрмитовы матрицы r×r×n типа ComplexF64 или Float64.
* Верхний треугольник n×B, где B=r(r+1)/2. Столбцы идут в порядке
  `[(i,j) for j in 1:r for i in 1:j]`. Допустимы те же два типа.
* `W=(;rank=r,length=n,read!)`. Функция `read!(dest,energies,columns)`
  заполняет ComplexF64 в форме энергия × столбец на указанных диапазонах.
  Первый проход читает все столбцы участками до 38 узлов, второй читает
  до `block` столбцов целиком. Между проходами Γ обязана совпасть по байтам.

Вызов `emit(row)` получает `columns`, пары `entries`, сдвиг `shift` и четыре
матрицы n×length(columns) в E₀. `width` и `R` содержат верхний треугольник
ширины и эрмитовой дисперсии на действительной оси. `H` и `Hji` содержат
обе ориентации верхней комплексной линии, без сопряжения при чтении.
При удвоении выдаются оба сдвига −1/4 и +1/4 от каждого исходного узла,
иначе один нулевой сдвиг. При нескольких исполнителях порядок блоков
произвольный. Чтение и выдача сериализованы, буферы выдачи действуют
только до возврата из `emit`. При исключении весь результат неполон.

Возвращаются вектор общих для каждой матрицы множителей Эрмита и
расчёт памяти [`linked_bdd_width_storage`](@ref). Инжекции n и p свободного
шага остаются отдельным входом вызывающей стороны.
"""
function linked_bdd_width_lines(emit,W,height;area_stencil=7,limiter=:continuous,
        refine=false,block=2,workers=1)
    r,n=_width_column_axes(W)
    storage=linked_bdd_width_storage(r,n;block,workers,refine)
    height isa Real && !(height isa Bool) && 0<Float64(height)<Inf &&
        limiter in (:continuous,:dyadic) || throw(ArgumentError("параметры дисперсии Γ"))
    g=_area_lattice([(;phase=0.,weight=1.)],area_stencil)
    entries=[(i,j) for j in 1:r for i in 1:j]
    source=(;W,r,n,entries,io=ReentrantLock())
    slots=_matsubara_resolvent_workers(workers,n)
    control=_width_column_factors(source,g,limiter,slots)
    shifts=refine ? (-.25,.25) : (0.,)
    kernels=map(δ->refine ? _area_shift_kernel(n,Float64(height),δ) :
                       _area_lattice_kernel(g,n,Float64(height)),shifts)
    fft=_area_lattice_fft(g,n;block=storage.block)
    _width_column_pass(emit,source,control,g,shifts,kernels,fft,slots)
    return (;control.factors,storage)
end
