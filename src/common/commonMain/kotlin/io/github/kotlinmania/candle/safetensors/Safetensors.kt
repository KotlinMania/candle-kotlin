// port-lint: source safetensors.rs
package io.github.kotlinmania.candle.safetensors

import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.op.BackpropOp
import io.github.kotlinmania.candle.storage.Storage
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.candle.tensor.fromStorage
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.asRef
import io.github.kotlinmania.rustlang.core.ptr.copyNonoverlapping
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.asRef
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.safetensors.tensor.Dtype
import io.github.kotlinmania.safetensors.tensor.TensorView
import io.github.kotlinmania.safetensors.tensor.serializeToFile
import io.github.kotlinmania.rustlang.core.result.Result as RustResult
import io.github.kotlinmania.safetensors.tensor as st

// Module to load `safetensor` files into CPU/GPU memory.
//
// There are multiple ways to load tensors from safetensor files:
// - `load` function for loading directly into memory and returning a HashMap of tensors
// - `MmapedSafetensors` for memory mapping files and avoiding full allocation
// - `SliceSafetensors` for working with in-memory buffers
// - `BufferedSafetensors` for owning a buffer of data
//
// Tensors can also be serialized to safetensor format using the `save` function or
// `Tensor.saveSafetensors` method.

public fun fromDtype(value: DType): Dtype =
    when (value) {
        DType.U8 -> Dtype.U8
        DType.U32 -> Dtype.U32
        DType.I16 -> Dtype.I16
        DType.I32 -> Dtype.I32
        DType.I64 -> Dtype.I64
        DType.Bf16 -> Dtype.Bf16
        DType.F16 -> Dtype.F16
        DType.F32 -> Dtype.F32
        DType.F64 -> Dtype.F64
        DType.F8e4m3 -> Dtype.F8E4m3
        DType.F6e2m3 -> Dtype.F6E2m3
        DType.F6e3m2 -> Dtype.F6E3m2
        DType.F4 -> Dtype.F4
        DType.F8e8m0 -> Dtype.F8E8m0
    }

public fun tryFromDType(value: Dtype): Result<DType> =
    when (value) {
        Dtype.U8 -> RustResult.Ok(DType.U8)
        Dtype.U32 -> RustResult.Ok(DType.U32)
        Dtype.I16 -> RustResult.Ok(DType.I16)
        Dtype.I32 -> RustResult.Ok(DType.I32)
        Dtype.I64 -> RustResult.Ok(DType.I64)
        Dtype.Bf16 -> RustResult.Ok(DType.Bf16)
        Dtype.F16 -> RustResult.Ok(DType.F16)
        Dtype.F32 -> RustResult.Ok(DType.F32)
        Dtype.F64 -> RustResult.Ok(DType.F64)
        Dtype.F8E4m3 -> RustResult.Ok(DType.F8e4m3)
        Dtype.F6E2m3 -> RustResult.Ok(DType.F6e2m3)
        Dtype.F6E3m2 -> RustResult.Ok(DType.F6e3m2)
        Dtype.F4 -> RustResult.Ok(DType.F4)
        Dtype.F8E8m0 -> RustResult.Ok(DType.F8e8m0)
        else -> {
            val dtype = value
            RustResult.Err(Error.UnsupportedSafeTensorDtype(dtype))
        }
    }

public fun Tensor.dtypeView(): Dtype = this.dtype().into()

public fun Tensor.shapeView(): List<Int> = this.shape().dims()

public fun Tensor.data(): List<UByte> {
    // This copies data from GPU to CPU.
    // Note: Avoid the unwrap here.
    return convertBack(this).unwrap()
}

public fun Tensor.dataLen(): Int {
    val n: Int = this.shape().elemCount()
    val bytesPerElement = this.dtype().sizeInBytes()
    return n * bytesPerElement
}

public fun Tensor.dtype(): Dtype = this.dtype().into()

public fun Tensor.shape(): List<Int> = this.dims()

public fun Tensor.saveSafetensors(name: String, filename: Path): Result<Unit> {
    val data = listOf(Pair(name, this.clone()))
    return RustResult.Ok<Unit, Error>(when (val tryResult = serializeToFile(data, null, filename)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) })
}

public fun <T : WithDType<T>> convertSlice(data: List<UByte>, shape: List<Int>, device: Device): Result<Tensor> {
    val sizeInBytes = T.DTYPE.sizeInBytes()
    val elemCount = data.size / sizeInBytes
    return if ((data.asPtr().rawAddress.toInt()).isMultipleOf(sizeInBytes)) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        val data1: List<T> = linearSliceView((data.asPtr()).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, elemCount.toInt(), UnresolvedTypeLayout<T>())
        Tensor.fromSlice(data1, shape, device)
    } else {
        // Note: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        val c: List<T> = ArrayList(elemCount)
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        run {
            copyNonoverlapping(data.asPtr(), (c.asMutPtr()).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, data.size, typeLayoutT = PrimitiveLayouts.U8)
            c.setLen(elemCount)
        }
        Tensor.fromSlice(c, shape, device)
    }
}

public fun <T, U : WithDType<U>> convertSliceWithCast(data: List<UByte>, shape: List<Int>, device: Device, conv: (T) -> Result<U>, typeLayoutT: TypeLayout<T> = UnresolvedTypeLayout()): Result<Tensor> {
    val sizeInBytes = sizeOf<T>(typeLayoutT = typeLayoutT)
    val elemCount = data.size / sizeInBytes
    return if ((data.asPtr().rawAddress.toInt()).isMultipleOf(sizeInBytes)) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        val data1: List<T> = linearSliceView((data.asPtr()).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, elemCount.toInt(), typeLayoutT)
        val data2 = when (val tryResult = data1.map({ t -> conv(t) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        Tensor.fromVec(data2, shape, device)
    } else {
        // Note: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        val c: List<T> = ArrayList(elemCount)
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        run {
            copyNonoverlapping(data.asPtr(), (c.asMutPtr()).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, data.size, typeLayoutT = PrimitiveLayouts.U8)
            c.setLen(elemCount)
        }
        val c1 = when (val tryResult = c.map(conv).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        Tensor.fromVec(c1, shape, device)
    }
}

public fun <T, U : WithDType<U>> convertWithCast(view: TensorView, device: Device, conv: (T) -> Result<U>, typeLayoutT: TypeLayout<T> = UnresolvedTypeLayout()): Result<Tensor> = convertSliceWithCast<T, U, (T) -> Result<U>>(view.data(), view.shape(), device, conv, typeLayoutT = typeLayoutT)

public fun <T : WithDType<T>> convert(view: TensorView, device: Device): Result<Tensor> = convertSlice<T>(view.data(), view.shape(), device)

public fun <T : WithDType<T>> convertBack(vs: List<T>): List<UByte> {
    val sizeInBytes = T.DTYPE.sizeInBytes()
    val length = vs.size * sizeInBytes
    val capacity = vs.capacity() * sizeInBytes
    val ptr = (vs.asMutPtr()).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }
    // Don't run the destructor for Vec<T>
    forget(vs)
    // SAFETY:
    //
    // Every T is larger than u8, so there is no issue regarding alignment.
    // This re-interpret the Vec<T> as a Vec<u8>.
    return Vec.fromRawParts(ptr, length, capacity)
}

public interface Load {
    public fun load(device: Device): Result<Tensor>
}

public fun TensorView.load(device: Device): Result<Tensor> = convert(this, device)

public fun Tensor.Companion.fromRawBuffer(data: List<UByte>, dtype: DType, shape: List<Int>, device: Device): Result<Tensor> {
    return when (dtype) {
        DType.U8 -> convertSlice<UByte>(data, shape, device)
        DType.U32 -> convertSlice<UInt>(data, shape, device)
        DType.I16 -> convertSlice<Short>(data, shape, device)
        DType.I32 -> convertSlice<Int>(data, shape, device)
        DType.I64 -> convertSlice<Long>(data, shape, device)
        DType.Bf16 -> convertSlice<Bf16>(data, shape, device)
        DType.F16 -> convertSlice<F16>(data, shape, device)
        DType.F32 -> convertSlice<Float>(data, shape, device)
        DType.F64 -> convertSlice<Double>(data, shape, device)
        DType.F8e4m3 -> convertSlice<F8e4m3>(data, shape, device)
        DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
            // For dummy types, create storage with raw bytes
            val storage =
                when (device) {
                    Device.Cpu -> {
                        val cpuStorage =
                            when (dtype) {
                                DType.F6e2m3 -> CpuStorage.F6E2M3(data.toMutableList())
                                DType.F6e3m2 -> CpuStorage.F6E3M2(data.toMutableList())
                                DType.F4 -> CpuStorage.F4(data.toMutableList())
                                DType.F8e8m0 -> CpuStorage.F8E8M0(data.toMutableList())
                                else -> error("unreachable")
                            }
                        Storage.Cpu(cpuStorage)
                    }
                    is Device.Cuda -> {
                        return RustResult.Err<Tensor, Error>(Error.Msg("CUDA support not compiled".toString()))
                    }
                    is Device.Metal -> {
                        return RustResult.Err<Tensor, Error>(Error.Msg("Metal support not compiled".toString()))
                    }
                }
            val op = BackpropOp.none()
            RustResult.Ok<Tensor, Error>(fromStorage(storage, shape, op, false))
        }
    }
}

public fun convertDummy(view: TensorView, device: Device): Result<Tensor> {
    // For dummy types, we'll create the appropriate storage variant that preserves
    // both the raw data and the correct dtype
    val (dtype, dtypeName) =
        when (view.dtype()) {
            Dtype.F6E2m3 -> Pair(DType.F6e2m3, "F6_E2M3 (MX6)")
            Dtype.F6E3m2 -> Pair(DType.F6e3m2, "F6_E3M2 (MX6)")
            Dtype.F4 -> Pair(DType.F4, "F4 (MX4)")
            Dtype.F8E8m0 -> Pair(DType.F8e8m0, "F8_E8M0")
            else -> error("convert_dummy called with non-dummy dtype")
        }
    // Load the raw bytes
    val data = view.data()
    val shape = view.shape()
    // Create storage with the appropriate dummy type variant
    val storage =
        when (device) {
            Device.Cpu -> {
                val cpuStorage =
                    when (dtype) {
                        DType.F6e2m3 -> CpuStorage.F6E2M3(data.toVec())
                        DType.F6e3m2 -> CpuStorage.F6E3M2(data.toVec())
                        DType.F4 -> CpuStorage.F4(data.toVec())
                        DType.F8e8m0 -> CpuStorage.F8E8M0(data.toVec())
                        else -> error("unreachable")
                    }
                Storage.Cpu(cpuStorage)
            }
            is Device.Cuda -> {
                return RustResult.Err<Tensor, Error>(Error.Msg("CUDA support not compiled".toString()))
            }
            is Device.Metal -> {
                return RustResult.Err<Tensor, Error>(Error.Msg("Metal support not compiled".toString()))
            }
        }
    // Create tensor with correct dtype
    val op = BackpropOp.none()
    return RustResult.Ok<Tensor, Error>(fromStorage(storage, shape, op, false))
}

public fun convertBack(tensor: Tensor): Result<List<UByte>> {
    // Note: This makes an unnecessary copy when the tensor is on the cpu.
    val tensor1 = when (val tryResult = tensor.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }
    return when (tensor1.dtype()) {
        DType.U8 -> RustResult.Ok<List<UByte>, Error>(convertBack<UByte>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.U32 -> RustResult.Ok<List<UByte>, Error>(convertBack<UInt>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.I16 -> RustResult.Ok<List<UByte>, Error>(convertBack<Short>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.I32 -> RustResult.Ok<List<UByte>, Error>(convertBack<Int>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.I64 -> RustResult.Ok<List<UByte>, Error>(convertBack<Long>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.F16 -> RustResult.Ok<List<UByte>, Error>(convertBack<F16>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.Bf16 -> RustResult.Ok<List<UByte>, Error>(convertBack<Bf16>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.F32 -> RustResult.Ok<List<UByte>, Error>(convertBack<Float>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.F64 -> RustResult.Ok<List<UByte>, Error>(convertBack<Double>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.F8e4m3 -> RustResult.Ok<List<UByte>, Error>(convertBack<F8e4m3>(when (val tryResult = tensor1.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
        DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
            RustResult.Err<List<UByte>, Error>(Error.Msg("Internal error: dtype mismatch in storage".toString()).bt())
        }
    }
}

public fun load(filename: Path, device: Device): Result<MutableMap<String, Tensor>> {
    val data = when (val tryResult = read(filename)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, Tensor>, Error>(tryResult.errValue()) }
    return loadBuffer(data, device)
}

public fun loadBuffer(data: List<UByte>, device: Device): Result<MutableMap<String, Tensor>> {
    val st = when (val tryResult = io.github.kotlinmania.safetensors.tensor.SafeTensors.deserialize(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, Tensor>, Error>(tryResult.errValue()) }
    return st.tensors().intoIter().map(closure@{ (name, view) -> RustResult.Ok(Pair(name, when (val tryResult = view.load(device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return@closure RustResult.Err(tryResult.errValue()) })) }).collect()
}

public fun <K : AsRef<String>> save(tensors: MutableMap<K, Tensor>, filename: Path): Result<Unit> {
    return RustResult.Ok<Unit, Error>(when (val tryResult = serializeToFile(tensors, null, filename)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) })
}

public data class SafeTensors(
    public var value: SafeTensors,
) {
    public var field0: SafeTensors
        get() = value
        set(v) {
            value = v
        }
}

public class MmapedSafetensors internal constructor(
    safetensorsCtorArg: List<Yoke<SafeTensors, Mmap>>,
    public var routing: MutableMap<String, Int>?,
) {
    public var safetensors: List<Yoke<SafeTensors, Mmap>> = safetensorsCtorArg
        internal set

    public constructor() : this(
        safetensorsCtorArg = emptyList(),
        routing = null,
    )

    public operator fun component1(): List<Yoke<SafeTensors, Mmap>> = this.safetensors

    public operator fun component2(): MutableMap<String, Int>? = this.routing

    public fun copy(safetensors: List<Yoke<SafeTensors, Mmap>> = this.safetensors, routing: MutableMap<String, Int>? = this.routing): MmapedSafetensors = MmapedSafetensors(safetensorsCtorArg = safetensors, routing = routing)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is MmapedSafetensors) return false
        if (this.safetensors != other.safetensors) return false
        if (this.routing != other.routing) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.safetensors.hashCode()
        result = 31 * result + this.routing.hashCode()
        return result
    }

    public fun load(name: String, dev: Device): Result<Tensor> {
        return when (val tryResult = this.get(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.load(dev)
    }

    public fun tensors(): List<Pair<String, TensorView>> {
        val tensors = mutableListOf<Pair<String, TensorView>>()
        for (safetensors in ArrayDeque(this.safetensors)) {
            tensors.add(safetensors.get().first.tensors())
        }
        return ArrayDeque(tensors).flatten().toMutableList()
    }

    public fun get(name: String): Result<TensorView> {
        val index1 =
            when (val matchVal = this.routing) {
                null -> 0
                else -> {
                    val routing = matchVal
                    val index = when (val tryResult = (routing.get(name)?.let { RustResult.Ok(it) } ?: RustResult.Err(Error.CannotFindTensor(path = name.toString()).bt()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<TensorView, Error>(tryResult.errValue()) }
                    index
                }
            }
        return RustResult.Ok<TensorView, Error>(when (val tryResult = this.safetensors[index1].get().first.tensor(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<TensorView, Error>(tryResult.errValue()) })
    }

    public companion object {
        public operator fun invoke(
            safetensors: List<Yoke<SafeTensors, Mmap>> = emptyList(),
            routing: MutableMap<String, Int>? = null,
        ): MmapedSafetensors = MmapedSafetensors(
            safetensorsCtorArg = safetensors,
            routing = routing,
        )

        /**
         * Creates a wrapper around a memory mapped file and deserialize the safetensors header.
         *
         * # Safety
         *
         * The unchecked is inherited from [memmap2.MmapOptions].
         */
        public fun new(p: Path): Result<MmapedSafetensors> {
            val p1 = p
            val file = when (val tryResult = File.open(p1).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedSafetensors, Error>(tryResult.errValue()) }
            val file1 = when (val tryResult = MmapOptions.new().map(file).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedSafetensors, Error>(tryResult.errValue()) }
            val safetensors =
                when (val tryResult = Yoke.tryAttachToCart(file1, closure1@{ data: List<UByte> ->
                    val st = when (val tryResult = io.github.kotlinmania.safetensors.tensor.SafeTensors.deserialize(data).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return@closure1 RustResult.Err(tryResult.errValue()) }
                    RustResult.Ok<Any?, Error>(SafeTensors(st))
                })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedSafetensors, Error>(tryResult.errValue()) }
            return RustResult.Ok<MmapedSafetensors, Error>(MmapedSafetensors(safetensors = mutableListOf(safetensors), routing = null))
        }

        /**
         * Creates a wrapper around multiple memory mapped file and deserialize the safetensors headers.
         *
         * If a tensor name appears in multiple files, the last entry is returned.
         *
         * # Safety
         *
         * The unchecked is inherited from [memmap2.MmapOptions].
         */
        public fun multi(paths: List<Path>): Result<MmapedSafetensors> {
            var routing = mutableMapOf()
            var safetensors = mutableListOf<Yoke<SafeTensors, Mmap>>()
            for ((index, p) in paths.mapIndexed { index, item -> Pair(index, item) }) {
                val p1 = p.asRef()
                val file = when (val tryResult = File.open(p1).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedSafetensors, Error>(tryResult.errValue()) }
                val file1 = when (val tryResult = MmapOptions.new().map(file).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedSafetensors, Error>(tryResult.errValue()) }
                val data =
                    when (val tryResult = Yoke.tryAttachToCart(file1, closure2@{ data: List<UByte> ->
                        val st = when (val tryResult = io.github.kotlinmania.safetensors.tensor.SafeTensors.deserialize(data).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return@closure2 RustResult.Err(tryResult.errValue()) }
                        RustResult.Ok<Any?, Error>(SafeTensors(st))
                    })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedSafetensors, Error>(tryResult.errValue()) }
                for (k in data.get().first.names()) {
                    routing.put(k.toString(), index)
                }
                safetensors.add(data)
            }
            return RustResult.Ok<MmapedSafetensors, Error>(MmapedSafetensors(safetensors = safetensors, routing = routing))
        }
    }
}

public data class SliceSafetensors(
    public var safetensors: SafeTensors = SafeTensors(),
) {
    public fun load(name: String, dev: Device): Result<Tensor> {
        return when (val tryResult = this.safetensors.tensor(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.load(dev)
    }

    public fun tensors(): List<Pair<String, TensorView>> = this.safetensors.tensors()

    public fun get(name: String): Result<TensorView> {
        return RustResult.Ok<TensorView, Error>(when (val tryResult = this.safetensors.tensor(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<TensorView, Error>(tryResult.errValue()) })
    }

    public companion object {
        /**
         * Creates a wrapper around a binary buffer and deserialize the safetensors header.
         */
        public fun new(buffer: List<UByte>): Result<SliceSafetensors> {
            val safetensors = when (val tryResult = io.github.kotlinmania.safetensors.tensor.SafeTensors.deserialize(buffer)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<SliceSafetensors, Error>(tryResult.errValue()) }
            return RustResult.Ok<SliceSafetensors, Error>(SliceSafetensors(safetensors = safetensors))
        }
    }
}

public class BufferedSafetensors internal constructor(
    safetensorsCtorArg: Yoke<SafeTensors, List<UByte>>,
) {
    public var safetensors: Yoke<SafeTensors, List<UByte>> = safetensorsCtorArg
        internal set

    public constructor() : this(
        safetensorsCtorArg = Yoke<SafeTensors, List<UByte>>(),
    )

    public operator fun component1(): Yoke<SafeTensors, List<UByte>> = this.safetensors

    public fun copy(safetensors: Yoke<SafeTensors, List<UByte>> = this.safetensors): BufferedSafetensors = BufferedSafetensors(safetensorsCtorArg = safetensors)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BufferedSafetensors) return false
        if (this.safetensors != other.safetensors) return false
        return true
    }

    override fun hashCode(): Int = this.safetensors.hashCode()

    public fun load(name: String, dev: Device): Result<Tensor> {
        return when (val tryResult = this.get(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.load(dev)
    }

    public fun tensors(): List<Pair<String, TensorView>> = this.safetensors.get().first.tensors()

    public fun get(name: String): Result<TensorView> {
        return RustResult.Ok<TensorView, Error>(when (val tryResult = this.safetensors.get().first.tensor(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<TensorView, Error>(tryResult.errValue()) })
    }

    public companion object {
        public operator fun invoke(
            safetensors: Yoke<SafeTensors, List<UByte>> = Yoke<SafeTensors, List<UByte>>(),
        ): BufferedSafetensors = BufferedSafetensors(
            safetensorsCtorArg = safetensors,
        )

        /**
         * Creates a wrapper around a binary buffer and deserialize the safetensors header.
         */
        public fun new(buffer: List<UByte>): Result<BufferedSafetensors> {
            val safetensors =
                when (val tryResult = Yoke.tryAttachToCart(buffer, closure3@{ data: List<UByte> ->
                    val st = when (val tryResult = io.github.kotlinmania.safetensors.tensor.SafeTensors.deserialize(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return@closure3 RustResult.Err(tryResult.errValue()) }
                    RustResult.Ok<Any?, Error>(SafeTensors(st))
                })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<BufferedSafetensors, Error>(tryResult.errValue()) }
            return RustResult.Ok<BufferedSafetensors, Error>(BufferedSafetensors(safetensors = safetensors))
        }
    }
}

public data class MmapedFile(
    public var path: PathBuf = PathBuf(),
    public var inner: Mmap = Mmap(),
) {
    public fun deserialize(): Result<SafeTensors> {
        val st = when (val tryResult = io.github.kotlinmania.safetensors.tensor.SafeTensors.deserialize(this.inner).mapErr({ e -> Error.from(e).withPath(this.path) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<SafeTensors, Error>(tryResult.errValue()) }
        return RustResult.Ok<SafeTensors, Error>(st)
    }

    public companion object {
        /**
         * Creates a wrapper around a memory mapped file from which you can retrieve
         * tensors using [MmapedFile.deserialize]
         *
         * # Safety
         *
         * The unchecked is inherited from [memmap2.MmapOptions].
         */
        public fun new(p: Path): Result<MmapedFile> {
            val p1 = p
            val file = when (val tryResult = File.open(p1).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedFile, Error>(tryResult.errValue()) }
            val inner = when (val tryResult = MmapOptions.new().map(file).mapErr({ e -> Error.from(e).withPath(p1) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MmapedFile, Error>(tryResult.errValue()) }
            return RustResult.Ok<MmapedFile, Error>(MmapedFile(inner = inner, path = p1.toPathBuf()))
        }
    }
}
