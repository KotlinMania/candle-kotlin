package io.github.kotlinmania.candle.quantized

import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.kquants.GgmlType
import io.github.kotlinmania.candle.quantized.kquants.matmul
import io.github.kotlinmania.candle.quantized.kquants.matmulF16
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.utils.barrierPool
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.half.bf16.fromF32
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.alignOf
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.num.divCeil
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.len
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.len
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public fun <T> asTSlice(data: List<UByte>, typeLayoutT: TypeLayout<T> = UnresolvedTypeLayout()): List<T> {
    val size = sizeOf<T>(typeLayoutT = typeLayoutT)
    check(data.size % size == 0)
    val ptr = data.asPtr()
    check((ptr.rawAddress.toInt()) % alignOf<T>(typeLayoutT = typeLayoutT) == 0)
    return linearSliceView(ConstPtr(ptr.rawAddress, ptr.rawMeta), (data.size / size).toInt(), typeLayoutT)
}

public fun checkShape(shape: Shape, blockSize: Int): Result<Unit> {
    val dims = shape.dims()
    if (dims.isEmpty()) {
        return RustResult.Err(Error.Msg("scalar tensor cannot be quantized $shape".into()).bt())
    }
    if (!dims[dims.len() - 1].isMultipleOf(blockSize)) {
        return RustResult.Err<Unit, Error>(Error.Msg("quantized tensor must have their last dim divisible by block size $shape $blockSize".into()).bt())
    }
    return RustResult.Ok<Unit, Error>(Unit)
}

public fun widenBf16(src: List<io.github.kotlinmania.half.Bf16>): List<Float> {
    val out: List<Float> = ArrayList(src.size)
    val outPtr = out.asMutPtr().rawAddress.toInt()
    val nUnits = src.size.divCeil(WIDEN_CHUNK)
    barrierPool().executeChunked(nUnits, { range ->
        val outPtr1 = MutPtr(outPtr.toLong())
        for (unit in range) {
            val lo = unit * WIDEN_CHUNK
            val hi = src.size.min(lo + WIDEN_CHUNK)
            for ((i, v) in ((src).subList(lo, hi)).mapIndexed { index, item -> Pair(index, item) }) {
                (PrimitiveLayouts.F32).writeNative((outPtr1.add(lo + i, PrimitiveLayouts.F32)).rawAddress, v.toF32())
            }
        }
    })
    // SAFETY: every element written by exactly one unit.
    out.setLen(src.size)
    return out
}

public fun narrowBf16(src: List<Float>): List<io.github.kotlinmania.half.Bf16> {
    val out: List<io.github.kotlinmania.half.Bf16> = ArrayList(src.size)
    val outPtr = out.asMutPtr().rawAddress.toInt()
    val nUnits = src.size.divCeil(WIDEN_CHUNK)
    barrierPool().executeChunked(nUnits, { range ->
        val outPtr1 = MutPtr(outPtr.toLong())
        for (unit in range) {
            val lo = unit * WIDEN_CHUNK
            val hi = src.size.min(lo + WIDEN_CHUNK)
            for ((i, v) in ((src).subList(lo, hi)).mapIndexed { index, item -> Pair(index, item) }) {
                (UnresolvedTypeLayout<io.github.kotlinmania.half.Bf16>()).writeNative((outPtr1.add(lo + i, UnresolvedTypeLayout<io.github.kotlinmania.half.Bf16>())).rawAddress, fromF32(v))
            }
        }
    })
    // SAFETY: every element written by exactly one unit.
    out.setLen(src.size)
    return out
}

public fun Device.qzeros(elemCount: Int, dtype: GgmlDType): Result<QStorage> {
    return when (this) {
        Device.Cpu -> {
            val storage = dtype.cpuZeros(elemCount)
            RustResult.Ok<QStorage, Error>(QStorage.Cpu(storage))
        }
        is Device.Metal -> {
            val (metal) = this as Device.Metal
            val storage1 = when (val tryResult = QMetalStorage.zeros(metal, elemCount, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QStorage, Error>(tryResult.errValue()) }
            RustResult.Ok<QStorage, Error>(QStorage.Metal(storage1))
        }
        is Device.Cuda -> {
            val (cuda) = this as Device.Cuda
            val storage2 = when (val tryResult = QCudaStorage.zeros(cuda, elemCount, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QStorage, Error>(tryResult.errValue()) }
            RustResult.Ok<QStorage, Error>(QStorage.Cuda(storage2))
        }
    }
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.matmulT(mkn: Triple<Int, Int, Int>, lhs: List<Float>, dst: MutableList<Float>): Result<Unit> = matmul(mkn, lhs, this.asSlice(), dst)

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.matmulTF16(mkn: Triple<Int, Int, Int>, lhs: List<F16>, dst: MutableList<F16>): Result<Unit> = matmulF16(mkn, lhs, this.asSlice(), dst)

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.embedding(ids: List<UInt>, rows: Int, hidden: Int, toFloatTFn: (List<T>, MutableList<Float>) -> Unit): Result<CpuStorage> {
    if (!hidden.isMultipleOf(T.BLCK_SIZE)) {
        return RustResult.Err<CpuStorage, Error>(Error.Msg("quantized embedding hidden size $hidden is not divisible by block size ${T.BLCK_SIZE}".into()).bt())
    }
    val rowBlocks = hidden / T.BLCK_SIZE
    if (this.size != rows * rowBlocks) {
        return RustResult.Err<CpuStorage, Error>(Error.Msg("quantized tensor has ${this.size} blocks, expected ${rows * rowBlocks}".into()).bt())
    }
    val out = MutableList(ids.size * hidden) { 0.0f }
    for ((outRow, rowId) in ids.mapIndexed { index, item -> Pair(index, item) }) {
        val row = rowId.toInt()
        if (row >= rows) {
            return RustResult.Err<CpuStorage, Error>(Error.Msg("embedding id $row is out of range for $rows rows".into()).bt())
        }
        val src = ((this).subList(row * rowBlocks, (row + 1) * rowBlocks))
        val dst = out.subList(outRow * hidden, (outRow + 1) * hidden)
        toFloatTFn(src, dst)
    }
    return RustResult.Ok<CpuStorage, Error>(CpuStorage.f32(out))
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.size(typeLayoutT: TypeLayout<T> = UnresolvedTypeLayout()): Int = this.size * sizeOf<T>(typeLayoutT = typeLayoutT)

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.fromFloat(xs: List<Float>, fromFloatTFn: (List<Float>, MutableList<T>) -> Unit) {
    fromFloatTFn(xs, this)
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.fromFloatImatrix(xs: List<Float>, imatrixWeights: List<Float>, nPerRow: Int, fromFloatImatrixTFn: (List<Float>, MutableList<T>, List<Float>, Int) -> Unit) {
    fromFloatImatrixTFn(xs, this, imatrixWeights, nPerRow)
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.dtype(): GgmlDType = T.DTYPE

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.blockSize(): Int = T.BLCK_SIZE

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.dequantize(elemCount: Int, toFloatTFn: (List<T>, MutableList<Float>) -> Unit): Result<CpuStorage> {
    val ys = MutableList(elemCount) { 0.0f }
    toFloatTFn(this.asSlice(), ys)
    return RustResult.Ok<CpuStorage, Error>(CpuStorage.f32(ys))
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.storageSizeInBytes(typeLayoutT: TypeLayout<T> = UnresolvedTypeLayout()): Int = this.size * sizeOf<T>(typeLayoutT = typeLayoutT)

public fun <VecDotType, T : GgmlType<T, VecDotType>> List<T>.asPtrQuantizedType(): ConstPtr = this.asPtr()
