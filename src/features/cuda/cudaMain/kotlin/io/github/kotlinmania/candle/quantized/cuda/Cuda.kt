// port-lint: source quantized/cuda.rs
package io.github.kotlinmania.candle.quantized.cuda

import io.github.kotlinmania.candle.cpubackend.Cmp
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.cudabackend.CudaStorage
import io.github.kotlinmania.candle.cudabackend.CudaStorageSlice
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dummycudabackend.CudaDevice
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.candle.quantized.QStorage
import io.github.kotlinmania.candle.quantized.fastmmvq.tryFwd
import io.github.kotlinmania.candle.quantized.kquants.BlockQ2K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ3K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ40
import io.github.kotlinmania.candle.quantized.kquants.BlockQ41
import io.github.kotlinmania.candle.quantized.kquants.BlockQ4K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ50
import io.github.kotlinmania.candle.quantized.kquants.BlockQ51
import io.github.kotlinmania.candle.quantized.kquants.BlockQ5K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ6K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ80
import io.github.kotlinmania.candle.quantized.kquants.BlockQ81
import io.github.kotlinmania.candle.quantized.kquants.BlockQ8K
import io.github.kotlinmania.candle.quantized.kquants.GgmlType
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.storage.Storage
import io.github.kotlinmania.candlekernels.QUANTIZED
import io.github.kotlinmania.cudarc.driver.CudaSlice
import io.github.kotlinmania.cudarc.driver.CudaStream
import io.github.kotlinmania.cudarc.driver.CudaView
import io.github.kotlinmania.cudarc.driver.LaunchConfig
import io.github.kotlinmania.cudarc.driver.SyncOnDrop
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.Ordering
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.constPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.sizeOfVal
import io.github.kotlinmania.rustlang.core.num.divCeil
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.len
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.sync.atomic.asPtr
import io.github.kotlinmania.rustlang.core.sync.atomic.load
import io.github.kotlinmania.rustlang.core.sync.atomic.store
import io.github.kotlinmania.candle.cudabackend.device.builderArg as barg
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public class PaddedCudaSlice internal constructor(
    innerCtorArg: CudaSlice<UByte>,
    public var len: Int,
) {
    public var inner: CudaSlice<UByte> = innerCtorArg
        internal set

    public constructor() : this(
        innerCtorArg = CudaSlice<UByte>(),
        len = 0,
    )

    public operator fun component1(): CudaSlice<UByte> = this.inner

    public operator fun component2(): Int = this.len

    public fun copy(inner: CudaSlice<UByte> = this.inner, len: Int = this.len): PaddedCudaSlice = PaddedCudaSlice(innerCtorArg = inner, len = len)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PaddedCudaSlice) return false
        if (this.inner != other.inner) return false
        if (this.len != other.len) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.inner.hashCode()
        result = 31 * result + this.len.hashCode()
        return result
    }

    public fun clone(): PaddedCudaSlice = PaddedCudaSlice(inner, len)

    public companion object {
        public operator fun invoke(
            inner: CudaSlice<UByte> = CudaSlice<UByte>(),
            len: Int = 0,
        ): PaddedCudaSlice = PaddedCudaSlice(
            innerCtorArg = inner,
            len = len,
        )
    }
}

public data class QCudaStorage(
    public var data: PaddedCudaSlice = PaddedCudaSlice(),
    public var dtype: GgmlDType = GgmlDType.entries.first(),
    public var device: CudaDevice = CudaDevice(),
) {
    public fun indexedMoeForward(selfShape: Shape, input: CudaStorage, inputL: Layout, ids: CudaStorage, idsL: Layout): Result<Pair<CudaStorage, Shape>> {
        return if (when (this.dtype()) {
            GgmlDType.Q80, GgmlDType.Q2k, GgmlDType.Q3k, GgmlDType.Q4k, GgmlDType.Q5k, GgmlDType.Q6k -> true
            else -> false
        }) {
            val inputStorage = when (val tryResult = input.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            val idsStorage = when (val tryResult = ids.asCudaSlice<UInt>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            indexedMoeForwardFusedQ81Input(this.data.inner.slice(0 until Int.MAX_VALUE), selfShape, this.dtype(), inputStorage, inputL.shape(), idsStorage.slice(0 until Int.MAX_VALUE), idsL.shape(), this.device)
        } else {
            return RustResult.Err(Error.Msg("The given quantized dtype ${this.dtype()} is not supported for indexed_moe_forward!".into()).bt())
        }
    }

    public fun dequantize(elemCount: Int): Result<CudaStorage> {
        fun <VecDotType, T : GgmlType<T, VecDotType>> deq(buffer: List<UByte>, n: Int, dst: MutableList<Float>, toFloatTFn: (List<T>, MutableList<Float>) -> Unit) {
            val slice = linearSliceView((buffer.asPtr()).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, n.toInt(), UnresolvedTypeLayout<T>())
            val vec = slice.toMutableList()
            toFloatTFn(vec, dst)
        }
        val fastKernel =
            when (this.dtype) {
                GgmlDType.Q40, GgmlDType.Q41, GgmlDType.Q50, GgmlDType.Q51, GgmlDType.Q80, GgmlDType.Q2k, GgmlDType.Q3k, GgmlDType.Q4k, GgmlDType.Q5k, GgmlDType.Q6k, GgmlDType.Q8k -> true
                else -> false
            }
        if (fastKernel) {
            return dequantizeF32(this.data, this.dtype, elemCount, this.device())
        }
        // Run the dequantization on cpu.
        val buffer = when (val tryResult = this.device.cloneDtoh(this.data.inner.slice(0 until this.data.len))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
        val out = MutableList(elemCount) { 0.0 }
        val blockLen = elemCount / this.dtype.blockSize()
        when (this.dtype) {
            GgmlDType.F32 -> deq<Float>(buffer, blockLen, out)
            GgmlDType.F16 -> deq<F16>(buffer, blockLen, out)
            GgmlDType.Bf16 -> deq<Bf16>(buffer, blockLen, out)
            GgmlDType.Q40 -> deq<BlockQ40>(buffer, blockLen, out)
            GgmlDType.Q41 -> deq<BlockQ41>(buffer, blockLen, out)
            GgmlDType.Q50 -> deq<BlockQ50>(buffer, blockLen, out)
            GgmlDType.Q51 -> deq<BlockQ51>(buffer, blockLen, out)
            GgmlDType.Q80 -> deq<BlockQ80>(buffer, blockLen, out)
            GgmlDType.Q81 -> deq<BlockQ81>(buffer, blockLen, out)
            GgmlDType.Q2k -> deq<BlockQ2K>(buffer, blockLen, out)
            GgmlDType.Q3k -> deq<BlockQ3K>(buffer, blockLen, out)
            GgmlDType.Q4k -> deq<BlockQ4K>(buffer, blockLen, out)
            GgmlDType.Q5k -> deq<BlockQ5K>(buffer, blockLen, out)
            GgmlDType.Q6k -> deq<BlockQ6K>(buffer, blockLen, out)
            GgmlDType.Q8k -> deq<BlockQ8K>(buffer, blockLen, out)
        }
        return this.device.storageFromCpuStorage(CpuStorage.F32(out))
    }

    public fun dequantizeF16(elemCount: Int): Result<CudaStorage> = dequantizeF16(this.data, this.dtype, elemCount, this.device())

    public fun quantize(src: CudaStorage): Result<Unit> {
        // Run the quantization on cpu.
        val src1 =
            when (val matchVal = src.slice) {
                is CudaStorageSlice.F32 -> {
                    val (data) = matchVal
                    when (val tryResult = this.device.cloneDtoh(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                else -> { return RustResult.Err<Unit, Error>(Error.Msg("only f32 can be quantized".into()).bt()) }
            }
        val srcLen = src1.len()
        val src2 = Storage.Cpu(CpuStorage.F32(src1))
        val qcpuStorage = when (val tryResult = Device.Cpu.qzeros(srcLen, this.dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = qcpuStorage.quantize(src2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val data1 = when (val tryResult = qcpuStorage.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val paddedLen = data1.len() + MATRIX_ROW_PADDING * this.dtype.typeSize() / this.dtype.blockSize()
        var inner = when (val tryResult = this.device.alloc<UByte>(paddedLen)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = this.device.memcpyHtod(data1, inner.sliceMut(0 until data1.len()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        this.data = PaddedCudaSlice(inner = inner, len = data1.len())
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun quantizeImatrix(src: CudaStorage, imatrixWeights: List<Float>, nPerRow: Int): Result<Unit> {
        // Run the quantization on cpu.
        val src1 =
            when (val matchVal = src.slice) {
                is CudaStorageSlice.F32 -> {
                    val (data) = matchVal
                    when (val tryResult = this.device.cloneDtoh(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                else -> { return RustResult.Err<Unit, Error>(Error.Msg("only f32 can be quantized".into()).bt()) }
            }
        val srcLen = src1.len()
        val src2 = Storage.Cpu(CpuStorage.F32(src1))
        val qcpuStorage = when (val tryResult = Device.Cpu.qzeros(srcLen, this.dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = qcpuStorage.quantizeImatrix(src2, imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val data1 = when (val tryResult = qcpuStorage.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val paddedLen = data1.len() + MATRIX_ROW_PADDING * this.dtype.typeSize() / this.dtype.blockSize()
        var inner = when (val tryResult = this.device.alloc<UByte>(paddedLen)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = this.device.memcpyHtod(data1, inner.sliceMut(0 until data1.len()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        this.data = PaddedCudaSlice(inner = inner, len = data1.len())
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun quantizeImatrixOnto(src: CpuStorage, imatrixWeights: List<Float>, nPerRow: Int): Result<Unit> {
        // Run the quantization on cpu.
        val srcLen = when (val tryResult = src.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }.len()
        val qcpuStorage = when (val tryResult = Device.Cpu.qzeros(srcLen, this.dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        if (qcpuStorage is QStorage.Cpu) {
            val (storage) = qcpuStorage
            storage.fromFloatImatrix(when (val tryResult = src.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }, imatrixWeights, nPerRow)
        } else {
            error("unreachable")
        }
        val data = when (val tryResult = qcpuStorage.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val paddedLen = data.len() + MATRIX_ROW_PADDING * this.dtype.typeSize() / this.dtype.blockSize()
        var inner = when (val tryResult = this.device.alloc<UByte>(paddedLen)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = this.device.memcpyHtod(data, inner.sliceMut(0 until data.len()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        this.data = PaddedCudaSlice(inner = inner, len = data.len())
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun quantizeOnto(src: CpuStorage): Result<Unit> {
        // Run the quantization on cpu.
        val srcLen = when (val tryResult = src.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }.len()
        val qcpuStorage = when (val tryResult = Device.Cpu.qzeros(srcLen, this.dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        if (qcpuStorage is QStorage.Cpu) {
            val (storage) = qcpuStorage
            storage.fromFloat(when (val tryResult = src.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) })
        } else {
            error("unreachable")
        }
        val data = when (val tryResult = qcpuStorage.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val paddedLen = data.len() + MATRIX_ROW_PADDING * this.dtype.typeSize() / this.dtype.blockSize()
        var inner = when (val tryResult = this.device.alloc<UByte>(paddedLen)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = this.device.memcpyHtod(data, inner.sliceMut(0 until data.len()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        this.data = PaddedCudaSlice(inner = inner, len = data.len())
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun storageSizeInBytes(): Int = this.data.len

    public fun embedding(rows: Int, hidden: Int, ids: CudaStorage, idsL: Layout): Result<CudaStorage> {
        if (!idsL.isContiguous()) {
            return RustResult.Err<CudaStorage, Error>(Error.Msg("quantized embedding requires contiguous ids".into()).bt())
        }
        if (!hidden.isMultipleOf(this.dtype.blockSize())) {
            return RustResult.Err<CudaStorage, Error>(Error.Msg("quantized embedding hidden size $hidden is not divisible by block size ${this.dtype.blockSize()}".into()).bt())
        }
        val expectedSize = rows * hidden * this.dtype.typeSize() / this.dtype.blockSize()
        if (this.storageSizeInBytes() != expectedSize) {
            return RustResult.Err<CudaStorage, Error>(Error.Msg("quantized tensor has ${this.storageSizeInBytes()} bytes, expected $expectedSize".into()).bt())
        }
        val ids1 = when (val tryResult = ids.asCudaSlice<UInt>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
        val ids2 =
            when (val matchVal = idsL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<CudaStorage, Error>(Error.RequiresContiguous(op = "quantized-embedding").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                else -> {
                    val o1 = matchVal.first
                    val o2 = matchVal.second
                    ids1.slice(o1 until o2)
                }
            }
        return getRows(this.data, this.dtype, hidden, ids2, this.device())
    }

    public fun fwd(selfShape: Shape, storage: CudaStorage, layout: Layout): Result<Pair<CudaStorage, Shape>> {
        // Optimized MMVQ and MMQ paths (support most paths: BF16/F16/F32, batch 1-8, all quant types, reuses per-device workspace).
        if (!FORCE_DMMV.load(Ordering.Relaxed)) {
            when (val matchVal = when (val tryResult = tryFwd(this, selfShape, storage, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }) {
                null -> {}
                else -> {
                    val result = matchVal
                    return RustResult.Ok<Pair<CudaStorage, Shape>, Error>(result)
                }
            }
            when (val matchVal1 = when (val tryResult = io.github.kotlinmania.candle.quantized.fastmmq.tryFwd(this, selfShape, storage, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }) {
                null -> {}
                else -> {
                    val result1 = matchVal1
                    return RustResult.Ok<Pair<CudaStorage, Shape>, Error>(result1)
                }
            }
        }
        // Fallback
        val maxBm =
            if (FORCE_DMMV.load(Ordering.Relaxed)) {
                1
            } else {
                8
            }
        val useVecKernel =
            run {
                val matchVal2 = layout.shape().dims()
                when {
                    matchVal2.size == 3 -> {
                        val b = matchVal2[0]
                        val m = matchVal2[1]
                        b * m <= maxBm
                    }
                    matchVal2.size == 2 -> {
                        val b1 = matchVal2[0]
                        b1 <= maxBm
                    }
                    else -> false
                }
            }
        return if (useVecKernel) {
            this.dequantizeMatmulVec(selfShape, storage, layout)
        } else {
            this.dequantizeMatmul(selfShape, storage, layout)
        }
    }

    public fun devicePtr(): Result<ConstPtr> = RustResult.Ok<ConstPtr, Error>(constPtrFromRustCast(this.data.inner.devicePtr(this.data.inner.stream()).first))

    public fun devicePtrWithGuard(stream: CudaStream): Result<Pair<ConstPtr, SyncOnDrop>> {
        val (ptr, guard) = this.data.inner.devicePtr(stream)
        return RustResult.Ok<Pair<ConstPtr, SyncOnDrop>, Error>(Pair(constPtrFromRustCast(ptr), guard))
    }

    public fun dequantizeMatmulVec(selfShape: Shape, rhs: CudaStorage, rhsL: Layout): Result<Pair<CudaStorage, Shape>> {
        val (nrows, ncols) = when (val tryResult = selfShape.dims2()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
        val rhs1 = when (val tryResult = rhs.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
        val rhs2 =
            when (val matchVal = rhsL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.RequiresContiguous(op = "dmmv").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
                else -> {
                    val o1 = matchVal.first
                    val o2 = matchVal.second
                    rhs1.slice(o1 until o2)
                }
            }
        val (bSize, k2) =
            run {
                val matchVal1 = rhsL.shape().dims()
                when {
                    matchVal1.size == 3 -> {
                        val b = matchVal1[0]
                        val m = matchVal1[1]
                        val k = matchVal1[2]
                        Pair(b * m, k)
                    }
                    matchVal1.size == 2 -> {
                        val b1 = matchVal1[0]
                        val k1 = matchVal1[1]
                        Pair(b1, k1)
                    }
                    else -> { return RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.Msg("unexpected rhs shape in dmmv ${rhsL.shape()}".into()).bt()) }
                }
            }
        if (ncols != k2) {
            return RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.Msg("mismatch on matmul dim $selfShape ${rhsL.shape()}".into()).bt())
        }
        val out =
            if (FORCE_DMMV.load(Ordering.Relaxed)) {
                when (val tryResult = dequantizeMulMatVec(this.data, rhs2, this.dtype, ncols, nrows, this.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
            } else {
                when (val tryResult = mulMatVecViaQ81(this.data, rhs2, this.dtype, ncols, nrows, bSize, this.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
            }
        val outShape = rhsL.shape().dims().toVec()
        outShape.pop()
        outShape.push(nrows)
        return RustResult.Ok<Pair<CudaStorage, Shape>, Error>(Pair(out, outShape.into()))
    }

    public fun dequantizeMatmul(selfShape: Shape, storage: CudaStorage, layout: Layout): Result<Pair<CudaStorage, Shape>> {
        val (n, k) = when (val tryResult = selfShape.dims2()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
        val (b1, m2, k22) =
            run {
                val matchVal = layout.shape().dims()
                when {
                    matchVal.size == 3 -> {
                        val b = matchVal[0]
                        val m = matchVal[1]
                        val k2 = matchVal[2]
                        Triple(b, m, k2)
                    }
                    matchVal.size == 2 -> {
                        val m1 = matchVal[0]
                        val k21 = matchVal[1]
                        Triple(1, m1, k21)
                    }
                    else -> {
                        val s = matchVal
                        return RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.Msg("unexpected shape for input $s".into()).bt())
                    }
                }
            }
        if (k22 != k) {
            return RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.Msg("mismatch on matmul dim $selfShape ${layout.shape()}".into()).bt())
        }
        val out =
            if (FORCE_DMMV.load(Ordering.Relaxed)) {
                val dataF32 = when (val tryResult = this.dequantize(n * k)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
                val rhsL = when (val tryResult = Layout.new(Pair(k, n).into(), mutableListOf(1, k), 0).broadcastAs(Triple(b1, k, n))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
                when (val tryResult = storage.matmul(dataF32, listOf(b1, m2, n, k), layout, rhsL)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
            } else {
                val storage1 = when (val tryResult = storage.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
                val storage2 =
                    when (val matchVal1 = layout.contiguousOffsets()) {
                        null -> when (val tryResult = RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.RequiresContiguous(op = "quantized-matmul").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
                        else -> {
                            val o1 = matchVal1.first
                            val o2 = matchVal1.second
                            storage1.slice(o1 until o2)
                        }
                    }
                when (val tryResult = mulMatViaQ81(this.data, storage2, this.dtype, n, k, k, b1 * m2, this.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
            }
        val outShape = layout.shape().dims().toVec()
        outShape.pop()
        outShape.push(n)
        return RustResult.Ok<Pair<CudaStorage, Shape>, Error>(Pair(out, outShape.into()))
    }

    public companion object {
        public fun zeros(device: CudaDevice, elCount: Int, dtype: GgmlDType): Result<QCudaStorage> {
            val sizeInBytes = ceilDiv(elCount, dtype.blockSize()) * dtype.typeSize()
            val paddedSizeInBytes = ceilDiv(elCount + MATRIX_ROW_PADDING, dtype.blockSize()) * dtype.typeSize()
            val inner = when (val tryResult = device.allocZeros<UByte>(paddedSizeInBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QCudaStorage, Error>(tryResult.errValue()) }
            return RustResult.Ok<QCudaStorage, Error>(QCudaStorage(data = PaddedCudaSlice(inner = inner, len = sizeInBytes), device = device.clone(), dtype = dtype))
        }
    }
}

public var FORCE_DMMV: AtomicBool = AtomicBool.new(false)

public fun setForceDmmv(f: Boolean) {
    FORCE_DMMV.store(f, Ordering.Relaxed)
}

public val WARP_SIZE: Int = 32

public val MMQ_X_Q4_0_AMPERE: Int = 4

public val MMQ_Y_Q4_0_AMPERE: Int = 32

public val NWARPS_Q4_0_AMPERE: Int = 4

public val GGML_CUDA_MMV_X: Int = 32

public val GGML_CUDA_MMV_Y: Int = 1

public val CUDA_QUANTIZE_BLOCK_SIZE: Int = 256

public val CUDA_DEQUANTIZE_BLOCK_SIZE: Int = 256

public val CUDA_GET_ROWS_BLOCK_SIZE: Int = 256

public val MATRIX_ROW_PADDING: Int = 512

public fun ceilDiv(p: Int, q: Int): Int = p.divCeil(q)

public fun pad(p: Int, q: Int): Int = ceilDiv(p, q) * q

public fun quantizeQ81(src: CudaView<Float>, dst: CudaSlice<UByte>, k: Int, ky: Int, dev: CudaDevice): Result<Unit> {
    val CHUNK_SIZE: Int = 65535
    val kxPadded = pad(k, MATRIX_ROW_PADDING)
    val numBlocks = ceilDiv(kxPadded, CUDA_QUANTIZE_BLOCK_SIZE)
    val totalRows = ky
    // Get Q8_1 metadata.
    val q81BlockSize = GgmlDType.Q81.blockSize()
    val q81TypeSize = GgmlDType.Q81.typeSize()
    // Calculate the size of the output buffer in bytes.
    val numBlocksPerRow = kxPadded / q81BlockSize
    val dstRowSizeBytes = numBlocksPerRow * q81TypeSize
    // gridDim.y limit
    val func = when (val tryResult = dev.getOrLoadFunc("quantize_q8_1", QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    var rowsProcessed = 0
    while (rowsProcessed < totalRows) {
        // --- calculate the number of rows for this chunk ---
        val remainingRows = totalRows - rowsProcessed
        // This is our gridDim.y, now <= 65535
        val rowsInChunk = Cmp.min(CHUNK_SIZE, remainingRows)
        // --- slice the source (f32) tensor by elements ---
        val srcStartElem = rowsProcessed * k
        val srcNumElems = rowsInChunk * k
        val srcChunk = src.slice(srcStartElem until (srcStartElem + srcNumElems))
        // --- slice the destination (u8) tensor by bytes ---
        val dstStartByte = rowsProcessed * dstRowSizeBytes
        val dstNumBytes = rowsInChunk * dstRowSizeBytes
        val dstChunk = dst.slice(dstStartByte until (dstStartByte + dstNumBytes))
        val cfg = LaunchConfig(gridDim = Triple(numBlocks.toUInt(), rowsInChunk.toUInt(), 1), blockDim = Triple(CUDA_QUANTIZE_BLOCK_SIZE.toUInt(), 1, 1), sharedMemBytes = 0)
        val builder = func.builder()
        builder.arg(srcChunk)
        builder.arg(dstChunk)
        barg(builder, k, kxPadded)
        when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        rowsProcessed += rowsInChunk
    }
    return RustResult.Ok<Unit, Error>(Unit)
}

public fun dequantizeF32(data: PaddedCudaSlice, dtype: GgmlDType, elemCount: Int, dev: CudaDevice): Result<CudaStorage> {
    val nb = elemCount.divCeil(256)
    val (kernelName, isK, blockDim, numBlocks) =
        when (dtype) {
            GgmlDType.Q40 -> listOf("dequantize_block_q4_0_f32", false, 32, nb)
            GgmlDType.Q41 -> listOf("dequantize_block_q4_1_f32", false, 32, nb)
            GgmlDType.Q50 -> listOf("dequantize_block_q5_0_f32", false, CUDA_DEQUANTIZE_BLOCK_SIZE, ceilDiv(elemCount, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE))
            GgmlDType.Q51 -> listOf("dequantize_block_q5_1_f32", false, CUDA_DEQUANTIZE_BLOCK_SIZE, ceilDiv(elemCount, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE))
            GgmlDType.Q80 -> listOf("dequantize_block_q8_0_f32", false, 32, nb)
            GgmlDType.Q2k -> listOf("dequantize_block_q2_K_f32", true, 64, nb)
            GgmlDType.Q3k -> listOf("dequantize_block_q3_K_f32", true, 64, nb)
            GgmlDType.Q4k -> listOf("dequantize_block_q4_K_f32", true, 32, nb)
            GgmlDType.Q5k -> listOf("dequantize_block_q5_K_f32", true, 64, nb)
            GgmlDType.Q6k -> listOf("dequantize_block_q6_K_f32", true, 64, nb)
            GgmlDType.Q8k -> listOf("dequantize_block_q8_K_f32", true, 32, nb)
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unsupported dtype for dequantize $dtype".into()).bt()) }
        }
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val dst = when (val tryResult = dev.alloc<Float>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    // See e.g.
    // https://github.com/ggerganov/llama.cpp/blob/cbbd1efa06f8c09f9dff58ff9d9af509cc4c152b/ggml-cuda.cu#L7270
    val cfg = LaunchConfig(gridDim = Triple(numBlocks.toUInt(), 1, 1), blockDim = Triple(blockDim.toUInt(), 1, 1), sharedMemBytes = 0)
    if (isK) {
        val builder = func.builder()
        builder.arg(data.inner)
        builder.arg(dst)
        when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    } else {
        val nb32 =
            when (dtype) {
                GgmlDType.Q50, GgmlDType.Q51 -> elemCount
                else -> elemCount / 32
            }
        val builder1 = func.builder()
        builder1.arg(data.inner)
        builder1.arg(dst)
        barg(builder1, nb32.toInt())
        when (val tryResult = builder1.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    }
    return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
}

public fun dequantizeF16(data: PaddedCudaSlice, dtype: GgmlDType, elemCount: Int, dev: CudaDevice): Result<CudaStorage> {
    val nb = elemCount.divCeil(256)
    val (kernelName, isK, blockDim, numBlocks) =
        when (dtype) {
            GgmlDType.Q40 -> listOf("dequantize_block_q4_0_f16", false, 32, nb)
            GgmlDType.Q41 -> listOf("dequantize_block_q4_1_f16", false, 32, nb)
            GgmlDType.Q50 -> listOf("dequantize_block_q5_0_f16", false, CUDA_DEQUANTIZE_BLOCK_SIZE, ceilDiv(elemCount, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE))
            GgmlDType.Q51 -> listOf("dequantize_block_q5_1_f16", false, CUDA_DEQUANTIZE_BLOCK_SIZE, ceilDiv(elemCount, 2 * CUDA_DEQUANTIZE_BLOCK_SIZE))
            GgmlDType.Q80 -> listOf("dequantize_block_q8_0_f16", false, 32, nb)
            GgmlDType.Q2k -> listOf("dequantize_block_q2_K_f16", true, 64, nb)
            GgmlDType.Q3k -> listOf("dequantize_block_q3_K_f16", true, 64, nb)
            GgmlDType.Q4k -> listOf("dequantize_block_q4_K_f16", true, 32, nb)
            GgmlDType.Q5k -> listOf("dequantize_block_q5_K_f16", true, 64, nb)
            GgmlDType.Q6k -> listOf("dequantize_block_q6_K_f16", true, 64, nb)
            GgmlDType.Q8k -> listOf("dequantize_block_q8_K_f16", true, 32, nb)
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unsupported dtype for dequantize $dtype".into()).bt()) }
        }
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val dst = when (val tryResult = dev.alloc<F16>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    // See e.g.
    // https://github.com/ggerganov/llama.cpp/blob/cbbd1efa06f8c09f9dff58ff9d9af509cc4c152b/ggml-cuda.cu#L7270
    val cfg = LaunchConfig(gridDim = Triple(numBlocks.toUInt(), 1, 1), blockDim = Triple(blockDim.toUInt(), 1, 1), sharedMemBytes = 0)
    if (isK) {
        val builder = func.builder()
        builder.arg(data.inner)
        builder.arg(dst)
        when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    } else {
        val nb32 =
            when (dtype) {
                GgmlDType.Q50, GgmlDType.Q51 -> elemCount
                else -> elemCount / 32
            }
        val builder1 = func.builder()
        builder1.arg(data.inner)
        builder1.arg(dst)
        barg(builder1, nb32.toInt())
        when (val tryResult = builder1.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    }
    return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
}

public fun getRows(data: PaddedCudaSlice, dtype: GgmlDType, hidden: Int, ids: CudaView<UInt>, dev: CudaDevice): Result<CudaStorage> {
    val (kernelName, blockDim, blockNumY, canStrideY) =
        when (dtype) {
            GgmlDType.F32 -> listOf("get_rows_f32", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.F16 -> listOf("get_rows_f16", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Bf16 -> listOf("get_rows_bf16", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Q40 -> listOf("get_rows_q4_0", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, 2 * CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Q41 -> listOf("get_rows_q4_1", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, 2 * CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Q50 -> listOf("get_rows_q5_0", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, 2 * CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Q51 -> listOf("get_rows_q5_1", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, 2 * CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Q80 -> listOf("get_rows_q8_0", CUDA_GET_ROWS_BLOCK_SIZE, ceilDiv(hidden, 2 * CUDA_GET_ROWS_BLOCK_SIZE), true)
            GgmlDType.Q2k -> listOf("get_rows_q2_K", 64, hidden / dtype.blockSize(), false)
            GgmlDType.Q3k -> listOf("get_rows_q3_K", 64, hidden / dtype.blockSize(), false)
            GgmlDType.Q4k -> listOf("get_rows_q4_K", 32, hidden / dtype.blockSize(), false)
            GgmlDType.Q5k -> listOf("get_rows_q5_K", 64, hidden / dtype.blockSize(), false)
            GgmlDType.Q6k -> listOf("get_rows_q6_K", 64, hidden / dtype.blockSize(), false)
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unsupported dtype for CUDA quantized embedding $dtype".into()).bt()) }
        }
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val idsLen = ids.len()
    val dst = when (val tryResult = dev.alloc<Float>(idsLen * hidden)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    if (idsLen == 0) {
        return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
    }
    if (!canStrideY && blockNumY > UShort.MAX_VALUE.toInt()) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("quantized embedding hidden size $hidden exceeds CUDA grid y limit".into()).bt())
    }
    val gridY =
        if (canStrideY) {
            blockNumY.min(UShort.MAX_VALUE.toInt())
        } else {
            blockNumY
        }
    val cfg = LaunchConfig(gridDim = Triple(idsLen.toUInt(), gridY.toUInt(), 1), blockDim = Triple(blockDim.toUInt(), 1, 1), sharedMemBytes = 0)
    val rowStride = hidden * dtype.typeSize() / dtype.blockSize()
    val builder = func.builder()
    builder.arg(data.inner)
    builder.arg(ids)
    builder.arg(dst)
    barg(builder, hidden.toLong(), rowStride)
    when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
}

public fun dequantizeMulMatVec(data: PaddedCudaSlice, y: CudaView<Float>, dtype: GgmlDType, ncols: Int, nrows: Int, dev: CudaDevice): Result<CudaStorage> {
    val dataElems = data.len / dtype.typeSize() * dtype.blockSize()
    if (dataElems < ncols * nrows) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected data size $dataElems, ncols $ncols $nrows".into()).bt())
    }
    if (y.len() != ncols) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected y size ${y.len()}, ncols $ncols $nrows".into()).bt())
    }
    val kernelName =
        when (dtype) {
            GgmlDType.Q40 -> "dequantize_mul_mat_vec_q4_0_cuda"
            GgmlDType.Q41 -> "dequantize_mul_mat_vec_q4_1_cuda"
            GgmlDType.Q50 -> "dequantize_mul_mat_vec_q5_0_cuda"
            GgmlDType.Q51 -> "dequantize_mul_mat_vec_q5_1_cuda"
            GgmlDType.Q80 -> "dequantize_mul_mat_vec_q8_0_cuda"
            GgmlDType.Q2k -> "dequantize_mul_mat_vec_q2_k"
            GgmlDType.Q3k -> "dequantize_mul_mat_vec_q3_k"
            GgmlDType.Q4k -> "dequantize_mul_mat_vec_q4_k"
            GgmlDType.Q5k -> "dequantize_mul_mat_vec_q5_k"
            GgmlDType.Q6k -> "dequantize_mul_mat_vec_q6_k"
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unsupported dtype for quantized matmul $dtype".into()).bt()) }
        }
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val dst = when (val tryResult = dev.alloc<Float>(nrows)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val blockNumY = ceilDiv(nrows, GGML_CUDA_MMV_Y)
    val cfg = LaunchConfig(gridDim = Triple(blockNumY.toUInt(), 1, 1), blockDim = Triple(WARP_SIZE.toUInt(), GGML_CUDA_MMV_Y.toUInt(), 1), sharedMemBytes = 0)
    val builder = func.builder()
    builder.arg(data.inner)
    builder.arg(y)
    builder.arg(dst)
    barg(builder, ncols, nrows)
    when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
}

public fun mulMatVecViaQ81(data: PaddedCudaSlice, y: CudaView<Float>, dtype: GgmlDType, ncols: Int, nrows: Int, bSize: Int, dev: CudaDevice): Result<CudaStorage> {
    val dataElems = data.len / dtype.typeSize() * dtype.blockSize()
    if (dataElems < ncols * nrows) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected data size $dataElems, ncols $ncols $nrows".into()).bt())
    }
    if (y.len() != ncols * bSize) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected y size ${y.len()}, ncols $ncols $nrows".into()).bt())
    }
    if (bSize == 0 || bSize > 8) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("only bsize between 1 and 8 are supported, got $bSize".into()).bt())
    }
    // Start by quantizing y
    val ncolsPadded = pad(ncols, MATRIX_ROW_PADDING)
    val ySizeInBytes = bSize * ncolsPadded * GgmlDType.Q81.typeSize() / GgmlDType.Q81.blockSize()
    val yQ81 = when (val tryResult = dev.allocZeros<UByte>(ySizeInBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    when (val tryResult = quantizeQ81(y, yQ81, ncols, bSize, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val kernelName =
        when (dtype) {
            GgmlDType.Q40 -> "mul_mat_vec_q4_0_q8_1_cuda"
            GgmlDType.Q41 -> "mul_mat_vec_q4_1_q8_1_cuda"
            GgmlDType.Q50 -> "mul_mat_vec_q5_0_q8_1_cuda"
            GgmlDType.Q51 -> "mul_mat_vec_q5_1_q8_1_cuda"
            GgmlDType.Q80 -> "mul_mat_vec_q8_0_q8_1_cuda"
            GgmlDType.Q2k -> "mul_mat_vec_q2_K_q8_1_cuda"
            GgmlDType.Q3k -> "mul_mat_vec_q3_K_q8_1_cuda"
            GgmlDType.Q4k -> "mul_mat_vec_q4_K_q8_1_cuda"
            GgmlDType.Q5k -> "mul_mat_vec_q5_K_q8_1_cuda"
            GgmlDType.Q6k -> "mul_mat_vec_q6_K_q8_1_cuda"
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unsupported dtype for quantized matmul $dtype".into()).bt()) }
        }
    val kernelName1 = "$kernelName$bSize"
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName1, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val dst = when (val tryResult = dev.allocZeros<Float>(nrows * bSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    // https://github.com/ggerganov/llama.cpp/blob/facb8b56f8fd3bb10a693bf0943ae9d69d0828ef/ggml-cuda/mmvq.cu#L98
    val (nblocks, nwarps) =
        when (bSize) {
            1 -> { Pair(nrows.toUInt(), 4) }
            in 2..4 -> { Pair((nrows.toUInt()).divCeil(2), 4) }
            in 5..8 -> Pair((nrows.toUInt()).divCeil(2), 2)
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected bsize $bSize".into()).bt()) }
        }
    val cfg = LaunchConfig(gridDim = Triple(nblocks, 1, 1), blockDim = Triple(WARP_SIZE.toUInt(), nwarps, 1), sharedMemBytes = 0)
    val builder = func.builder()
    builder.arg(data.inner)
    builder.arg(yQ81)
    builder.arg(dst)
    barg(builder, ncols, nrows, ncolsPadded, nrows)
    when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
}

public fun mulMatViaQ81(data: PaddedCudaSlice, y: CudaView<Float>, dtype: GgmlDType, xRows: Int, xCols: Int, yRows: Int, yCols: Int, dev: CudaDevice): Result<CudaStorage> {
    val dataElems = data.len / dtype.typeSize() * dtype.blockSize()
    if (dataElems < xRows * xCols) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected lhs size $dataElems, $xRows $xCols".into()).bt())
    }
    if (y.len() != yRows * yCols) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected y size ${y.len()}, $yRows $yCols".into()).bt())
    }
    if (xCols != yRows) {
        return RustResult.Err<CudaStorage, Error>(Error.Msg("unexpected x/y size $xRows $xCols $yRows $yCols".into()).bt())
    }
    val k = xCols
    // Start by quantizing y
    val kPadded = pad(k, MATRIX_ROW_PADDING)
    val ySizeInBytes = kPadded * yCols * GgmlDType.Q81.typeSize() / GgmlDType.Q81.blockSize()
    val yQ81 = when (val tryResult = dev.allocZeros<UByte>(ySizeInBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    when (val tryResult = quantizeQ81(y, yQ81, k, yCols, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val (kernelName, mmqX, mmqY) =
        when (dtype) {
            GgmlDType.Q40 -> Triple("mul_mat_q4_0", 64, 128)
            GgmlDType.Q41 -> Triple("mul_mat_q4_1", 64, 128)
            GgmlDType.Q50 -> Triple("mul_mat_q5_0", 128, 64)
            GgmlDType.Q51 -> Triple("mul_mat_q5_1", 128, 64)
            GgmlDType.Q80 -> Triple("mul_mat_q8_0", 128, 64)
            GgmlDType.Q2k -> Triple("mul_mat_q2_K", 64, 128)
            GgmlDType.Q3k -> Triple("mul_mat_q3_K", 128, 128)
            GgmlDType.Q4k -> Triple("mul_mat_q4_K", 64, 128)
            GgmlDType.Q5k -> Triple("mul_mat_q5_K", 64, 128)
            GgmlDType.Q6k -> Triple("mul_mat_q6_K", 64, 64)
            else -> { return RustResult.Err<CudaStorage, Error>(Error.Msg("unsupported dtype for quantized matmul $dtype".into()).bt()) }
        }
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val dst = when (val tryResult = dev.allocZeros<Float>(xRows * yCols)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    val cfg = LaunchConfig(gridDim = Triple(ceilDiv(xRows, mmqY).toUInt(), ceilDiv(yCols, mmqX).toUInt(), 1), blockDim = Triple(WARP_SIZE.toUInt(), 4, 1), sharedMemBytes = 0)
    val builder = func.builder()
    builder.arg(data.inner)
    builder.arg(yQ81)
    builder.arg(dst)
    barg(builder, xCols, xRows, yCols, kPadded, xRows)
    when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
    return RustResult.Ok<CudaStorage, Error>(CudaStorage.wrapCudaSlice(dst, dev.clone()))
}

public fun indexedMoeForwardFusedQ81Input(weight: CudaView<UByte>, wShape: Shape, wDtype: GgmlDType, input: CudaSlice<Float>, inShape: Shape, ids: CudaView<UInt>, idxShape: Shape, dev: CudaDevice): Result<Pair<CudaStorage, Shape>> {
    val (_, n, k) = when (val tryResult = wShape.dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
    val batch = inShape.dims()[0]
    val inputDim1 = inShape.dims()[1]
    val topk = idxShape.dims()[1]
    check(batch == idxShape.dims()[0]) { "batch dim not match!" }
    // Quantize input into q81.
    val totalRows = batch * inputDim1
    val kPadded = pad(k, MATRIX_ROW_PADDING)
    // Get Q8_1 metadata.
    val q81BlockSize = GgmlDType.Q81.blockSize()
    val q81TypeSize = GgmlDType.Q81.typeSize()
    // Calculate the size of the output buffer in bytes.
    val numBlocksPerRow = kPadded / q81BlockSize
    val dstRowSizeBytes = numBlocksPerRow * q81TypeSize
    val ySizeInBytes = totalRows * dstRowSizeBytes
    val inputQuant = when (val tryResult = dev.allocZeros<UByte>(ySizeInBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
    val inputView = input.slice(0 until Int.MAX_VALUE)
    when (val tryResult = quantizeQ81(inputView, inputQuant, k, totalRows, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
    // output buffer
    val outsize = batch * topk * n
    val out = when (val tryResult = dev.allocZeros<Float>(outsize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
    val kernelName =
        when (wDtype) {
            GgmlDType.Q2k -> "indexed_moe_forward_q2k_q8_1"
            GgmlDType.Q3k -> "indexed_moe_forward_q3k_q8_1"
            GgmlDType.Q4k -> "indexed_moe_forward_q4k_q8_1"
            GgmlDType.Q5k -> "indexed_moe_forward_q5k_q8_1"
            GgmlDType.Q6k -> "indexed_moe_forward_q6k_q8_1"
            GgmlDType.Q80 -> "indexed_moe_forward_q8_0_q8_1"
            else -> { return RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.Msg("unsupported dtype for indexed_moe_forward $wDtype".into()).bt()) }
        }
    val func = when (val tryResult = dev.getOrLoadFunc(kernelName, QUANTIZED)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
    val (nblocks, nwarps) = Pair(n.toUInt(), 4)
    val cfg = LaunchConfig(gridDim = Triple(nblocks, batch.toUInt(), topk.toUInt()), blockDim = Triple(WARP_SIZE.toUInt(), nwarps, 1), sharedMemBytes = 0)
    val builder = func.builder()
    builder.arg(weight)
    builder.arg(inputQuant)
    builder.arg(ids)
    builder.arg(out)
    barg(builder, n.toInt(), k.toInt(), batch.toInt(), topk.toInt(), kPadded, inputDim1.toInt())
    when (val tryResult = builder.launch(cfg).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CudaStorage, Shape>, Error>(tryResult.errValue()) }
    val outShape = inShape.dims().toVec()
    outShape.pop()
    outShape.push(n)
    outShape[1] = topk
    return RustResult.Ok<Pair<CudaStorage, Shape>, Error>(Pair(CudaStorage.wrapCudaSlice(out, dev.clone()), outShape.into()))
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> loadQuantized(device: CudaDevice, data: List<T>): Result<QStorage> {
    val data1 = linearSliceView((data.asPtr()).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, sizeOfVal(data, typeLayoutT = UnresolvedTypeLayout<List<T>>()).toInt(), PrimitiveLayouts.U8)
    val dtype = T.DTYPE
    val paddedLen = data1.size + MATRIX_ROW_PADDING * dtype.typeSize() / dtype.blockSize()
    var inner = when (val tryResult = device.allocZeros<UByte>(paddedLen)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QStorage, Error>(tryResult.errValue()) }
    when (val tryResult = device.memcpyHtod(data1, inner.sliceMut(0 until data1.size))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QStorage, Error>(tryResult.errValue()) }
    return RustResult.Ok<QStorage, Error>(QStorage.Cuda(QCudaStorage(data = PaddedCudaSlice(inner = inner, len = data1.size), device = device.clone(), dtype = dtype)))
}
