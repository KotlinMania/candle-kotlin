package io.github.kotlinmania.candle.quantized

import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.customop.CustomOp1
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dummycudabackend.CudaStorage
import io.github.kotlinmania.candle.dummymetalbackend.MetalStorage
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.op.BackpropOp
import io.github.kotlinmania.candle.quantized.repack.PackedCache
import io.github.kotlinmania.candle.quantized.repack.tryGemvFused
import io.github.kotlinmania.candle.quantized.repack.tryIndexedGemv
import io.github.kotlinmania.candle.quantized.repack.tryMatmulF32
import io.github.kotlinmania.candle.quantized.repackx86.Level
import io.github.kotlinmania.candle.quantized.repackx86.PackedX86
import io.github.kotlinmania.candle.quantized.repackx86.X86Level
import io.github.kotlinmania.candle.quantized.repackx86.gemvFused
import io.github.kotlinmania.candle.quantized.repackx86.pack
import io.github.kotlinmania.candle.quantized.repackx86.quantizeLhs
import io.github.kotlinmania.candle.quantized.repackx86.select
import io.github.kotlinmania.candle.shape.D
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.storage.Storage
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.candle.tensor.fromStorage
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.asRef
import io.github.kotlinmania.rustlang.core.slice.splitLast
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public class QTensor(
    public var storage: QStorage = QStorage(),
    public var shape: Shape = Shape(),
    public var repackedQs: PackedCache = PackedCache(),
) : CustomOp1 {
    public fun fmt(f: StringBuilder) {
        f.append("QTensor[${this.shape}; ${this.dtype()}]")
    }

    public fun dtype(): GgmlDType = this.storage.dtype()

    public fun device(): Device = this.storage.device()

    public fun rank(): Int = this.shape.rank()

    public fun dequantize(device: Device): Result<Tensor> {
        val storage = when (val tryResult = this.storage.dequantize(this.shape.elemCount())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        val none = BackpropOp.none()
        return fromStorage(storage, this.shape.clone(), none, false).toDevice(device)
    }

    public fun dequantizeF16(device: Device): Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        return when (val matchVal = this.storage) {
            is QStorage.Cuda -> {
                val (s) = matchVal
                val s1 = when (val tryResult = s.dequantizeF16(this.shape.elemCount())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
                val none = BackpropOp.none()
                fromStorage(Storage.Cuda(s1), this.shape.clone(), none, false).toDevice(device)
            }
            else -> {
                val s2 = when (val tryResult = when (val tryResult = this.dequantize(device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.toDtype(DType.F16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
                RustResult.Ok<Tensor, Error>(s2)
            }
        }
    }

    public fun embedding(ids: Tensor): Result<Tensor> {
        val (rows, hidden) = when (val tryResult = this.shape.dims2()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        if (!hidden.isMultipleOf(this.dtype().blockSize())) {
            return RustResult.Err<Tensor, Error>(Error.Msg("quantized embedding hidden size $hidden is not divisible by block size ${this.dtype().blockSize()}".into()).bt())
        }
        val outShape = ids.dims().toVec()
        outShape.push(hidden)
        val device = this.device()
        val ids1 = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = ids.toDevice(device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.toDtype(DType.U32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }.contiguous()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        val storage3 =
            when (val matchVal = this.storage) {
                is QStorage.Cpu -> {
                    val (storage) = matchVal
                    val ids2 = when (val tryResult = ids1.toVec1<UInt>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
                    Storage.Cpu(when (val tryResult = storage.embedding(ids2, rows, hidden)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) })
                }
                is QStorage.Metal -> {
                    val (storage1) = matchVal
                    when (val matchVal1 = ids1.storage()) {
                        is Storage.Metal -> {
                            val (idsStorage) = matchVal1
                            Storage.Metal(when (val tryResult = storage1.embedding(rows, hidden, idsStorage, ids1.layout())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) })
                        }
                        else -> error("ids were moved to the QTensor device")
                    }
                }
                is QStorage.Cuda -> {
                    val (storage2) = matchVal
                    when (val matchVal2 = ids1.storage()) {
                        is Storage.Cuda -> {
                            val (idsStorage1) = matchVal2
                            Storage.Cuda(when (val tryResult = storage2.embedding(rows, hidden, idsStorage1, ids1.layout())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) })
                        }
                        else -> error("ids were moved to the QTensor device")
                    }
                }
            }
        val none = BackpropOp.none()
        return RustResult.Ok<Tensor, Error>(fromStorage(storage3, outShape, none, false))
    }

    public fun storageSizeInBytes(): Int = this.storage.sizeInBytes()

    public fun data(): Result<List<UByte>> = this.storage.data()

    public fun indexedMoeForward(x: Tensor, ids: Tensor): Result<Tensor> {
        return when (val matchVal = this.storage) {
            is QStorage.Cuda -> {
                val (s) = matchVal
                run {
                    val matchVal1 = Pair(x.storage(), ids.storage())
                    when {
                        matchVal1.first is Storage.Cuda && matchVal1.second is Storage.Cuda -> {
                            val (xStorage) = matchVal1.first as Storage.Cuda
                            val (idsStorage) = matchVal1.second as Storage.Cuda
                            val (storage, outShape) = when (val tryResult = s.indexedMoeForward(this.shape(), xStorage, x.layout(), idsStorage, ids.layout())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
                            RustResult.Ok<Tensor, Error>(fromStorage(Storage.Cuda(storage), outShape, BackpropOp.none(), false))
                        }
                        else -> {
                            error("Non-cuda indexed_moe_forward is not implemented!")
                        }
                    }
                }
            }
            else -> {
                error("indexed_moe_forward is not implemented in this platform!")
            }
        }
    }

    public fun devicePtr(): Result<ConstPtr> {
        return when (val matchVal = this.storage) {
            is QStorage.Cuda -> {
                val (storage) = matchVal
                storage.devicePtr()
            }
            is QStorage.Metal -> {
                return RustResult.Err<ConstPtr, Error>(Error.Msg("not implemented".into()).bt())
            }
            is QStorage.Cpu -> {
                return RustResult.Err<ConstPtr, Error>(Error.Msg("not implemented".into()).bt())
            }
        }
    }

    public fun storageRef(): QuantizedType =
        when (val matchVal = this.storage) {
            is QStorage.Cpu -> {
                val (s) = matchVal
                s.asRef()
            }
            else -> error("cpu-only path")
        }

    /**
     * Indexed (MoE) matmul over stacked expert weights [nExperts, nOut, k]: each
     * (token, expert-id) pair gemvs against its expert's rows via the repacked cache.
     * Returns None when the layout, dtype, or device is unsupported.
     */
    public fun indexedGemv(x: Tensor, ids: Tensor): Result<Tensor?> {
        return run {
            if (!x.device().isCpu() ||
                !when (x.dtype()) {
                    DType.F32, DType.Bf16 -> true
                    else -> false
                } || !x.isContiguous()) {
                return RustResult.Ok<Tensor?, Error>(null)
            }
            val (nExperts, nOut, k) = this.shape.dims3() ?: return RustResult.Ok<Tensor?, Error>(null)
            val (batch, xT, xk) = x.dims3() ?: return RustResult.Ok<Tensor?, Error>(null)
            val (idsB, topk) = ids.dims2() ?: return RustResult.Ok<Tensor?, Error>(null)
            if (xk != k || idsB != batch || (xT != 1 && xT != topk)) {
                return RustResult.Ok<Tensor?, Error>(null)
            }
            val storage = this.storage ?: return RustResult.Ok<Tensor?, Error>(null)
            val idsV: List<UInt> = when (val tryResult = when (val tryResult = when (val tryResult = ids.toDtype(DType.U32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }.toVec1<UInt>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
            if (idsV.any({ e -> e.toInt() >= nExperts })) {
                return RustResult.Err<Tensor?, Error>(Error.Msg("expert index out of range".into()).bt())
            }
            val guard = x.storage()
            val cpu = guard ?: return RustResult.Ok<Tensor?, Error>(null)
            val offset = x.layout().startOffset()
            val nRows = batch * xT
            val widened: Any?
            val lhs: List<Float> =
                if (x.dtype() == DType.Bf16) {
                    val bslice = when (val tryResult = cpu.asSlice<io.github.kotlinmania.half.Bf16>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
                    widened = widenBf16(((bslice).subList(offset, offset + nRows * k)))
                    widened
                } else {
                    val slice = when (val tryResult = cpu.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
                    ((slice).subList(offset, offset + nRows * k))
                }
            val dst = MutableList((batch * topk * nOut).toInt()) { 0.0f }
            val ok = when (val tryResult = tryIndexedGemv(storage.asRef(), this.repackedQs, nExperts, nOut, k, lhs, nRows, idsV, topk, dst)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
            (guard).let { }
            if (!ok) {
                return RustResult.Ok<Tensor?, Error>(null)
            }
            val out = when (val tryResult = Tensor.fromVec(dst, Triple(batch, topk, nOut), Device.Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
            if (x.dtype() == DType.Bf16) {
                RustResult.Ok<Tensor?, Error>(when (val tryResult = out.toDtype(DType.Bf16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) })
            } else {
                RustResult.Ok<Tensor?, Error>(out)
            }
        }
    }

    public override fun name(): String = "qmatmul"

    public override fun cpuFwd(storage: CpuStorage, layout: Layout): Result<Pair<CpuStorage, Shape>> {
        if (!layout.isContiguous()) {
            return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.Msg("input tensor is not contiguous $layout".into()).bt())
        }
        val srcShape = layout.shape()
        // self is transposed so n is first then k.
        val (n, k) = when (val tryResult = this.shape.dims2()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
        if (srcShape.rank() < 2) {
            return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.Msg("input tensor has only one dimension $layout".into()).bt())
        }
        val dstShape = srcShape.dims().toVec()
        val lastK = dstShape.pop()!!
        if (lastK != k) {
            return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.Msg("input tensor $layout incompatible with ${this.shape}".into()).bt())
        }
        dstShape.push(n)
        val dstShape1 = Shape.from(dstShape)
        val selfStorage =
            when (val matchVal = this.storage) {
                is QStorage.Cpu -> {
                    val (storage1) = matchVal
                    storage1
                }
                is QStorage.Metal -> { return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.Msg("Invalid storage".into()).bt()) }
                is QStorage.Cuda -> { return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.Msg("Invalid storage".into()).bt()) }
            }
        return when (storage.dtype()) {
            DType.F32 -> {
                val slice = when (val tryResult = storage.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                val slice1 = ((slice).subList(layout.startOffset(), layout.startOffset() + srcShape.elemCount()))
                val dstStorage = MutableList((dstShape1.elemCount()).toInt()) { 0.0f }
                val mkn = Triple(dstShape1.elemCount() / n, k, n)
                val usedPacked = when (val tryResult = tryMatmulF32(selfStorage.asRef(), this.repackedQs, mkn, slice1, dstStorage)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                if (usedPacked) {
                    return RustResult.Ok<Pair<CpuStorage, Shape>, Error>(Pair(CpuStorage.F32(dstStorage), dstShape1))
                }
                when (val tryResult = selfStorage.matmulT(mkn, slice1, dstStorage)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                RustResult.Ok<Pair<CpuStorage, Shape>, Error>(Pair(CpuStorage.F32(dstStorage), dstShape1))
            }
            DType.F16 -> {
                val slice2 = when (val tryResult = storage.asSlice<F16>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                val slice3 = ((slice2).subList(layout.startOffset(), layout.startOffset() + srcShape.elemCount()))
                val dstStorage1 = run { val repeatElem0 = F16.ZERO; MutableList((dstShape1.elemCount()).toInt()) { repeatElem0 } }
                when (val tryResult = selfStorage.matmulTF16(Triple(dstShape1.elemCount() / n, k, n), slice3, dstStorage1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                RustResult.Ok<Pair<CpuStorage, Shape>, Error>(Pair(CpuStorage.F16(dstStorage1), dstShape1))
            }
            DType.Bf16 -> {
                // widen to f32 once and take the repacked path; output stays bf16
                val slice4 = when (val tryResult = storage.asSlice<io.github.kotlinmania.half.Bf16>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                val slice5 = ((slice4).subList(layout.startOffset(), layout.startOffset() + srcShape.elemCount()))
                val lhs = widenBf16(slice5)
                val dstStorage2 = MutableList((dstShape1.elemCount()).toInt()) { 0.0f }
                val mkn1 = Triple(dstShape1.elemCount() / n, k, n)
                val usedPacked1 = when (val tryResult = tryMatmulF32(selfStorage.asRef(), this.repackedQs, mkn1, lhs, dstStorage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                if (!usedPacked1) {
                    when (val tryResult = selfStorage.matmulT(mkn1, lhs, dstStorage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                val dst: List<io.github.kotlinmania.half.Bf16> = narrowBf16(dstStorage2)
                RustResult.Ok<Pair<CpuStorage, Shape>, Error>(Pair(CpuStorage.BF16(dst), dstShape1))
            }
            else -> { return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.Msg("Expected f32/f16/bf16".into()).bt()) }
        }
    }

    public override fun metalFwd(storage: MetalStorage, layout: Layout): Result<Pair<MetalStorage, Shape>> {
        val selfStorage =
            when (val matchVal = this.storage) {
                is QStorage.Metal -> {
                    val (metal) = matchVal
                    metal
                }
                else -> error("Cannot call metal matmul on non metal QTensor")
            }
        return selfStorage.fwd(this.shape, storage, layout)
    }

    public override fun cudaFwd(storage: CudaStorage, layout: Layout): Result<Pair<CudaStorage, Shape>> {
        val selfStorage =
            when (val matchVal = this.storage) {
                is QStorage.Cuda -> {
                    val (cuda) = matchVal
                    cuda
                }
                else -> error("Cannot call cuda matmul on non cuda QTensor")
            }
        return selfStorage.fwd(this.shape, storage, layout)
    }

    public companion object {
        public fun new(storage: QStorage, shape: Shape): Result<QTensor> {
            val shape1 = shape
            when (val tryResult = checkShape(shape1, storage.blockSize())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            return RustResult.Ok(QTensor(storage = storage, shape = shape1, repackedQs = PackedCache.new()))
        }

        public fun quantize(src: Tensor, dtype: GgmlDType): Result<QTensor> {
            val shape = src.shape()
            val blockSize = dtype.blockSize()
            when (val tryResult = checkShape(shape, blockSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            val src1 = when (val tryResult = when (val tryResult = src.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            val elemCount = shape.elemCount()
            if (!elemCount.isMultipleOf(blockSize)) {
                return RustResult.Err(Error.Msg("tensor size ($shape) is not divisible by block size $blockSize".into()).bt())
            }
            var storage = when (val tryResult = src1.device().qzeros(elemCount, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            when (val tryResult = storage.quantize(src1.storage())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            return RustResult.Ok<QTensor, Error>(QTensor(storage = storage, shape = shape.clone(), repackedQs = PackedCache.new()))
        }

        public fun quantizeImatrix(src: Tensor, imatrixWeights: List<Float>, dtype: GgmlDType): Result<QTensor> {
            // (nPerRow/QK_K-1)*QK_K+(QK_K/32-1)*32+32=nPerRow
            // Size of imatrix == last dim of tensor
            val nPerRow = when (val tryResult = src.dim(D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            if (imatrixWeights.size != nPerRow) {
                return RustResult.Err<QTensor, Error>(Error.Msg("imatrix weights must have the same length ${imatrixWeights.size} as the last dim of src ${when (val tryResult = src.dim(D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }}".into()).bt())
            }
            val shape = src.shape()
            val blockSize = dtype.blockSize()
            when (val tryResult = checkShape(shape, blockSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            val src1 = when (val tryResult = when (val tryResult = src.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            val elemCount = shape.elemCount()
            if (!elemCount.isMultipleOf(blockSize)) {
                return RustResult.Err<QTensor, Error>(Error.Msg("tensor size ($shape) is not divisible by block size $blockSize".into()).bt())
            }
            var storage = when (val tryResult = src1.device().qzeros(elemCount, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            when (val tryResult = storage.quantizeImatrix(src1.storage(), imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            return RustResult.Ok<QTensor, Error>(QTensor(storage = storage, shape = shape.clone(), repackedQs = PackedCache.new()))
        }

        /**
         * Quantize `src` (currently on the CPU) to a QTensor on `dev`
         */
        public fun quantizeImatrixOnto(src: Tensor, imatrixWeights: List<Float>, dtype: GgmlDType, dev: Device): Result<QTensor> {
            if (!src.device().isCpu()) {
                return RustResult.Err<QTensor, Error>(Error.Msg("`quantize_onto` expects a `src` to be on the cpu, got ${src.device()}.".into()).bt())
            }
            // (nPerRow/QK_K-1)*QK_K+(QK_K/32-1)*32+32=nPerRow
            // Size of imatrix == last dim of tensor
            val nPerRow = when (val tryResult = src.dim(D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            if (imatrixWeights.size != nPerRow) {
                return RustResult.Err<QTensor, Error>(Error.Msg("imatrix weights must have the same length ${imatrixWeights.size} as the last dim of src ${when (val tryResult = src.dim(D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }}".into()).bt())
            }
            val shape = src.shape()
            val blockSize = dtype.blockSize()
            when (val tryResult = checkShape(shape, blockSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            val src1 = when (val tryResult = when (val tryResult = src.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            val elemCount = shape.elemCount()
            if (!elemCount.isMultipleOf(blockSize)) {
                return RustResult.Err<QTensor, Error>(Error.Msg("tensor size ($shape) is not divisible by block size $blockSize".into()).bt())
            }
            // storage is on the `dev`, src is on `cpu`
            var storage = when (val tryResult = dev.qzeros(elemCount, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            when (val tryResult = storage.quantizeImatrixOnto(src1.storage(), imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            return RustResult.Ok<QTensor, Error>(QTensor(storage = storage, shape = shape.clone(), repackedQs = PackedCache.new()))
        }

        /**
         * Quantize `src` (currently on the CPU) to a QTensor on `dev`
         */
        public fun quantizeOnto(src: Tensor, dtype: GgmlDType, dev: Device): Result<QTensor> {
            if (!src.device().isCpu()) {
                return RustResult.Err<QTensor, Error>(Error.Msg("`quantize_onto` expects a `src` to be on the cpu, got ${src.device()}.".into()).bt())
            }
            val shape = src.shape()
            val blockSize = dtype.blockSize()
            when (val tryResult = checkShape(shape, blockSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            val src1 = when (val tryResult = when (val tryResult = src.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            val elemCount = shape.elemCount()
            if (!elemCount.isMultipleOf(blockSize)) {
                return RustResult.Err<QTensor, Error>(Error.Msg("tensor size ($shape) is not divisible by block size $blockSize".into()).bt())
            }
            // storage is on the `dev`, src is on `cpu`
            var storage = when (val tryResult = dev.qzeros(elemCount, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            when (val tryResult = storage.quantizeOnto(src1.storage())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            return RustResult.Ok<QTensor, Error>(QTensor(storage = storage, shape = shape.clone(), repackedQs = PackedCache.new()))
        }

        /**
         * Fused m==1 matmul over same-dtype tensors sharing one lhs (e.g. qkv or gate+up in
         * decode): one lhs quantization and one parallel region. None when unsupported.
         */
        public fun gemvFusedSharedLhs(ts: List<QTensor>, lhs: Tensor): Result<List<Tensor>?> {
            run {
                if (ts.isEmpty() || !lhs.device().isCpu() || lhs.dtype() != DType.F32) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                if (!lhs.isContiguous()) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                val dims = lhs.dims()
                val (k, batch) = dims.splitLast() ?: return RustResult.Ok<List<Tensor>?, Error>(null)
                if (batch.iter().product<Int>() != 1) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                val ns = ArrayList(ts.size)
                val parts: List<Pair<QuantizedType, PackedCache>> = ArrayList(ts.size)
                for (t in ts) {
                    val (n, tk) = when (val tryResult = t.shape.dims2()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>?, Error>(tryResult.errValue()) }
                    if (tk != k) {
                        return RustResult.Ok<List<Tensor>?, Error>(null)
                    }
                    val s = t.storage ?: return RustResult.Ok<List<Tensor>?, Error>(null)
                    ns.add(n)
                    parts.add(Pair(s.asRef(), t.repackedQs))
                }
                val storage = lhs.storage()
                val cpu = storage ?: return RustResult.Ok<List<Tensor>?, Error>(null)
                val slice = when (val tryResult = cpu.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>?, Error>(tryResult.errValue()) }
                val offset = lhs.layout().startOffset()
                val slice1 = ((slice).subList(offset, offset + k))
                val dsts: List<List<Float>> = ns.map({ n1 -> MutableList((n1).toInt()) { 0.0f } }).toMutableList()
                if (!when (val tryResult = tryGemvFused(k, slice1, parts, dsts)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>?, Error>(tryResult.errValue()) }) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                (storage).let { }
                val outs =
                    when (val tryResult = (dsts.zip(ns)).map({ (d, n1) ->
                        var shape = dims.toVec()
                        shape.lastMut()!! = n1
                        Tensor.fromVec(d, shape, Device.Cpu)
                    }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>?, Error>(tryResult.errValue()) }
                RustResult.Ok<List<Tensor>?, Error>(outs)
            }
            run {
                // the fused kernel is 512-bit only; downlevel tiers fall through to
                // per-matmul calls which dispatch to the 256-bit kernels
                if (Level() != X86Level.Avx512Vnni) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                if (ts.isEmpty() || !lhs.device().isCpu() || lhs.dtype() != DType.F32) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                if (!lhs.isContiguous()) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                val dims1 = lhs.dims()
                val (k1, batch1) = dims1.splitLast() ?: return RustResult.Ok<List<Tensor>?, Error>(null)
                val m: Int = batch1.iter().product()
                if (m == 0) {
                    return RustResult.Ok<List<Tensor>?, Error>(null)
                }
                val dtype = ts[0].dtype()
                val shapes = ArrayList(ts.size)
                for (t1 in ts) {
                    val (n1, tk1) = t1.shape.dims2() ?: return RustResult.Ok<List<Tensor>?, Error>(null)
                    if (tk1 != k1 || t1.dtype() != dtype ||
                        !when (val matchVal = t1.storage) {
                            is QStorage.Cpu -> true
                            else -> false
                        } || !select(dtype, m, n1, k1)) {
                        return RustResult.Ok<List<Tensor>?, Error>(null)
                    }
                    shapes.add(n1)
                }
                val guard = lhs.storage()
                val cpu1 = guard ?: return RustResult.Ok<List<Tensor>?, Error>(null)
                val slice2 = when (val tryResult = cpu1.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>?, Error>(tryResult.errValue()) }
                val offset1 = lhs.layout().startOffset()
                val lhsData = ((slice2).subList(offset1, offset1 + m * k1))
                val lhsQ = quantizeLhs(lhsData, m, k1)
                val packs: List<PackedX86> =
                    (ts.mapIndexed { index, item -> Pair(index, item) }.map({ (i, t2) ->
                        val n2 = shapes[i]
                        t2.repackedQs.x86GetOrInit({ pack(dtype, t2.storageRef(), n2, k1) })
                    })).toMutableList()
                val parts1: List<Pair<PackedX86, Int>> = (packs.zip(shapes)).map({ (p, n2) -> Pair(p, n2) }).toMutableList()
                val dsts1: List<List<Float>> = shapes.map({ n2 -> MutableList(m * n2) { 0.0f } }).toMutableList()
                gemvFused(parts1, lhsQ, m, k1, dsts1)
                (guard).let { }
                val out = ArrayList(ts.size)
                val outDims = dims1.toVec()
                for ((dst, n2) in (dsts1.zip(shapes))) {
                    outDims.lastMut()!! = n2
                    out.add(when (val tryResult = Tensor.fromVec(dst, outDims.clone(), Device.Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>?, Error>(tryResult.errValue()) })
                }
                RustResult.Ok<List<Tensor>?, Error>(out)
            }
            return run {
                RustResult.Ok<List<Tensor>?, Error>(null)
            }
        }
    }
}
