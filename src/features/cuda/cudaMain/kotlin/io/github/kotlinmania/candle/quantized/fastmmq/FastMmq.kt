// port-lint: source quantized/fast_mmq.rs
package io.github.kotlinmania.candle.quantized.fastmmq

import io.github.kotlinmania.candle.cudabackend.CudaStorage
import io.github.kotlinmania.candle.cudabackend.device.DeviceId
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dummycudabackend.CudaDevice
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.candle.quantized.cuda.MATRIX_ROW_PADDING
import io.github.kotlinmania.candle.quantized.cuda.QCudaStorage
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candlekernels.Ffi
import io.github.kotlinmania.cudarc.driver.CudaSlice
import io.github.kotlinmania.cudarc.driver.sys.CudeviceAttribute
import io.github.kotlinmania.rustlang.core.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.constPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.mutPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.num.divCeil
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.mutptr.writeBytes
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.std.sync.nonpoison.mutex.Mutex
import io.github.kotlinmania.rustlang.std.sync.oncelock.OnceLock
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// CUDA fast path for GGUF tiled matmul (prompt/prefill phase).
// Handles batch > 8 (complement to fastMmvq which handles batch 1-8).

public val QK8_1: Int = 32

public val BLOCK_Q8_1_MMQ_SIZE: Int = 4 * QK8_1 + 4 * 4

// 128 qs + 16 scale bytes = 144
public fun pad(p: Int, q: Int): Int = p.divCeil(q) * q

/**
 * Quant types supported by MMQ kernels (same as MMVQ).
 */
public fun supports(dtype: GgmlDType): Boolean =
    when (dtype) {
        GgmlDType.Q40, GgmlDType.Q41, GgmlDType.Q50, GgmlDType.Q51, GgmlDType.Q80, GgmlDType.Q2k, GgmlDType.Q3k, GgmlDType.Q4k, GgmlDType.Q5k, GgmlDType.Q6k -> true
        else -> false
    }

/**
 * qk (block quantization size) per dtype.
 */
public fun qkFor(dtype: GgmlDType): Int =
    when (dtype) {
        GgmlDType.Q40, GgmlDType.Q41, GgmlDType.Q50, GgmlDType.Q51, GgmlDType.Q80 -> {
            32
        }
        GgmlDType.Q2k, GgmlDType.Q3k, GgmlDType.Q4k, GgmlDType.Q5k, GgmlDType.Q6k -> 256
        else -> error("unreachable")
    }

// dsLayout mapping: which Q81Mmq scale layout to use per weight type.
public enum class DsLayout(
    public val value: UInt,
) {
    D4(0u),
    DS4(1u),
    D2S6(2u),
}

public fun dsLayoutFor(dtype: GgmlDType): DsLayout =
    when (dtype) {
        GgmlDType.Q40, GgmlDType.Q41 -> DsLayout.Ds4
        GgmlDType.Q50 -> DsLayout.D4
        GgmlDType.Q51 -> DsLayout.Ds4
        GgmlDType.Q80 -> DsLayout.D4
        GgmlDType.Q2k -> DsLayout.D2s6
        GgmlDType.Q3k -> DsLayout.D4
        GgmlDType.Q4k, GgmlDType.Q5k -> DsLayout.Ds4
        GgmlDType.Q6k -> DsLayout.D4
        else -> error("unreachable")
    }

public fun interface QuantizeLauncher {
    public operator fun invoke(x: ConstPtr, ids: ConstPtr, vy: MutPtr, typeX: Int, ne00: Long, s01: Long, s02: Long, s03: Long, ne0: Long, ne1: Long, ne2: Long, ne3: Long, stream: MutPtr)
}

public fun quantizeLauncher(layout: DsLayout): QuantizeLauncher =
    when (layout) {
        DsLayout.D4 -> Ffi::launchMmqQuantizeQ81D4
        DsLayout.Ds4 -> Ffi::launchMmqQuantizeQ81Ds4
        DsLayout.D2s6 -> Ffi::launchMmqQuantizeQ81D2s6
    }

public fun interface MmqLauncher {
    public operator fun invoke(tmpFixup: MutPtr, x: ConstPtr, y: ConstPtr, dst: MutPtr, ncolsX: Long, nrowsX: Long, ncolsY: Long, strideRowX: Long, strideColDst: Long, cc: Int, nsm: Int, smpbo: Long, warpSize: Int, stream: MutPtr)
}

public fun mmqLauncher(dtype: GgmlDType): MmqLauncher? {
    val f: MmqLauncher =
        when (dtype) {
            GgmlDType.Q40 -> Ffi::launchMmqGgufQ40
            GgmlDType.Q41 -> Ffi::launchMmqGgufQ41
            GgmlDType.Q50 -> Ffi::launchMmqGgufQ50
            GgmlDType.Q51 -> Ffi::launchMmqGgufQ51
            GgmlDType.Q80 -> Ffi::launchMmqGgufQ80
            GgmlDType.Q2k -> Ffi::launchMmqGgufQ2K
            GgmlDType.Q3k -> Ffi::launchMmqGgufQ3K
            GgmlDType.Q4k -> Ffi::launchMmqGgufQ4K
            GgmlDType.Q5k -> Ffi::launchMmqGgufQ5K
            GgmlDType.Q6k -> Ffi::launchMmqGgufQ6K
            else -> { return null }
        }
    return f
}

// ---------------------------------------------------------------------------
// Per-device workspaces (grows-only, reused across calls).
// ---------------------------------------------------------------------------
public class WorkspaceSlot internal constructor(
    sliceCtorArg: CudaSlice<UByte>,
    public var cap: Int,
) {
    public var slice: CudaSlice<UByte> = sliceCtorArg
        internal set

    public constructor() : this(
        sliceCtorArg = CudaSlice<UByte>(),
        cap = 0,
    )

    public operator fun component1(): CudaSlice<UByte> = this.slice

    public operator fun component2(): Int = this.cap

    public fun copy(slice: CudaSlice<UByte> = this.slice, cap: Int = this.cap): WorkspaceSlot = WorkspaceSlot(sliceCtorArg = slice, cap = cap)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is WorkspaceSlot) return false
        if (this.slice != other.slice) return false
        if (this.cap != other.cap) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.slice.hashCode()
        result = 31 * result + this.cap.hashCode()
        return result
    }

    public companion object {
        public operator fun invoke(
            slice: CudaSlice<UByte> = CudaSlice<UByte>(),
            cap: Int = 0,
        ): WorkspaceSlot = WorkspaceSlot(
            sliceCtorArg = slice,
            cap = cap,
        )
    }
}

public typealias WsMap = Mutex<MutableMap<DeviceId, Mutex<WorkspaceSlot>>>

public var MMQ_WORKSPACE: OnceLock<WsMap> = OnceLock.new()

public var FIXUP_WORKSPACE: OnceLock<WsMap> = OnceLock.new()

public fun workspaceEnsure(ws: OnceLock<WsMap>, dev: CudaDevice, bytes: Int): Result<Pair<ULong, MutexGuard<WorkspaceSlot>>> {
    val map = ws.getOrInit({ Mutex.new(mutableMapOf()) })
    val deviceKey = dev.id()
    val deviceMtx: Mutex<WorkspaceSlot> = run {
        val guard = map.lock().unwrap()
        when (val matchVal = guard.get(deviceKey)) {
            null -> {
                val slice = when (val tryResult = dev.alloc<UByte>(bytes.max(1))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                val leaked = Box.leak(Mutex.new(WorkspaceSlot(slice = slice, cap = bytes.max(1))))
                guard.insert(deviceKey, leaked)
                leaked
            }
            else -> {
                val mtx = matchVal
                mtx
            }
        }
    }
    val slot = deviceMtx.lock().unwrap()
    if (slot.cap < bytes) {
        slot.slice = when (val tryResult = dev.alloc<UByte>(bytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        slot.cap = bytes
    }
    val ptr = slot.slice.devicePtr(slot.slice.stream()).first
    return RustResult.Ok(Pair(ptr, slot))
}

// ---------------------------------------------------------------------------
// Per-device info cache (compute capability, SM count, etc.)
// ---------------------------------------------------------------------------
public data class DeviceInfo(
    public var cc: Int = 0,
    public var nsm: Int = 0,
    public var smpbo: Long = 0L,
    public var warpSize: Int = 0,
) {
    public companion object {
        public fun typeLayout(): TypeLayout<DeviceInfo> =
            object : TypeLayout<DeviceInfo> {
                override val alignBytes: Long = 8L
                override val sizeBytes: Long = 24L
                override fun readNative(addr: Long): DeviceInfo =
                    DeviceInfo(
                        (PrimitiveLayouts.I32).readNative(addr),
                        (PrimitiveLayouts.I32).readNative(addr + 4L),
                        (PrimitiveLayouts.I64).readNative(addr + 8L),
                        (PrimitiveLayouts.I32).readNative(addr + 16L),
                    )
                override fun writeNative(addr: Long, value: DeviceInfo) {
                    (PrimitiveLayouts.I32).writeNative(addr, value.cc)
                    (PrimitiveLayouts.I32).writeNative(addr + 4L, value.nsm)
                    (PrimitiveLayouts.I64).writeNative(addr + 8L, value.smpbo)
                    (PrimitiveLayouts.I32).writeNative(addr + 16L, value.warpSize)
                }
                override fun readBytes(buf: ByteArray, offset: Int): DeviceInfo =
                    DeviceInfo(
                        (PrimitiveLayouts.I32).readBytes(buf, offset),
                        (PrimitiveLayouts.I32).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.I64).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.I32).readBytes(buf, offset + 16),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: DeviceInfo) {
                    (PrimitiveLayouts.I32).writeBytes(buf, offset, value.cc)
                    (PrimitiveLayouts.I32).writeBytes(buf, offset + 4, value.nsm)
                    (PrimitiveLayouts.I64).writeBytes(buf, offset + 8, value.smpbo)
                    (PrimitiveLayouts.I32).writeBytes(buf, offset + 16, value.warpSize)
                }
            }
    }
}

public var DEVICE_INFO: OnceLock<Mutex<MutableMap<DeviceId, DeviceInfo>>> = OnceLock.new()

public fun getDeviceInfo(dev: CudaDevice): DeviceInfo {
    val map = DEVICE_INFO.getOrInit({ Mutex.new(mutableMapOf()) })
    val key = dev.id()
    val guard = map.lock().unwrap()
    when (val matchVal = guard.get(key)) {
        null -> {}
        else -> {
            val info = matchVal
            return info
        }
    }
    val cuDevice = dev.cudaStream().context().cuDevice()
    val major = Result.Device.getAttribute(cuDevice, CudeviceAttribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrapOr(8)
    val minor = Result.Device.getAttribute(cuDevice, CudeviceAttribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrapOr(0)
    val nsm = Result.Device.getAttribute(cuDevice, CudeviceAttribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrapOr(1)
    val smpbo = Result.Device.getAttribute(cuDevice, CudeviceAttribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).unwrapOr(49152)
    val warpSize = Result.Device.getAttribute(cuDevice, CudeviceAttribute.CU_DEVICE_ATTRIBUTE_WARP_SIZE).unwrapOr(32)
    val info1 = DeviceInfo(cc = major * 100 + minor * 10, nsm = nsm, smpbo = smpbo.toLong(), warpSize = warpSize)
    guard.insert(key, info1)
    return info1
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/**
 * Try the fast MMQ path. Returns `Ok(None)` when the fast path is not applicable:
 * - unsupported quant dtype
 * - batch size 0
 * - non-BF16/F16/F32 input
 * - non-contiguous input
 */
public fun tryFwd(qstorage: QCudaStorage, selfShape: Shape, rhs: CudaStorage, rhsL: Layout): Result<Pair<CudaStorage, Shape>?> {
    // Stream-k fixup workspace
    val MMQ_X_MAX: Int = 128
    val MMQ_Y_MAX: Int = 128
    val MAX_SMS: Int = 256
    val wDtype = qstorage.dtype()
    if (!supports(wDtype)) {
        return RustResult.Ok(null)
    }
    val inputDtype = rhs.dtype()
    if (!when (inputDtype) {
        DType.Bf16, DType.F16, DType.F32 -> true
        else -> false
    }) {
        return RustResult.Ok(null)
    }
    val (nrows, ncols) = when (val tryResult = selfShape.dims2()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val (bSize, k2) =
        run {
            val matchVal = rhsL.shape().dims()
            when {
                matchVal.size == 3 -> {
                    val b = matchVal[0]
                    val m = matchVal[1]
                    val k = matchVal[2]
                    Pair(b * m, k)
                }
                matchVal.size == 2 -> {
                    val b1 = matchVal[0]
                    val k1 = matchVal[1]
                    Pair(b1, k1)
                }
                else -> { return RustResult.Ok(null) }
            }
        }
    if (ncols != k2) {
        return RustResult.Ok(null)
    }
    if (bSize == 0) {
        return RustResult.Ok(null)
    }
    val qk = qkFor(wDtype)
    if (k2 % qk != 0) {
        return RustResult.Ok(null)
    }
    val (o1, o2) =
        when (val matchVal1 = rhsL.contiguousOffsets()) {
            null -> { return RustResult.Ok(null) }
            else -> {
                val offsets = matchVal1
                offsets
            }
        }
    val dev = qstorage.device()
    val stream = dev.cudaStream()
    val streamPtr = mutPtrFromRustCast(stream.cuStream())
    // MMQ quantize expects f32 input. Convert if needed.
    val rhsF32Storage: CudaStorage? =
        if (inputDtype != DType.F32) {
            val layoutForCast = Layout.contiguousWithOffset(rhsL.shape(), rhsL.startOffset())
            when (val tryResult = rhs.toDtype(layoutForCast, DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        } else {
            null
        }
    // Get the f32 slice (either original or converted)
    val rhsF32Ref = (rhsF32Storage ?: rhs)
    val rhsF32Slice = when (val tryResult = rhsF32Ref.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // For the converted case, offset is 0 (toDtype returns contiguous from 0).
    // For the original f32 case, apply the original offsets.
    val rhsF32Slice1 =
        if (rhsF32Storage != null) {
            rhsF32Slice.slice(0 until bSize * k2)
        } else {
            rhsF32Slice.slice(o1 until o2)
        }
    val rhsPtr = constPtrFromRustCast(rhsF32Slice1.devicePtr(stream).first)
    // Compute padded dimensions
    val kPadded = pad(k2, MATRIX_ROW_PADDING)
    // Must also be multiple of 4*QK8_1 = 128 for blockQ81Mmq
    val kPadded1 = pad(kPadded, 4 * QK8_1)
    // Workspace for blockQ81Mmq quantized activations
    val blocksPerRow = kPadded1 / (4 * QK8_1)
    val workspaceMain = bSize * blocksPerRow * BLOCK_Q8_1_MMQ_SIZE
    // Extra padding for mmqXMax (128 for MMA path)
    val workspaceExtra = 128 * BLOCK_Q8_1_MMQ_SIZE
    val workspaceBytes = workspaceMain + workspaceExtra
    val (scratchPtr, workspaceGuard) = when (val tryResult = workspaceEnsure(MMQ_WORKSPACE, dev, workspaceBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val scratchPtr1 = MutPtr(scratchPtr.toLong())
    val fixupBytes = MAX_SMS * MMQ_X_MAX * MMQ_Y_MAX * sizeOf<Float>(typeLayoutT = PrimitiveLayouts.F32)
    val (fixupPtr, fixupGuard) = when (val tryResult = workspaceEnsure(FIXUP_WORKSPACE, dev, fixupBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val fixupPtr1 = MutPtr(fixupPtr.toLong())
    val weightPtr = constPtrFromRustCast(when (val tryResult = qstorage.devicePtr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    val strideRowX = (k2 / qk).toLong()
    val di = getDeviceInfo(dev)
    val out = when (val tryResult = dev.alloc<Float>(nrows * bSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val strideColDst = nrows.toLong()
    val outPtr = mutPtrFromRustCast(out.devicePtr(stream).first)
    run {
        val quantize = quantizeLauncher(dsLayoutFor(wDtype))
        quantize(rhsPtr, ConstPtr(0L), scratchPtr1, 0, k2.toLong(), k2.toLong(), 0, 0, kPadded1.toLong(), bSize.toLong(), 1, 1, streamPtr)
        val launcher = (mmqLauncher(wDtype) ?: error("supports() checked"))
        launcher(fixupPtr1, weightPtr, ConstPtr(scratchPtr1.rawAddress, scratchPtr1.rawMeta), outPtr, k2.toLong(), nrows.toLong(), bSize.toLong(), strideRowX, strideColDst, di.cc, di.nsm, di.smpbo, di.warpSize, streamPtr)
    }
    val outShape = rhsL.shape().dims().toVec()
    outShape.pop()
    outShape.push(nrows)
    val outStorage = CudaStorage.wrapCudaSlice(out, dev.clone())
    return if (inputDtype == DType.F32) {
        RustResult.Ok(Pair(outStorage, outShape.into()))
    } else {
        // Cast f32 output back to input dtype
        val outLayout = Layout.contiguous(Shape.from(outShape.clone()))
        val castStorage = when (val tryResult = outStorage.toDtype(outLayout, inputDtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        RustResult.Ok(Pair(castStorage, outShape.into()))
    }
}
