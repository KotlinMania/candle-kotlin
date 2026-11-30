// port-lint: source cuda_backend/device.rs
package io.github.kotlinmania.candle.cudabackend.device

import io.github.kotlinmania.candle.backend.BackendDevice
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.cpubackend.CpuStorageRef
import io.github.kotlinmania.candle.cudabackend.Affine
import io.github.kotlinmania.candle.cudabackend.CudaStorage
import io.github.kotlinmania.candle.cudabackend.CudaStorageSlice
import io.github.kotlinmania.candle.cudabackend.error.CudaError
import io.github.kotlinmania.candle.device.DeviceLocation
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.cudarc.cublas.CudaBlas
import io.github.kotlinmania.cudarc.driver.CudaContext
import io.github.kotlinmania.cudarc.driver.CudaFunction
import io.github.kotlinmania.cudarc.driver.CudaModule
import io.github.kotlinmania.cudarc.driver.CudaSlice
import io.github.kotlinmania.cudarc.driver.CudaStream
import io.github.kotlinmania.cudarc.driver.DevicePtr
import io.github.kotlinmania.cudarc.driver.DevicePtrMut
import io.github.kotlinmania.cudarc.driver.DeviceRepr
import io.github.kotlinmania.cudarc.driver.HostSlice
import io.github.kotlinmania.cudarc.driver.LaunchArgs
import io.github.kotlinmania.cudarc.driver.ValidAsZeroBits
import io.github.kotlinmania.cudarc.driver.sys.CUstreamCaptureStatus
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.RustAny
import io.github.kotlinmania.rustlang.core.RustTypeId
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.Ordering
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.sizeOfVal
import io.github.kotlinmania.rustlang.core.num.saturatingSub
import io.github.kotlinmania.rustlang.core.ptr.constptr.asRef
import io.github.kotlinmania.rustlang.core.ptr.constptr.cast
import io.github.kotlinmania.rustlang.core.ptr.constptr.len
import io.github.kotlinmania.rustlang.core.ptr.constptr.read
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.sync.atomic.Atomic
import io.github.kotlinmania.rustlang.core.sync.atomic.asPtr
import io.github.kotlinmania.rustlang.core.sync.atomic.fetchAdd
import io.github.kotlinmania.rustlang.std.sync.nonpoison.mutex.Mutex
import io.github.kotlinmania.rustlang.std.sync.nonpoison.rwlock.RwLock
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public typealias Storage = CudaStorage

/**
 * Unique identifier for cuda devices.
 */
public data class DeviceId(
    public var value: Int = 0,
) {
    public var field0: Int
        get() = value
        set(v) {
            value = v
        }

    public companion object {
        public fun typeLayout(): TypeLayout<DeviceId> =
            object : TypeLayout<DeviceId> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 4L
                override fun readNative(addr: Long): DeviceId =
                    DeviceId(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: DeviceId) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.value)
                }
                override fun readBytes(buf: ByteArray, offset: Int): DeviceId =
                    DeviceId(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: DeviceId) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.value)
                }
            }

        public fun new(): DeviceId {
            val COUNTER: AtomicUsize = Atomic.AtomicUsize.new(1)
            return DeviceId(COUNTER.fetchAdd(1, Atomic.Ordering.Relaxed))
        }
    }
}

public data class CudaRng(
    public var value: io.github.kotlinmania.cudarc.curand.CudaRng,
) {
    public var field0: io.github.kotlinmania.cudarc.curand.CudaRng
        get() = value
        set(v) {
            value = v
        }
}

public val CUDA_GRAPH_HTOD_CACHE_MAX_BYTES: Int = 4096

public typealias CudaGraphHtodCacheKey = Triple<DeviceId, RustTypeId, List<UByte>>

public typealias CudaGraphHtodCache = MutableMap<CudaGraphHtodCacheKey, RustAny>

public class CudaGraphHtodCacheGuard {
    public fun drop() {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with({ depth ->
            check(depth.get() > 0)
            depth.set(depth.get().saturatingSub(1))
        })
    }

    public companion object {
        public fun typeLayout(): TypeLayout<CudaGraphHtodCacheGuard> =
            object : TypeLayout<CudaGraphHtodCacheGuard> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CudaGraphHtodCacheGuard =
                    CudaGraphHtodCacheGuard()
                override fun writeNative(addr: Long, value: CudaGraphHtodCacheGuard) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CudaGraphHtodCacheGuard =
                    CudaGraphHtodCacheGuard()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CudaGraphHtodCacheGuard) {
                }
            }
    }
}

public data class ModuleStore(
    public var mdls: List<CudaModule> = List(kernels.ALL_IDS.len()) { CudaModule() },
)

public class CudaDevice internal constructor(
    public var id: DeviceId,
    public var context: CudaContext,
    modulesCtorArg: RwLock<ModuleStore>,
    customModulesCtorArg: RwLock<MutableMap<String, CudaModule>>,
    public var stream: CudaStream,
    public var blas: CudaBlas,
    curandCtorArg: Mutex<CudaRng>,
    seedValueCtorArg: RwLock<ULong>,
) : BackendDevice<CudaDevice, CudaStorage> {
    public var modules: RwLock<ModuleStore> = modulesCtorArg
        internal set

    public var customModules: RwLock<MutableMap<String, CudaModule>> = customModulesCtorArg
        internal set

    public var curand: Mutex<CudaRng> = curandCtorArg
        internal set

    public var seedValue: RwLock<ULong> = seedValueCtorArg
        internal set

    public constructor() : this(
        id = DeviceId(),
        context = CudaContext(),
        modulesCtorArg = RwLock<ModuleStore>(),
        customModulesCtorArg = RwLock<MutableMap<String, CudaModule>>(),
        stream = CudaStream(),
        blas = CudaBlas(),
        curandCtorArg = Mutex<CudaRng>(),
        seedValueCtorArg = RwLock<ULong>(),
    )

    public fun clone(): CudaDevice = CudaDevice(id, context, modules, customModules, stream, blas, curand, seedValue)

    public fun fmt(f: StringBuilder) {
        f.append("CudaDevice(${this.id})")
    }

    public fun <T : DeviceRepr> alloc(len: Int): Result<CudaSlice<T>> = this.stream.alloc<T>(len).w()

    public fun <T> allocZeros(len: Int): Result<CudaSlice<T>> where T : DeviceRepr, T : ValidAsZeroBits = this.stream.allocZeros<T>(len).w()

    public fun enableCudaGraphHtodCache(): CudaGraphHtodCacheGuard {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with({ depth -> depth.set(depth.get() + 1) })
        return CudaGraphHtodCacheGuard()
    }

    public fun <T : DeviceRepr, Src : HostSlice<T>, Dst : DevicePtrMut<T>> memcpyHtod(src: Src, dst: Dst): Result<Unit> {
        if (cudaGraphHtodCacheEnabled() && !src.isEmpty()) {
            return this.memcpyHtodCaptureCached(src, dst)
        }
        return this.stream.memcpyHtod(src, dst).w()
    }

    public fun <T : DeviceRepr, Src : DevicePtr<T>> cloneDtoh(src: Src): Result<List<T>> {
        when (val tryResult = this.checkCaptureCopy("clone_dtoh")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return this.stream.cloneDtoh(src).w()
    }

    public fun <T, Src : DevicePtr<T>, Dst : DevicePtrMut<T>> memcpyDtod(src: Src, dst: Dst): Result<Unit> = this.stream.memcpyDtod(src, dst).w()

    public fun <T : DeviceRepr, Src : DevicePtr<T>, Dst : HostSlice<T>> memcpyDtoh(src: Src, dst: Dst): Result<Unit> {
        when (val tryResult = this.checkCaptureCopy("memcpy_dtoh")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return this.stream.memcpyDtoh(src, dst).w()
    }

    public fun <T : DeviceRepr, Src : HostSlice<T>> cloneHtod(src: Src): Result<CudaSlice<T>> {
        if (cudaGraphHtodCacheEnabled() && !src.isEmpty()) {
            return this.cloneHtodCaptureCached(src)
        }
        return this.stream.cloneHtod(src).w()
    }

    public fun checkCaptureCopy(op: String): Result<Unit> {
        if (cudaGraphHtodCacheEnabled()) {
            val isCapturing = this.cudaGraphCaptureActive()
            if (isCapturing) {
                return RustResult.Err(Error.Msg("$op during CUDA graph capture: host/device copies are not permitted while capturing (use param cache for kernel parameters)".into()).bt())
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun <T : DeviceRepr, Src : HostSlice<T>, Dst : DevicePtrMut<T>> memcpyHtodCaptureCached(src: Src, dst: Dst): Result<Unit> {
        check(dst.len() >= src.len())
        when (val matchVal = when (val tryResult = this.cachedHtodSlice(src)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
            null -> {}
            else -> {
                val cached = matchVal
                return this.stream.memcpyDtod(cached, dst).w()
            }
        }
        return this.stream.memcpyHtod(src, dst).w()
    }

    public fun <T : DeviceRepr, Src : HostSlice<T>> cloneHtodCaptureCached(src: Src): Result<CudaSlice<T>> {
        when (val matchVal = when (val tryResult = this.cachedHtodSlice(src)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaSlice<T>, Error>(tryResult.errValue()) }) {
            null -> {}
            else -> {
                val cached = matchVal
                return RustResult.Ok<CudaSlice<T>, Error>(cached)
            }
        }
        return this.stream.cloneHtod(src).w()
    }

    public fun <T : DeviceRepr, Src : HostSlice<T>> cachedHtodSlice(src: Src): Result<CudaSlice<T>?> {
        val (srcSlice, sync) = src.streamSyncedSlice(this.stream)
        val byteLen = sizeOfVal(srcSlice)
        if (byteLen > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES) {
            if (this.cudaGraphCaptureActive()) {
                return RustResult.Err<CudaSlice<T>?, Error>(Error.Msg("CUDA graph capture cannot upload uncached host data".into()).bt())
            }
            return RustResult.Ok<CudaSlice<T>?, Error>(null)
        }
        val bytes = linearSliceView(srcSlice.asPtr().cast(), byteLen.toInt(), PrimitiveLayouts.U8).toVec()
        val key = Triple(this.id, RustTypeId.of<T>(), bytes)
        when (val matchVal = CUDA_GRAPH_HTOD_CACHE.with({ cache ->
            cache.borrow().get(key)?.let({ cached ->
                cached.downcastRef<CudaSlice<T>>().cloned()
            })
        })) {
            null -> {}
            else -> {
                val cached = matchVal
                return RustResult.Ok<CudaSlice<T>?, Error>(cached)
            }
        }
        if (this.cudaGraphCaptureActive()) {
            return RustResult.Err<CudaSlice<T>?, Error>(Error.Msg("CUDA graph capture missing cached host data".into()).bt())
        }
        val cached1 = when (val tryResult = this.stream.cloneHtod(src).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaSlice<T>?, Error>(tryResult.errValue()) }
        CUDA_GRAPH_HTOD_CACHE.with({ cache ->
            cache.borrowMut().insert(key, cached1.clone())
        })
        return RustResult.Ok<CudaSlice<T>?, Error>(cached1)
    }

    public fun cudaGraphCaptureActive(): Boolean =
        run {
            val matchVal = this.stream.captureStatus()
            when {
                matchVal is RustResult.Ok<*, *> && matchVal.okValue() != CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE -> {
                    val status = matchVal.okValue()
                    true
                }
                else -> false
            }
        }

    public fun cudaStream(): CudaStream = this.stream.clone()

    /**
     * When turned on, all cuda tensors **created after calling this function** will
     * not track uses via cuda events.
     *
     * # Safety
     *
     * It is up to the user to ensure proper synchronization between multiple streams:
     * - Ensure that no tensor is freed before a use on another stream is finished.
     * - Ensure that a tensor is not used on another stream before allocation on the
     *   allocating stream finishes.
     * - Ensure that a tensor is not written two concurrently by multiple streams.
     */
    public fun disableEventTracking() {
        this.context.disableEventTracking()
    }

    public fun isEventTracking(): Boolean = this.context.isEventTracking()

    public fun getOrLoadCustomFunc(fnName: String, moduleName: String, ptx: String): Result<CudaFunc> {
        val ms = this.customModules.read().unwrap()
        when (val matchVal = ms.get(moduleName)) {
            null -> {}
            else -> {
                val mdl = matchVal
                val func = when (val tryResult = mdl.loadFunction(fnName).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaFunc, Error>(tryResult.errValue()) }
                return RustResult.Ok<CudaFunc, Error>(CudaFunc(func = func, stream = this.stream.clone()))
            }
        }
        (ms).let { }
        val ms1 = this.customModules.write().unwrap()
        val cudaModule = when (val tryResult = this.context.loadModule(ptx.into()).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaFunc, Error>(tryResult.errValue()) }
        ms1.insert(moduleName.toString(), cudaModule.clone())
        val func1 = when (val tryResult = cudaModule.loadFunction(fnName).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaFunc, Error>(tryResult.errValue()) }
        return RustResult.Ok<CudaFunc, Error>(CudaFunc(func = func1, stream = this.stream.clone()))
    }

    public fun getOrLoadFunc(fnName: String, mdl: kernels.Module): Result<CudaFunc> {
        val ms = this.modules.read().unwrap()
        when (val matchVal = ms.mdls[mdl.index()].asRef()) {
            null -> {}
            else -> {
                val mdl1 = matchVal
                val func = when (val tryResult = mdl1.loadFunction(fnName).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaFunc, Error>(tryResult.errValue()) }
                return RustResult.Ok<CudaFunc, Error>(CudaFunc(func = func, stream = this.stream.clone()))
            }
        }
        (ms).let { }
        val ms1 = this.modules.write().unwrap()
        val cudaModule = when (val tryResult = this.context.loadModule(mdl.ptx().into()).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaFunc, Error>(tryResult.errValue()) }
        ms1.mdls[mdl.index()] = cudaModule.clone()
        val func1 = when (val tryResult = cudaModule.loadFunction(fnName).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaFunc, Error>(tryResult.errValue()) }
        return RustResult.Ok<CudaFunc, Error>(CudaFunc(func = func1, stream = this.stream.clone()))
    }

    public fun cublasHandle(): CudaBlas = this.blas.clone()

    public override fun setSeed(seed: ULong): Result<Unit> {
        // We do not call setSeed but instead create a new curand object. This ensures that the
        // state will be identical and the same random numbers will be generated.
        val curand = this.curand.lock().unwrap()
        curand.first = when (val tryResult = io.github.kotlinmania.cudarc.curand.CudaRng.new(seed, this.stream.clone()).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        this.seedValue.write().unwrap() = seed
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public override fun getCurrentSeed(): Result<ULong> = RustResult.Ok<ULong, Error>(this.seedValue.read().unwrap())

    public override fun location(): DeviceLocation = DeviceLocation.Cuda(gpuId = this.context.ordinal())

    public override fun sameDevice(rhs: CudaDevice): Boolean = this.id == rhs.id

    public override fun zerosImpl(shape: Shape, dtype: DType): Result<CudaStorage> {
        val elemCount = shape.elemCount()
        val slice =
            when (dtype) {
                DType.U8 -> {
                    val data = when (val tryResult = this.allocZeros<UByte>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u8(data)
                }
                DType.U32 -> {
                    val data1 = when (val tryResult = this.allocZeros<UInt>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u32(data1)
                }
                DType.I16 -> {
                    val data2 = when (val tryResult = this.allocZeros<Short>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i16(data2)
                }
                DType.I32 -> {
                    val data3 = when (val tryResult = this.allocZeros<Int>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i32(data3)
                }
                DType.I64 -> {
                    val data4 = when (val tryResult = this.allocZeros<Long>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i64(data4)
                }
                DType.Bf16 -> {
                    val data5 = when (val tryResult = this.allocZeros<Bf16>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.bf16(data5)
                }
                DType.F16 -> {
                    val data6 = when (val tryResult = this.allocZeros<F16>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f16(data6)
                }
                DType.F32 -> {
                    val data7 = when (val tryResult = this.allocZeros<Float>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data7)
                }
                DType.F64 -> {
                    val data8 = when (val tryResult = this.allocZeros<Double>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data8)
                }
                DType.F8e4m3 -> {
                    val data9 = when (val tryResult = this.allocZeros(elemCount, F8E4M3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f8e4m3(data9)
                }
                DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.InternalError("Dummy types not supported in CUDA backend").into())
                }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice, device = this.clone()))
    }

    public override fun randUniform(shape: Shape, dtype: DType, lo: Double, up: Double): Result<CudaStorage> {
        val elemCount = shape.elemCount()
        val curand = this.curand.lock().unwrap()
        val slice =
            when (dtype) {
                // Note: Add support for F16 and BF16 though this is likely to require some upstream
                // cudarc changes.
                DType.U8, DType.U32, DType.I16, DType.I32, DType.I64, DType.F16, DType.Bf16 -> when (val tryResult = RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = dtype, op = "rand_uniform")).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                DType.F32 -> {
                    val data = when (val tryResult = this.alloc<Float>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    when (val tryResult = curand.first.fillWithUniform(data).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data)
                }
                DType.F64 -> {
                    val data1 = when (val tryResult = this.alloc<Double>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    when (val tryResult = curand.first.fillWithUniform(data1).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data1)
                }
                DType.F8e4m3, DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    when (val tryResult = RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = dtype, op = "rand_uniform")).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                }
            }
        val slice1 =
            if (lo == 0.0 && up == 1.0) {
                slice
            } else {
                val layout = Layout.contiguous(shape)
                when (val tryResult = Affine(up - lo, lo).map(slice, this, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice1, device = this.clone()))
    }

    public override fun randNormal(shape: Shape, dtype: DType, mean: Double, std: Double): Result<CudaStorage> {
        // Note: Add support for F16 and BF16 though this is likely to require some upstream
        // cudarc changes.
        val elemCount = shape.elemCount()
        val curand = this.curand.lock().unwrap()
        // curand can only generate an odd number of values.
        // https://github.com/huggingface/candle/issues/734
        val elemCountRound =
            if (elemCount % 2 == 1) {
                elemCount + 1
            } else {
                elemCount
            }
        val slice =
            when (dtype) {
                DType.U8, DType.U32, DType.I16, DType.I32, DType.I64, DType.F16, DType.Bf16 -> when (val tryResult = RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = dtype, op = "rand_normal")).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                DType.F32 -> {
                    val data = when (val tryResult = this.alloc<Float>(elemCountRound)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    when (val tryResult = curand.first.fillWithNormal(data, mean.toFloat(), std.toFloat()).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data)
                }
                DType.F64 -> {
                    val data1 = when (val tryResult = this.alloc<Double>(elemCountRound)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    when (val tryResult = curand.first.fillWithNormal(data1, mean, std).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data1)
                }
                DType.F8e4m3, DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    when (val tryResult = RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = dtype, op = "rand_normal")).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice, device = this.clone()))
    }

    public override fun allocUninit(shape: Shape, dtype: DType): Result<CudaStorage> {
        val elemCount = shape.elemCount()
        val slice =
            when (dtype) {
                DType.U8 -> {
                    val data = when (val tryResult = this.alloc<UByte>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u8(data)
                }
                DType.U32 -> {
                    val data1 = when (val tryResult = this.alloc<UInt>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u32(data1)
                }
                DType.I16 -> {
                    val data2 = when (val tryResult = this.alloc<Short>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i16(data2)
                }
                DType.I32 -> {
                    val data3 = when (val tryResult = this.alloc<Int>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i32(data3)
                }
                DType.I64 -> {
                    val data4 = when (val tryResult = this.alloc<Long>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i64(data4)
                }
                DType.Bf16 -> {
                    val data5 = when (val tryResult = this.alloc<Bf16>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.bf16(data5)
                }
                DType.F16 -> {
                    val data6 = when (val tryResult = this.alloc<F16>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f16(data6)
                }
                DType.F32 -> {
                    val data7 = when (val tryResult = this.alloc<Float>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data7)
                }
                DType.F64 -> {
                    val data8 = when (val tryResult = this.alloc<Double>(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data8)
                }
                DType.F8e4m3 -> {
                    val data9 = when (val tryResult = this.alloc(elemCount, F8E4M3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f8e4m3(data9)
                }
                DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.InternalError("Dummy types not supported in CUDA backend").into())
                }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice, device = this.clone()))
    }

    public override fun <T : WithDType<T>> storageFromSlice(s: List<T>, cpuStorageRefTFn: (List<T>) -> CpuStorageRef): Result<CudaStorage> {
        val slice =
            when (val matchVal = cpuStorageRefTFn(s)) {
                is CpuStorageRef.U8 -> {
                    val (storage) = matchVal
                    val data = when (val tryResult = this.cloneHtod(storage)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u8(data)
                }
                is CpuStorageRef.U32 -> {
                    val (storage1) = matchVal
                    val data1 = when (val tryResult = this.cloneHtod(storage1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u32(data1)
                }
                is CpuStorageRef.I16 -> {
                    val (storage2) = matchVal
                    val data2 = when (val tryResult = this.cloneHtod(storage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i16(data2)
                }
                is CpuStorageRef.I32 -> {
                    val (storage3) = matchVal
                    val data3 = when (val tryResult = this.cloneHtod(storage3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i32(data3)
                }
                is CpuStorageRef.I64 -> {
                    val (storage4) = matchVal
                    val data4 = when (val tryResult = this.cloneHtod(storage4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i64(data4)
                }
                is CpuStorageRef.Bf16 -> {
                    val (storage5) = matchVal
                    val data5 = when (val tryResult = this.cloneHtod(storage5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.bf16(data5)
                }
                is CpuStorageRef.F16 -> {
                    val (storage6) = matchVal
                    val data6 = when (val tryResult = this.cloneHtod(storage6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f16(data6)
                }
                is CpuStorageRef.F32 -> {
                    val (storage7) = matchVal
                    val data7 = when (val tryResult = this.cloneHtod(storage7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data7)
                }
                is CpuStorageRef.F64 -> {
                    val (storage8) = matchVal
                    val data8 = when (val tryResult = this.cloneHtod(storage8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data8)
                }
                is CpuStorageRef.F8e4m3 -> {
                    val (storage9) = matchVal
                    val data9 = when (val tryResult = this.cloneHtod(storage9)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f8e4m3(data9)
                }
                is CpuStorageRef.F4 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = T.DTYPE, op = "storage_from_slice").into())
                }
                is CpuStorageRef.F6e2m3 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = T.DTYPE, op = "storage_from_slice").into())
                }
                is CpuStorageRef.F6e3m2 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = T.DTYPE, op = "storage_from_slice").into())
                }
                is CpuStorageRef.F8e8m0 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = T.DTYPE, op = "storage_from_slice").into())
                }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice, device = this.clone()))
    }

    public override fun storageFromCpuStorage(storage: CpuStorage): Result<CudaStorage> {
        val slice =
            when (storage) {
                is CpuStorage.U8 -> {
                    val (storage1) = storage
                    val data = when (val tryResult = this.cloneHtod(storage1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u8(data)
                }
                is CpuStorage.U32 -> {
                    val (storage2) = storage
                    val data1 = when (val tryResult = this.cloneHtod(storage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u32(data1)
                }
                is CpuStorage.I16 -> {
                    val (storage3) = storage
                    val data2 = when (val tryResult = this.cloneHtod(storage3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i16(data2)
                }
                is CpuStorage.I32 -> {
                    val (storage4) = storage
                    val data3 = when (val tryResult = this.cloneHtod(storage4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i32(data3)
                }
                is CpuStorage.I64 -> {
                    val (storage5) = storage
                    val data4 = when (val tryResult = this.cloneHtod(storage5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i64(data4)
                }
                is CpuStorage.Bf16 -> {
                    val (storage6) = storage
                    val data5 = when (val tryResult = this.cloneHtod(storage6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.bf16(data5)
                }
                is CpuStorage.F16 -> {
                    val (storage7) = storage
                    val data6 = when (val tryResult = this.cloneHtod(storage7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f16(data6)
                }
                is CpuStorage.F32 -> {
                    val (storage8) = storage
                    val data7 = when (val tryResult = this.cloneHtod(storage8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data7)
                }
                is CpuStorage.F64 -> {
                    val (storage9) = storage
                    val data8 = when (val tryResult = this.cloneHtod(storage9)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data8)
                }
                is CpuStorage.F8e4m3 -> {
                    val (storage10) = storage
                    val data9 = when (val tryResult = this.cloneHtod(storage10)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f8e4m3(data9)
                }
                is CpuStorage.F4 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage").into())
                }
                is CpuStorage.F6e2m3 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage").into())
                }
                is CpuStorage.F6e3m2 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage").into())
                }
                is CpuStorage.F8e8m0 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage").into())
                }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice, device = this.clone()))
    }

    public override fun storageFromCpuStorageOwned(storage: CpuStorage): Result<CudaStorage> {
        val slice =
            when (storage) {
                is CpuStorage.U8 -> {
                    val (storage1) = storage
                    val data = when (val tryResult = this.cloneHtod(storage1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u8(data)
                }
                is CpuStorage.U32 -> {
                    val (storage2) = storage
                    val data1 = when (val tryResult = this.cloneHtod(storage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.u32(data1)
                }
                is CpuStorage.I16 -> {
                    val (storage3) = storage
                    val data2 = when (val tryResult = this.cloneHtod(storage3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i16(data2)
                }
                is CpuStorage.I32 -> {
                    val (storage4) = storage
                    val data3 = when (val tryResult = this.cloneHtod(storage4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i32(data3)
                }
                is CpuStorage.I64 -> {
                    val (storage5) = storage
                    val data4 = when (val tryResult = this.cloneHtod(storage5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.i64(data4)
                }
                is CpuStorage.Bf16 -> {
                    val (storage6) = storage
                    val data5 = when (val tryResult = this.cloneHtod(storage6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.bf16(data5)
                }
                is CpuStorage.F16 -> {
                    val (storage7) = storage
                    val data6 = when (val tryResult = this.cloneHtod(storage7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f16(data6)
                }
                is CpuStorage.F32 -> {
                    val (storage8) = storage
                    val data7 = when (val tryResult = this.cloneHtod(storage8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f32(data7)
                }
                is CpuStorage.F64 -> {
                    val (storage9) = storage
                    val data8 = when (val tryResult = this.cloneHtod(storage9)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f64(data8)
                }
                is CpuStorage.F8e4m3 -> {
                    val (storage10) = storage
                    val data9 = when (val tryResult = this.cloneHtod(storage10)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaStorage, Error>(tryResult.errValue()) }
                    CudaStorageSlice.f8e4m3(data9)
                }
                is CpuStorage.F4 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage_owned").into())
                }
                is CpuStorage.F6e2m3 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage_owned").into())
                }
                is CpuStorage.F6e3m2 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage_owned").into())
                }
                is CpuStorage.F8e8m0 -> {
                    return RustResult.Err<CudaStorage, Error>(CudaError.UnsupportedDtype(dtype = storage.dtype(), op = "storage_from_cpu_storage_owned").into())
                }
            }
        return RustResult.Ok<CudaStorage, Error>(CudaStorage(slice = slice, device = this.clone()))
    }

    public override fun synchronize(): Result<Unit> {
        when (val tryResult = this.stream.synchronize().mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public companion object {
        public operator fun invoke(
            id: DeviceId = DeviceId(),
            context: CudaContext = CudaContext(),
            modules: RwLock<ModuleStore> = RwLock<ModuleStore>(),
            customModules: RwLock<MutableMap<String, CudaModule>> = RwLock<MutableMap<String, CudaModule>>(),
            stream: CudaStream = CudaStream(),
            blas: CudaBlas = CudaBlas(),
            curand: Mutex<CudaRng> = Mutex<CudaRng>(),
            seedValue: RwLock<ULong> = RwLock<ULong>(),
        ): CudaDevice = CudaDevice(
            id = id,
            context = context,
            modulesCtorArg = modules,
            customModulesCtorArg = customModules,
            stream = stream,
            blas = blas,
            curandCtorArg = curand,
            seedValueCtorArg = seedValue,
        )

        public fun newWithStream(ordinal: Int): Result<CudaDevice> {
            val context = when (val tryResult = CudaContext.new(ordinal).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaDevice, Error>(tryResult.errValue()) }
            val stream = when (val tryResult = context.newStream().w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaDevice, Error>(tryResult.errValue()) }
            return CudaDevice.fromContextAndStream(context, stream)
        }

        public fun fromContextAndStream(context: CudaContext, stream: CudaStream): Result<CudaDevice> {
            val blas = when (val tryResult = CudaBlas.new(stream.clone()).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaDevice, Error>(tryResult.errValue()) }
            val curand = when (val tryResult = io.github.kotlinmania.cudarc.curand.CudaRng.new(299792458, stream.clone()).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaDevice, Error>(tryResult.errValue()) }
            val moduleStore = ModuleStore(mdls = List(kernels.ALL_IDS.len()) { null })
            return RustResult.Ok<CudaDevice, Error>(CudaDevice(id = DeviceId.new(), context = context, stream = stream, blas = blas, curand = Mutex.new(CudaRng(curand)), modules = RwLock.new(moduleStore), customModules = RwLock.new(mutableMapOf()), seedValue = RwLock.new(299792458)))
        }

        public fun new(ordinal: Int): Result<CudaDevice> {
            val context = when (val tryResult = CudaContext.new(ordinal).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CudaDevice, Error>(tryResult.errValue()) }
            val stream = context.perThreadStream()
            return CudaDevice.fromContextAndStream(context, stream)
        }
    }
}

public fun cudaGraphHtodCacheEnabled(): Boolean = CUDA_GRAPH_HTOD_CACHE_DEPTH.with({ depth -> depth.get() > 0 })

public data class CudaFunc(
    public var func: CudaFunction = CudaFunction(),
    public var stream: CudaStream = CudaStream(),
) {
    public fun deref(): CudaFunction = this.func

    public fun intoCudaFunction(): CudaFunction = this.func

    public fun builder(): LaunchArgs = this.stream.launchBuilder(this.func)
}

private const val BUILDER_ARG_TEMPLATE: String = "\$(val arg = \$arg; \$b.arg(arg);) *"

public fun builderArg(b: String = "", arg: String = ""): String =
    arrayOf("\$b" to b, "\$arg" to arg).fold(BUILDER_ARG_TEMPLATE) { acc0, (k0, v0) -> acc0.replace(k0, v0) }
