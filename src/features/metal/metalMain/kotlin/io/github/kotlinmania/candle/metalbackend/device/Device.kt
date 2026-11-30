// port-lint: source metal_backend/device.rs
package io.github.kotlinmania.candle.metalbackend.device

import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.metalbackend.MetalError
import io.github.kotlinmania.candlemetalkernels.Kernels
import io.github.kotlinmania.candlemetalkernels.metal.BlitCommandsGuard
import io.github.kotlinmania.candlemetalkernels.metal.Buffer
import io.github.kotlinmania.candlemetalkernels.metal.BufferMap
import io.github.kotlinmania.candlemetalkernels.metal.Commands
import io.github.kotlinmania.candlemetalkernels.metal.CommandsGuard
import io.github.kotlinmania.candlemetalkernels.metal.Device
import io.github.kotlinmania.candlemetalkernels.metal.MTLResourceOptions
import io.github.kotlinmania.candlemetalkernels.metal.ResidencySet
import io.github.kotlinmania.objc2foundation.Nsurl
import io.github.kotlinmania.objc2metal.MTLCaptureDescriptor
import io.github.kotlinmania.objc2metal.MTLCaptureDestination
import io.github.kotlinmania.objc2metal.MTLCaptureManager
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.Ordering
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.sizeOfVal
import io.github.kotlinmania.rustlang.core.num.nextPowerOfTwo
import io.github.kotlinmania.rustlang.core.ptr.constptr.asRef
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.sync.atomic.Atomic
import io.github.kotlinmania.rustlang.core.sync.atomic.asPtr
import io.github.kotlinmania.rustlang.core.sync.atomic.fetchAdd
import io.github.kotlinmania.rustlang.std.sync.nonpoison.mutex.Mutex
import io.github.kotlinmania.rustlang.std.sync.nonpoison.rwlock.RwLock
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

/**
 * Unique identifier for metal devices.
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

public class MetalDevice internal constructor(
    /**
     * Unique identifier, the registryID is not sufficient as it identifies the GPU rather than
     * the device itself.
     */
    public var id: DeviceId,
    /**
     * Raw metal device: <https://developer.apple.com/documentation/metal/mtldevice?language=objc>
     */
    public var device: Device,
    public var commands: Commands,
    buffersCtorArg: RwLock<BufferMap>,
    privateBuffersCtorArg: RwLock<BufferMap>,
    /**
     * Simple keeper struct to keep track of the already compiled kernels so we can reuse them.
     * Heavily used by [candleMetalKernels]
     */
    public var kernels: Kernels,
    seedCtorArg: Mutex<Buffer>,
    seedValueCtorArg: RwLock<ULong>,
    /**
     * Residency set registered on the command queue.
     */
    public var residencySet: ResidencySet,
) {
    /**
     * Simple allocator struct.
     * The buffers are stored in size buckets since ML tends to use similar shapes over and over.
     * We store the buffers in [Arc] because it's much faster than Obj-c internal ref counting
     * (could be linked to FFI communication overhead).
     *
     * Whenever a buffer has a strongCount==1, we can reuse it, it means it was dropped in the
     * graph calculation, and only we the allocator kept a reference to it, therefore it's free
     * to be reused. However, in order for this to work, we need to guarantee the order of
     * operation, so that this buffer is not being used by another kernel at the same time.
     * Arc is the CPU reference count, it doesn't mean anything on the GPU side of things.
     *
     * Whenever we actually allocate a new buffer, we make a full sweep to clean up unused buffers
     * (strongCount = 1).
     */
    public var buffers: RwLock<BufferMap> = buffersCtorArg
        internal set

    /**
     * Same as `buffers` but uses `PRIVATE_RESOURCE_OPTIONS` (StorageModePrivate on macOS).
     * Intermediate compute buffers don't need CPU access so Private avoids coherency overhead.
     */
    public var privateBuffers: RwLock<BufferMap> = privateBuffersCtorArg
        internal set

    /**
     * Seed for random number generation.
     */
    public var seed: Mutex<Buffer> = seedCtorArg
        internal set

    /**
     * Last seed value set on this device.
     */
    public var seedValue: RwLock<ULong> = seedValueCtorArg
        internal set

    public constructor() : this(
        id = DeviceId(),
        device = Device(),
        commands = Commands(),
        buffersCtorArg = RwLock<BufferMap>(),
        privateBuffersCtorArg = RwLock<BufferMap>(),
        kernels = Kernels(),
        seedCtorArg = Mutex<Buffer>(),
        seedValueCtorArg = RwLock<ULong>(),
        residencySet = ResidencySet(),
    )

    public operator fun component1(): DeviceId = this.id

    public operator fun component2(): Device = this.device

    public operator fun component3(): Commands = this.commands

    public operator fun component4(): RwLock<BufferMap> = this.buffers

    public operator fun component5(): RwLock<BufferMap> = this.privateBuffers

    public operator fun component6(): Kernels = this.kernels

    public operator fun component7(): Mutex<Buffer> = this.seed

    public operator fun component8(): RwLock<ULong> = this.seedValue

    public operator fun component9(): ResidencySet = this.residencySet

    public fun copy(id: DeviceId = this.id, device: Device = this.device, commands: Commands = this.commands, buffers: RwLock<BufferMap> = this.buffers, privateBuffers: RwLock<BufferMap> = this.privateBuffers, kernels: Kernels = this.kernels, seed: Mutex<Buffer> = this.seed, seedValue: RwLock<ULong> = this.seedValue, residencySet: ResidencySet = this.residencySet): MetalDevice = MetalDevice(id = id, device = device, commands = commands, buffersCtorArg = buffers, privateBuffersCtorArg = privateBuffers, kernels = kernels, seedCtorArg = seed, seedValueCtorArg = seedValue, residencySet = residencySet)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is MetalDevice) return false
        if (this.id != other.id) return false
        if (this.device != other.device) return false
        if (this.commands != other.commands) return false
        if (this.buffers != other.buffers) return false
        if (this.privateBuffers != other.privateBuffers) return false
        if (this.kernels != other.kernels) return false
        if (this.seed != other.seed) return false
        if (this.seedValue != other.seedValue) return false
        if (this.residencySet != other.residencySet) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.id.hashCode()
        result = 31 * result + this.device.hashCode()
        result = 31 * result + this.commands.hashCode()
        result = 31 * result + this.buffers.hashCode()
        result = 31 * result + this.privateBuffers.hashCode()
        result = 31 * result + this.kernels.hashCode()
        result = 31 * result + this.seed.hashCode()
        result = 31 * result + this.seedValue.hashCode()
        result = 31 * result + this.residencySet.hashCode()
        return result
    }

    public fun clone(): MetalDevice = MetalDevice(id, device, commands, buffers, privateBuffers, kernels, seed, seedValue, residencySet)

    public fun fmt(f: StringBuilder) {
        f.append("MetalDevice(${this.id})")
    }

    public fun deref(): Device = this.device

    public fun metalDevice(): Device = this.device

    public fun dropUnusedBuffers(): Result<Unit> {
        val buffers = when (val tryResult = this.buffers.write().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        for (subbuffers in buffers.valuesMut()) {
            subbuffers.retain({ s ->
                if (Arc.strongCount(s) == 1) {
                    this.residencySet.remove(s)
                    false
                } else {
                    true
                }
            })
        }
        val privateBuffers = when (val tryResult = this.privateBuffers.write().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        for (subbuffers1 in privateBuffers.valuesMut()) {
            subbuffers1.retain({ s ->
                if (Arc.strongCount(s) == 1) {
                    this.residencySet.remove(s)
                    false
                } else {
                    true
                }
            })
        }
        return RustResult.Ok(Unit)
    }

    public fun commandEncoder(): Result<CommandsGuard> {
        val commandEncoder = when (val tryResult = this.commands.commandEncoder().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(commandEncoder)
    }

    public fun blitCommandEncoder(): Result<BlitCommandsGuard> {
        val commandEncoder = when (val tryResult = this.commands.blitCommandEncoder().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(commandEncoder)
    }

    public fun waitUntilCompleted(): Result<Unit> {
        when (val tryResult = this.commands.waitUntilCompleted().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = this.dropUnusedBuffers()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(Unit)
    }

    /**
     * Commit and wait on the buffer holding the caller's work; safe for concurrent CPU readbacks.
     */
    public fun flushAndWaitCurrent(): Result<Unit> {
        when (val tryResult = this.commands.flushAndWaitCurrent().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = this.dropUnusedBuffers()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(Unit)
    }

    /**
     * Registers buffers in the device's residency set, keeping them
     * permanently GPU-resident instead of paying per-command-buffer residency
     * bookkeeping. Useful for buffers candle did not allocate, e.g.
     * `newBufferWithBytesNoCopy` views over an mmap'd weights file. No-op on
     * systems without residency-set support.
     */
    public fun registerBuffers(bufs: Any) {
        this.residencySet.insertBatch(bufs)
    }

    /**
     * Unregisters buffers previously passed to `registerBuffers`, releasing
     * the set's retain so they can be deallocated. Only unregister buffers
     * you registered yourself, after GPU work referencing them has completed.
     */
    public fun unregisterBuffers(bufs: Any) {
        this.residencySet.removeBatch(bufs)
    }

    /**
     * Returns a builder for buffer allocation. See `BufferBuilder`.
     */
    public fun newBufferBuilder(): BufferBuilder = BufferBuilder.new(this)

    /**
     * Creates a new buffer (not necessarily zeroed).
     *
     * Uses StorageModePrivate on macOS for faster GPU access (no CPU coherency overhead).
     * Falls back to StorageModeShared on iOS where Private is not always available.
     */
    public fun newBuffer(elementCount: Int, dtype: DType, name: String): Result<Buffer> {
        val size = elementCount * dtype.sizeInBytes()
        val buffers = when (val tryResult = this.privateBuffers.write().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val matchVal = findAvailableBuffer(size, buffers)) {
            null -> {}
            else -> {
                val b = matchVal
                return RustResult.Ok(b.clone())
            }
        }
        val size1 = bufSize(size)
        val subbuffers = buffers.entry(size1).orInsert(mutableListOf())
        val newBuffer = when (val tryResult = this.device.newBuffer(size1, PRIVATE_RESOURCE_OPTIONS).mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val newBuffer1 = newBuffer
        this.residencySet.insert(newBuffer1)
        subbuffers.push(newBuffer1.clone())
        return RustResult.Ok(newBuffer1)
    }

    /**
     * Creates a new private buffer (not necessarily zeroed).
     *
     * This is intentionally not in the Metal buffer pool to allow the efficient implementation of persistent buffers.
     */
    public fun newPrivateBuffer(elementCount: Int, dtype: DType, name: String): Result<Buffer> {
        val size = elementCount * dtype.sizeInBytes()
        val buffer = when (val tryResult = this.device.newBuffer(size, PRIVATE_RESOURCE_OPTIONS).mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val buffer1 = buffer
        this.residencySet.insert(buffer1)
        return RustResult.Ok(buffer1)
    }

    /**
     * Creates a new buffer from data.
     *
     * Does not require synchronization, as [newBufferWithBytes](https://developer.apple.com/documentation/metal/mtldevice/1433429-newbufferwithbytes)
     * allocates the buffer and copies over the existing data before returning the MTLBuffer.
     */
    public fun <T> newBufferWithData(data: List<T>): Result<Buffer> {
        val size = sizeOfVal(data, typeLayoutT = UnresolvedTypeLayout<List<T>>())
        val newBuffer = when (val tryResult = this.device.newBufferWithData(data.asPtr(), size, RESOURCE_OPTIONS).mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val buffers = when (val tryResult = this.buffers.write().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val subbuffers = buffers.entry(size).orInsert(mutableListOf())
        val newBuffer1 = newBuffer
        this.residencySet.insert(newBuffer1)
        subbuffers.push(newBuffer1.clone())
        return RustResult.Ok(newBuffer1)
    }

    public fun allocateZeros(sizeInBytes: Int): Result<Buffer> {
        val buffer = when (val tryResult = this.allocateBuffer(sizeInBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val blit = when (val tryResult = this.blitCommandEncoder()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        blit.setLabel("zeros")
        blit.fillBuffer(buffer, Pair(0, buffer.length()), 0)
        //
        // // Alternative impl
        // if sizeInBytes > 0 (
        // let encoder = self.commandEncoder()?;
        // callConstFill(
        // &self.device,
        // &encoder,
        // &self.kernels,
        // "fillU8",
        // sizeInBytes,
        // &buffer,
        // 0u8,
        // )
        // .mapErr(Error.wrap)?;
        // )
        //
        return RustResult.Ok(buffer)
    }

    /**
     * The critical allocator algorithm
     */
    public fun allocateBuffer(size: Int): Result<Buffer> {
        val buffers = when (val tryResult = this.buffers.write().mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val matchVal = findAvailableBuffer(size, buffers)) {
            null -> {}
            else -> {
                val b = matchVal
                // Cloning also ensures we increment the strong count
                return RustResult.Ok(b.clone())
            }
        }
        val size1 = bufSize(size)
        val subbuffers = buffers.entry(size1).orInsert(mutableListOf())
        val newBuffer = when (val tryResult = this.device.newBuffer(size1, RESOURCE_OPTIONS).mapErr(MetalError::from)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val newBuffer1 = newBuffer
        this.residencySet.insert(newBuffer1)
        subbuffers.push(newBuffer1.clone())
        return RustResult.Ok(newBuffer1)
    }

    /**
     * Create a metal GPU capture trace on [path].
     */
    public fun capture(path: Path): Result<Unit> {
        val capture = MTLCaptureManager.sharedCaptureManager()
        val descriptor = MTLCaptureDescriptor.new()
        descriptor.setDestination(MTLCaptureDestination.GPUTraceDocument)
        descriptor.setCaptureDevice(this.device().asRef())
        // The [setOutputUrl] call requires an absolute path so we convert it if needed.
        if (path.isAbsolute()) {
            val url = Nsurl.fromFilePath(path)
            descriptor.setOutputURL(url.asDeref())
        } else {
            val path1 = when (val tryResult = currentDir()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.join(path)
            val url1 = Nsurl.fromFilePath(path1)
            descriptor.setOutputURL(url1.asDeref())
        }
        when (val tryResult = capture.startCaptureWithDescriptorError(descriptor).mapErr({ e -> MetalError.from(e.toString()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(Unit)
    }

    public companion object {
        public operator fun invoke(
            id: DeviceId = DeviceId(),
            device: Device = Device(),
            commands: Commands = Commands(),
            buffers: RwLock<BufferMap> = RwLock<BufferMap>(),
            privateBuffers: RwLock<BufferMap> = RwLock<BufferMap>(),
            kernels: Kernels = Kernels(),
            seed: Mutex<Buffer> = Mutex<Buffer>(),
            seedValue: RwLock<ULong> = RwLock<ULong>(),
            residencySet: ResidencySet = ResidencySet(),
        ): MetalDevice = MetalDevice(
            id = id,
            device = device,
            commands = commands,
            buffersCtorArg = buffers,
            privateBuffersCtorArg = privateBuffers,
            kernels = kernels,
            seedCtorArg = seed,
            seedValueCtorArg = seedValue,
            residencySet = residencySet,
        )
    }
}

// Resource options used for creating buffers. Shared storage mode allows both CPU and GPU to access the buffer.
public val RESOURCE_OPTIONS: MTLResourceOptions = MTLResourceOptions(MTLResourceOptions.StorageModeShared.first or MTLResourceOptions.HazardTrackingModeUntracked.first)

// Resource options used for `newPrivateBuffer`. This uses `private` where supported.
public val PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = RESOURCE_OPTIONS

public val PRIVATE_RESOURCE_OPTIONS1: MTLResourceOptions = MTLResourceOptions(MTLResourceOptions.StorageModePrivate.first or MTLResourceOptions.HazardTrackingModeUntracked.first)

public fun bufSize(size: Int): Int = size.nextPowerOfTwo()

public fun bufferLabel(buffer: Buffer, label: String?) {}

public typealias DataUpload = (MetalDevice) -> Result<Buffer>

public sealed class BufferInit {
    public data class Typed(public var elemCount: Int, public var dtype: DType) : BufferInit()
    public data class Size(public var value: Int) : BufferInit()
    public data class Zeros(public var value: Int) : BufferInit()
    public data class Data(public var value: DataUpload) : BufferInit()
}

/**
 * Builder for `MTLBuffer` allocations; pool reuse handled by [MetalDevice].
 */
public data class BufferBuilder(
    public var device: MetalDevice = MetalDevice(),
    public var label: String? = null,
) {
    /**
     * Allocate elemCount * dtype size bytes, uninitialized, private storage.
     */
    public fun withSizeFor(elemCount: Int, dtype: DType): ReadyBufferBuilder = this.ready(BufferInit.Typed(elemCount = elemCount, dtype = dtype))

    /**
     * Allocate size bytes, uninitialized, shared storage.
     */
    public fun withSize(size: Int): ReadyBufferBuilder = this.ready(BufferInit.Size(size))

    /**
     * Allocate size bytes, zero-filled, shared storage. Pool rounding may make
     * the allocation larger than size; the extra bytes are also zeroed.
     */
    public fun withZeros(size: Int): ReadyBufferBuilder = this.ready(BufferInit.Zeros(size))

    /**
     * Allocate a shared buffer initialized from data. Always allocates; does not
     * reuse the pool.
     */
    public fun <T> withData(data: List<T>): ReadyBufferBuilder =
        this.ready(BufferInit.Data({ device ->
            device.newBufferWithData(data)
        }))

    public fun withLabel(label: String): BufferBuilder {
        this.label = label
        return this
    }

    public fun ready(init: BufferInit): ReadyBufferBuilder = ReadyBufferBuilder(device = this.device, init = init, label = this.label)

    public companion object {
        public fun new(device: MetalDevice): BufferBuilder = BufferBuilder(device = device, label = null)
    }
}

/**
 * [BufferBuilder] with an init kind set; `build()` lives here.
 */
public data class ReadyBufferBuilder(
    public var device: MetalDevice = MetalDevice(),
    public var init: BufferInit = BufferInit(),
    public var label: String? = null,
) {
    public fun withLabel(label: String): ReadyBufferBuilder {
        this.label = label
        return this
    }

    public fun build(): Result<Buffer> {
        val buffer =
            when (val matchVal = this.init) {
                is BufferInit.Typed -> {
                    val elemCount = matchVal.elemCount
                    val dtype = matchVal.dtype
                    when (val tryResult = this.device.newBuffer(elemCount, dtype, "")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
                is BufferInit.Size -> {
                    val (size) = matchVal
                    when (val tryResult = this.device.allocateBuffer(size)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
                is BufferInit.Zeros -> {
                    val (size1) = matchVal
                    when (val tryResult = this.device.allocateZeros(size1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
                is BufferInit.Data -> {
                    val (upload) = matchVal
                    when (val tryResult = upload(this.device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
            }
        bufferLabel(buffer, this.label)
        return RustResult.Ok(buffer)
    }
}

public fun findAvailableBuffer(size: Int, buffers: BufferMap): Buffer? {
    var bestBuffer: Buffer? = null
    var bestBufferSize = Int.MAX_VALUE
    for ((bufferSize, subbuffers) in buffers.iter()) {
        if (bufferSize >= size && bufferSize < bestBufferSize) {
            for (sub in subbuffers) {
                if (Arc.strongCount(sub) == 1) {
                    bestBuffer = sub
                    bestBufferSize = bufferSize
                }
            }
        }
    }
    return bestBuffer
}
