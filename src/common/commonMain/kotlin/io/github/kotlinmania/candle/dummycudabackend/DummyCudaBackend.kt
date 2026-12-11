// port-lint: source dummy_cuda_backend.rs
package io.github.kotlinmania.candle.dummycudabackend

import io.github.kotlinmania.candle.backend.BackendDevice
import io.github.kotlinmania.candle.backend.BackendStorage
import io.github.kotlinmania.candle.conv.ParamsConv1D
import io.github.kotlinmania.candle.conv.ParamsConv2D
import io.github.kotlinmania.candle.conv.ParamsConvTranspose1D
import io.github.kotlinmania.candle.conv.ParamsConvTranspose2D
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.device.DeviceLocation
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.op.BinaryOpT
import io.github.kotlinmania.candle.op.CmpOp
import io.github.kotlinmania.candle.op.ReduceOp
import io.github.kotlinmania.candle.op.UnaryOpT
import io.github.kotlinmania.candle.scalar.Scalar
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Implementation of the Cuda backend when Cuda support has not been compiled in.

public typealias Device = CudaDevice

public typealias Storage = CudaStorage

public class CudaDevice : BackendDevice<CudaDevice, CudaStorage> {
    public fun clone(): CudaDevice = CudaDevice()

    public fun id(): DeviceId = DeviceId(0)

    public override fun setSeed(arg0: ULong): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public override fun getCurrentSeed(): Result<ULong> = RustResult.Err<ULong, Error>(Error.NotCompiledWithCudaSupport)

    public override fun location(): DeviceLocation {
        error("cuda support has not been enabled, add `cuda` feature to enable.")
    }

    public override fun sameDevice(arg0: CudaDevice): Boolean {
        error("cuda support has not been enabled, add `cuda` feature to enable.")
    }

    public override fun zerosImpl(shape: Shape, dtype: DType): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun allocUninit(shape: Shape, dtype: DType): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun <T : WithDType<T>> storageFromSlice(arg0: List<T>): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun storageFromCpuStorage(arg0: CpuStorage): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun storageFromCpuStorageOwned(arg0: CpuStorage): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun randUniform(arg0: Shape, arg1: DType, arg2: Double, arg3: Double): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun randNormal(arg0: Shape, arg1: DType, arg2: Double, arg3: Double): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun synchronize(): Result<Unit> = RustResult.Ok<Unit, Error>(Unit)

    public companion object {
        public fun typeLayout(): TypeLayout<CudaDevice> =
            object : TypeLayout<CudaDevice> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CudaDevice =
                    CudaDevice()
                override fun writeNative(addr: Long, value: CudaDevice) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CudaDevice =
                    CudaDevice()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CudaDevice) {
                }
            }

        public fun newWithStream(arg0: Int): Result<CudaDevice> = RustResult.Err(Error.NotCompiledWithCudaSupport)

        public fun new(arg0: Int): Result<CudaDevice> = RustResult.Err<CudaDevice, Error>(Error.NotCompiledWithCudaSupport)
    }
}

public class CudaStorage : BackendStorage<CudaStorage, CudaDevice> {
    public fun transferToDevice(dst: CudaDevice): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun tryClone(arg0: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun dtype(): DType {
        error("cuda support has not been enabled, add `cuda` feature to enable.")
    }

    public override fun device(): CudaDevice {
        error("cuda support has not been enabled, add `cuda` feature to enable.")
    }

    public override fun constSet(arg0: Scalar, arg1: Layout): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public override fun toCpuStorage(): Result<CpuStorage> = RustResult.Err<CpuStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun affine(arg0: Layout, arg1: Double, arg2: Double): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun powf(arg0: Layout, arg1: Double): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun elu(arg0: Layout, arg1: Double): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun reduceOp(arg0: ReduceOp, arg1: Layout, arg2: List<Int>): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun cmp(arg0: CmpOp, arg1: CudaStorage, arg2: Layout, arg3: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun toDtype(arg0: Layout, arg1: DType): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun <B : UnaryOpT<B>> unaryImpl(arg0: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun <B : BinaryOpT<B>> binaryImpl(arg0: CudaStorage, arg1: Layout, arg2: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun whereCond(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: CudaStorage, arg4: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun conv1d(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: ParamsConv1D): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun convTranspose1d(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: ParamsConvTranspose1D): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun conv2d(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: ParamsConv2D): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun convTranspose2d(l: Layout, kernel: CudaStorage, kernelL: Layout, params: ParamsConvTranspose2D): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun indexSelect(arg0: CudaStorage, arg1: Layout, arg2: Layout, arg3: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun gather(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun scatterSet(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: CudaStorage, arg4: Layout, arg5: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public override fun scatterAddSet(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: CudaStorage, arg4: Layout, arg5: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public override fun indexAdd(arg0: Layout, arg1: CudaStorage, arg2: Layout, arg3: CudaStorage, arg4: Layout, arg5: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun matmul(arg0: CudaStorage, arg1: List<Any?>, arg2: Layout, arg3: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun copyStridedSrc(arg0: CudaStorage, arg1: Int, arg2: Layout): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public override fun copy2d(arg0: CudaStorage, arg1: Int, arg2: Int, arg3: Int, arg4: Int, arg5: Int, arg6: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public override fun avgPool2d(arg0: Layout, arg1: Pair<Int, Int>, arg2: Pair<Int, Int>): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun maxPool2d(arg0: Layout, arg1: Pair<Int, Int>, arg2: Pair<Int, Int>): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun upsampleNearest1d(arg0: Layout, arg1: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun upsampleNearest2d(arg0: Layout, arg1: Int, arg2: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public override fun upsampleBilinear2d(arg0: Layout, arg1: Int, arg2: Int, arg3: Boolean, arg4: Double?, arg5: Double?): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public companion object {
        public fun typeLayout(): TypeLayout<CudaStorage> =
            object : TypeLayout<CudaStorage> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CudaStorage =
                    CudaStorage()
                override fun writeNative(addr: Long, value: CudaStorage) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CudaStorage =
                    CudaStorage()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CudaStorage) {
                }
            }
    }
}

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
    }
}

/**
 * This bool controls whether reduced precision reductions (e.g., with fp16 accumulation type) are
 * allowed with f16 GEMMs.
 */
public fun gemmReducedPrecisionF16(): Boolean = true

/**
 * This bool controls whether reduced precision reductions (e.g., with fp16 accumulation type) are
 * allowed with f16 GEMMs.
 */
public fun setGemmReducedPrecisionF16(arg0: Boolean) {}

/**
 * This bool controls whether reduced precision reductions (e.g., with fp16 accumulation type) are
 * allowed with bf16 GEMMs.
 */
public fun gemmReducedPrecisionBf16(): Boolean = true

/**
 * This bool controls whether reduced precision reductions (e.g., with fp16 accumulation type) are
 * allowed with bf16 GEMMs.
 */
public fun setGemmReducedPrecisionBf16(arg0: Boolean) {}

/**
 * This bool controls whether reduced precision reductions (e.g., with tf32 accumulation type) are
 * allowed with f32 GEMMs.
 */
public fun gemmReducedPrecisionF32(): Boolean = true

/**
 * This bool controls whether reduced precision reductions (e.g., with tf32 accumulation type) are
 * allowed with f32 GEMMs.
 */
public fun setGemmReducedPrecisionF32(b: Boolean) {}
