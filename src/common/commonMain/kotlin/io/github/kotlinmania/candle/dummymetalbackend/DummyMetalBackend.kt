// port-lint: source dummy_metal_backend.rs
package io.github.kotlinmania.candle.dummymetalbackend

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
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public typealias Device = MetalDevice

public typealias Storage = MetalStorage

public class MetalDevice : BackendDevice<MetalDevice, MetalStorage> {
    public fun clone(): MetalDevice = MetalDevice()

    public override fun setSeed(arg0: ULong): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithMetalSupport)

    public override fun getCurrentSeed(): Result<ULong> = RustResult.Err<ULong, Error>(Error.NotCompiledWithMetalSupport)

    public override fun location(): DeviceLocation {
        error("metal support has not been enabled, add `metal` feature to enable.")
    }

    public override fun sameDevice(arg0: MetalDevice): Boolean {
        error("metal support has not been enabled, add `metal` feature to enable.")
    }

    public override fun zerosImpl(shape: Shape, dtype: DType): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun allocUninit(shape: Shape, dtype: DType): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun <T : WithDType<T>> storageFromSlice(arg0: List<T>): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun storageFromCpuStorage(arg0: CpuStorage): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun storageFromCpuStorageOwned(arg0: CpuStorage): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun randUniform(arg0: Shape, arg1: DType, arg2: Double, arg3: Double): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun randNormal(arg0: Shape, arg1: DType, arg2: Double, arg3: Double): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun synchronize(): Result<Unit> = RustResult.Ok<Unit, Error>(Unit)

    public companion object {
        public fun typeLayout(): TypeLayout<MetalDevice> =
            object : TypeLayout<MetalDevice> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): MetalDevice =
                    MetalDevice()
                override fun writeNative(addr: Long, value: MetalDevice) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): MetalDevice =
                    MetalDevice()
                override fun writeBytes(buf: ByteArray, offset: Int, value: MetalDevice) {
                }
            }

        public fun new(arg0: Int): Result<MetalDevice> = RustResult.Err(Error.NotCompiledWithMetalSupport)
    }
}

public class MetalStorage : BackendStorage<MetalStorage, MetalDevice> {
    public override fun tryClone(arg0: Layout): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun dtype(): DType {
        error("metal support has not been enabled, add `metal` feature to enable.")
    }

    public override fun device(): MetalDevice {
        error("metal support has not been enabled, add `metal` feature to enable.")
    }

    public override fun constSet(arg0: Scalar, arg1: Layout): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithMetalSupport)

    public override fun toCpuStorage(): Result<CpuStorage> = RustResult.Err<CpuStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun affine(arg0: Layout, arg1: Double, arg2: Double): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun powf(arg0: Layout, arg1: Double): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun elu(arg0: Layout, arg1: Double): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun reduceOp(arg0: ReduceOp, arg1: Layout, arg2: List<Int>): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun cmp(arg0: CmpOp, arg1: MetalStorage, arg2: Layout, arg3: Layout): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun toDtype(arg0: Layout, arg1: DType): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun <B : UnaryOpT<B>> unaryImpl(arg0: Layout): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun <B : BinaryOpT<B>> binaryImpl(arg0: MetalStorage, arg1: Layout, arg2: Layout): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun whereCond(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: MetalStorage, arg4: Layout): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun conv1d(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: ParamsConv1D): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun convTranspose1d(l: Layout, kernel: MetalStorage, kernelL: Layout, params: ParamsConvTranspose1D): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun conv2d(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: ParamsConv2D): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun convTranspose2d(l: Layout, kernel: MetalStorage, kernelL: Layout, params: ParamsConvTranspose2D): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun indexSelect(arg0: MetalStorage, arg1: Layout, arg2: Layout, arg3: Int): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun gather(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: Int): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun scatterSet(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: MetalStorage, arg4: Layout, arg5: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithMetalSupport)

    public override fun scatterAddSet(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: MetalStorage, arg4: Layout, arg5: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithMetalSupport)

    public override fun indexAdd(arg0: Layout, arg1: MetalStorage, arg2: Layout, arg3: MetalStorage, arg4: Layout, arg5: Int): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun matmul(arg0: MetalStorage, arg1: List<Any?>, arg2: Layout, arg3: Layout): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun copyStridedSrc(arg0: MetalStorage, arg1: Int, arg2: Layout): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithMetalSupport)

    public override fun copy2d(arg0: MetalStorage, arg1: Int, arg2: Int, arg3: Int, arg4: Int, arg5: Int, arg6: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithMetalSupport)

    public override fun avgPool2d(arg0: Layout, arg1: Pair<Int, Int>, arg2: Pair<Int, Int>): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun maxPool2d(arg0: Layout, arg1: Pair<Int, Int>, arg2: Pair<Int, Int>): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun upsampleNearest1d(arg0: Layout, arg1: Int): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun upsampleNearest2d(arg0: Layout, arg1: Int, arg2: Int): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public override fun upsampleBilinear2d(arg0: Layout, arg1: Int, arg2: Int, arg3: Boolean, arg4: Double?, arg5: Double?): Result<MetalStorage> = RustResult.Err<MetalStorage, Error>(Error.NotCompiledWithMetalSupport)

    public companion object {
        public fun typeLayout(): TypeLayout<MetalStorage> =
            object : TypeLayout<MetalStorage> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): MetalStorage =
                    MetalStorage()
                override fun writeNative(addr: Long, value: MetalStorage) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): MetalStorage =
                    MetalStorage()
                override fun writeBytes(buf: ByteArray, offset: Int, value: MetalStorage) {
                }
            }
    }
}

public sealed class MetalError {
    public data class Message(public var value: String) : MetalError()

    public companion object {
        public fun from(e: String): MetalError = MetalError.Message(e)
    }
}
