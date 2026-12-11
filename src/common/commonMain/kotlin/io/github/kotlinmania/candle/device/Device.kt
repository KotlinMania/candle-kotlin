// port-lint: source device.rs
package io.github.kotlinmania.candle.device

import io.github.kotlinmania.candle.cpubackend.CpuDevice
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.FloatDType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.dummycudabackend.CudaDevice
import io.github.kotlinmania.candle.dummymetalbackend.MetalDevice
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.storage.Storage
import io.github.kotlinmania.candle.utils.cudaIsAvailable
import io.github.kotlinmania.candle.utils.metalIsAvailable
import io.github.kotlinmania.candle.utils.withThreadpool
import io.github.kotlinmania.rustlang.core.F16
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

/**
 * A `DeviceLocation` represents a physical device whereas multiple `Device`
 * can live on the same location (typically for cuda devices).
 */
public sealed class DeviceLocation {
    public data object Cpu : DeviceLocation()
    public data class Cuda(public var gpuId: Int) : DeviceLocation()
    public data class Metal(public var gpuId: Int) : DeviceLocation()

    public fun rustEquals(other: DeviceLocation): Boolean = this == other
}

/**
 * Cpu, Cuda, or Metal
 */
public sealed class Device {
    public data object Cpu : Device()
    public data class Cuda(public var value: CudaDevice) : Device()
    public data class Metal(public var value: MetalDevice) : Device()

    public fun asCudaDevice(): Result<CudaDevice> {
        return when (this) {
            is Cuda -> {
                val (d) = this as Cuda
                RustResult.Ok(d)
            }
            Device.Cpu -> { return RustResult.Err(Error.Msg("expected a cuda device, got cpu".into()).bt()) }
            is Metal -> { return RustResult.Err<CudaDevice, Error>(Error.Msg("expected a cuda device, got Metal".into()).bt()) }
        }
    }

    public fun asMetalDevice(): Result<MetalDevice> {
        return when (this) {
            is Cuda -> { return RustResult.Err<MetalDevice, Error>(Error.Msg("expected a metal device, got cuda".into()).bt()) }
            Device.Cpu -> { return RustResult.Err<MetalDevice, Error>(Error.Msg("expected a metal device, got cpu".into()).bt()) }
            is Metal -> {
                val (d) = this as Metal
                RustResult.Ok<MetalDevice, Error>(d)
            }
        }
    }

    /**
     * Run `f` with device specific context.
     *
     * On CPU this installs candle's private rayon thread pool for the
     * duration of `f`, keeping worker threads warm across the many short
     * parallel sections in a model forward pass. Currently noop for other backends.
     */
    public fun <R> withContext(f: () -> R): R =
        when (this) {
            Device.Cpu -> withThreadpool(f)
            else -> f()
        }

    public fun setSeed(seed: ULong): Result<Unit> =
        when (this) {
            Device.Cpu -> CpuDevice.setSeed(seed)
            is Cuda -> {
                val (c) = this as Cuda
                c.setSeed(seed)
            }
            is Metal -> {
                val (m) = this as Metal
                m.setSeed(seed)
            }
        }

    public fun getCurrentSeed(): Result<ULong> =
        when (this) {
            Device.Cpu -> CpuDevice.getCurrentSeed()
            is Cuda -> {
                val (c) = this as Cuda
                c.getCurrentSeed()
            }
            is Metal -> {
                val (m) = this as Metal
                m.getCurrentSeed()
            }
        }

    public fun sameDevice(rhs: Device): Boolean =
        run {
            val matchVal = Pair(this, rhs)
            when {
                matchVal.first == Device.Cpu && matchVal.second == Device.Cpu -> true
                matchVal.first is Cuda && matchVal.second is Cuda -> {
                    val (lhs) = matchVal.first as Cuda
                    val (rhs1) = matchVal.second as Cuda
                    lhs.sameDevice(rhs1)
                }
                matchVal.first is Metal && matchVal.second is Metal -> {
                    val (lhs1) = matchVal.first as Metal
                    val (rhs2) = matchVal.second as Metal
                    lhs1.sameDevice(rhs2)
                }
                else -> false
            }
        }

    public fun location(): DeviceLocation =
        when (this) {
            Device.Cpu -> DeviceLocation.Cpu
            is Cuda -> {
                val (device) = this as Cuda
                device.location()
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                device1.location()
            }
        }

    public fun isCpu(): Boolean =
        when (this) {
            Device.Cpu -> true
            else -> false
        }

    public fun isCuda(): Boolean =
        when (this) {
            is Cuda -> true
            else -> false
        }

    public fun isMetal(): Boolean =
        when (this) {
            is Metal -> true
            else -> false
        }

    public fun supportsBf16(): Boolean =
        when (this) {
            is Cuda -> true
            is Metal -> true
            Device.Cpu -> false
        }

    /**
     * Return `BF16` for devices that support it, otherwise default to `F32`.
     */
    public fun bf16DefaultToF32(): DType =
        if (this.supportsBf16()) {
            DType.Bf16
        } else {
            DType.F32
        }

    public fun randUniformF64(lo: Double, up: Double, shape: Shape, dtype: DType): Result<Storage> {
        return when (this) {
            Device.Cpu -> {
                val storage = when (val tryResult = CpuDevice.randUniform(shape, dtype, lo, up)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cpu(storage))
            }
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                // Note: Remove the special case if we start supporting generating f16/bf16 directly.
                if (dtype == DType.F16 || dtype == DType.Bf16) {
                    val storage1 = when (val tryResult = device.randUniform(shape, DType.F32, lo, up)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                    Storage.Cuda(storage1).toDtype(Layout.contiguous(shape), dtype)
                } else {
                    val storage2 = when (val tryResult = device.randUniform(shape, dtype, lo, up)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                    RustResult.Ok<Storage, Error>(Storage.Cuda(storage2))
                }
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage3 = when (val tryResult = device1.randUniform(shape, dtype, lo, up)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage3))
            }
        }
    }

    public fun <T : FloatDType<T>> randUniform(lo: T, up: T, shape: Shape): Result<Storage> = this.randUniformF64(lo.toF64(), up.toF64(), shape, lo.DTYPE)

    public fun randNormalF64(mean: Double, std: Double, shape: Shape, dtype: DType): Result<Storage> {
        return when (this) {
            Device.Cpu -> {
                val storage = when (val tryResult = CpuDevice.randNormal(shape, dtype, mean, std)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cpu(storage))
            }
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                // Note: Remove the special case if we start supporting generating f16/bf16 directly.
                if (dtype == DType.F16 || dtype == DType.Bf16) {
                    val storage1 = when (val tryResult = device.randNormal(shape, DType.F32, mean, std)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                    Storage.Cuda(storage1).toDtype(Layout.contiguous(shape), dtype)
                } else {
                    val storage2 = when (val tryResult = device.randNormal(shape, dtype, mean, std)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                    RustResult.Ok<Storage, Error>(Storage.Cuda(storage2))
                }
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage3 = when (val tryResult = device1.randNormal(shape, dtype, mean, std)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage3))
            }
        }
    }

    public fun <T : FloatDType<T>> randNormal(mean: T, std: T, shape: Shape): Result<Storage> = this.randNormalF64(mean.toF64(), std.toF64(), shape, mean.DTYPE)

    public fun zeros(shape: Shape, dtype: DType): Result<Storage> {
        return when (this) {
            Device.Cpu -> {
                val storage = when (val tryResult = CpuDevice.zerosImpl(shape, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cpu(storage))
            }
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                val storage1 = when (val tryResult = device.zerosImpl(shape, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cuda(storage1))
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage2 = when (val tryResult = device1.zerosImpl(shape, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage2))
            }
        }
    }

    public fun allocUninit(shape: Shape, dtype: DType): Result<Storage> {
        return when (this) {
            Device.Cpu -> {
                val storage = when (val tryResult = CpuDevice.allocUninit(shape, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cpu(storage))
            }
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                val storage1 = when (val tryResult = device.allocUninit(shape, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cuda(storage1))
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage2 = when (val tryResult = device1.allocUninit(shape, dtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage2))
            }
        }
    }

    public fun <D : WithDType<D>> storageFromSlice(data: List<D>): Result<Storage> {
        return when (this) {
            Device.Cpu -> RustResult.Ok<Storage, Error>(Storage.Cpu(data.toCpuStorage()))
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                val storage = when (val tryResult = device.storageFromSlice(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cuda(storage))
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage1 = when (val tryResult = device1.storageFromSlice(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage1))
            }
        }
    }

    public fun <A : NdArray> storage(array: A): Result<Storage> {
        return when (this) {
            Device.Cpu -> RustResult.Ok<Storage, Error>(Storage.Cpu(array.toCpuStorage()))
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                val storage = array.toCpuStorage()
                val storage1 = when (val tryResult = device.storageFromCpuStorageOwned(storage)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cuda(storage1))
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage2 = array.toCpuStorage()
                val storage3 = when (val tryResult = device1.storageFromCpuStorageOwned(storage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage3))
            }
        }
    }

    public fun <S : WithDType<S>> storageOwned(data: List<S>, toCpuStorageOwnedSFn: (List<S>) -> CpuStorage): Result<Storage> {
        return when (this) {
            Device.Cpu -> RustResult.Ok<Storage, Error>(Storage.Cpu(toCpuStorageOwnedSFn(data)))
            is Device.Cuda -> {
                val (device) = this as Device.Cuda
                val storage = toCpuStorageOwnedSFn(data)
                val storage1 = when (val tryResult = device.storageFromCpuStorageOwned(storage)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Cuda(storage1))
            }
            is Device.Metal -> {
                val (device1) = this as Device.Metal
                val storage2 = toCpuStorageOwnedSFn(data)
                val storage3 = when (val tryResult = device1.storageFromCpuStorageOwned(storage2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }
                RustResult.Ok<Storage, Error>(Storage.Metal(storage3))
            }
        }
    }

    public fun synchronize(): Result<Unit> =
        when (this) {
            Device.Cpu -> RustResult.Ok<Unit, Error>(Unit)
            is Cuda -> {
                val (d) = this as Cuda
                d.synchronize()
            }
            is Metal -> {
                val (d1) = this as Metal
                d1.synchronize()
            }
        }

    public companion object {
        public fun newCuda(ordinal: Int): Result<Device> {
            return RustResult.Ok(Device.Cuda(when (val tryResult = CudaDevice.new(ordinal)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }))
        }

        public fun newCudaWithStream(ordinal: Int): Result<Device> {
            return RustResult.Ok<Device, Error>(Device.Cuda(when (val tryResult = CudaDevice.newWithStream(ordinal)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Device, Error>(tryResult.errValue()) }))
        }

        public fun newMetal(ordinal: Int): Result<Device> {
            return RustResult.Ok<Device, Error>(Device.Metal(when (val tryResult = MetalDevice.new(ordinal)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Device, Error>(tryResult.errValue()) }))
        }

        public fun cudaIfAvailable(ordinal: Int): Result<Device> =
            if (cudaIsAvailable()) {
                Device.newCuda(ordinal)
            } else {
                RustResult.Ok<Device, Error>(Device.Cpu)
            }

        public fun metalIfAvailable(ordinal: Int): Result<Device> =
            if (metalIsAvailable()) {
                Device.newMetal(ordinal)
            } else {
                RustResult.Ok<Device, Error>(Device.Cpu)
            }
    }
}

public interface NdArray {
    public fun shape(): Result<Shape>

    public fun toCpuStorage(): CpuStorage
}

public fun <S : WithDType<S>> S.shape(): Result<Shape> = RustResult.Ok<Shape, Error>(Shape.from(Unit))

public fun <S : WithDType<S>> S.toCpuStorage(toCpuStorageSFn: (List<S>) -> CpuStorage): CpuStorage = toCpuStorageSFn(listOf(this))

public fun <S : WithDType<S>> List<S>.shape(n: Int = 0): Result<Shape> = RustResult.Ok<Shape, Error>(Shape.from(this.size))

public fun <S : WithDType<S>> List<S>.toCpuStorage(n: Int = 0, toCpuStorageSFn: (List<S>) -> CpuStorage): CpuStorage = toCpuStorageSFn(this.asSlice())

public fun <S : WithDType<S>> List<S>.shape(): Result<Shape> = RustResult.Ok<Shape, Error>(Shape.from(this.size))

public fun <S : WithDType<S>> List<S>.toCpuStorage(toCpuStorageSFn: (List<S>) -> CpuStorage): CpuStorage = toCpuStorageSFn(this)

public fun <S : WithDType<S>> List<List<S>>.shape(n: Int = 0, m: Int = 0): Result<Shape> = RustResult.Ok<Shape, Error>(Shape.from(Pair(m, n)))

public fun <S : WithDType<S>> List<List<S>>.toCpuStorage(n: Int = 0, m: Int = 0, toCpuStorageOwnedSFn: (List<S>) -> CpuStorage): CpuStorage = toCpuStorageOwnedSFn(this.concat())

public fun <S : WithDType<S>> List<List<List<S>>>.shape(n1: Int = 0, n2: Int = 0, n3: Int = 0): Result<Shape> = RustResult.Ok<Shape, Error>(Shape.from(Triple(n1, n2, n3)))

public fun <S : WithDType<S>> List<List<List<S>>>.toCpuStorage(n1: Int = 0, n2: Int = 0, n3: Int = 0, toCpuStorageOwnedSFn: (List<S>) -> CpuStorage): CpuStorage {
    val vec = ArrayList(n1 * n2 * n3)
    for (i1 in 0 until n1) {
        for (i2 in 0 until n2) {
            vec.extend(this[i1][i2])
        }
    }
    return toCpuStorageOwnedSFn(vec)
}

public fun <S : WithDType<S>> List<List<List<List<S>>>>.shape(n1: Int = 0, n2: Int = 0, n3: Int = 0, n4: Int = 0): Result<Shape> = RustResult.Ok<Shape, Error>(Shape.from(listOf(n1, n2, n3, n4)))

public fun <S : WithDType<S>> List<List<List<List<S>>>>.toCpuStorage(n1: Int = 0, n2: Int = 0, n3: Int = 0, n4: Int = 0, toCpuStorageOwnedSFn: (List<S>) -> CpuStorage): CpuStorage {
    val vec = ArrayList(n1 * n2 * n3 * n4)
    for (i1 in 0 until n1) {
        for (i2 in 0 until n2) {
            for (i3 in 0 until n3) {
                vec.extend(this[i1][i2][i3])
            }
        }
    }
    return toCpuStorageOwnedSFn(vec)
}
