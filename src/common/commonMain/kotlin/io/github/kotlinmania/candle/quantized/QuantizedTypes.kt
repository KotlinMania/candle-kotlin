package io.github.kotlinmania.candle.quantized

import io.github.kotlinmania.candle.Module
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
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
import io.github.kotlinmania.candle.quantized.kquants.QK4_0
import io.github.kotlinmania.candle.quantized.kquants.QK4_1
import io.github.kotlinmania.candle.quantized.kquants.QK5_0
import io.github.kotlinmania.candle.quantized.kquants.QK5_1
import io.github.kotlinmania.candle.quantized.kquants.QK8_0
import io.github.kotlinmania.candle.quantized.kquants.QK8_1
import io.github.kotlinmania.candle.quantized.kquants.QK_K
import io.github.kotlinmania.candle.shape.D
import io.github.kotlinmania.candle.storage.Storage
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.alloc.borrow.Cow
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.asRef
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public sealed class QStorage {
    public data class Cpu(public var value: QuantizedType) : QStorage()
    public data class Metal(public var value: QMetalStorage) : QStorage()
    public data class Cuda(public var value: QCudaStorage) : QStorage()

    public fun blockSize(): Int =
        when (this) {
            is QStorage.Cpu -> {
                val (storage) = this as QStorage.Cpu
                storage.blockSize()
            }
            is QStorage.Metal -> {
                val (storage1) = this as QStorage.Metal
                storage1.dtype().blockSize()
            }
            is QStorage.Cuda -> {
                val (storage2) = this as QStorage.Cuda
                storage2.dtype().blockSize()
            }
        }

    public fun dtype(): GgmlDType =
        when (this) {
            is QStorage.Cpu -> {
                val (storage) = this as QStorage.Cpu
                storage.dtype()
            }
            is QStorage.Metal -> {
                val (storage1) = this as QStorage.Metal
                storage1.dtype()
            }
            is QStorage.Cuda -> {
                val (storage2) = this as QStorage.Cuda
                storage2.dtype()
            }
        }

    public fun device(): Device =
        when (this) {
            is QStorage.Cpu -> Device.Cpu
            is QStorage.Metal -> {
                val (storage) = this as QStorage.Metal
                Device.Metal(storage.device().clone())
            }
            is QStorage.Cuda -> {
                val (storage1) = this as QStorage.Cuda
                Device.Cuda(storage1.device().clone())
            }
        }

    public fun sizeInBytes(): Int =
        when (this) {
            is QStorage.Cpu -> {
                val (storage) = this as QStorage.Cpu
                storage.storageSizeInBytes()
            }
            is QStorage.Metal -> {
                val (storage1) = this as QStorage.Metal
                storage1.storageSizeInBytes()
            }
            is QStorage.Cuda -> {
                val (storage2) = this as QStorage.Cuda
                storage2.storageSizeInBytes()
            }
        }

    public fun quantize(src: Storage): Result<Unit> {
        run {
            val matchVal = Pair(this, src)
            when {
                matchVal.first is QStorage.Cpu && matchVal.second is Storage.Cpu -> {
                    val (storage) = matchVal.first as QStorage.Cpu
                    val (src1) = matchVal.second as Storage.Cpu
                    storage.fromFloat(when (val tryResult = src1.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                matchVal.first is QStorage.Metal && matchVal.second is Storage.Metal -> {
                    val (storage1) = matchVal.first as QStorage.Metal
                    val (src2) = matchVal.second as Storage.Metal
                    when (val tryResult = storage1.quantize(src2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
                matchVal.first is QStorage.Cuda && matchVal.second is Storage.Cuda -> {
                    val (storage2) = matchVal.first as QStorage.Cuda
                    val (src3) = matchVal.second as Storage.Cuda
                    when (val tryResult = storage2.quantize(src3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
                else -> { return RustResult.Err(Error.Msg("Invalid quantize storage locations do not match".into()).bt()) }
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun quantizeImatrix(src: Storage, imatrixWeights: List<Float>, nPerRow: Int): Result<Unit> {
        run {
            val matchVal = Pair(this, src)
            when {
                matchVal.first is QStorage.Cpu && matchVal.second is Storage.Cpu -> {
                    val (storage) = matchVal.first as QStorage.Cpu
                    val (src1) = matchVal.second as Storage.Cpu
                    storage.fromFloatImatrix(when (val tryResult = src1.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }, imatrixWeights, nPerRow)
                }
                matchVal.first is QStorage.Metal && matchVal.second is Storage.Metal -> {
                    val (storage1) = matchVal.first as QStorage.Metal
                    val (src2) = matchVal.second as Storage.Metal
                    when (val tryResult = storage1.quantizeImatrix(src2, imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                matchVal.first is QStorage.Cuda && matchVal.second is Storage.Cuda -> {
                    val (storage2) = matchVal.first as QStorage.Cuda
                    val (src3) = matchVal.second as Storage.Cuda
                    when (val tryResult = storage2.quantizeImatrix(src3, imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                else -> { return RustResult.Err<Unit, Error>(Error.Msg("Invalid quantize storage locations do not match".into()).bt()) }
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun quantizeOnto(src: Storage): Result<Unit> {
        run {
            val matchVal = Pair(this, src)
            when {
                matchVal.first is QStorage.Cpu && matchVal.second is Storage.Cpu -> {
                    val (storage) = matchVal.first as QStorage.Cpu
                    val (src1) = matchVal.second as Storage.Cpu
                    storage.fromFloat(when (val tryResult = src1.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) })
                }
                matchVal.first is QStorage.Metal && matchVal.second is Storage.Cpu -> {
                    val (storage1) = matchVal.first as QStorage.Metal
                    val (src2) = matchVal.second as Storage.Cpu
                    when (val tryResult = storage1.quantizeOnto(src2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                matchVal.first is QStorage.Cuda && matchVal.second is Storage.Cpu -> {
                    val (storage2) = matchVal.first as QStorage.Cuda
                    val (src3) = matchVal.second as Storage.Cpu
                    when (val tryResult = storage2.quantizeOnto(src3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                else -> { return RustResult.Err<Unit, Error>(Error.Msg("Invalid quantize source storage locations: not on cpu".into()).bt()) }
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun quantizeImatrixOnto(src: Storage, imatrixWeights: List<Float>, nPerRow: Int): Result<Unit> {
        run {
            val matchVal = Pair(this, src)
            when {
                matchVal.first is QStorage.Cpu && matchVal.second is Storage.Cpu -> {
                    val (storage) = matchVal.first as QStorage.Cpu
                    val (src1) = matchVal.second as Storage.Cpu
                    storage.fromFloatImatrix(when (val tryResult = src1.asSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }, imatrixWeights, nPerRow)
                }
                matchVal.first is QStorage.Metal && matchVal.second is Storage.Cpu -> {
                    val (storage1) = matchVal.first as QStorage.Metal
                    val (src2) = matchVal.second as Storage.Cpu
                    when (val tryResult = storage1.quantizeImatrixOnto(src2, imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                matchVal.first is QStorage.Cuda && matchVal.second is Storage.Cpu -> {
                    val (storage2) = matchVal.first as QStorage.Cuda
                    val (src3) = matchVal.second as Storage.Cpu
                    when (val tryResult = storage2.quantizeImatrixOnto(src3, imatrixWeights, nPerRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
                else -> { return RustResult.Err<Unit, Error>(Error.Msg("Invalid quantize storage locations do not match".into()).bt()) }
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun dequantize(elemCount: Int): Result<Storage> {
        return when (this) {
            is QStorage.Cpu -> {
                val (storage) = this as QStorage.Cpu
                RustResult.Ok<Storage, Error>(Storage.Cpu(when (val tryResult = storage.dequantize(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }))
            }
            is QStorage.Metal -> {
                val (storage1) = this as QStorage.Metal
                RustResult.Ok<Storage, Error>(Storage.Metal(when (val tryResult = storage1.dequantize(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }))
            }
            is QStorage.Cuda -> {
                val (storage2) = this as QStorage.Cuda
                RustResult.Ok<Storage, Error>(Storage.Cuda(when (val tryResult = storage2.dequantize(elemCount)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Storage, Error>(tryResult.errValue()) }))
            }
        }
    }

    public fun data(): Result<List<UByte>> {
        return when (this) {
            is QStorage.Cpu -> {
                val (storage) = this as QStorage.Cpu
                val dataPtr = storage.asPtr()
                val sizeInBytes = storage.storageSizeInBytes()
                val data = linearSliceView(dataPtr, sizeInBytes.toInt(), PrimitiveLayouts.U8)
                RustResult.Ok<List<UByte>, Error>(Cow.from(data))
            }
            is QStorage.Cuda -> {
                val (storage1) = this as QStorage.Cuda
                RustResult.Ok<List<UByte>, Error>(Cow.from(when (val tryResult = storage1.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
            }
            is QStorage.Metal -> {
                val (storage2) = this as QStorage.Metal
                RustResult.Ok<List<UByte>, Error>(Cow.from(when (val tryResult = storage2.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<UByte>, Error>(tryResult.errValue()) }))
            }
        }
    }

    public fun devicePtr(): Result<ConstPtr> {
        return when (this) {
            is QStorage.Cuda -> {
                val (storage) = this as QStorage.Cuda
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

    public companion object {
        public fun fromData(data: List<UByte>, device: Device, dtype: GgmlDType): Result<QStorage> {
            val data1: List<UByte> = data
            return when (device) {
                Device.Cpu -> RustResult.Ok(QStorage.Cpu(dtype.fromData(data1)))
                is Device.Metal -> {
                    val (d) = device
                    when (dtype) {
                        GgmlDType.F32 -> loadQuantized(d, asTSlice<Float>(data1, typeLayoutT = PrimitiveLayouts.F32))
                        GgmlDType.F16 -> loadQuantized(d, asTSlice<F16>(data1, typeLayoutT = PrimitiveLayouts.F16_LAYOUT))
                        GgmlDType.Q40 -> loadQuantized(d, asTSlice<BlockQ40>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ40>()))
                        GgmlDType.Q41 -> loadQuantized(d, asTSlice<BlockQ41>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ41>()))
                        GgmlDType.Q50 -> loadQuantized(d, asTSlice<BlockQ50>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ50>()))
                        GgmlDType.Q51 -> loadQuantized(d, asTSlice<BlockQ51>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ51>()))
                        GgmlDType.Q80 -> loadQuantized(d, asTSlice<BlockQ80>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ80>()))
                        GgmlDType.Q81 -> loadQuantized(d, asTSlice<BlockQ81>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ81>()))
                        GgmlDType.Q2k -> loadQuantized(d, asTSlice<BlockQ2K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ2K>()))
                        GgmlDType.Q3k -> loadQuantized(d, asTSlice<BlockQ3K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ3K>()))
                        GgmlDType.Q4k -> loadQuantized(d, asTSlice<BlockQ4K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ4K>()))
                        GgmlDType.Q5k -> loadQuantized(d, asTSlice<BlockQ5K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ5K>()))
                        GgmlDType.Q6k -> loadQuantized(d, asTSlice<BlockQ6K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ6K>()))
                        GgmlDType.Q8k -> loadQuantized(d, asTSlice<BlockQ8K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ8K>()))
                        GgmlDType.Bf16 -> loadQuantized(d, asTSlice<Bf16>(data1, typeLayoutT = UnresolvedTypeLayout<Bf16>()))
                    }
                }
                is Device.Cuda -> {
                    val (d1) = device
                    when (dtype) {
                        GgmlDType.F32 -> loadQuantized(d1, asTSlice<Float>(data1, typeLayoutT = PrimitiveLayouts.F32))
                        GgmlDType.F16 -> loadQuantized(d1, asTSlice<F16>(data1, typeLayoutT = PrimitiveLayouts.F16_LAYOUT))
                        GgmlDType.Q40 -> loadQuantized(d1, asTSlice<BlockQ40>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ40>()))
                        GgmlDType.Q41 -> loadQuantized(d1, asTSlice<BlockQ41>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ41>()))
                        GgmlDType.Q50 -> loadQuantized(d1, asTSlice<BlockQ50>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ50>()))
                        GgmlDType.Q51 -> loadQuantized(d1, asTSlice<BlockQ51>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ51>()))
                        GgmlDType.Q80 -> loadQuantized(d1, asTSlice<BlockQ80>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ80>()))
                        GgmlDType.Q81 -> loadQuantized(d1, asTSlice<BlockQ81>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ81>()))
                        GgmlDType.Q2k -> loadQuantized(d1, asTSlice<BlockQ2K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ2K>()))
                        GgmlDType.Q3k -> loadQuantized(d1, asTSlice<BlockQ3K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ3K>()))
                        GgmlDType.Q4k -> loadQuantized(d1, asTSlice<BlockQ4K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ4K>()))
                        GgmlDType.Q5k -> loadQuantized(d1, asTSlice<BlockQ5K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ5K>()))
                        GgmlDType.Q6k -> loadQuantized(d1, asTSlice<BlockQ6K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ6K>()))
                        GgmlDType.Q8k -> loadQuantized(d1, asTSlice<BlockQ8K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ8K>()))
                        GgmlDType.Bf16 -> loadQuantized(d1, asTSlice<Bf16>(data1, typeLayoutT = UnresolvedTypeLayout<Bf16>()))
                    }
                }
            }
        }
    }
}

public enum class GgmlDType(
    public val value: UInt,
) {
    F32(0u),
    F16(1u),
    BF16(2u),
    Q4_0(3u),
    Q4_1(4u),
    Q5_0(5u),
    Q5_1(6u),
    Q8_0(7u),
    Q8_1(8u),
    Q2K(9u),
    Q3K(10u),
    Q4K(11u),
    Q5K(12u),
    Q6K(13u),
    Q8K(14u);

    public fun toU32(): UInt =
        when (this) {
            GgmlDType.F32 -> 0u
            GgmlDType.F16 -> 1u
            GgmlDType.Q40 -> 2u
            GgmlDType.Q41 -> 3u
            GgmlDType.Q50 -> 6u
            GgmlDType.Q51 -> 7u
            GgmlDType.Q80 -> 8u
            GgmlDType.Q81 -> 9u
            GgmlDType.Q2k -> 10u
            GgmlDType.Q3k -> 11u
            GgmlDType.Q4k -> 12u
            GgmlDType.Q5k -> 13u
            GgmlDType.Q6k -> 14u
            GgmlDType.Q8k -> 15u
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            GgmlDType.Bf16 -> 30u
        }

    /**
     * The block dtype
     */
    public fun cpuZeros(elemCount: Int): QuantizedType =
        when (this) {
            GgmlDType.F32 -> run { val repeatElem0 = Float.zeros(); MutableList(elemCount) { repeatElem0 } }
            GgmlDType.F16 -> run { val repeatElem1 = F16.zeros(); MutableList(elemCount) { repeatElem1 } }
            GgmlDType.Q40 -> run { val repeatElem2 = BlockQ40.zeros(); MutableList(elemCount / BlockQ40.BLCK_SIZE) { repeatElem2 } }
            GgmlDType.Q41 -> run { val repeatElem3 = BlockQ41.zeros(); MutableList(elemCount / BlockQ41.BLCK_SIZE) { repeatElem3 } }
            GgmlDType.Q50 -> run { val repeatElem4 = BlockQ50.zeros(); MutableList(elemCount / BlockQ50.BLCK_SIZE) { repeatElem4 } }
            GgmlDType.Q51 -> run { val repeatElem5 = BlockQ51.zeros(); MutableList(elemCount / BlockQ51.BLCK_SIZE) { repeatElem5 } }
            GgmlDType.Q80 -> run { val repeatElem6 = BlockQ80.zeros(); MutableList(elemCount / BlockQ80.BLCK_SIZE) { repeatElem6 } }
            GgmlDType.Q81 -> run { val repeatElem7 = BlockQ81.zeros(); MutableList(elemCount / BlockQ81.BLCK_SIZE) { repeatElem7 } }
            GgmlDType.Q2k -> run { val repeatElem8 = BlockQ2K.zeros(); MutableList(elemCount / BlockQ2K.BLCK_SIZE) { repeatElem8 } }
            GgmlDType.Q3k -> run { val repeatElem9 = BlockQ3K.zeros(); MutableList(elemCount / BlockQ3K.BLCK_SIZE) { repeatElem9 } }
            GgmlDType.Q4k -> run { val repeatElem10 = BlockQ4K.zeros(); MutableList(elemCount / BlockQ4K.BLCK_SIZE) { repeatElem10 } }
            GgmlDType.Q5k -> run { val repeatElem11 = BlockQ5K.zeros(); MutableList(elemCount / BlockQ5K.BLCK_SIZE) { repeatElem11 } }
            GgmlDType.Q6k -> run { val repeatElem12 = BlockQ6K.zeros(); MutableList(elemCount / BlockQ6K.BLCK_SIZE) { repeatElem12 } }
            GgmlDType.Q8k -> run { val repeatElem13 = BlockQ8K.zeros(); MutableList(elemCount / BlockQ8K.BLCK_SIZE) { repeatElem13 } }
            GgmlDType.Bf16 -> run { val repeatElem14 = Bf16.zeros(); MutableList(elemCount) { repeatElem14 } }
        }

    public fun fromData(data: List<UByte>): QuantizedType {
        val data1: List<UByte> = data
        return when (this) {
            GgmlDType.F32 -> asTSlice<Float>(data1, typeLayoutT = PrimitiveLayouts.F32).toVec()
            GgmlDType.F16 -> asTSlice<F16>(data1, typeLayoutT = PrimitiveLayouts.F16_LAYOUT).toVec()
            GgmlDType.Q40 -> asTSlice<BlockQ40>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ40>()).toVec()
            GgmlDType.Q41 -> asTSlice<BlockQ41>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ41>()).toVec()
            GgmlDType.Q50 -> asTSlice<BlockQ50>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ50>()).toVec()
            GgmlDType.Q51 -> asTSlice<BlockQ51>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ51>()).toVec()
            GgmlDType.Q80 -> asTSlice<BlockQ80>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ80>()).toVec()
            GgmlDType.Q81 -> asTSlice<BlockQ81>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ81>()).toVec()
            GgmlDType.Q2k -> asTSlice<BlockQ2K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ2K>()).toVec()
            GgmlDType.Q3k -> asTSlice<BlockQ3K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ3K>()).toVec()
            GgmlDType.Q4k -> asTSlice<BlockQ4K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ4K>()).toVec()
            GgmlDType.Q5k -> asTSlice<BlockQ5K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ5K>()).toVec()
            GgmlDType.Q6k -> asTSlice<BlockQ6K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ6K>()).toVec()
            GgmlDType.Q8k -> asTSlice<BlockQ8K>(data1, typeLayoutT = UnresolvedTypeLayout<BlockQ8K>()).toVec()
            GgmlDType.Bf16 -> asTSlice<Bf16>(data1, typeLayoutT = UnresolvedTypeLayout<Bf16>()).toVec()
        }
    }

    /**
     * The type size for blocks in bytes.
     */
    public fun typeSize(): Int =
        when (this) {
            GgmlDType.F32 -> 4
            GgmlDType.F16, GgmlDType.Bf16 -> 2
            GgmlDType.Q40 -> sizeOf<BlockQ40>(typeLayoutT = UnresolvedTypeLayout<BlockQ40>())
            GgmlDType.Q41 -> sizeOf<BlockQ41>(typeLayoutT = UnresolvedTypeLayout<BlockQ41>())
            GgmlDType.Q50 -> sizeOf<BlockQ50>(typeLayoutT = UnresolvedTypeLayout<BlockQ50>())
            GgmlDType.Q51 -> sizeOf<BlockQ51>(typeLayoutT = UnresolvedTypeLayout<BlockQ51>())
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            GgmlDType.Q80 -> sizeOf<BlockQ80>(typeLayoutT = UnresolvedTypeLayout<BlockQ80>())
            GgmlDType.Q81 -> sizeOf<BlockQ81>(typeLayoutT = UnresolvedTypeLayout<BlockQ81>())
            GgmlDType.Q2k -> sizeOf<BlockQ2K>(typeLayoutT = UnresolvedTypeLayout<BlockQ2K>())
            GgmlDType.Q3k -> sizeOf<BlockQ3K>(typeLayoutT = UnresolvedTypeLayout<BlockQ3K>())
            GgmlDType.Q4k -> sizeOf<BlockQ4K>(typeLayoutT = UnresolvedTypeLayout<BlockQ4K>())
            GgmlDType.Q5k -> sizeOf<BlockQ5K>(typeLayoutT = UnresolvedTypeLayout<BlockQ5K>())
            GgmlDType.Q6k -> sizeOf<BlockQ6K>(typeLayoutT = UnresolvedTypeLayout<BlockQ6K>())
            GgmlDType.Q8k -> sizeOf<BlockQ8K>(typeLayoutT = UnresolvedTypeLayout<BlockQ8K>())
        }

    /**
     * The block size, i.e. the number of elements stored in each block.
     */
    public fun blockSize(): Int =
        when (this) {
            GgmlDType.F32 -> 1
            GgmlDType.F16, GgmlDType.Bf16 -> 1
            GgmlDType.Q40 -> QK4_0
            GgmlDType.Q41 -> QK4_1
            GgmlDType.Q50 -> QK5_0
            GgmlDType.Q51 -> QK5_1
            GgmlDType.Q80 -> QK8_0
            GgmlDType.Q81 -> QK8_1
            GgmlDType.Q2k, GgmlDType.Q3k, GgmlDType.Q4k, GgmlDType.Q5k, GgmlDType.Q6k, GgmlDType.Q8k -> QK_K
        }

    public companion object {
        public fun fromU32(u: UInt): Result<GgmlDType> {
            val dtype =
                when (u) {
                    0u -> GgmlDType.F32
                    1u -> GgmlDType.F16
                    2u -> GgmlDType.Q40
                    3u -> GgmlDType.Q41
                    6u -> GgmlDType.Q50
                    7u -> GgmlDType.Q51
                    8u -> GgmlDType.Q80
                    9u -> GgmlDType.Q81
                    10u -> GgmlDType.Q2k
                    11u -> GgmlDType.Q3k
                    12u -> GgmlDType.Q4k
                    13u -> GgmlDType.Q5k
                    14u -> GgmlDType.Q6k
                    15u -> GgmlDType.Q8k
                    // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
                    30u -> GgmlDType.Bf16
                    else -> { return RustResult.Err<GgmlDType, Error>(Error.Msg("unknown dtype for tensor $u".into()).bt()) }
                }
            return RustResult.Ok<GgmlDType, Error>(dtype)
        }
    }
}

// A version of GgmlType without `vecDot` so that it can be dynamic boxed.
public interface QuantizedType {
    public fun dtype(): GgmlDType

    public fun matmulT(mkn: Triple<Int, Int, Int>, lhs: List<Float>, dst: MutableList<Float>): Result<Unit>

    public fun matmulTF16(mkn: Triple<Int, Int, Int>, lhs: List<F16>, dst: MutableList<F16>): Result<Unit>

    public fun embedding(ids: List<UInt>, rows: Int, hidden: Int): Result<CpuStorage>

    public fun dequantize(elemCount: Int): Result<CpuStorage>

    public fun storageSizeInBytes(): Int

    public fun asPtr(): ConstPtr

    public fun blockSize(): Int

    public fun fromFloat(xs: List<Float>)

    public fun fromFloatImatrix(xs: List<Float>, imatrixWeights: List<Float>, nPerRow: Int)

    public fun size(): Int
}

public sealed class QMatMul : Module {
    public data class QTensor(public var value: io.github.kotlinmania.candle.quantized.QTensor) : QMatMul()
    public data class Tensor(public var value: io.github.kotlinmania.candle.tensor.Tensor) : QMatMul()
    public data class TensorF16(public var value: io.github.kotlinmania.candle.tensor.Tensor) : QMatMul()

    public fun dequantizeF16(): Result<io.github.kotlinmania.candle.tensor.Tensor> =
        when (this) {
            is QTensor -> {
                val (t) = this as QTensor
                t.dequantizeF16(t.device())
            }
            is Tensor -> {
                val (t1) = this as Tensor
                t1.toDtype(DType.F16)
            }
            is TensorF16 -> {
                val (t2) = this as TensorF16
                RustResult.Ok<io.github.kotlinmania.candle.tensor.Tensor, Error>(t2.clone())
            }
        }

    public fun forwardViaF16(xs: io.github.kotlinmania.candle.tensor.Tensor): Result<io.github.kotlinmania.candle.tensor.Tensor> {
        val w = when (val tryResult = this.dequantizeF16()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
        val inDtype = xs.dtype()
        val w1 =
            run {
                val matchVal = xs.dims()
                when {
                    matchVal.size == 4 -> {
                        val b1 = matchVal[0]
                        val b2 = matchVal[1]
                        when (val tryResult = when (val tryResult = w.broadcastLeft(Pair(b1, b2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                    }
                    matchVal.size == 3 -> {
                        val bsize = matchVal[0]
                        when (val tryResult = when (val tryResult = w.broadcastLeft(bsize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                    }
                    else -> when (val tryResult = w.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                }
            }
        return when (val tryResult = when (val tryResult = xs.toDtype(DType.F16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.matmul(w1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.toDtype(inDtype)
    }

    public fun indexedMoeForward(x: io.github.kotlinmania.candle.tensor.Tensor, ids: io.github.kotlinmania.candle.tensor.Tensor): Result<io.github.kotlinmania.candle.tensor.Tensor> =
        when (this) {
            is QTensor -> {
                val (t) = this as QTensor
                t.indexedMoeForward(x, ids)
            }
            else -> {
                error("Not implemented!")
            }
        }

    public fun embedding(ids: io.github.kotlinmania.candle.tensor.Tensor): Result<io.github.kotlinmania.candle.tensor.Tensor> {
        return when (this) {
            is QTensor -> {
                val (t) = this as QTensor
                t.embedding(ids)
            }
            is Tensor -> {
                val (w) = this as Tensor
                var finalDims = ids.dims().toVec()
                finalDims.push(when (val tryResult = w.dim(D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) })
                val ids1 = when (val tryResult = when (val tryResult = ids.toDevice(w.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                when (val tryResult = w.indexSelect(ids1, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.reshape(finalDims)
            }
            is TensorF16 -> {
                val (w1) = this as TensorF16
                var finalDims1 = ids.dims().toVec()
                finalDims1.push(when (val tryResult = w1.dim(D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) })
                val ids2 = when (val tryResult = when (val tryResult = ids.toDevice(w1.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                when (val tryResult = w1.indexSelect(ids2, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.reshape(finalDims1)
            }
        }
    }

    public override fun forward(xs: io.github.kotlinmania.candle.tensor.Tensor): Result<io.github.kotlinmania.candle.tensor.Tensor> {
        return when (this) {
            is QTensor -> {
                val (t) = this as QTensor
                xs.applyOp1NoBwd(t.asRef())
            }
            is Tensor -> {
                val (w) = this as Tensor
                val w1 =
                    run {
                        val matchVal = xs.dims()
                        when {
                            matchVal.size == 4 -> {
                                val b1 = matchVal[0]
                                val b2 = matchVal[1]
                                when (val tryResult = when (val tryResult = w.broadcastLeft(Pair(b1, b2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                            }
                            matchVal.size == 3 -> {
                                val bsize = matchVal[0]
                                when (val tryResult = when (val tryResult = w.broadcastLeft(bsize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                            }
                            else -> when (val tryResult = w.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                        }
                    }
                xs.matmul(w1)
            }
            is TensorF16 -> {
                val (w2) = this as TensorF16
                val inDtype = xs.dtype()
                val w3 =
                    run {
                        val matchVal1 = xs.dims()
                        when {
                            matchVal1.size == 4 -> {
                                val b11 = matchVal1[0]
                                val b21 = matchVal1[1]
                                when (val tryResult = when (val tryResult = w2.broadcastLeft(Pair(b11, b21))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                            }
                            matchVal1.size == 3 -> {
                                val bsize1 = matchVal1[0]
                                when (val tryResult = when (val tryResult = w2.broadcastLeft(bsize1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                            }
                            else -> when (val tryResult = w2.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }
                        }
                    }
                when (val tryResult = when (val tryResult = xs.toDtype(DType.F16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.matmul(w3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<io.github.kotlinmania.candle.tensor.Tensor, Error>(tryResult.errValue()) }.toDtype(inDtype)
            }
        }
    }

    public companion object {
        public fun fromArc(qtensor: io.github.kotlinmania.candle.quantized.QTensor): Result<QMatMul> {
            val dequantize =
                when (qtensor.dtype()) {
                    GgmlDType.F32, GgmlDType.F16, GgmlDType.Bf16 -> true
                    else -> DEQUANTIZE_ALL.with({ b -> b })
                }
            val t =
                if (dequantize) {
                    val tensor = when (val tryResult = qtensor.dequantize(qtensor.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QMatMul, Error>(tryResult.errValue()) }
                    QMatMul.Tensor(tensor)
                } else if (DEQUANTIZE_ALL_F16.with({ b -> b })) {
                    val tensor1 = when (val tryResult = qtensor.dequantizeF16(qtensor.device())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QMatMul, Error>(tryResult.errValue()) }
                    QMatMul.TensorF16(tensor1)
                } else {
                    QMatMul.QTensor(qtensor)
                }
            return RustResult.Ok<QMatMul, Error>(t)
        }

        public fun fromQtensor(qtensor: io.github.kotlinmania.candle.quantized.QTensor): Result<QMatMul> = QMatMul.fromArc(qtensor)
    }
}
