// port-lint: source dtype.rs
package io.github.kotlinmania.candle.dtype

import io.github.kotlinmania.candle.cpu.kernels.VecOps
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.cpubackend.CpuStorageRef
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.scalar.Scalar
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.numtraits.NumAssign
import io.github.kotlinmania.numtraits.bounds.Bounded
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Types for elements that can be stored and manipulated using tensors.

/**
 * The different types of elements allowed in tensors.
 */
public sealed class DType : FromStr<DTypeParseError> {
    // Unsigned 8 bits integer.
    public data object U8 : DType()
    // Unsigned 32 bits integer.
    public data object U32 : DType()
    // Signed 16 bits integer.
    public data object I16 : DType()
    // Signed 32 bits integer.
    public data object I32 : DType()
    // Signed 64 bits integer.
    public data object I64 : DType()
    // Brain floating-point using half precision (16 bits).
    public data object Bf16 : DType()
    // Floating-point using half precision (16 bits).
    public data object F16 : DType()
    // Floating-point using single precision (32 bits).
    public data object F32 : DType()
    // Floating-point using double precision (64 bits).
    public data object F64 : DType()
    // 8-bit floating point with 4-bit exponent and 3-bit mantissa.
    public data object F8e4m3 : DType()
    /**
     * 6-bit float with 2 exponent bits and 3 mantissa bits (MX6 format)
     */
    public data object F6e2m3 : DType()
    /**
     * 6-bit float with 3 exponent bits and 2 mantissa bits (MX6 format)
     */
    public data object F6e3m2 : DType()
    /**
     * 4-bit float (MX4 format)
     */
    public data object F4 : DType()
    /**
     * 8-bit float with 8 exponent bits and 0 mantissa bits
     */
    public data object F8e8m0 : DType()

    public fun rustEquals(other: DType): Boolean = this == other

    private fun kmDiscriminant(): Int =
        when (this) {
        U8 -> 0
        U32 -> 1
        I16 -> 2
        I32 -> 3
        I64 -> 4
        Bf16 -> 5
        F16 -> 6
        F32 -> 7
        F64 -> 8
        F8e4m3 -> 9
        F6e2m3 -> 10
        F6e3m2 -> 11
        F4 -> 12
        F8e8m0 -> 13
        }

    public fun toByte(): Byte = kmDiscriminant().toByte()

    public fun toUByte(): UByte = kmDiscriminant().toUByte()

    public fun toShort(): Short = kmDiscriminant().toShort()

    public fun toUShort(): UShort = kmDiscriminant().toUShort()

    public fun toInt(): Int = kmDiscriminant()

    public fun toUInt(): UInt = kmDiscriminant().toUInt()

    public fun toLong(): Long = kmDiscriminant().toLong()

    public fun toULong(): ULong = kmDiscriminant().toULong()

    /**
     * String representation for dtypes.
     */
    public fun asStr(): String =
        when (this) {
            DType.U8 -> "u8"
            DType.U32 -> "u32"
            DType.I16 -> "i16"
            DType.I32 -> "i32"
            DType.I64 -> "i64"
            DType.Bf16 -> "bf16"
            DType.F16 -> "f16"
            DType.F32 -> "f32"
            DType.F64 -> "f64"
            DType.F8e4m3 -> "f8e4m3"
            DType.F6e2m3 -> "f6e2m3"
            DType.F6e3m2 -> "f6e3m2"
            DType.F4 -> "f4"
            DType.F8e8m0 -> "f8e8m0"
        }

    /**
     * The size used by each element in bytes, i.e. 1 for `U8`, 4 for `F32`.
     */
    public fun sizeInBytes(): Int =
        when (this) {
            DType.U8 -> 1
            DType.U32 -> 4
            DType.I16 -> 2
            DType.I32 -> 4
            DType.I64 -> 8
            DType.Bf16 -> 2
            DType.F16 -> 2
            DType.F32 -> 4
            DType.F64 -> 8
            DType.F8e4m3 -> 1
            DType.F6e2m3 -> 0
            // 6 bits
            DType.F6e3m2 -> 0
            // 6 bits
            DType.F4 -> 0
            // 4 bits
            DType.F8e8m0 -> 1
        }

    public fun isInt(): Boolean =
        when (this) {
            DType.U8, DType.U32, DType.I16, DType.I32, DType.I64 -> true
            DType.Bf16, DType.F16, DType.F32, DType.F64, DType.F8e4m3, DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> false
        }

    public fun isFloat(): Boolean =
        when (this) {
            DType.U8, DType.U32, DType.I16, DType.I32, DType.I64 -> false
            DType.Bf16, DType.F16, DType.F32, DType.F64, DType.F8e4m3, DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> true
        }

    public companion object {
        public fun fromStr(s: String): RustResult<DType, DTypeParseError> =
            when (s) {
                "u8" -> RustResult.Ok<DType, DTypeParseError>(DType.U8)
                "u32" -> RustResult.Ok<DType, DTypeParseError>(DType.U32)
                "i16" -> RustResult.Ok<DType, DTypeParseError>(DType.I16)
                "i32" -> RustResult.Ok<DType, DTypeParseError>(DType.I32)
                "i64" -> RustResult.Ok<DType, DTypeParseError>(DType.I64)
                "bf16" -> RustResult.Ok<DType, DTypeParseError>(DType.Bf16)
                "f16" -> RustResult.Ok<DType, DTypeParseError>(DType.F16)
                "f32" -> RustResult.Ok<DType, DTypeParseError>(DType.F32)
                "f64" -> RustResult.Ok<DType, DTypeParseError>(DType.F64)
                "f8e4m3" -> RustResult.Ok<DType, DTypeParseError>(DType.F8e4m3)
                "f6e2m3" -> RustResult.Ok<DType, DTypeParseError>(DType.F6e2m3)
                "f6e3m2" -> RustResult.Ok<DType, DTypeParseError>(DType.F6e3m2)
                "f4" -> RustResult.Ok<DType, DTypeParseError>(DType.F4)
                "f8e8m0" -> RustResult.Ok<DType, DTypeParseError>(DType.F8e8m0)
                else -> RustResult.Err<DType, DTypeParseError>(DTypeParseError(s.toString()))
            }
    }
}

public class DTypeParseError(
    public var value: String = "",
) : Error {
    public var field0: String
        get() = value
        set(v) {
            value = v
        }

    public fun fmt(f: StringBuilder) {
        f.append("cannot parse '${this.value}' as a dtype")
    }
}

public interface WithDType<T> : NumAssign, Any, VecOps<T> {
    public val DTYPE: DType

    public fun fromF64(v: Double): T

    public fun toF64(): Double

    public fun toScalar(): Scalar

    public fun cpuStorageRef(data: List<T>): CpuStorageRef

    public fun toCpuStorageOwned(data: List<T>): CpuStorage

    public fun toCpuStorage(data: List<T>): CpuStorage = this.toCpuStorageOwned(data.toMutableList())

    public fun cpuStorageAsSlice(s: CpuStorage): Result<List<T>>

    public fun cpuStorageData(s: CpuStorage): Result<List<T>>
}

public val DTYPE: DType = DType.F16

public fun withDTypeFromF64F16(v: Double): F16 = F16.fromF64(v)

public fun F16.toF64(): Double = F16.toF64(this)

public fun F16.toScalar(): Scalar = Scalar.F16(this)

public fun withDTypeCpuStorageRefF16(data: List<F16>): CpuStorageRef = CpuStorageRef.f16(data)

public fun withDTypeToCpuStorageOwnedF16(data: List<F16>): CpuStorage = CpuStorage.f16(data)

public fun withDTypeCpuStorageDataF16(s: CpuStorage): Result<List<F16>> =
    when (s) {
        is CpuStorage.F16 -> {
            val (data) = s
            RustResult.Ok<List<F16>, Error>(data)
        }
        else -> RustResult.Err<List<F16>, Error>(Error.UnexpectedDType(expected = DType.F16, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public fun withDTypeCpuStorageAsSliceF16(s: CpuStorage): Result<List<F16>> =
    when (s) {
        is CpuStorage.F16 -> {
            val (data) = s
            RustResult.Ok<List<F16>, Error>(data)
        }
        else -> RustResult.Err<List<F16>, Error>(Error.UnexpectedDType(expected = DType.F16, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public val DTYPE1: DType = DType.Bf16

public fun withDTypeFromF64Bf16(v: Double): Bf16 = Bf16.fromF64(v)

public fun Bf16.toF64(): Double = Bf16.toF64(this)

public fun Bf16.toScalar(): Scalar = Scalar.BF16(this)

public fun withDTypeCpuStorageRefBf16(data: List<Bf16>): CpuStorageRef = CpuStorageRef.bf16(data)

public fun withDTypeToCpuStorageOwnedBf16(data: List<Bf16>): CpuStorage = CpuStorage.bf16(data)

public fun withDTypeCpuStorageDataBf16(s: CpuStorage): Result<List<Bf16>> =
    when (s) {
        is CpuStorage.Bf16 -> {
            val (data) = s
            RustResult.Ok<List<Bf16>, Error>(data)
        }
        else -> RustResult.Err<List<Bf16>, Error>(Error.UnexpectedDType(expected = DType.Bf16, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public fun withDTypeCpuStorageAsSliceBf16(s: CpuStorage): Result<List<Bf16>> =
    when (s) {
        is CpuStorage.Bf16 -> {
            val (data) = s
            RustResult.Ok<List<Bf16>, Error>(data)
        }
        else -> RustResult.Err<List<Bf16>, Error>(Error.UnexpectedDType(expected = DType.Bf16, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public val DTYPE2: DType = DType.F64

public fun withDTypeFromF64Double(v: Double): Double = { v1: Double -> v1(v1) }

public fun Double.toF64(): Double = { v: Double -> v(this) }

public fun Double.toScalar(): Scalar = Scalar.F64(this)

public fun withDTypeCpuStorageRefDouble(data: List<Double>): CpuStorageRef = CpuStorageRef.f64(data)

public fun withDTypeToCpuStorageOwnedDouble(data: List<Double>): CpuStorage = CpuStorage.f64(data)

public fun withDTypeCpuStorageDataDouble(s: CpuStorage): Result<List<Double>> =
    when (s) {
        is CpuStorage.F64 -> {
            val (data) = s
            RustResult.Ok<List<Double>, Error>(data)
        }
        else -> RustResult.Err<List<Double>, Error>(Error.UnexpectedDType(expected = DType.F64, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public fun withDTypeCpuStorageAsSliceDouble(s: CpuStorage): Result<List<Double>> =
    when (s) {
        is CpuStorage.F64 -> {
            val (data) = s
            RustResult.Ok<List<Double>, Error>(data)
        }
        else -> RustResult.Err<List<Double>, Error>(Error.UnexpectedDType(expected = DType.F64, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public val DTYPE3: DType = DType.F8e4m3

public fun withDTypeFromF64F8e4m3(v: Double): F8e4m3 = F8e4m3.fromF64(v)

public fun F8e4m3.toF64(): Double = { v: F8e4m3 -> v.toF64()(this) }

public fun F8e4m3.toScalar(): Scalar = Scalar.F8E4M3(this)

public fun withDTypeCpuStorageRefF8e4m3(data: List<F8e4m3>): CpuStorageRef = CpuStorageRef.f8e4m3(data)

public fun withDTypeToCpuStorageOwnedF8e4m3(data: List<F8e4m3>): CpuStorage = CpuStorage.f8e4m3(data)

public fun withDTypeCpuStorageDataF8e4m3(s: CpuStorage): Result<List<F8e4m3>> =
    when (s) {
        is CpuStorage.F8e4m3 -> {
            val (data) = s
            RustResult.Ok<List<F8e4m3>, Error>(data)
        }
        else -> RustResult.Err<List<F8e4m3>, Error>(Error.UnexpectedDType(expected = DType.F8e4m3, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public fun withDTypeCpuStorageAsSliceF8e4m3(s: CpuStorage): Result<List<F8e4m3>> =
    when (s) {
        is CpuStorage.F8e4m3 -> {
            val (data) = s
            RustResult.Ok<List<F8e4m3>, Error>(data)
        }
        else -> RustResult.Err<List<F8e4m3>, Error>(Error.UnexpectedDType(expected = DType.F8e4m3, got = s.dtype(), msg = "unexpected dtype").bt())
    }

public interface IntDType<T> : WithDType<T>, Bounded {
    public fun isTrue(): Boolean

    public fun asUsize(): Int
}

public fun Long.isTrue(): Boolean = this != 0L

public fun Long.asUsize(): Int = this.toInt()

public fun UInt.isTrue(): Boolean = this != 0u

public fun UInt.asUsize(): Int = this.toInt()

public fun UByte.isTrue(): Boolean = this != 0u.toUByte()

public fun UByte.asUsize(): Int = this.toInt()

public fun Short.isTrue(): Boolean = this != 0.toShort()

public fun Short.asUsize(): Int = this.toInt()

public fun Int.isTrue(): Boolean = this != 0

public fun Int.asUsize(): Int = this

public interface FloatDType<T> : WithDType<T>
