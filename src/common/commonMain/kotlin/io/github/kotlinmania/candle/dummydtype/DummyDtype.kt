// port-lint: source dummy_dtype.rs
package io.github.kotlinmania.candle.dummydtype

import io.github.kotlinmania.candle.cpu.kernels.VecOps
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.cpubackend.CpuStorageRef
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.scalar.Scalar
import io.github.kotlinmania.numtraits.Num
import io.github.kotlinmania.numtraits.identities.One
import io.github.kotlinmania.numtraits.identities.Zero
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ops.arith.AddAssign
import io.github.kotlinmania.rustlang.core.ops.arith.DivAssign
import io.github.kotlinmania.rustlang.core.ops.arith.MulAssign
import io.github.kotlinmania.rustlang.core.ops.arith.Rem
import io.github.kotlinmania.rustlang.core.ops.arith.RemAssign
import io.github.kotlinmania.rustlang.core.ops.arith.SubAssign
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Dummy data types for experimental/future float formats
//
// These are Note types for experimental floating-point formats
// that are defined in the safetensors spec but not yet fully implemented.

/**
 * 6-bit float with 2 exponent bits and 3 mantissa bits (MX6 format)
 * This is a dummy type.
 */
public class F6e2m3 : WithDType<F6e2m3>, AddAssign<F6e2m3>, SubAssign<F6e2m3>, MulAssign<F6e2m3>, DivAssign<F6e2m3>, RemAssign<F6e2m3>, Add<F6e2m3>, Sub<F6e2m3>, Mul<F6e2m3>, Div<F6e2m3>, Rem<F6e2m3, F6e2m3>, Zero, One, Num, VecOps<F6e2m3> {
    public fun clone(): F6e2m3 = F6e2m3()

    public override fun toF64(): Double {
        error(("F6E2M3").toString() + " is a dummy type and cannot be converted")
    }

    public override fun toScalar(): Scalar {
        error(("F6E2M3").toString() + " is a dummy type and cannot be converted to scalar")
    }

    public fun addAssign(other: F6e2m3) {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public fun subAssign(other: F6e2m3) {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public fun mulAssign(other: F6e2m3) {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public fun divAssign(other: F6e2m3) {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public fun remAssign(other: F6e2m3) {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override fun add(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override fun sub(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override fun mul(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun div(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun rem(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public fun isZero(): Boolean {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override fun min(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    public override fun max(other: F6e2m3): F6e2m3 {
        error(("F6E2M3").toString() + " is a dummy type and does not support operations")
    }

    // Display implementations
    public fun fmt(f: StringBuilder) {
        f.append("F6E2M3")
    }

    public companion object {
        public fun typeLayout(): TypeLayout<F6e2m3> =
            object : TypeLayout<F6e2m3> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): F6e2m3 =
                    F6e2m3()
                override fun writeNative(addr: Long, value: F6e2m3) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): F6e2m3 =
                    F6e2m3()
                override fun writeBytes(buf: ByteArray, offset: Int, value: F6e2m3) {
                }
            }

        public val DTYPE: DType = DType.F6e2m3

        public fun fromF64(v: Double): F6e2m3 {
            error(("F6E2M3").toString() + " is a dummy type and cannot be constructed")
        }

        public fun cpuStorageRef(data: List<F6e2m3>): CpuStorageRef {
            error(("F6E2M3").toString() + " is a dummy type and does not support storage")
        }

        public fun toCpuStorageOwned(data: List<F6e2m3>): CpuStorage {
            error(("F6E2M3").toString() + " is a dummy type and does not support storage")
        }

        public fun cpuStorageData(s: CpuStorage): Result<List<F6e2m3>> = RustResult.Err(Error.UnsupportedDTypeForOp(DType.F6e2m3, "cpu_storage_data").bt())

        public fun cpuStorageAsSlice(s: CpuStorage): Result<List<F6e2m3>> = RustResult.Err<List<F6e2m3>, Error>(Error.UnsupportedDTypeForOp(DType.F6e2m3, "cpu_storage_as_slice").bt())

        public fun zero(): F6e2m3 {
            error(("F6E2M3").toString() + " is a dummy type and does not support operations")
        }

        public fun one(): F6e2m3 {
            error(("F6E2M3").toString() + " is a dummy type and does not support operations")
        }

        public fun fromStrRadix(str: String, radix: UInt): RustResult<F6e2m3, ParseFloatError> {
            error(("F6E2M3").toString() + " is a dummy type and does not support parsing")
        }
    }
}

/**
 * 6-bit float with 3 exponent bits and 2 mantissa bits (MX6 format)
 * This is a dummy type.
 */
public class F6e3m2 : WithDType<F6e3m2>, AddAssign<F6e3m2>, SubAssign<F6e3m2>, MulAssign<F6e3m2>, DivAssign<F6e3m2>, RemAssign<F6e3m2>, Add<F6e3m2>, Sub<F6e3m2>, Mul<F6e3m2>, Div<F6e3m2>, Rem<F6e3m2, F6e3m2>, Zero, One, Num, VecOps<F6e3m2> {
    public fun clone(): F6e3m2 = F6e3m2()

    public override fun toF64(): Double {
        error(("F6E3M2").toString() + " is a dummy type and cannot be converted")
    }

    public override fun toScalar(): Scalar {
        error(("F6E3M2").toString() + " is a dummy type and cannot be converted to scalar")
    }

    public fun addAssign(other: F6e3m2) {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public fun subAssign(other: F6e3m2) {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public fun mulAssign(other: F6e3m2) {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public fun divAssign(other: F6e3m2) {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public fun remAssign(other: F6e3m2) {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override fun add(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override fun sub(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override fun mul(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun div(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun rem(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public fun isZero(): Boolean {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override fun min(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public override fun max(other: F6e3m2): F6e3m2 {
        error(("F6E3M2").toString() + " is a dummy type and does not support operations")
    }

    public fun fmt(f: StringBuilder) {
        f.append("F6E3M2")
    }

    public companion object {
        public fun typeLayout(): TypeLayout<F6e3m2> =
            object : TypeLayout<F6e3m2> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): F6e3m2 =
                    F6e3m2()
                override fun writeNative(addr: Long, value: F6e3m2) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): F6e3m2 =
                    F6e3m2()
                override fun writeBytes(buf: ByteArray, offset: Int, value: F6e3m2) {
                }
            }

        public val DTYPE: DType = DType.F6e3m2

        public fun fromF64(v: Double): F6e3m2 {
            error(("F6E3M2").toString() + " is a dummy type and cannot be constructed")
        }

        public fun cpuStorageRef(data: List<F6e3m2>): CpuStorageRef {
            error(("F6E3M2").toString() + " is a dummy type and does not support storage")
        }

        public fun toCpuStorageOwned(data: List<F6e3m2>): CpuStorage {
            error(("F6E3M2").toString() + " is a dummy type and does not support storage")
        }

        public fun cpuStorageData(s: CpuStorage): Result<List<F6e3m2>> = RustResult.Err<List<F6e3m2>, Error>(Error.UnsupportedDTypeForOp(DType.F6e3m2, "cpu_storage_data").bt())

        public fun cpuStorageAsSlice(s: CpuStorage): Result<List<F6e3m2>> = RustResult.Err<List<F6e3m2>, Error>(Error.UnsupportedDTypeForOp(DType.F6e3m2, "cpu_storage_as_slice").bt())

        public fun zero(): F6e3m2 {
            error(("F6E3M2").toString() + " is a dummy type and does not support operations")
        }

        public fun one(): F6e3m2 {
            error(("F6E3M2").toString() + " is a dummy type and does not support operations")
        }

        public fun fromStrRadix(str: String, radix: UInt): RustResult<F6e3m2, ParseFloatError> {
            error(("F6E3M2").toString() + " is a dummy type and does not support parsing")
        }
    }
}

/**
 * 4-bit float (MX4 format)
 * This is a dummy type.
 */
public class F4 : WithDType<F4>, AddAssign<F4>, SubAssign<F4>, MulAssign<F4>, DivAssign<F4>, RemAssign<F4>, Add<F4>, Sub<F4>, Mul<F4>, Div<F4>, Rem<F4, F4>, Zero, One, Num, VecOps<F4> {
    public fun clone(): F4 = F4()

    public override fun toF64(): Double {
        error(("F4").toString() + " is a dummy type and cannot be converted")
    }

    public override fun toScalar(): Scalar {
        error(("F4").toString() + " is a dummy type and cannot be converted to scalar")
    }

    public fun addAssign(other: F4) {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public fun subAssign(other: F4) {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public fun mulAssign(other: F4) {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public fun divAssign(other: F4) {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public fun remAssign(other: F4) {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override fun add(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override fun sub(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override fun mul(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun div(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun rem(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public fun isZero(): Boolean {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override fun min(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public override fun max(other: F4): F4 {
        error(("F4").toString() + " is a dummy type and does not support operations")
    }

    public fun fmt(f: StringBuilder) {
        f.append("F4")
    }

    public companion object {
        public fun typeLayout(): TypeLayout<F4> =
            object : TypeLayout<F4> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): F4 =
                    F4()
                override fun writeNative(addr: Long, value: F4) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): F4 =
                    F4()
                override fun writeBytes(buf: ByteArray, offset: Int, value: F4) {
                }
            }

        public val DTYPE: DType = DType.F4

        public fun fromF64(v: Double): F4 {
            error(("F4").toString() + " is a dummy type and cannot be constructed")
        }

        public fun cpuStorageRef(data: List<F4>): CpuStorageRef {
            error(("F4").toString() + " is a dummy type and does not support storage")
        }

        public fun toCpuStorageOwned(data: List<F4>): CpuStorage {
            error(("F4").toString() + " is a dummy type and does not support storage")
        }

        public fun cpuStorageData(s: CpuStorage): Result<List<F4>> = RustResult.Err<List<F4>, Error>(Error.UnsupportedDTypeForOp(DType.F4, "cpu_storage_data").bt())

        public fun cpuStorageAsSlice(s: CpuStorage): Result<List<F4>> = RustResult.Err<List<F4>, Error>(Error.UnsupportedDTypeForOp(DType.F4, "cpu_storage_as_slice").bt())

        public fun zero(): F4 {
            error(("F4").toString() + " is a dummy type and does not support operations")
        }

        public fun one(): F4 {
            error(("F4").toString() + " is a dummy type and does not support operations")
        }

        public fun fromStrRadix(str: String, radix: UInt): RustResult<F4, ParseFloatError> {
            error(("F4").toString() + " is a dummy type and does not support parsing")
        }
    }
}

/**
 * 8-bit float with 8 exponent bits and 0 mantissa bits
 * This is a dummy type.
 */
public class F8e8m0 : WithDType<F8e8m0>, AddAssign<F8e8m0>, SubAssign<F8e8m0>, MulAssign<F8e8m0>, DivAssign<F8e8m0>, RemAssign<F8e8m0>, Add<F8e8m0>, Sub<F8e8m0>, Mul<F8e8m0>, Div<F8e8m0>, Rem<F8e8m0, F8e8m0>, Zero, One, Num, VecOps<F8e8m0> {
    public fun clone(): F8e8m0 = F8e8m0()

    public override fun toF64(): Double {
        error(("F8E8M0").toString() + " is a dummy type and cannot be converted")
    }

    public override fun toScalar(): Scalar {
        error(("F8E8M0").toString() + " is a dummy type and cannot be converted to scalar")
    }

    public fun addAssign(other: F8e8m0) {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public fun subAssign(other: F8e8m0) {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public fun mulAssign(other: F8e8m0) {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public fun divAssign(other: F8e8m0) {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public fun remAssign(other: F8e8m0) {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override fun add(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override fun sub(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override fun mul(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun div(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override operator fun rem(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public fun isZero(): Boolean {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override fun min(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public override fun max(other: F8e8m0): F8e8m0 {
        error(("F8E8M0").toString() + " is a dummy type and does not support operations")
    }

    public fun fmt(f: StringBuilder) {
        f.append("F8E8M0")
    }

    public companion object {
        public fun typeLayout(): TypeLayout<F8e8m0> =
            object : TypeLayout<F8e8m0> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): F8e8m0 =
                    F8e8m0()
                override fun writeNative(addr: Long, value: F8e8m0) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): F8e8m0 =
                    F8e8m0()
                override fun writeBytes(buf: ByteArray, offset: Int, value: F8e8m0) {
                }
            }

        public val DTYPE: DType = DType.F8e8m0

        public fun fromF64(v: Double): F8e8m0 {
            error(("F8E8M0").toString() + " is a dummy type and cannot be constructed")
        }

        public fun cpuStorageRef(data: List<F8e8m0>): CpuStorageRef {
            error(("F8E8M0").toString() + " is a dummy type and does not support storage")
        }

        public fun toCpuStorageOwned(data: List<F8e8m0>): CpuStorage {
            error(("F8E8M0").toString() + " is a dummy type and does not support storage")
        }

        public fun cpuStorageData(s: CpuStorage): Result<List<F8e8m0>> = RustResult.Err<List<F8e8m0>, Error>(Error.UnsupportedDTypeForOp(DType.F8e8m0, "cpu_storage_data").bt())

        public fun cpuStorageAsSlice(s: CpuStorage): Result<List<F8e8m0>> = RustResult.Err<List<F8e8m0>, Error>(Error.UnsupportedDTypeForOp(DType.F8e8m0, "cpu_storage_as_slice").bt())

        public fun zero(): F8e8m0 {
            error(("F8E8M0").toString() + " is a dummy type and does not support operations")
        }

        public fun one(): F8e8m0 {
            error(("F8E8M0").toString() + " is a dummy type and does not support operations")
        }

        public fun fromStrRadix(str: String, radix: UInt): RustResult<F8e8m0, ParseFloatError> {
            error(("F8E8M0").toString() + " is a dummy type and does not support parsing")
        }
    }
}
