// port-lint: source scalar.rs
package io.github.kotlinmania.candle.scalar

import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// TensorScalar Enum and Trait

public sealed class Scalar {
    public data class U8(public var value: UByte) : Scalar()
    public data class U32(public var value: UInt) : Scalar()
    public data class I16(public var value: Short) : Scalar()
    public data class I32(public var value: Int) : Scalar()
    public data class I64(public var value: Long) : Scalar()
    public data class Bf16(public var value: Bf16) : Scalar()
    public data class F16(public var value: F16) : Scalar()
    public data class F32(public var value: Float) : Scalar()
    public data class F64(public var value: Double) : Scalar()
    public data class F8e4m3(public var value: F8e4m3) : Scalar()

    public fun rustEquals(other: Scalar): Boolean = this == other

    public fun dtype(): DType =
        when (this) {
            is Scalar.U8 -> DType.U8
            is Scalar.U32 -> DType.U32
            is Scalar.I16 -> DType.I16
            is Scalar.I32 -> DType.I32
            is Scalar.I64 -> DType.I64
            is Scalar.Bf16 -> DType.Bf16
            is Scalar.F16 -> DType.F16
            is Scalar.F32 -> DType.F32
            is Scalar.F64 -> DType.F64
            is Scalar.F8e4m3 -> DType.F8e4m3
        }

    public fun toF64(): Double =
        when (this) {
            is Scalar.U8 -> {
                val (v) = this as Scalar.U8
                v.toDouble()
            }
            is Scalar.U32 -> {
                val (v1) = this as Scalar.U32
                v1.toDouble()
            }
            is Scalar.I16 -> {
                val (v2) = this as Scalar.I16
                v2.toDouble()
            }
            is Scalar.I32 -> {
                val (v3) = this as Scalar.I32
                v3.toDouble()
            }
            is Scalar.I64 -> {
                val (v4) = this as Scalar.I64
                v4.toDouble()
            }
            is Scalar.Bf16 -> {
                val (v5) = this as Scalar.Bf16
                v5.toF64()
            }
            is Scalar.F16 -> {
                val (v6) = this as Scalar.F16
                v6.toF64()
            }
            is Scalar.F32 -> {
                val (v7) = this as Scalar.F32
                v7.toDouble()
            }
            is Scalar.F64 -> {
                val (v8) = this as Scalar.F64
                v8
            }
            is Scalar.F8e4m3 -> {
                val (v9) = this as Scalar.F8e4m3
                v9.toF64()
            }
        }

    public companion object {
        public fun zero(dtype: DType): Scalar =
            when (dtype) {
                DType.U8 -> Scalar.U8(0)
                DType.U32 -> Scalar.U32(0)
                DType.I16 -> Scalar.I16(0)
                DType.I32 -> Scalar.I32(0)
                DType.I64 -> Scalar.I64(0)
                DType.Bf16 -> Scalar.Bf16(Bf16.ZERO)
                DType.F16 -> Scalar.F16(F16.ZERO)
                DType.F32 -> Scalar.F32(0.0)
                DType.F64 -> Scalar.F64(0.0)
                DType.F8e4m3 -> Scalar.F8e4m3(F8e4m3.ZERO)
                DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    error("Cannot create zero scalar for dummy type $dtype")
                }
            }

        public fun one(dtype: DType): Scalar =
            when (dtype) {
                DType.U8 -> Scalar.U8(1)
                DType.U32 -> Scalar.U32(1)
                DType.I16 -> Scalar.I16(1)
                DType.I32 -> Scalar.I32(1)
                DType.I64 -> Scalar.I64(1)
                DType.Bf16 -> Scalar.Bf16(Bf16.ONE)
                DType.F16 -> Scalar.F16(F16.ONE)
                DType.F32 -> Scalar.F32(1.0)
                DType.F64 -> Scalar.F64(1.0)
                DType.F8e4m3 -> Scalar.F8e4m3(F8e4m3.ONE)
                DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    error("Cannot create one scalar for dummy type $dtype")
                }
            }
    }
}

public fun <T : WithDType<T>> fromScalar(value: T): Scalar = value.toScalar()

public sealed class TensorScalar {
    public data class Tensor(public var value: io.github.kotlinmania.candle.tensor.Tensor) : TensorScalar()
    public data class Scalar(public var value: io.github.kotlinmania.candle.tensor.Tensor) : TensorScalar()
}

public interface TensorOrScalar {
    public fun toTensorScalar(): Result<TensorScalar>
}

public fun Tensor.toTensorScalar(): Result<TensorScalar> = RustResult.Ok(TensorScalar.Tensor(this.clone()))

public fun <T : WithDType<T>> T.toTensorScalar(): Result<TensorScalar> {
    val scalar = when (val tryResult = Tensor.new(this, Device.Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    return RustResult.Ok(TensorScalar.Scalar(scalar))
}
