// port-lint: source convert.rs
package io.github.kotlinmania.candle.convert

import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Implement conversion traits for tensors

public fun <T : WithDType<T>> tryFromVecT(tensor: Tensor): Result<List<T>, Error> = tensor.toVec1<T>()

public fun <T : WithDType<T>> tryFromVecVecT(tensor: Tensor): Result<List<List<T>>, Error> = tensor.toVec2<T>()

public fun <T : WithDType<T>> tryFromVecVecVecT(tensor: Tensor): Result<List<List<List<T>>>, Error> = tensor.toVec3<T>()

public fun <T : WithDType<T>> tryFromTensor(v: List<T>): Result<Tensor, Error> = Tensor.fromSlice(v, v.size, Device.Cpu)

public fun Double.Companion.tryFrom(tensor: Tensor): Result<Double, Error> = tensor.toScalar<Double>()

public fun tryFromTensor(v: Double): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun Float.Companion.tryFrom(tensor: Tensor): Result<Float, Error> = tensor.toScalar<Float>()

public fun tryFromTensor(v: Float): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun F16.Companion.tryFrom(tensor: Tensor): Result<F16, Error> = tensor.toScalar<F16>()

public fun tryFromTensor(v: F16): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun tryFromBf16(tensor: Tensor): Result<Bf16, Error> = tensor.toScalar<Bf16>()

public fun tryFromTensor(v: Bf16): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun Long.Companion.tryFrom(tensor: Tensor): Result<Long, Error> = tensor.toScalar<Long>()

public fun tryFromTensor(v: Long): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun Int.Companion.tryFrom(tensor: Tensor): Result<Int, Error> = tensor.toScalar<Int>()

public fun tryFromTensor(v: Int): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun Short.Companion.tryFrom(tensor: Tensor): Result<Short, Error> = tensor.toScalar<Short>()

public fun tryFromTensor(v: Short): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun UInt.Companion.tryFrom(tensor: Tensor): Result<UInt, Error> = tensor.toScalar<UInt>()

public fun tryFromTensor(v: UInt): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun UByte.Companion.tryFrom(tensor: Tensor): Result<UByte, Error> = tensor.toScalar<UByte>()

public fun tryFromTensor(v: UByte): Result<Tensor, Error> = Tensor.new(v, Device.Cpu)

public fun <W : Write<W>> Tensor.writeBytes(f: W): Result<Unit> {
    val vs = when (val tryResult = this.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    when (this.dtype()) {
        DType.Bf16 -> {
            val vs1 = when (val tryResult = vs.toVec1<Bf16>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            for (v in vs1.reinterpretCast()) {
                when (val tryResult = f.writeU16<LittleEndian>(v)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.F16 -> {
            val vs2 = when (val tryResult = vs.toVec1<F16>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            for (v1 in vs2.reinterpretCast()) {
                when (val tryResult = f.writeU16<LittleEndian>(v1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.F32 -> {
            // Note: Avoid using a buffer when data is already on the CPU.
            for (v2 in when (val tryResult = vs.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
                when (val tryResult = f.writeF32<LittleEndian>(v2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.F64 -> {
            for (v3 in when (val tryResult = vs.toVec1<Double>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
                when (val tryResult = f.writeF64<LittleEndian>(v3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.U32 -> {
            for (v4 in when (val tryResult = vs.toVec1<UInt>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
                when (val tryResult = f.writeU32<LittleEndian>(v4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.I16 -> {
            for (v5 in when (val tryResult = vs.toVec1<Short>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
                when (val tryResult = f.writeI16<LittleEndian>(v5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.I32 -> {
            for (v6 in when (val tryResult = vs.toVec1<Int>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
                when (val tryResult = f.writeI32<LittleEndian>(v6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.I64 -> {
            for (v7 in when (val tryResult = vs.toVec1<Long>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }) {
                when (val tryResult = f.writeI64<LittleEndian>(v7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.U8 -> {
            val vs3 = when (val tryResult = vs.toVec1<UByte>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            when (val tryResult = f.writeAll(vs3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        }
        DType.F8e4m3 -> {
            val vs4 = when (val tryResult = vs.toVec1<F8e4m3>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            for (v8 in vs4) {
                when (val tryResult = f.writeU8(v8.toBits())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
            return RustResult.Err<Unit, Error>(Error.UnsupportedDTypeForOp(this.dtype(), "write_bytes").bt())
        }
    }
    return RustResult.Ok<Unit, Error>(Unit)
}
