// port-lint: source op.rs
package io.github.kotlinmania.candle.op

import io.github.kotlinmania.candle.cpu.erf.erfF32
import io.github.kotlinmania.candle.cpu.erf.erfF64
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.libm.math.tanh.tanh
import io.github.kotlinmania.libm.math.tanhf.tanhf
import io.github.kotlinmania.numtraits.float.Float
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.convert.num.from
import io.github.kotlinmania.rustlang.core.intrinsics.kmCeilf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmCeilf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmCosf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmCosf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmExpf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmExpf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmFabsf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmFabsf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmFloorf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmFloorf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmLogf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmLogf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmMaxnumf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmMaxnumf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmRoundf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmRoundf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmSinf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmSinf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmSqrtf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmSqrtf64
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.num.f32.recip
import io.github.kotlinmania.rustlang.core.num.f64.recip
import io.github.kotlinmania.rustlang.core.ptr.writeBytes

// Tensor Operation Enums and Traits

public enum class CmpOp(
    public val value: UInt,
) {
    Eq(0u),
    Ne(1u),
    Le(2u),
    Ge(3u),
    Lt(4u),
    Gt(5u),
}

public enum class ReduceOp(
    public val value: UInt,
) {
    Sum(0u),
    Min(1u),
    Max(2u),
    ArgMin(3u),
    ArgMax(4u);

    public fun name(): String =
        when (this) {
            ReduceOp.ArgMax -> "argmax"
            ReduceOp.ArgMin -> "argmin"
            ReduceOp.Min -> "min"
            ReduceOp.Max -> "max"
            ReduceOp.Sum -> "sum"
        }
}

// These ops return the same type as their input type.
public enum class BinaryOp(
    public val value: UInt,
) {
    Add(0u),
    Mul(1u),
    Sub(2u),
    Div(3u),
    Maximum(4u),
    Minimum(5u),
}

// Unary ops with no argument
public enum class UnaryOp(
    public val value: UInt,
) {
    Exp(0u),
    Log(1u),
    Sin(2u),
    Cos(3u),
    Abs(4u),
    Neg(5u),
    Recip(6u),
    Sqr(7u),
    Sqrt(8u),
    Gelu(9u),
    GeluErf(10u),
    Erf(11u),
    Relu(12u),
    Silu(13u),
    Tanh(14u),
    Floor(15u),
    Ceil(16u),
    Round(17u),
    Sign(18u),
}

public sealed class Op {
    public data class Binary(public var field0: Tensor, public var field1: Tensor, public var field2: BinaryOp) : Op()
    public data class Unary(public var field0: Tensor, public var field1: UnaryOp) : Op()
    public data class Cmp(public var field0: Tensor, public var field1: CmpOp) : Op()
    // The third argument is the reduced shape with `keepdim = true`.
    public data class Reduce(public var field0: Tensor, public var field1: ReduceOp, public var field2: List<Int>) : Op()
    public data class Matmul(public var field0: Tensor, public var field1: Tensor) : Op()
    public data class Gather(public var field0: Tensor, public var field1: Tensor, public var field2: Int) : Op()
    public data class Scatter(public var field0: Tensor, public var field1: Tensor, public var field2: Tensor, public var field3: Int) : Op()
    public data class ScatterAdd(public var field0: Tensor, public var field1: Tensor, public var field2: Tensor, public var field3: Int) : Op()
    public data class IndexSelect(public var field0: Tensor, public var field1: Tensor, public var field2: Int) : Op()
    public data class IndexAdd(public var field0: Tensor, public var field1: Tensor, public var field2: Tensor, public var field3: Int) : Op()
    public data class WhereCond(public var field0: Tensor, public var field1: Tensor, public var field2: Tensor) : Op()
    public data class Conv1D(public var arg: Tensor, public var kernel: Tensor, public var padding: Int, public var stride: Int, public var dilation: Int) : Op()
    public data class ConvTranspose1D(public var arg: Tensor, public var kernel: Tensor, public var padding: Int, public var outputPadding: Int, public var stride: Int, public var dilation: Int) : Op()
    public data class Conv2D(public var arg: Tensor, public var kernel: Tensor, public var padding: Int, public var stride: Int, public var dilation: Int) : Op()
    public data class ConvTranspose2D(public var arg: Tensor, public var kernel: Tensor, public var padding: Int, public var outputPadding: Int, public var stride: Int, public var dilation: Int) : Op()
    public data class AvgPool2D(public var arg: Tensor, public var kernelSize: Pair<Int, Int>, public var stride: Pair<Int, Int>) : Op()
    public data class MaxPool2D(public var arg: Tensor, public var kernelSize: Pair<Int, Int>, public var stride: Pair<Int, Int>) : Op()
    public data class UpsampleNearest1D(public var arg: Tensor, public var targetSize: Int) : Op()
    public data class UpsampleNearest2D(public var arg: Tensor, public var targetH: Int, public var targetW: Int) : Op()
    public data class UpsampleBilinear2D(public var arg: Tensor, public var targetH: Int, public var targetW: Int, public var alignCorners: Boolean) : Op()
    public data class Cat(public var field0: List<Tensor>, public var field1: Int) : Op()
    // add is currently unused.
    public data class Affine(public var arg: Tensor, public var mul: Double, public var add: Double) : Op()
    public data class ToDType(public var value: Tensor) : Op()
    public data class Copy(public var value: Tensor) : Op()
    public data class Broadcast(public var value: Tensor) : Op()
    public data class Narrow(public var field0: Tensor, public var field1: Int, public var field2: Int, public var field3: Int) : Op()
    public data class SliceScatter0(public var field0: Tensor, public var field1: Tensor, public var field2: Int) : Op()
    public data class Reshape(public var value: Tensor) : Op()
    public data class ToDevice(public var value: Tensor) : Op()
    public data class Transpose(public var field0: Tensor, public var field1: Int, public var field2: Int) : Op()
    public data class Permute(public var field0: Tensor, public var field1: List<Int>) : Op()
    public data class Elu(public var field0: Tensor, public var field1: Double) : Op()
    public data class Powf(public var field0: Tensor, public var field1: Double) : Op()
    public data class CustomOp1(public var field0: Tensor, public var field1: io.github.kotlinmania.candle.customop.CustomOp1) : Op()
    public data class CustomOp2(public var field0: Tensor, public var field1: Tensor, public var field2: io.github.kotlinmania.candle.customop.CustomOp2) : Op()
    public data class CustomOp3(public var field0: Tensor, public var field1: Tensor, public var field2: Tensor, public var field3: io.github.kotlinmania.candle.customop.CustomOp3) : Op()
}

public interface UnaryOpT<T> {
    public val NAME: String

    public val KERNEL: String

    public val V: T

    public fun bf16(v1: Bf16): Bf16

    public fun f16(v1: F16): F16

    public fun f32(v1: Float): Float

    public fun f64(v1: Double): Double

    public fun u8(v1: UByte): UByte

    public fun u32(v1: UInt): UInt

    public fun i16(v1: Short): Short

    public fun i32(v1: Int): Int

    public fun i64(v1: Long): Long

    public fun f8e4m3(v1: F8e4m3): F8e4m3

    public fun bf16Vec(xs: List<Bf16>, ys: MutableList<Bf16>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.bf16(x)
        }
    }

    public fun f16Vec(xs: List<F16>, ys: MutableList<F16>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.f16(x)
        }
    }

    public fun f32Vec(xs: List<Float>, ys: MutableList<Float>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.f32(x)
        }
    }

    public fun f64Vec(xs: List<Double>, ys: MutableList<Double>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.f64(x)
        }
    }
}

public interface BinaryOpT<T> {
    public val NAME: String

    public val KERNEL: String

    public val V: T

    public fun bf16(v1: Bf16, v2: Bf16): Bf16

    public fun f16(v1: F16, v2: F16): F16

    public fun f32(v1: Float, v2: Float): Float

    public fun f64(v1: Double, v2: Double): Double

    public fun u8(v1: UByte, v2: UByte): UByte

    public fun u32(v1: UInt, v2: UInt): UInt

    public fun i16(v1: Short, v2: Short): Short

    public fun i32(v1: Int, v2: Int): Int

    public fun i64(v1: Long, v2: Long): Long

    public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3

    public fun bf16Vec(xs1: List<Bf16>, xs2: List<Bf16>, ys: MutableList<Bf16>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.bf16(a, b)
        }
    }

    public fun f16Vec(xs1: List<F16>, xs2: List<F16>, ys: MutableList<F16>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.f16(a, b)
        }
    }

    public fun f32Vec(xs1: List<Float>, xs2: List<Float>, ys: MutableList<Float>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.f32(a, b)
        }
    }

    public fun f64Vec(xs1: List<Double>, xs2: List<Double>, ys: MutableList<Double>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.f64(a, b)
        }
    }

    public fun u8Vec(xs1: List<UByte>, xs2: List<UByte>, ys: MutableList<UByte>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.u8(a, b)
        }
    }

    public fun u32Vec(xs1: List<UInt>, xs2: List<UInt>, ys: MutableList<UInt>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.u32(a, b)
        }
    }

    public fun i16Vec(xs1: List<Short>, xs2: List<Short>, ys: MutableList<Short>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.i16(a, b)
        }
    }

    public fun i32Vec(xs1: List<Int>, xs2: List<Int>, ys: MutableList<Int>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.i32(a, b)
        }
    }

    public fun i64Vec(xs1: List<Long>, xs2: List<Long>, ys: MutableList<Long>) {
        for (i in 0 until minOf(xs1.size, xs2.size, ys.size)) {
            val a = xs1[i]
            val b = xs2[i]
            ys[i] = this.i64(a, b)
        }
    }

    public fun bf16ScalarVec(scalar: Bf16, xs: List<Bf16>, ys: MutableList<Bf16>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.bf16(x, scalar)
        }
    }

    public fun f16ScalarVec(scalar: F16, xs: List<F16>, ys: MutableList<F16>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.f16(x, scalar)
        }
    }

    public fun f32ScalarVec(scalar: Float, xs: List<Float>, ys: MutableList<Float>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.f32(x, scalar)
        }
    }

    public fun f64ScalarVec(scalar: Double, xs: List<Double>, ys: MutableList<Double>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.f64(x, scalar)
        }
    }

    public fun u8ScalarVec(scalar: UByte, xs: List<UByte>, ys: MutableList<UByte>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.u8(x, scalar)
        }
    }

    public fun u32ScalarVec(scalar: UInt, xs: List<UInt>, ys: MutableList<UInt>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.u32(x, scalar)
        }
    }

    public fun i16ScalarVec(scalar: Short, xs: List<Short>, ys: MutableList<Short>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.i16(x, scalar)
        }
    }

    public fun i32ScalarVec(scalar: Int, xs: List<Int>, ys: MutableList<Int>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.i32(x, scalar)
        }
    }

    public fun i64ScalarVec(scalar: Long, xs: List<Long>, ys: MutableList<Long>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = this.i64(x, scalar)
        }
    }
}

public class Add : BinaryOpT<Add> {
    public companion object {
        public fun typeLayout(): TypeLayout<Add> =
            object : TypeLayout<Add> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Add =
                    Add()
                override fun writeNative(addr: Long, value: Add) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Add =
                    Add()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Add) {
                }
            }

        public val NAME: String = "add"

        public val KERNEL: String = "badd"

        public val V: Add = Add()

        public fun bf16(v1: Bf16, v2: Bf16): Bf16 = { v11, v21 -> v11 + v21(v11, v21) }

        public fun f16(v1: F16, v2: F16): F16 = { v11, v21 -> v11 + v21(v11, v21) }

        public fun f32(v1: Float, v2: Float): Float = { v11, v21 -> v11 + v21(v11, v21) }

        public fun f64(v1: Double, v2: Double): Double = { v11, v21 -> v11 + v21(v11, v21) }

        public fun u8(v1: UByte, v2: UByte): UByte = { v11, v21 -> v11 + v21(v11, v21) }

        public fun u32(v1: UInt, v2: UInt): UInt = { v11, v21 -> v11 + v21(v11, v21) }

        public fun i16(v1: Short, v2: Short): Short = { v11, v21 -> v11 + v21(v11, v21) }

        public fun i32(v1: Int, v2: Int): Int = { v11, v21 -> v11 + v21(v11, v21) }

        public fun i64(v1: Long, v2: Long): Long = { v11, v21 -> v11 + v21(v11, v21) }

        public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3 = { v11, v21 -> v11 + v21(v11, v21) }

        public fun f32Vec(lhs: List<Float>, rhs: List<Float>, res: MutableList<Float>) {
            Float.vecAdd(lhs, rhs, res)
        }

        public fun f64Vec(lhs: List<Double>, rhs: List<Double>, res: MutableList<Double>) {
            Double.vecAdd(lhs, rhs, res)
        }

        public fun bf16Vec(lhs: List<Bf16>, rhs: List<Bf16>, res: MutableList<Bf16>) {
            Bf16.vecAdd(lhs, rhs, res)
        }

        public fun f16Vec(lhs: List<F16>, rhs: List<F16>, res: MutableList<F16>) {
            F16.vecAdd(lhs, rhs, res)
        }

        public fun bf16ScalarVec(scalar: Bf16, xs: List<Bf16>, ys: MutableList<Bf16>) {
            Bf16.scalarAdd(scalar, xs, ys)
        }

        public fun f16ScalarVec(scalar: F16, xs: List<F16>, ys: MutableList<F16>) {
            F16.scalarAdd(scalar, xs, ys)
        }

        public fun f32ScalarVec(scalar: Float, xs: List<Float>, ys: MutableList<Float>) {
            Float.scalarAdd(scalar, xs, ys)
        }

        public fun f64ScalarVec(scalar: Double, xs: List<Double>, ys: MutableList<Double>) {
            Double.scalarAdd(scalar, xs, ys)
        }
    }
}

public class Div : BinaryOpT<Div> {
    public companion object {
        public fun typeLayout(): TypeLayout<Div> =
            object : TypeLayout<Div> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Div =
                    Div()
                override fun writeNative(addr: Long, value: Div) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Div =
                    Div()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Div) {
                }
            }

        public val NAME: String = "div"

        public val KERNEL: String = "bdiv"

        public val V: Div = Div()

        public fun bf16(v1: Bf16, v2: Bf16): Bf16 = { v11, v21 -> v11 / v21(v11, v21) }

        public fun f16(v1: F16, v2: F16): F16 = { v11, v21 -> v11 / v21(v11, v21) }

        public fun f32(v1: Float, v2: Float): Float = { v11, v21 -> v11 / v21(v11, v21) }

        public fun f64(v1: Double, v2: Double): Double = { v11, v21 -> v11 / v21(v11, v21) }

        public fun u8(v1: UByte, v2: UByte): UByte = { v11, v21 -> v11 / v21(v11, v21) }

        public fun u32(v1: UInt, v2: UInt): UInt = { v11, v21 -> v11 / v21(v11, v21) }

        public fun i16(v1: Short, v2: Short): Short = { v11, v21 -> v11 / v21(v11, v21) }

        public fun i32(v1: Int, v2: Int): Int = { v11, v21 -> v11 / v21(v11, v21) }

        public fun i64(v1: Long, v2: Long): Long = { v11, v21 -> v11 / v21(v11, v21) }

        public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3 = { v11, v21 -> v11 / v21(v11, v21) }
    }
}

public class Mul : BinaryOpT<Mul> {
    public companion object {
        public fun typeLayout(): TypeLayout<Mul> =
            object : TypeLayout<Mul> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Mul =
                    Mul()
                override fun writeNative(addr: Long, value: Mul) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Mul =
                    Mul()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Mul) {
                }
            }

        public val NAME: String = "mul"

        public val KERNEL: String = "bmul"

        public val V: Mul = Mul()

        public fun bf16(v1: Bf16, v2: Bf16): Bf16 = { v11, v21 -> v11 * v21(v11, v21) }

        public fun f16(v1: F16, v2: F16): F16 = { v11, v21 -> v11 * v21(v11, v21) }

        public fun f32(v1: Float, v2: Float): Float = { v11, v21 -> v11 * v21(v11, v21) }

        public fun f64(v1: Double, v2: Double): Double = { v11, v21 -> v11 * v21(v11, v21) }

        public fun u8(v1: UByte, v2: UByte): UByte = { v11, v21 -> v11 * v21(v11, v21) }

        public fun u32(v1: UInt, v2: UInt): UInt = { v11, v21 -> v11 * v21(v11, v21) }

        public fun i16(v1: Short, v2: Short): Short = { v11, v21 -> v11 * v21(v11, v21) }

        public fun i32(v1: Int, v2: Int): Int = { v11, v21 -> v11 * v21(v11, v21) }

        public fun i64(v1: Long, v2: Long): Long = { v11, v21 -> v11 * v21(v11, v21) }

        public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3 = { v11, v21 -> v11 * v21(v11, v21) }

        public fun f32Vec(lhs: List<Float>, rhs: List<Float>, res: MutableList<Float>) {
            Float.vecMul(lhs, rhs, res)
        }

        public fun f64Vec(lhs: List<Double>, rhs: List<Double>, res: MutableList<Double>) {
            Double.vecMul(lhs, rhs, res)
        }

        public fun bf16Vec(lhs: List<Bf16>, rhs: List<Bf16>, res: MutableList<Bf16>) {
            Bf16.vecMul(lhs, rhs, res)
        }

        public fun f16Vec(lhs: List<F16>, rhs: List<F16>, res: MutableList<F16>) {
            F16.vecMul(lhs, rhs, res)
        }

        public fun bf16ScalarVec(scalar: Bf16, xs: List<Bf16>, ys: MutableList<Bf16>) {
            Bf16.scalarMul(scalar, xs, ys)
        }

        public fun f16ScalarVec(scalar: F16, xs: List<F16>, ys: MutableList<F16>) {
            F16.scalarMul(scalar, xs, ys)
        }

        public fun f32ScalarVec(scalar: Float, xs: List<Float>, ys: MutableList<Float>) {
            Float.scalarMul(scalar, xs, ys)
        }

        public fun f64ScalarVec(scalar: Double, xs: List<Double>, ys: MutableList<Double>) {
            Double.scalarMul(scalar, xs, ys)
        }
    }
}

public class Sub : BinaryOpT<Sub> {
    public companion object {
        public fun typeLayout(): TypeLayout<Sub> =
            object : TypeLayout<Sub> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Sub =
                    Sub()
                override fun writeNative(addr: Long, value: Sub) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Sub =
                    Sub()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Sub) {
                }
            }

        public val NAME: String = "sub"

        public val KERNEL: String = "bsub"

        public val V: Sub = Sub()

        public fun bf16(v1: Bf16, v2: Bf16): Bf16 = { v11, v21 -> v11 - v21(v11, v21) }

        public fun f16(v1: F16, v2: F16): F16 = { v11, v21 -> v11 - v21(v11, v21) }

        public fun f32(v1: Float, v2: Float): Float = { v11, v21 -> v11 - v21(v11, v21) }

        public fun f64(v1: Double, v2: Double): Double = { v11, v21 -> v11 - v21(v11, v21) }

        public fun u8(v1: UByte, v2: UByte): UByte = { v11, v21 -> v11 - v21(v11, v21) }

        public fun u32(v1: UInt, v2: UInt): UInt = { v11, v21 -> v11 - v21(v11, v21) }

        public fun i16(v1: Short, v2: Short): Short = { v11, v21 -> v11 - v21(v11, v21) }

        public fun i32(v1: Int, v2: Int): Int = { v11, v21 -> v11 - v21(v11, v21) }

        public fun i64(v1: Long, v2: Long): Long = { v11, v21 -> v11 - v21(v11, v21) }

        public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3 = { v11, v21 -> v11 - v21(v11, v21) }
    }
}

public class Maximum : BinaryOpT<Maximum> {
    public companion object {
        public fun typeLayout(): TypeLayout<Maximum> =
            object : TypeLayout<Maximum> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Maximum =
                    Maximum()
                override fun writeNative(addr: Long, value: Maximum) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Maximum =
                    Maximum()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Maximum) {
                }
            }

        public val NAME: String = "maximum"

        public val KERNEL: String = "bmaximum"

        public val V: Maximum = Maximum()

        public fun bf16(v1: Bf16, v2: Bf16): Bf16 =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f16(v1: F16, v2: F16): F16 =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f32(v1: Float, v2: Float): Float =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f64(v1: Double, v2: Double): Double =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun u8(v1: UByte, v2: UByte): UByte =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun u32(v1: UInt, v2: UInt): UInt =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun i16(v1: Short, v2: Short): Short =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun i32(v1: Int, v2: Int): Int =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun i64(v1: Long, v2: Long): Long =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3 =
            { v11, v21 -> if (v11 < v21) {
                v21
            } else {
                v11
            }(v11, v21) }
    }
}

public class Minimum : BinaryOpT<Minimum> {
    public companion object {
        public fun typeLayout(): TypeLayout<Minimum> =
            object : TypeLayout<Minimum> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Minimum =
                    Minimum()
                override fun writeNative(addr: Long, value: Minimum) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Minimum =
                    Minimum()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Minimum) {
                }
            }

        public val NAME: String = "minimum"

        public val KERNEL: String = "bminimum"

        public val V: Minimum = Minimum()

        public fun bf16(v1: Bf16, v2: Bf16): Bf16 =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f16(v1: F16, v2: F16): F16 =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f32(v1: Float, v2: Float): Float =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f64(v1: Double, v2: Double): Double =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun u8(v1: UByte, v2: UByte): UByte =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun u32(v1: UInt, v2: UInt): UInt =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun i16(v1: Short, v2: Short): Short =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun i32(v1: Int, v2: Int): Int =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun i64(v1: Long, v2: Long): Long =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }

        public fun f8e4m3(v1: F8e4m3, v2: F8e4m3): F8e4m3 =
            { v11, v21 -> if (v11 > v21) {
                v21
            } else {
                v11
            }(v11, v21) }
    }
}

public class Exp : UnaryOpT<Exp> {
    public companion object {
        public fun typeLayout(): TypeLayout<Exp> =
            object : TypeLayout<Exp> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Exp =
                    Exp()
                override fun writeNative(addr: Long, value: Exp) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Exp =
                    Exp()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Exp) {
                }
            }

        public val NAME: String = "exp"

        public val KERNEL: String = "uexp"

        public val V: Exp = Exp()

        public fun bf16(v: Bf16): Bf16 = v.exp()

        public fun f16(v: F16): F16 = F16.fromFloat(kmExpf32(v.toFloat()))

        public fun f32(v: Float): Float = kmExpf32(v)

        public fun f64(v: Double): Double = kmExpf64(v)

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.exp()
    }
}

public class Log : UnaryOpT<Log> {
    public companion object {
        public fun typeLayout(): TypeLayout<Log> =
            object : TypeLayout<Log> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Log =
                    Log()
                override fun writeNative(addr: Long, value: Log) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Log =
                    Log()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Log) {
                }
            }

        public val NAME: String = "log"

        public val KERNEL: String = "ulog"

        public val V: Log = Log()

        public fun bf16(v: Bf16): Bf16 = v.ln()

        public fun f16(v: F16): F16 = F16.fromFloat(kmLogf32(v.toFloat()))

        public fun f32(v: Float): Float = kmLogf32(v)

        public fun f64(v: Double): Double = kmLogf64(v)

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.ln()
    }
}

public class Sin : UnaryOpT<Sin> {
    public companion object {
        public fun typeLayout(): TypeLayout<Sin> =
            object : TypeLayout<Sin> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Sin =
                    Sin()
                override fun writeNative(addr: Long, value: Sin) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Sin =
                    Sin()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Sin) {
                }
            }

        public val NAME: String = "sin"

        public val KERNEL: String = "usin"

        public val V: Sin = Sin()

        public fun bf16(v: Bf16): Bf16 = v.sin()

        public fun f16(v: F16): F16 = F16.fromFloat(kmSinf32(v.toFloat()))

        public fun f32(v: Float): Float = kmSinf32(v)

        public fun f64(v: Double): Double = kmSinf64(v)

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.sin()
    }
}

public class Cos : UnaryOpT<Cos> {
    public companion object {
        public fun typeLayout(): TypeLayout<Cos> =
            object : TypeLayout<Cos> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Cos =
                    Cos()
                override fun writeNative(addr: Long, value: Cos) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Cos =
                    Cos()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Cos) {
                }
            }

        public val NAME: String = "cos"

        public val KERNEL: String = "ucos"

        public val V: Cos = Cos()

        public fun bf16(v: Bf16): Bf16 = v.cos()

        public fun f16(v: F16): F16 = F16.fromFloat(kmCosf32(v.toFloat()))

        public fun f32(v: Float): Float = kmCosf32(v)

        public fun f64(v: Double): Double = kmCosf64(v)

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.cos()
    }
}

public class Abs : UnaryOpT<Abs> {
    public companion object {
        public fun typeLayout(): TypeLayout<Abs> =
            object : TypeLayout<Abs> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Abs =
                    Abs()
                override fun writeNative(addr: Long, value: Abs) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Abs =
                    Abs()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Abs) {
                }
            }

        public val NAME: String = "abs"

        public val KERNEL: String = "uabs"

        public val V: Abs = Abs()

        public fun bf16(v: Bf16): Bf16 = v.abs()

        public fun f16(v: F16): F16 = F16.fromFloat(kmFabsf32(v.toFloat()))

        public fun f32(v: Float): Float = kmFabsf32(v)

        public fun f64(v: Double): Double = kmFabsf64(v)

        public fun u8(v: UByte): UByte = v

        public fun u32(v: UInt): UInt = v

        public fun i16(v: Short): Short = v.abs()

        public fun i32(v: Int): Int = v.abs()

        public fun i64(v: Long): Long = v.abs()

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.abs()
    }
}

public class Neg : UnaryOpT<Neg> {
    public companion object {
        public fun typeLayout(): TypeLayout<Neg> =
            object : TypeLayout<Neg> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Neg =
                    Neg()
                override fun writeNative(addr: Long, value: Neg) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Neg =
                    Neg()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Neg) {
                }
            }

        public val NAME: String = "neg"

        public val KERNEL: String = "uneg"

        public val V: Neg = Neg()

        public fun bf16(v: Bf16): Bf16 = -v

        public fun f16(v: F16): F16 = -v

        public fun f32(v: Float): Float = -v

        public fun f64(v: Double): Double = -v

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = -v
    }
}

public class Recip : UnaryOpT<Recip> {
    public companion object {
        public fun typeLayout(): TypeLayout<Recip> =
            object : TypeLayout<Recip> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Recip =
                    Recip()
                override fun writeNative(addr: Long, value: Recip) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Recip =
                    Recip()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Recip) {
                }
            }

        public val NAME: String = "recip"

        public val KERNEL: String = "urecip"

        public val V: Recip = Recip()

        public fun bf16(v: Bf16): Bf16 = v.recip()

        public fun f16(v: F16): F16 = F16.fromFloat(v.toFloat().recip())

        public fun f32(v: Float): Float = v.recip()

        public fun f64(v: Double): Double = v.recip()

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.recip()
    }
}

public class Sqr : UnaryOpT<Sqr> {
    public companion object {
        public fun typeLayout(): TypeLayout<Sqr> =
            object : TypeLayout<Sqr> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Sqr =
                    Sqr()
                override fun writeNative(addr: Long, value: Sqr) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Sqr =
                    Sqr()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Sqr) {
                }
            }

        public val NAME: String = "sqr"

        public val KERNEL: String = "usqr"

        public val V: Sqr = Sqr()

        public fun bf16(v: Bf16): Bf16 = v * v

        public fun f16(v: F16): F16 = v * v

        public fun f32(v: Float): Float = v * v

        public fun f64(v: Double): Double = v * v

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v * v
    }
}

public class Sqrt : UnaryOpT<Sqrt> {
    public companion object {
        public fun typeLayout(): TypeLayout<Sqrt> =
            object : TypeLayout<Sqrt> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Sqrt =
                    Sqrt()
                override fun writeNative(addr: Long, value: Sqrt) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Sqrt =
                    Sqrt()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Sqrt) {
                }
            }

        public val NAME: String = "sqrt"

        public val KERNEL: String = "usqrt"

        public val V: Sqrt = Sqrt()

        public fun bf16(v: Bf16): Bf16 = v.sqrt()

        public fun f16(v: F16): F16 = F16.fromFloat(kmSqrtf32(v.toFloat()))

        public fun f32(v: Float): Float = kmSqrtf32(v)

        public fun f64(v: Double): Double = kmSqrtf64(v)

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.sqrt()
    }
}

public class Gelu : UnaryOpT<Gelu> {
    public companion object {
        public fun typeLayout(): TypeLayout<Gelu> =
            object : TypeLayout<Gelu> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Gelu =
                    Gelu()
                override fun writeNative(addr: Long, value: Gelu) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Gelu =
                    Gelu()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Gelu) {
                }
            }

        /**
         * Tanh based approximation of the `gelu` operation
         * GeluErf is the more precise one.
         * <https://en.wikipedia.org/wiki/ActivationFunction#ComparisonOfActivationFunctions>
         */
        public val NAME: String = "gelu"

        public val V: Gelu = Gelu()

        public fun bf16(v: Bf16): Bf16 = Bf16.fromF32Const(0.5) * v * (Bf16.ONE + Bf16.tanh(Bf16.fromF32Const(SQRT_TWO_OVER_PI_F32) * v * (Bf16.ONE + Bf16.fromF32Const(0.044715) * v * v)))

        public fun f16(v: F16): F16 = F16.fromF32Const(0.5) * v * (F16.ONE + F16.fromFloat(tanhf((F16.fromF32Const(SQRT_TWO_OVER_PI_F32) * v * (F16.ONE + F16.fromF32Const(0.044715) * v * v)).toFloat())))

        public fun f32(v: Float): Float = 0.5f * v * (1.0f + tanhf(SQRT_TWO_OVER_PI_F32 * v * (1.0f + 0.044715f * v * v)))

        public fun f64(v: Double): Double = 0.5 * v * (1.0 + tanh(SQRT_TWO_OVER_PI_F64 * v * (1.0 + 0.044715 * v * v)))

        public fun u8(arg0: UByte): UByte = 0u.toUByte()

        public fun u32(arg0: UInt): UInt = 0u

        public fun i16(arg0: Short): Short = 0

        public fun i32(arg0: Int): Int = 0

        public fun i64(arg0: Long): Long = 0L

        public fun f8e4m3(v: F8e4m3): F8e4m3 = F8e4m3.fromF32(0.5) * v * (F8e4m3.ONE + F8e4m3.tanh(F8e4m3.fromF32(SQRT_TWO_OVER_PI_F32) * v * (F8e4m3.ONE + F8e4m3.fromF32(0.044715) * v * v)))

        public val KERNEL: String = "ugelu"
    }
}

public class GeluErf : UnaryOpT<GeluErf> {
    public companion object {
        public fun typeLayout(): TypeLayout<GeluErf> =
            object : TypeLayout<GeluErf> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): GeluErf =
                    GeluErf()
                override fun writeNative(addr: Long, value: GeluErf) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): GeluErf =
                    GeluErf()
                override fun writeBytes(buf: ByteArray, offset: Int, value: GeluErf) {
                }
            }

        public val NAME: String = "gelu_erf"

        public val KERNEL: String = "ugelu_erf"

        public val V: GeluErf = GeluErf()

        public fun bf16(v: Bf16): Bf16 = Bf16.fromF64(GeluErf.f64(v.toF64()))

        public fun f16(v: F16): F16 = F16.fromF64(GeluErf.f64(v.toF64()))

        public fun f32(v: Float): Float = (erfF32(v * 0.70710677f) + 1.0f) * 0.5f * v

        public fun f64(v: Double): Double = (erfF64(v * 0.7071067811865476) + 1.0) * 0.5 * v

        public fun u8(arg0: UByte): UByte = 0u.toUByte()

        public fun u32(arg0: UInt): UInt = 0u

        public fun i16(arg0: Short): Short = 0

        public fun i32(arg0: Int): Int = 0

        public fun i64(arg0: Long): Long = 0L

        public fun f8e4m3(v: F8e4m3): F8e4m3 = F8e4m3.fromF32(GeluErf.f32(v.toF32()))
    }
}

public class Erf : UnaryOpT<Erf> {
    public companion object {
        public fun typeLayout(): TypeLayout<Erf> =
            object : TypeLayout<Erf> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Erf =
                    Erf()
                override fun writeNative(addr: Long, value: Erf) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Erf =
                    Erf()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Erf) {
                }
            }

        /**
         * `erf` operation
         * <https://en.wikipedia.org/wiki/ErrorFunction>
         */
        public val NAME: String = "erf"

        public val KERNEL: String = "uerf"

        public val V: Erf = Erf()

        public fun bf16(v: Bf16): Bf16 = Bf16.fromF64(Erf.f64(v.toF64()))

        public fun f16(v: F16): F16 = F16.fromF64(Erf.f64(v.toF64()))

        public fun f32(v: Float): Float = erfF32(v)

        public fun f64(v: Double): Double = erfF64(v)

        public fun u8(arg0: UByte): UByte = 0u.toUByte()

        public fun u32(arg0: UInt): UInt = 0u

        public fun i16(arg0: Short): Short = 0

        public fun i32(arg0: Int): Int = 0

        public fun i64(arg0: Long): Long = 0L

        public fun f8e4m3(v: F8e4m3): F8e4m3 = F8e4m3.fromF64(Erf.f64(v.toF64()))
    }
}

public class Relu : UnaryOpT<Relu> {
    public companion object {
        public fun typeLayout(): TypeLayout<Relu> =
            object : TypeLayout<Relu> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Relu =
                    Relu()
                override fun writeNative(addr: Long, value: Relu) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Relu =
                    Relu()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Relu) {
                }
            }

        public val NAME: String = "relu"

        public val KERNEL: String = "urelu"

        public val V: Relu = Relu()

        public fun bf16(v: Bf16): Bf16 = v.max(Bf16.ZERO)

        public fun f16(v: F16): F16 = F16.fromFloat(kmMaxnumf32(v.toFloat(), F16.ZERO.toFloat()))

        public fun f32(v: Float): Float = kmMaxnumf32(v, 0.0f.toFloat())

        public fun f64(v: Double): Double = kmMaxnumf64(v, 0.0.toDouble())

        public fun u8(v: UByte): UByte = v

        public fun u32(v: UInt): UInt = v

        public fun i16(v: Short): Short = v.max(0)

        public fun i32(v: Int): Int = v.max(0)

        public fun i64(v: Long): Long = v.max(0L)

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.max(F8e4m3.ZERO)
    }
}

public class Silu : UnaryOpT<Silu> {
    public companion object {
        public fun typeLayout(): TypeLayout<Silu> =
            object : TypeLayout<Silu> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Silu =
                    Silu()
                override fun writeNative(addr: Long, value: Silu) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Silu =
                    Silu()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Silu) {
                }
            }

        /**
         * Silu operation
         */
        public val NAME: String = "silu"

        public val V: Silu = Silu()

        public fun bf16(v: Bf16): Bf16 = v / (Bf16.ONE + (-v).exp())

        public fun f16(v: F16): F16 = v / (F16.ONE + F16.fromFloat(kmExpf32((-v).toFloat())))

        public fun f32(v: Float): Float = v / (1.0f + kmExpf32((-v)))

        public fun f64(v: Double): Double = v / (1.0 + kmExpf64((-v)))

        public fun u8(arg0: UByte): UByte = 0u.toUByte()

        public fun u32(arg0: UInt): UInt = 0u

        public fun i16(arg0: Short): Short = 0

        public fun i32(arg0: Int): Int = 0

        public fun i64(arg0: Long): Long = 0L

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v / (F8e4m3.ONE + (-v).exp())

        public val KERNEL: String = "usilu"
    }
}

public class Tanh : UnaryOpT<Tanh> {
    public companion object {
        public fun typeLayout(): TypeLayout<Tanh> =
            object : TypeLayout<Tanh> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Tanh =
                    Tanh()
                override fun writeNative(addr: Long, value: Tanh) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Tanh =
                    Tanh()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Tanh) {
                }
            }

        public val NAME: String = "tanh"

        public val KERNEL: String = "utanh"

        public val V: Tanh = Tanh()

        public fun bf16(v: Bf16): Bf16 = v.tanh()

        public fun f16(v: F16): F16 = F16.fromFloat(tanhf(v.toFloat()))

        public fun f32(v: Float): Float = tanhf(v)

        public fun f64(v: Double): Double = tanh(v)

        public fun u8(arg0: UByte): UByte {
            error("no unary function for u8")
        }

        public fun u32(arg0: UInt): UInt {
            error("no unary function for u32")
        }

        public fun i16(arg0: Short): Short {
            error("no unary function for i16")
        }

        public fun i32(arg0: Int): Int {
            error("no unary function for i32")
        }

        public fun i64(arg0: Long): Long {
            error("no unary function for i64")
        }

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.tanh()
    }
}

public class Floor : UnaryOpT<Floor> {
    public companion object {
        public fun typeLayout(): TypeLayout<Floor> =
            object : TypeLayout<Floor> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Floor =
                    Floor()
                override fun writeNative(addr: Long, value: Floor) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Floor =
                    Floor()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Floor) {
                }
            }

        public val NAME: String = "floor"

        public val KERNEL: String = "ufloor"

        public val V: Floor = Floor()

        public fun bf16(v: Bf16): Bf16 = v.floor()

        public fun f16(v: F16): F16 = F16.fromFloat(kmFloorf32(v.toFloat()))

        public fun f32(v: Float): Float = kmFloorf32(v)

        public fun f64(v: Double): Double = kmFloorf64(v)

        public fun u8(v: UByte): UByte = v

        public fun u32(v: UInt): UInt = v

        public fun i16(v: Short): Short = v

        public fun i32(v: Int): Int = v

        public fun i64(v: Long): Long = v

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.floor()
    }
}

public class Ceil : UnaryOpT<Ceil> {
    public companion object {
        public fun typeLayout(): TypeLayout<Ceil> =
            object : TypeLayout<Ceil> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Ceil =
                    Ceil()
                override fun writeNative(addr: Long, value: Ceil) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Ceil =
                    Ceil()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Ceil) {
                }
            }

        public val NAME: String = "ceil"

        public val KERNEL: String = "uceil"

        public val V: Ceil = Ceil()

        public fun bf16(v: Bf16): Bf16 = v.ceil()

        public fun f16(v: F16): F16 = F16.fromFloat(kmCeilf32(v.toFloat()))

        public fun f32(v: Float): Float = kmCeilf32(v)

        public fun f64(v: Double): Double = kmCeilf64(v)

        public fun u8(v: UByte): UByte = v

        public fun u32(v: UInt): UInt = v

        public fun i16(v: Short): Short = v

        public fun i32(v: Int): Int = v

        public fun i64(v: Long): Long = v

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.ceil()
    }
}

public class Round : UnaryOpT<Round> {
    public companion object {
        public fun typeLayout(): TypeLayout<Round> =
            object : TypeLayout<Round> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Round =
                    Round()
                override fun writeNative(addr: Long, value: Round) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Round =
                    Round()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Round) {
                }
            }

        public val NAME: String = "round"

        public val KERNEL: String = "uround"

        public val V: Round = Round()

        public fun bf16(v: Bf16): Bf16 = v.round()

        public fun f16(v: F16): F16 = F16.fromFloat(kmRoundf32(v.toFloat()))

        public fun f32(v: Float): Float = kmRoundf32(v)

        public fun f64(v: Double): Double = kmRoundf64(v)

        public fun u8(v: UByte): UByte = v

        public fun u32(v: UInt): UInt = v

        public fun i16(v: Short): Short = v

        public fun i32(v: Int): Int = v

        public fun i64(v: Long): Long = v

        public fun f8e4m3(v: F8e4m3): F8e4m3 = v.round()
    }
}

public class Sign : UnaryOpT<Sign> {
    public companion object {
        public fun typeLayout(): TypeLayout<Sign> =
            object : TypeLayout<Sign> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Sign =
                    Sign()
                override fun writeNative(addr: Long, value: Sign) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Sign =
                    Sign()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Sign) {
                }
            }

        public val NAME: String = "sign"

        public val KERNEL: String = "usign"

        public val V: Sign = Sign()

        public fun bf16(v: Bf16): Bf16 = Bf16.from((if (v > Bf16.ZERO) 1 else 0).toByte()) - Bf16.from((if (v < Bf16.ZERO) 1 else 0).toByte())

        public fun f16(v: F16): F16 = F16.from((if (v > F16.ZERO) 1 else 0).toByte()) - F16.from((if (v < F16.ZERO) 1 else 0).toByte())

        public fun f32(v: Float): Float = Float.from(v > 0.0f) - Float.from(v < 0.0f)

        public fun f64(v: Double): Double = Double.from(v > 0.0) - Double.from(v < 0.0)

        public fun u8(v: UByte): UByte = minOf(1u.toUByte(), v)

        public fun u32(v: UInt): UInt = minOf(1u, v)

        public fun i16(v: Short): Short = (if (v > 0.toShort()) 1 else 0).toShort() - (if (v < 0.toShort()) 1 else 0).toShort()

        public fun i32(v: Int): Int = (if (v > 0) 1 else 0) - (if (v < 0) 1 else 0)

        public fun i64(v: Long): Long = (if (v > 0L) 1L else 0L) - (if (v < 0L) 1L else 0L)

        public fun f8e4m3(v: F8e4m3): F8e4m3 =
            if (v > F8e4m3.ZERO) {
                F8e4m3.ONE
            } else if (v < F8e4m3.ZERO) {
                -F8e4m3.ONE
            } else {
                F8e4m3.ZERO
            }
    }
}

// Hardcode the value for sqrt(2/pi)
// https://github.com/huggingface/candle/issues/1982
public val SQRT_TWO_OVER_PI_F32: Float = 0.79788456080286535587989211986876373f

public val SQRT_TWO_OVER_PI_F64: Double = 0.79788456080286535587989211986876373

/**
 * `BackpropOp` is a wrapper around `Option<Op>`. The main goal is to ensure that dependencies are
 * properly checked when creating a new value
 */
public data class BackpropOp(
    public var value: Op? = null,
) {
    public var field0: Op?
        get() = value
        set(v) {
            value = v
        }

    public fun isNone(): Boolean = this.value == null

    public fun deref(): Op? = this.value

    public companion object {
        public fun none(): BackpropOp = BackpropOp(null)

        public fun new1(arg: Tensor, f: (Tensor) -> Op): BackpropOp {
            val op =
                if (arg.trackOp()) {
                    f(arg.clone())
                } else {
                    null
                }
            return BackpropOp(op)
        }

        public fun new2(arg1: Tensor, arg2: Tensor, f: (Tensor, Tensor) -> Op): BackpropOp {
            val op =
                if (arg1.trackOp() || arg2.trackOp()) {
                    f(arg1.clone(), arg2.clone())
                } else {
                    null
                }
            return BackpropOp(op)
        }

        public fun new3(arg1: Tensor, arg2: Tensor, arg3: Tensor, f: (Tensor, Tensor, Tensor) -> Op): BackpropOp {
            val op =
                if (arg1.trackOp() || arg2.trackOp() || arg3.trackOp()) {
                    f(arg1.clone(), arg2.clone(), arg3.clone())
                } else {
                    null
                }
            return BackpropOp(op)
        }

        public fun new(args: List<Tensor>, f: (List<Tensor>) -> Op): BackpropOp {
            val op =
                if (args.any({ arg -> arg.asRef().trackOp() })) {
                    val args1: List<Tensor> = args.map({ arg -> arg.asRef().clone() }).toMutableList()
                    f(args1)
                } else {
                    null
                }
            return BackpropOp(op)
        }
    }
}
