// port-lint: source cpu/kernels.rs
package io.github.kotlinmania.candle.cpu.kernels

import io.github.kotlinmania.candle.cpu.vecAddBf16
import io.github.kotlinmania.candle.cpu.vecAddF16
import io.github.kotlinmania.candle.cpu.vecDotBf16
import io.github.kotlinmania.candle.cpu.vecDotF16
import io.github.kotlinmania.candle.cpu.vecDotF32
import io.github.kotlinmania.candle.cpu.vecMulBf16
import io.github.kotlinmania.candle.cpu.vecScalarAddBf16
import io.github.kotlinmania.candle.cpu.vecScalarAddF16
import io.github.kotlinmania.candle.cpu.vecSum
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.half.f16.fromF32
import io.github.kotlinmania.numtraits.NumAssign
import io.github.kotlinmania.rayon.scope
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.intrinsics.kmMaxnumf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmMaxnumf64
import io.github.kotlinmania.rustlang.core.intrinsics.kmMinnumf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmMinnumf64
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr

public interface VecOps<T> : NumAssign {
    public fun min(rhs: T): T

    public fun max(rhs: T): T

    /**
     * Element-wise addition of two slices into a third.
     */
    public fun vecAdd(lhs: List<T>, rhs: List<T>, res: MutableList<T>) {
        for (i in 0 until minOf(lhs.size, rhs.size, res.size)) {
            val a = lhs[i]
            val b = rhs[i]
            res[i] = a + b
        }
    }

    public fun vecMul(lhs: List<T>, rhs: List<T>, res: MutableList<T>) {
        for (i in 0 until minOf(lhs.size, rhs.size, res.size)) {
            val a = lhs[i]
            val b = rhs[i]
            res[i] = a * b
        }
    }

    public fun scalarMul(scalar: T, xs: List<T>, ys: MutableList<T>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = x * scalar
        }
    }

    /**
     * Add a broadcast scalar to every element of a slice: `ys[i] = xs[i] + scalar`.
     */
    public fun scalarAdd(scalar: T, xs: List<T>, ys: MutableList<T>) {
        for (i in 0 until minOf(xs.size, ys.size)) {
            val x = xs[i]
            ys[i] = x + scalar
        }
    }

    /**
     * Dot-product of two vectors.
     *
     * # Safety
     *
     * The length of `lhs` and `rhs` have to be at least `len`. `res` has to point to a valid
     * element.
     */
    public fun vecDot(lhs: ConstPtr, rhs: ConstPtr, res: MutPtr, len: Int)

    /**
     * Sum of all elements in a vector.
     *
     * # Safety
     *
     * The length of `xs` must be at least `len`. `res` has to point to a valid
     * element.
     */
    public fun vecReduceSum(xs: ConstPtr, res: MutPtr, len: Int)

    /**
     * Maximum element in a non-empty vector.
     *
     * # Safety
     *
     * The length of `xs` must be at least `len` and positive. `res` has to point to a valid
     * element.
     */
    public fun vecReduceMax(xs: ConstPtr, res: MutPtr, len: Int) {
        val res1 = res
        (UnresolvedTypeLayout<T>()).writeNative((res1).rawAddress, (UnresolvedTypeLayout<T>()).readNative((xs).rawAddress))
        for (i in 1 until len) {
            (UnresolvedTypeLayout<T>()).writeNative((res1).rawAddress, (UnresolvedTypeLayout<T>()).readNative((res1).rawAddress).max((UnresolvedTypeLayout<T>()).readNative((xs.add(i.toInt(), UnresolvedTypeLayout<T>())).rawAddress)))
        }
    }

    /**
     * Minimum element in a non-empty vector.
     *
     * # Safety
     *
     * The length of `xs` must be at least `len` and positive. `res` has to point to a valid
     * element.
     */
    public fun vecReduceMin(xs: ConstPtr, res: MutPtr, len: Int) {
        val res1 = res
        (UnresolvedTypeLayout<T>()).writeNative((res1).rawAddress, (UnresolvedTypeLayout<T>()).readNative((xs).rawAddress))
        for (i in 1 until len) {
            (UnresolvedTypeLayout<T>()).writeNative((res1).rawAddress, (UnresolvedTypeLayout<T>()).readNative((res1).rawAddress).min((UnresolvedTypeLayout<T>()).readNative((xs.add(i.toInt(), UnresolvedTypeLayout<T>())).rawAddress)))
        }
    }
}

public fun Float.min(other: Float): Float = kmMinnumf32(this, other)

public fun Float.max(other: Float): Float = kmMaxnumf32(this, other)

public fun vecOpsVecAddFloat(lhs: List<Float>, rhs: List<Float>, res: MutableList<Float>) {
    for (i in 0 until minOf(lhs.size, rhs.size, res.size)) {
        val a = lhs[i]
        val b = rhs[i]
        res[i] = a + b
    }
}

public fun vecOpsVecDotFloat(lhs: ConstPtr, rhs: ConstPtr, res: MutPtr, len: Int) {
    vecDotF32(lhs, rhs, res, len)
}

public fun vecOpsVecReduceSumFloat(xs: ConstPtr, res: MutPtr, len: Int) {
    vecSum(xs, res, len)
}

public fun F16.min(other: F16): F16 = F16.fromFloat(kmMinnumf32(this.toFloat(), other.toFloat()))

public fun F16.max(other: F16): F16 = F16.fromFloat(kmMaxnumf32(this.toFloat(), other.toFloat()))

public fun vecOpsVecAddF16(lhs: List<F16>, rhs: List<F16>, res: MutableList<F16>) {
    vecAddF16(lhs.asPtr(), rhs.asPtr(), res.asMutPtr(), lhs.size)
}

public fun vecOpsScalarAddF16(scalar: F16, xs: List<F16>, ys: MutableList<F16>) {
    vecScalarAddF16(scalar, xs.asPtr(), ys.asMutPtr(), xs.size)
}

public fun vecOpsVecDotF16(lhs: ConstPtr, rhs: ConstPtr, res: MutPtr, len: Int) {
    val res1 = res
    val resF32 = 0.0f
    vecDotF16(lhs, rhs, resF32, len)
    (PrimitiveLayouts.F16_LAYOUT).writeNative((res1).rawAddress, fromF32(resF32))
}

public fun Double.min(other: Double): Double = kmMinnumf64(this, other)

public fun Double.max(other: Double): Double = kmMaxnumf64(this, other)

public fun vecOpsVecAddDouble(lhs: List<Double>, rhs: List<Double>, res: MutableList<Double>) {
    for (i in 0 until minOf(lhs.size, rhs.size, res.size)) {
        val a = lhs[i]
        val b = rhs[i]
        res[i] = a + b
    }
}

public fun Bf16.min(other: Bf16): Bf16 = Bf16.min(this, other)

public fun Bf16.max(other: Bf16): Bf16 = Bf16.max(this, other)

public fun vecOpsVecAddBf16(lhs: List<Bf16>, rhs: List<Bf16>, res: MutableList<Bf16>) {
    vecAddBf16(lhs.asPtr(), rhs.asPtr(), res.asMutPtr(), lhs.size)
}

public fun vecOpsVecMulBf16(lhs: List<Bf16>, rhs: List<Bf16>, res: MutableList<Bf16>) {
    vecMulBf16(lhs.asPtr(), rhs.asPtr(), res.asMutPtr(), lhs.size)
}

public fun vecOpsScalarAddBf16(scalar: Bf16, xs: List<Bf16>, ys: MutableList<Bf16>) {
    vecScalarAddBf16(scalar, xs.asPtr(), ys.asMutPtr(), xs.size)
}

public fun vecOpsVecDotBf16(lhs: ConstPtr, rhs: ConstPtr, res: MutPtr, len: Int) {
    val res1 = res
    val resF32 = 0.0f
    vecDotBf16(lhs, rhs, resF32, len)
    (UnresolvedTypeLayout<Bf16>()).writeNative((res1).rawAddress, io.github.kotlinmania.half.bf16.fromF32(resF32))
}

public fun UByte.min(other: UByte): UByte = minOf(this, other)

public fun UByte.max(other: UByte): UByte = maxOf(this, other)

public fun UInt.min(other: UInt): UInt = minOf(this, other)

public fun UInt.max(other: UInt): UInt = maxOf(this, other)

public fun Short.min(other: Short): Short = minOf(this, other)

public fun Short.max(other: Short): Short = maxOf(this, other)

public fun Int.min(other: Int): Int = minOf(this, other)

public fun Int.max(other: Int): Int = maxOf(this, other)

public fun Long.min(other: Long): Long = minOf(this, other)

public fun Long.max(other: Long): Long = maxOf(this, other)

public fun F8e4m3.min(other: F8e4m3): F8e4m3 = F8e4m3.min(this, other)

public fun F8e4m3.max(other: F8e4m3): F8e4m3 = F8e4m3.max(this, other)

public fun parForEach(nThreads: Int, func: (Int) -> Unit) {
    if (nThreads == 1) {
        func(0)
    } else {
        scope({ s ->
            for (threadIdx in 0 until nThreads) {
                val func1 = func
                s.spawn({ func1(threadIdx) })
            }
        })
    }
}

public fun parRange(lo: Int, up: Int, nThreads: Int, func: (Int) -> Unit) {
    if (nThreads == 1) {
        for (i in lo until up) {
            func(i)
        }
    } else {
        scope({ s ->
            for (threadIdx in 0 until nThreads) {
                val func1 = func
                s.spawn({
                    for (i1 in (threadIdx until up).stepBy(nThreads)) {
                        func1(i1)
                    }
                })
            }
        })
    }
}
