// port-lint: tests tests/custom_op_tests.rs
package io.github.kotlinmania.candle.customoptests

import io.github.kotlinmania.candle.CpuStorage
import io.github.kotlinmania.candle.CustomOp1
import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.InplaceOp1
import io.github.kotlinmania.candle.InplaceOp2
import io.github.kotlinmania.candle.InplaceOp3
import io.github.kotlinmania.candle.Layout
import io.github.kotlinmania.candle.Result
import io.github.kotlinmania.candle.Shape
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.candle.Var
import io.github.kotlinmania.candle.bail
import io.github.kotlinmania.candle.mapDtype
import io.github.kotlinmania.candle.testutils.toVec1Round
import io.github.kotlinmania.rustlang.core.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public fun <T : io.github.kotlinmania.numtraits.float.Float> fwd(v: T, alpha: Double, fromTFn: (Double) -> T, nanTFn: () -> T, oneTFn: () -> T): T =
    if (v.isSignPositive()) {
        v
    } else {
        val alpha1 = fromTFn(alpha).unwrapOr(nanTFn())
        (v.exp() - oneTFn()) * alpha1
    }

public class Elu(
    public var alpha: Double = 0.0,
) : CustomOp1, InplaceOp1 {
    public fun name(): String = "elu"

    public fun cpuFwd(s: CpuStorage, l: Layout): Result<Pair<CpuStorage, Shape>> {
        val storage = mapDtype("elu", s, { s1 -> cpubackend.unaryMap(s1, l, { v -> fwd(v, this.alpha) }) }, listOf(F8E4M3, BF16, F16, F32, F64))
        return RustResult.Ok(Pair(storage, l.shape().clone()))
    }

    public fun nameInplaceOp1(): String = "elu"

    public fun cpuFwdInplaceOp1(s: CpuStorage, l: Layout): Result<Unit> {
        val alpha = this.alpha
        when (s) {
            is CpuStorage.F8e4m3 -> {
                val (s1) = s
                s1.iterMut().forEach({ v -> v = fwd(v, alpha) })
            }
            is CpuStorage.Bf16 -> {
                val (s2) = s
                s2.iterMut().forEach({ v -> v = fwd(v, alpha) })
            }
            is CpuStorage.F16 -> {
                val (s3) = s
                s3.iterMut().forEach({ v -> v = fwd(v, alpha) })
            }
            is CpuStorage.F32 -> {
                val (s4) = s
                s4.iterMut().forEach({ v -> v = fwd(v, alpha) })
            }
            is CpuStorage.F64 -> {
                val (s5) = s
                s5.iterMut().forEach({ v -> v = fwd(v, alpha) })
            }
            else -> bail("unsupported dtype for inplace elu")
        }
        return RustResult.Ok(Unit)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<Elu> =
            object : TypeLayout<Elu> {
                override val alignBytes: Long = 8L
                override val sizeBytes: Long = 8L
                override fun readNative(addr: Long): Elu =
                    Elu(
                        (PrimitiveLayouts.F64).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: Elu) {
                    (PrimitiveLayouts.F64).writeNative(addr, value.alpha)
                }
                override fun readBytes(buf: ByteArray, offset: Int): Elu =
                    Elu(
                        (PrimitiveLayouts.F64).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: Elu) {
                    (PrimitiveLayouts.F64).writeBytes(buf, offset, value.alpha)
                }
            }
    }
}

// Define a similar struct as Elu but with backward support.
public fun <T : io.github.kotlinmania.numtraits.float.Float> bwd(v: T, alpha: Double, fromTFn: (Double) -> T, oneTFn: () -> T, nanTFn: () -> T): T =
    if (v.isSignPositive()) {
        oneTFn()
    } else {
        val alpha1 = fromTFn(alpha).unwrapOr(nanTFn())
        v.exp() * alpha1
    }

public class EluBackward(
    public var alpha: Double = 0.0,
) : CustomOp1 {
    public fun name(): String = "elu-bwd"

    public fun cpuFwd(s: CpuStorage, l: Layout): Result<Pair<CpuStorage, Shape>> {
        val storage = mapDtype("elu-bwd", s, { s1 -> cpubackend.unaryMap(s1, l, { v -> bwd(v, this.alpha) }) }, listOf(F8E4M3, BF16, F16, F32, F64))
        return RustResult.Ok(Pair(storage, l.shape().clone()))
    }

    public companion object {
        public fun typeLayout(): TypeLayout<EluBackward> =
            object : TypeLayout<EluBackward> {
                override val alignBytes: Long = 8L
                override val sizeBytes: Long = 8L
                override fun readNative(addr: Long): EluBackward =
                    EluBackward(
                        (PrimitiveLayouts.F64).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: EluBackward) {
                    (PrimitiveLayouts.F64).writeNative(addr, value.alpha)
                }
                override fun readBytes(buf: ByteArray, offset: Int): EluBackward =
                    EluBackward(
                        (PrimitiveLayouts.F64).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: EluBackward) {
                    (PrimitiveLayouts.F64).writeBytes(buf, offset, value.alpha)
                }
            }
    }
}

public class EluWithBackward(
    public var value: Elu = Elu(),
) : CustomOp1 {
    public var field0: Elu
        get() = value
        set(v) {
            value = v
        }

    public fun name(): String = "elu"

    public fun cpuFwd(s: CpuStorage, l: Layout): Result<Pair<CpuStorage, Shape>> = this.value.cpuFwd(s, l)

    public fun bwd(arg: Tensor, res: Tensor, gradRes: Tensor): Result<Tensor?> {
        val alpha = this.value.alpha
        val bwd = when (val tryResult = arg.applyOp1(EluBackward(alpha = alpha))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(when (val tryResult = gradRes.mul(bwd)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    }

    public companion object {
        public fun typeLayout(): TypeLayout<EluWithBackward> =
            object : TypeLayout<EluWithBackward> {
                override val alignBytes: Long = 8L
                override val sizeBytes: Long = 8L
                override fun readNative(addr: Long): EluWithBackward =
                    EluWithBackward(
                        (Elu.typeLayout()).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: EluWithBackward) {
                    (Elu.typeLayout()).writeNative(addr, value.value)
                }
                override fun readBytes(buf: ByteArray, offset: Int): EluWithBackward =
                    EluWithBackward(
                        (Elu.typeLayout()).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: EluWithBackward) {
                    (Elu.typeLayout()).writeBytes(buf, offset, value.value)
                }
            }

        public fun new(alpha: Double): EluWithBackward = EluWithBackward(Elu(alpha = alpha))
    }
}

public class InplaceAdd : InplaceOp2, InplaceOp3 {
    public fun name(): String = "inplace-add"

    public fun cpuFwd(s1: CpuStorage, l1: Layout, s2: CpuStorage, l2: Layout): Result<Unit> {
        val elems = l1.shape().elemCount()
        val start1 = l1.startOffset()
        val start2 = l2.startOffset()
        val (d1, d2) = Pair(s1, s2) ?: bail("unsupported dtype for inplace-add")
        val rhs: List<Float> = ((d2).subList(start2, start2 + elems)).toMutableList()
        for ((v, r) in (((d1).subList(start1, start1 + elems)).zip(rhs))) {
            v += r
        }
        return RustResult.Ok(Unit)
    }

    public fun nameInplaceOp3(): String = "inplace-add3"

    public fun cpuFwd(arg0: CpuStorage, arg1: Layout, arg2: CpuStorage, arg3: Layout, arg4: CpuStorage, arg5: Layout): Result<Unit> = RustResult.Ok(Unit)

    public companion object {
        public fun typeLayout(): TypeLayout<InplaceAdd> =
            object : TypeLayout<InplaceAdd> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): InplaceAdd =
                    InplaceAdd()
                override fun writeNative(addr: Long, value: InplaceAdd) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): InplaceAdd =
                    InplaceAdd()
                override fun writeBytes(buf: ByteArray, offset: Int, value: InplaceAdd) {
                }
            }
    }
}

public class CustomOpTestsTests {
    @kotlin.test.Test
    public fun customOp1NoBackward(): Result<Unit> {
        val cpu = Device.Cpu
        val t = when (val tryResult = when (val tryResult = Tensor.arange(0u, 12u, cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val t1 = when (val tryResult = (t - 5.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val eluT = when (val tryResult = t1.applyOp1NoBwd(Elu(alpha = 1.0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = toVec1Round(eluT, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.9933, -0.9817, -0.9502, -0.8647, -0.6321, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun customOp1WithBackward(): Result<Unit> {
        val cpu = Device.Cpu
        val t = when (val tryResult = Var.new(listOf(-2.0f, 0.0f, 2.0f), cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val eluT = when (val tryResult = t.applyOp1(EluWithBackward.new(2.0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = toVec1Round(eluT, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-1.7293, 0.0, 2.0))
        val grads = when (val tryResult = eluT.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val gradX = grads.get(t)!!
        check(when (val tryResult = toVec1Round(gradX, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.2707, 1.0, 1.0))
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun inplaceOp1(): Result<Unit> {
        val cpu = Device.Cpu
        val t = when (val tryResult = when (val tryResult = Tensor.arange(0u, 12u, cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val t1 = when (val tryResult = (t - 5.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = t1.inplaceOp1(Elu(alpha = 1.0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = toVec1Round(t1, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.9933, -0.9817, -0.9502, -0.8647, -0.6321, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun inplaceOpSharedStorageErrorsInsteadOfDeadlocking(): Result<Unit> {
        val cpu = Device.Cpu
        val t = when (val tryResult = Tensor.fromVec(mutableListOf(1.0f, 2.0, 3.0, 4.0), 4, cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val dst = when (val tryResult = t.narrow(0, 0, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val src = when (val tryResult = t.narrow(0, 2, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val res = dst.inplaceOp2(src, InplaceAdd())
        check(res.isErr()) { "shared-storage inplace_op2 must error" }
        val res1 = dst.inplaceOp3(src, src, InplaceAdd())
        res1.expectErr("shared-storage inplace_op3 must error")
        // Distinct storages keep working.
        val a = when (val tryResult = Tensor.fromVec(mutableListOf(1.0f, 2.0), 2, cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val b = when (val tryResult = Tensor.fromVec(mutableListOf(10.0f, 20.0), 2, cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = a.inplaceOp2(b, InplaceAdd())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = a.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(11.0, 22.0))
        return RustResult.Ok(Unit)
    }
}
