// port-lint: source quantized/k_quants.rs
@file:OptIn(ExperimentalUnsignedTypes::class)

package io.github.kotlinmania.candle.quantized.kquants

import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.cpu.features.get
import io.github.kotlinmania.candle.cpu.vecDotBf16
import io.github.kotlinmania.candle.cpu.vecDotF16
import io.github.kotlinmania.candle.cpu.vecDotF32
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.candle.quantized.avx.vecDotQ2kQ8k
import io.github.kotlinmania.candle.quantized.avx.vecDotQ3kQ8k
import io.github.kotlinmania.candle.quantized.avx.vecDotQ40Q80
import io.github.kotlinmania.candle.quantized.avx.vecDotQ4kQ8k
import io.github.kotlinmania.candle.quantized.avx.vecDotQ5kQ8k
import io.github.kotlinmania.candle.quantized.avx.vecDotQ6kQ8k
import io.github.kotlinmania.candle.quantized.avx.vecDotQ80Q80
import io.github.kotlinmania.candle.quantized.avx.vecDotQ8kQ8k
import io.github.kotlinmania.candle.quantized.neon.quantizeQ80
import io.github.kotlinmania.candle.quantized.neon.quantizeRowQ8k
import io.github.kotlinmania.candle.quantized.neon.vecDot4Q4kQ8k
import io.github.kotlinmania.candle.quantized.neon.vecDot4Q6kQ8k
import io.github.kotlinmania.candle.quantized.neon.vecDot4Q80Q80
import io.github.kotlinmania.candle.quantized.neon.vecDot8Q4kQ8k
import io.github.kotlinmania.candle.quantized.repack.BlockQ4Kx8
import io.github.kotlinmania.candle.quantized.utils.getScaleMinK4
import io.github.kotlinmania.candle.quantized.utils.groupForDequantization
import io.github.kotlinmania.candle.quantized.utils.groupForQuantization
import io.github.kotlinmania.candle.quantized.utils.makeQ3Quants
import io.github.kotlinmania.candle.quantized.utils.makeQkx1Quants
import io.github.kotlinmania.candle.quantized.utils.makeQkx3Quants
import io.github.kotlinmania.candle.quantized.utils.makeQpQuants
import io.github.kotlinmania.candle.quantized.utils.makeQxQuants
import io.github.kotlinmania.candle.quantized.utils.nearestInt
import io.github.kotlinmania.candle.utils.barrierPool
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.cell.RefCell
import io.github.kotlinmania.rustlang.core.cmp.clamp
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.intrinsics.kmFabsf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmMaxnumf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmMinnumf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmRoundf32
import io.github.kotlinmania.rustlang.core.intrinsics.kmSqrtf32
import io.github.kotlinmania.rustlang.core.mem.AddressableArrayLocal
import io.github.kotlinmania.rustlang.core.mem.PrimitiveArrayLayouts
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.alignUpBytes
import io.github.kotlinmania.rustlang.core.mem.linearMutSliceView
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.maybeuninit.MaybeUninit
import io.github.kotlinmania.rustlang.core.mem.mutPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.num.divCeil
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.len
import io.github.kotlinmania.rustlang.core.ptr.copyNonoverlapping
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.len
import io.github.kotlinmania.rustlang.core.ptr.mutptr.writeBytes
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.slice.chunks
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import kotlin.experimental.and
import kotlin.experimental.inv
import kotlin.experimental.or
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public fun hasAvx2Fma(): Boolean {
    val features = get()
    return features.avx2 && features.fma
}

// Default to QK_K 256 rather than 64.
public val QK_K: Int = 256

public val K_SCALE_SIZE: Int = 12

public val QK4_0: Int = 32

public val QK4_1: Int = 32

public val QK5_0: Int = 32

public val QK5_1: Int = 32

public val QK8_0: Int = 32

public val QK8_1: Int = 32

public interface GgmlType<T, VecDotType> {
    public val DTYPE: GgmlDType

    public val BLCK_SIZE: Int

    public val DIRECT_COPY: Boolean
        get() = false

    public fun zeros(): T = MaybeUninit.zeroed(UnresolvedTypeLayout<T>()).assumeInit()

    public fun toFloat(xs: List<T>, ys: MutableList<Float>)

    public fun fromFloat(xs: List<Float>, ys: MutableList<T>)

    public fun fromFloatImatrix(xs: List<Float>, ys: MutableList<T>, imatrixWeights: List<Float>, nPerRow: Int) {
        error("`from_float_imatrix` is unimplemented for ${T.DTYPE}")
    }

    public fun directCopy(xs: List<Float>, ys: MutableList<T>) {}

    /**
     * Dot product used as a building block for quantized matmul.
     * n is the number of elements to be considered.
     */
    public fun vecDot(n: Int, xs: List<T>, ys: List<VecDotType>): Float

    /**
     * Two dot products sharing one LHS load: returns (dot(xs0,ys), dot(xs1,ys)).
     * Can be overriden with optimized kernel
     */
    public fun vecDot2(n: Int, xs0: List<T>, xs1: List<T>, ys: List<VecDotType>): Pair<Float, Float> = Pair(this.vecDot(n, xs0, ys), this.vecDot(n, xs1, ys))

    /**
     * Four dot products sharing one LHS load: returns (dot(xs0,ys),..dot(xs3,ys)).
     * Can be overriden with optimized kernel
     */
    public fun vecDot4(n: Int, xs0: List<T>, xs1: List<T>, xs2: List<T>, xs3: List<T>, ys: List<VecDotType>): List<Any?> {
        val (d0, d1) = this.vecDot2(n, xs0, xs1, ys)
        val (d2, d3) = this.vecDot2(n, xs2, xs3, ys)
        return listOf(d0, d1, d2, d3)
    }

    /**
     * Generic implementation of the dot product without simd optimizations.
     */
    public fun vecDotUnopt(n: Int, xs: List<T>, ys: List<VecDotType>): Float
}

public class BlockQ40(
    public var d: F16 = F16(),
    public var qs: UByteArray = UByteArray(QK4_0 / 2),
) : GgmlType<BlockQ40, BlockQ80> {
    public fun clone(): BlockQ40 = BlockQ40(d, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ40> =
            object : TypeLayout<BlockQ40> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((2L + ((QK4_0 / 2).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ40 =
                    BlockQ40(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveArrayLayouts.uByteArray((QK4_0 / 2).toInt())).readNative(addr + 2L),
                    )
                override fun writeNative(addr: Long, value: BlockQ40) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.uByteArray((QK4_0 / 2).toInt())).writeNative(addr + 2L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ40 =
                    BlockQ40(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.uByteArray((QK4_0 / 2).toInt())).readBytes(buf, offset + 2),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ40) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.uByteArray((QK4_0 / 2).toInt())).writeBytes(buf, offset + 2, value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q40

        public val BLCK_SIZE: Int = QK4_0

        // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1525
        public fun toFloat(xs: List<BlockQ40>, ys: MutableList<Float>) {
            val k = ys.size
            val qk = BlockQ40.BLCK_SIZE
            check(k.isMultipleOf(qk)) { "dequantize_row_q4_0: $k is not divisible by $qk" }
            val nb = k / qk
            for (i in 0 until nb) {
                val d = xs[i].d.toF32()
                for (j in 0 until (qk / 2)) {
                    val x0 = (xs[i].qs[j] and 0x0Fu.toUByte()).toShort() - 8
                    val x1 = ((xs[i].qs[j].toUInt() shr 4).toUByte()).toShort() - 8
                    ys[i * qk + j] = (x0.toFloat()) * d
                    ys[i * qk + j + qk / 2] = (x1.toFloat()) * d
                }
            }
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ40>) {
            // quantizeRowQ40
            val qk = BlockQ40.BLCK_SIZE
            val k = xs.size
            check(k.isMultipleOf(qk)) { "$k is not divisible by $qk" }
            check(ys.size == k / qk)
            for ((i, ys1) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                var amax = 0.0f
                var max = 0.0f
                val xs1 = ((xs).subList(i * qk, (i + 1) * qk))
                for (x in xs1.iter()) {
                    if (amax < x.abs()) {
                        amax = x.abs()
                        max = x
                    }
                }
                val d = max / -8.0
                val id =
                    if (d != 0.0f) {
                        1.0 / d
                    } else {
                        0.0
                    }
                ys1.d = F16.fromF32(d)
                for ((j, q) in ys1.qs.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                    val x0 = xs1[j] * id
                    val x1 = xs1[qk / 2 + j] * id
                    val xi0 = minOf(15, (x0 + 8.5).toUByte())
                    val xi1 = minOf(15, (x1 + 8.5).toUByte())
                    q = xi0 or (xi1 shl 4)
                }
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/b5ffb2849d23afe73647f68eec7b68187af09be6/ggml.c#L2361C10-L2361C122
        public fun vecDot(n: Int, xs: List<BlockQ40>, ys: List<BlockQ80>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ40Q80(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ40Q80(n, xs, ys)
            return io.github.kotlinmania.candle.quantized.simd128.vecDotQ40Q80(n, xs, ys)
            return BlockQ40.vecDotUnopt(n, xs, ys)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ40>, ys: List<BlockQ80>): Float {
            check(n.isMultipleOf(QK8_0)) { "vec_dot_q4_0_q8_0: $n is not divisible by $qk80" }
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                var sumI = 0
                for (j in 0 until QK8_0 / 2) {
                    val v0 = (xs1.qs[j] and 0x0F).toInt() - 8
                    val v1 = (xs1.qs[j] shr 4).toInt() - 8
                    sumI += v0 * ys1.qs[j].toInt() + v1 * ys1.qs[j + QK8_0 / 2].toInt()
                }
                sumf += sumI.toFloat() * F16.toF32(xs1.d) * F16.toF32(ys1.d)
            }
            return sumf
        }
    }
}

public class BlockQ41(
    public var d: F16 = F16(),
    public var m: F16 = F16(),
    public var qs: UByteArray = UByteArray(QK4_1 / 2),
) : GgmlType<BlockQ41, BlockQ81> {
    public fun clone(): BlockQ41 = BlockQ41(d, m, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ41> =
            object : TypeLayout<BlockQ41> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((4L + ((QK4_1 / 2).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ41 =
                    BlockQ41(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + 2L),
                        (PrimitiveArrayLayouts.uByteArray((QK4_1 / 2).toInt())).readNative(addr + 4L),
                    )
                override fun writeNative(addr: Long, value: BlockQ41) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + 2L, value.m)
                    (PrimitiveArrayLayouts.uByteArray((QK4_1 / 2).toInt())).writeNative(addr + 4L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ41 =
                    BlockQ41(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + 2),
                        (PrimitiveArrayLayouts.uByteArray((QK4_1 / 2).toInt())).readBytes(buf, offset + 4),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ41) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + 2, value.m)
                    (PrimitiveArrayLayouts.uByteArray((QK4_1 / 2).toInt())).writeBytes(buf, offset + 4, value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q41

        public val BLCK_SIZE: Int = QK4_1

        public fun vecDot(n: Int, xs: List<BlockQ41>, ys: List<BlockQ81>): Float = BlockQ41.vecDotUnopt(n, xs, ys)

        public fun vecDotUnopt(n: Int, xs: List<BlockQ41>, ys: List<BlockQ81>): Float {
            // ggmlVecDotQ41Q81
            val qk = QK8_1
            check(n.isMultipleOf(qk)) { "vec_dot_q4_1_q8_1: $n is not divisible by $qk" }
            check((n / qk).isMultipleOf(2)) { "vec_dot_q4_1_q8_1: $n, nb is not divisible by 2" }
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                var sumi = 0
                for (j in 0 until qk / 2) {
                    val v0 = xs1.qs[j].toInt() and 0x0F
                    val v1 = xs1.qs[j].toInt() shr 4
                    sumi += (v0 * ys1.qs[j].toInt()) + (v1 * ys1.qs[j + qk / 2].toInt())
                }
                sumf += sumi.toFloat() * F16.toF32(xs1.d) * F16.toF32(ys1.d) + F16.toF32(xs1.m) * F16.toF32(ys1.s)
            }
            return sumf
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ41>) {
            // quantizeRowQ41
            val qk = BlockQ41.BLCK_SIZE
            check(ys.size * qk == xs.size)
            for ((i, ys1) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                val xs1 = ((xs).subList(i * qk, (i + 1) * qk))
                var min = Float.POSITIVE_INFINITY
                var max = Float.NEGATIVE_INFINITY
                for (x in xs1.iter()) {
                    min = kmMinnumf32(x, min)
                    max = kmMaxnumf32(x, max)
                }
                val d = (max - min) / ((1 shl 4) - 1).toFloat()
                val id =
                    if (d != 0.0f) {
                        1.0f / d
                    } else {
                        0.0
                    }
                ys1.d = F16.fromF32(d)
                ys1.m = F16.fromF32(min)
                for ((j, q) in ys1.qs.iterMut().take(qk / 2).mapIndexed { index, item -> Pair(index, item) }) {
                    val x0 = (xs1[j] - min) * id
                    val x1 = (xs1[qk / 2 + j] - min) * id
                    val xi0 = minOf(15, (x0 + 0.5f).toUByte())
                    val xi1 = minOf(15, (x1 + 0.5f).toUByte())
                    q = xi0 or (xi1 shl 4)
                }
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1545
        public fun toFloat(xs: List<BlockQ41>, ys: MutableList<Float>) {
            val k = ys.size
            check(k.isMultipleOf(QK4_1)) { "dequantize_row_q4_1: $k is not divisible by $qk41" }
            val nb = k / QK4_1
            for (i in 0 until nb) {
                val d = xs[i].d.toF32()
                val m = xs[i].m.toF32()
                for (j in 0 until (QK4_1 / 2)) {
                    val x0 = xs[i].qs[j] and 0x0Fu.toUByte()
                    val x1 = (xs[i].qs[j].toUInt() shr 4).toUByte()
                    ys[i * QK4_1 + j] = (x0.toFloat()) * d + m
                    ys[i * QK4_1 + j + QK4_1 / 2] = (x1.toFloat()) * d + m
                }
            }
        }
    }
}

public class BlockQ50(
    public var d: F16 = F16(),
    public var qh: UByteArray = UByteArray(4),
    public var qs: UByteArray = UByteArray(QK5_0 / 2),
) : GgmlType<BlockQ50, BlockQ80> {
    public fun clone(): BlockQ50 = BlockQ50(d, qh, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ50> =
            object : TypeLayout<BlockQ50> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((6L + ((QK5_0 / 2).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ50 =
                    BlockQ50(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveArrayLayouts.uByteArray(4)).readNative(addr + 2L),
                        (PrimitiveArrayLayouts.uByteArray((QK5_0 / 2).toInt())).readNative(addr + 6L),
                    )
                override fun writeNative(addr: Long, value: BlockQ50) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.uByteArray(4)).writeNative(addr + 2L, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK5_0 / 2).toInt())).writeNative(addr + 6L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ50 =
                    BlockQ50(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.uByteArray(4)).readBytes(buf, offset + 2),
                        (PrimitiveArrayLayouts.uByteArray((QK5_0 / 2).toInt())).readBytes(buf, offset + 6),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ50) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.uByteArray(4)).writeBytes(buf, offset + 2, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK5_0 / 2).toInt())).writeBytes(buf, offset + 6, value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q50

        public val BLCK_SIZE: Int = QK5_0

        public fun vecDot(n: Int, xs: List<BlockQ50>, ys: List<BlockQ80>): Float {
            val qk = BlockQ50.BLCK_SIZE
            check(n.isMultipleOf(qk)) { "vec_dot_q5_0_q8_0: $n is not divisible by $qk" }
            check((n / qk).isMultipleOf(2)) { "vec_dot_q5_0_q8_0: $n, nb is not divisible by 2" }
            return BlockQ50.vecDotUnopt(n, xs, ys)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ50>, ys: List<BlockQ80>): Float {
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                val qh = LittleEndian.readU32(xs1.qh)
                var sumi = 0
                for (j in 0 until BlockQ50.BLCK_SIZE / 2) {
                    val xh0 = (((qh and (1u shl j.toInt())) shr j.toInt()) shl 4).toUByte()
                    val xh1 = ((qh and (1u shl (j + 16).toInt())) shr (j + 12).toInt()).toUByte()
                    val x0 = ((xs1.qs[j] and 0x0F).toInt() or xh0.toInt()) - 16
                    val x1 = ((xs1.qs[j] shr 4).toInt() or xh1.toInt()) - 16
                    sumi += (x0 * ys1.qs[j].toInt()) + (x1 * ys1.qs[j + BlockQ50.BLCK_SIZE / 2].toInt())
                }
                sumf += sumi.toFloat() * F16.toF32(xs1.d) * F16.toF32(ys1.d)
            }
            return sumf
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ50>) {
            // quantizeRowQ50
            check(ys.size * BlockQ50.BLCK_SIZE == xs.size)
            for ((i, ys1) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                val xs1 = ((xs).subList(i * BlockQ50.BLCK_SIZE, (i + 1) * BlockQ50.BLCK_SIZE))
                var amax = 0.0f
                var max = 0.0f
                for (x in xs1.iter()) {
                    if (amax < x.abs()) {
                        amax = x.abs()
                        max = x
                    }
                }
                val d = max / -16.0
                val id =
                    if (d != 0.0f) {
                        1.0 / d
                    } else {
                        0.0
                    }
                ys1.d = F16.fromF32(d)
                var qh = 0u
                for (j in 0 until BlockQ50.BLCK_SIZE / 2) {
                    val x0 = xs1[j] * id
                    val x1 = xs1[j + BlockQ50.BLCK_SIZE / 2] * id
                    val xi0 = ((x0 + 16.5).toByte()).min(31).toUByte()
                    val xi1 = ((x1 + 16.5).toByte()).min(31).toUByte()
                    ys1.qs[j] = (xi0 and 0x0Fu.toUByte()) or (((xi1 and 0x0Fu.toUByte()).toUInt() shl 4).toUByte())
                    qh = qh or (((xi0.toUInt() and 0x10u) shr 4) shl j.toInt())
                    qh = qh or (((xi1.toUInt() and 0x10u) shr 4) shl (j + BlockQ50.BLCK_SIZE / 2).toInt())
                }
                LittleEndian.writeU32(ys1.qh, qh)
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1566
        public fun toFloat(xs: List<BlockQ50>, ys: MutableList<Float>) {
            val k = ys.size
            check(k.isMultipleOf(QK5_0)) { "dequantize_row_q5_0: $k is not divisible by $qk50" }
            val nb = k / QK5_0
            for (i in 0 until nb) {
                val d = xs[i].d.toF32()
                val qh: UInt = LittleEndian.readU32(xs[i].qh)
                for (j in 0 until (QK5_0 / 2)) {
                    val xh0 = (((qh shr j.toInt()) shl 4) and 0x10u).toUByte()
                    val xh1 = ((qh shr (j + 12).toInt()) and 0x10u).toUByte()
                    val x0 = ((xs[i].qs[j] and 0x0Fu.toUByte()) or xh0).toInt() - 16
                    val x1 = (((xs[i].qs[j].toUInt() shr 4).toUByte()) or xh1).toInt() - 16
                    ys[i * QK5_0 + j] = (x0.toFloat()) * d
                    ys[i * QK5_0 + j + QK5_0 / 2] = (x1.toFloat()) * d
                }
            }
        }
    }
}

public class BlockQ51(
    public var d: F16 = F16(),
    public var m: F16 = F16(),
    public var qh: UByteArray = UByteArray(4),
    public var qs: UByteArray = UByteArray(QK5_1 / 2),
) : GgmlType<BlockQ51, BlockQ81> {
    public fun clone(): BlockQ51 = BlockQ51(d, m, qh, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ51> =
            object : TypeLayout<BlockQ51> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((8L + ((QK5_1 / 2).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ51 =
                    BlockQ51(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + 2L),
                        (PrimitiveArrayLayouts.uByteArray(4)).readNative(addr + 4L),
                        (PrimitiveArrayLayouts.uByteArray((QK5_1 / 2).toInt())).readNative(addr + 8L),
                    )
                override fun writeNative(addr: Long, value: BlockQ51) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + 2L, value.m)
                    (PrimitiveArrayLayouts.uByteArray(4)).writeNative(addr + 4L, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK5_1 / 2).toInt())).writeNative(addr + 8L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ51 =
                    BlockQ51(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + 2),
                        (PrimitiveArrayLayouts.uByteArray(4)).readBytes(buf, offset + 4),
                        (PrimitiveArrayLayouts.uByteArray((QK5_1 / 2).toInt())).readBytes(buf, offset + 8),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ51) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + 2, value.m)
                    (PrimitiveArrayLayouts.uByteArray(4)).writeBytes(buf, offset + 4, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK5_1 / 2).toInt())).writeBytes(buf, offset + 8, value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q51

        public val BLCK_SIZE: Int = QK5_1

        public fun vecDot(n: Int, xs: List<BlockQ51>, ys: List<BlockQ81>): Float = BlockQ51.vecDotUnopt(n, xs, ys)

        public fun vecDotUnopt(n: Int, xs: List<BlockQ51>, ys: List<BlockQ81>): Float {
            val qk = BlockQ51.BLCK_SIZE
            check(n.isMultipleOf(qk)) { "vec_dot_q5_1_q8_1: $n is not divisible by $qk" }
            check((n / qk).isMultipleOf(2)) { "vec_dot_q5_1_q8_1: $n, nb is not divisible by 2" }
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                val qh = LittleEndian.readU32(xs1.qh)
                var sumi = 0
                for (j in 0 until BlockQ51.BLCK_SIZE / 2) {
                    val xh0 = ((qh shr j.toInt()) shl 4) and 0x10
                    val xh1 = (qh shr (j + 12).toInt()) and 0x10
                    val x0 = (xs1.qs[j].toInt() and 0xF) or xh0.toInt()
                    val x1 = (xs1.qs[j].toInt() shr 4) or xh1.toInt()
                    sumi += (x0 * ys1.qs[j].toInt()) + (x1 * ys1.qs[j + BlockQ51.BLCK_SIZE / 2].toInt())
                }
                sumf += sumi.toFloat() * F16.toF32(xs1.d) * F16.toF32(ys1.d) + F16.toF32(xs1.m) * F16.toF32(ys1.s)
            }
            return sumf
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ51>) {
            // quantizeRowQ51
            val qk = BlockQ51.BLCK_SIZE
            check(ys.size * qk == xs.size)
            for ((i, ys1) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                val xs1 = ((xs).subList(i * qk, (i + 1) * qk))
                var min = Float.POSITIVE_INFINITY
                var max = Float.NEGATIVE_INFINITY
                for (x in xs1.iter()) {
                    min = kmMinnumf32(x, min)
                    max = kmMaxnumf32(x, max)
                }
                val d = (max - min) / ((1 shl 5) - 1).toFloat()
                val id =
                    if (d != 0.0f) {
                        1.0f / d
                    } else {
                        0.0
                    }
                ys1.d = F16.fromF32(d)
                ys1.m = F16.fromF32(min)
                var qh = 0u
                for ((j, q) in ys1.qs.iterMut().take(qk / 2).mapIndexed { index, item -> Pair(index, item) }) {
                    val x0 = (xs1[j] - min) * id
                    val x1 = (xs1[qk / 2 + j] - min) * id
                    val xi0 = (x0 + 0.5f).toUByte()
                    val xi1 = (x1 + 0.5f).toUByte()
                    q = (xi0 and 0x0Fu.toUByte()) or (((xi1 and 0x0Fu.toUByte()).toUInt() shl 4).toUByte())
                    // get the 5-th bit and store it in qh at the right position
                    qh = qh or (((xi0.toUInt() and 0x10u) shr 4) shl j.toInt())
                    qh = qh or (((xi1.toUInt() and 0x10u) shr 4) shl (j + qk / 2).toInt())
                }
                LittleEndian.writeU32(ys1.qh, qh)
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1592
        public fun toFloat(xs: List<BlockQ51>, ys: MutableList<Float>) {
            val k = ys.size
            check(k.isMultipleOf(QK5_1)) { "dequantize_row_q5_1: $k is not divisible by $qk51" }
            val nb = k / QK5_1
            for (i in 0 until nb) {
                val d = xs[i].d.toF32()
                val m = xs[i].m.toF32()
                val qh: UInt = LittleEndian.readU32(xs[i].qh)
                for (j in 0 until (QK5_1 / 2)) {
                    val xh0 = (((qh shr j.toInt()) shl 4) and 0x10u).toUByte()
                    val xh1 = ((qh shr (j + 12).toInt()) and 0x10u).toUByte()
                    val x0 = (xs[i].qs[j] and 0x0Fu.toUByte()) or xh0
                    val x1 = ((xs[i].qs[j].toUInt() shr 4).toUByte()) or xh1
                    ys[i * QK5_1 + j] = (x0.toFloat()) * d + m
                    ys[i * QK5_1 + j + QK5_1 / 2] = (x1.toFloat()) * d + m
                }
            }
        }
    }
}

public class BlockQ80(
    public var d: F16 = F16(),
    public var qs: ByteArray = ByteArray(QK8_0),
) : GgmlType<BlockQ80, BlockQ80> {
    public fun clone(): BlockQ80 = BlockQ80(d, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ80> =
            object : TypeLayout<BlockQ80> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((2L + ((QK8_0).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ80 =
                    BlockQ80(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveArrayLayouts.byteArray((QK8_0).toInt())).readNative(addr + 2L),
                    )
                override fun writeNative(addr: Long, value: BlockQ80) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK8_0).toInt())).writeNative(addr + 2L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ80 =
                    BlockQ80(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.byteArray((QK8_0).toInt())).readBytes(buf, offset + 2),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ80) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK8_0).toInt())).writeBytes(buf, offset + 2, value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q80

        public val BLCK_SIZE: Int = QK8_0

        // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L1619
        public fun toFloat(xs: List<BlockQ80>, ys: MutableList<Float>) {
            val k = ys.size
            check(k.isMultipleOf(QK8_0)) { "dequantize_row_q8_0: $k is not divisible by $qk80" }
            val nb = k / QK8_0
            for (i in 0 until nb) {
                val d = xs[i].d.toF32()
                for (j in 0 until QK8_0) {
                    ys[i * QK8_0 + j] = xs[i].qs[j].toFloat() * d
                }
            }
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ80>) {
            run {
                quantizeQ80(xs, ys)
            }
        }

        public fun vecDot(n: Int, xs: List<BlockQ80>, ys: List<BlockQ80>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ80Q80(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ80Q80(n, xs, ys)
            return io.github.kotlinmania.candle.quantized.simd128.vecDotQ80Q80(n, xs, ys)
            return BlockQ80.vecDotUnopt(n, xs, ys)
        }

        public fun vecDot4(n: Int, xs0: List<BlockQ80>, xs1: List<BlockQ80>, xs2: List<BlockQ80>, xs3: List<BlockQ80>, ys: List<BlockQ80>): List<Any?> {
            return vecDot4Q80Q80(n, xs0, xs1, xs2, xs3, ys)
            val (d0, d1) = BlockQ80.vecDot2(n, xs0, xs1, ys)
            val (d2, d3) = BlockQ80.vecDot2(n, xs2, xs3, ys)
            return listOf(d0, d1, d2, d3)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ80>, ys: List<BlockQ80>): Float {
            check(n.isMultipleOf(QK8_0)) { "vec_dot_q8_0_q8_0: $n is not divisible by $qk80" }
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                val sumI = (xs1.qs.iter().zip(ys1.qs.iter())).map({ (x, y) -> x.toInt() * y.toInt() }).sum<Int>()
                sumf += sumI.toFloat() * F16.toF32(xs1.d) * F16.toF32(ys1.d)
            }
            return sumf
        }
    }
}

public class BlockQ81(
    public var d: F16 = F16(),
    public var s: F16 = F16(),
    public var qs: ByteArray = ByteArray(QK8_1),
) : GgmlType<BlockQ81, BlockQ81> {
    public fun clone(): BlockQ81 = BlockQ81(d, s, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ81> =
            object : TypeLayout<BlockQ81> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((4L + ((QK8_1).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ81 =
                    BlockQ81(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + 2L),
                        (PrimitiveArrayLayouts.byteArray((QK8_1).toInt())).readNative(addr + 4L),
                    )
                override fun writeNative(addr: Long, value: BlockQ81) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + 2L, value.s)
                    (PrimitiveArrayLayouts.byteArray((QK8_1).toInt())).writeNative(addr + 4L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ81 =
                    BlockQ81(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + 2),
                        (PrimitiveArrayLayouts.byteArray((QK8_1).toInt())).readBytes(buf, offset + 4),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ81) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + 2, value.s)
                    (PrimitiveArrayLayouts.byteArray((QK8_1).toInt())).writeBytes(buf, offset + 4, value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q81

        public val BLCK_SIZE: Int = QK8_1

        public fun vecDot(n: Int, xs: List<BlockQ81>, ys: List<BlockQ81>): Float = BlockQ81.vecDotUnopt(n, xs, ys)

        public fun vecDotUnopt(n: Int, xs: List<BlockQ81>, ys: List<BlockQ81>): Float {
            check(n.isMultipleOf(QK8_1)) { "vec_dot_q8_1_q8_1: $n is not divisible by $qk81" }
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                val sumI = (xs1.qs.iter().zip(ys1.qs.iter())).map({ (x, y) -> x.toInt() * y.toInt() }).sum<Int>()
                sumf += sumI.toFloat() * F16.toF32(xs1.d) * F16.toF32(ys1.d)
            }
            return sumf
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ81>) {
            // quantizeRowQ81
            check(ys.size * BlockQ81.BLCK_SIZE == xs.size)
            for ((i, ys1) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                var amax = 0.0f
                val xs1 = ((xs).subList(i * BlockQ81.BLCK_SIZE, (i + 1) * BlockQ81.BLCK_SIZE))
                for (x in xs1.iter()) {
                    amax = amax.max(x.abs())
                }
                val d = amax / ((1 shl 7) - 1).toFloat()
                val id =
                    if (d != 0.0f) {
                        1.0f / d
                    } else {
                        0.0
                    }
                ys1.d = F16.fromF32(d)
                var sum = 0
                for (j in 0 until BlockQ81.BLCK_SIZE / 2) {
                    val v0 = xs1[j] * id
                    val v1 = xs1[j + BlockQ81.BLCK_SIZE / 2] * id
                    ys1.qs[j] = kmRoundf32(v0).toByte()
                    ys1.qs[j + BlockQ81.BLCK_SIZE / 2] = kmRoundf32(v1).toByte()
                    sum += ys1.qs[j].toInt() + ys1.qs[j + BlockQ81.BLCK_SIZE / 2].toInt()
                }
                ys1.s = F16.fromF32(sum.toFloat()) * ys1.d
            }
        }

        public fun toFloat(xs: List<BlockQ81>, ys: MutableList<Float>) {
            check(xs.size * BlockQ81.BLCK_SIZE == ys.size)
            val (yChunks, _) = ys.asChunksMut(BlockQ81.BLCK_SIZE)
            for ((block, ys1) in (xs.zip(yChunks))) {
                val d = block.d.toF32()
                for ((dst, src) in (ys1.iterMut().zip(block.qs.iter()))) {
                    dst = src.toFloat() * d
                }
            }
        }
    }
}

public class BlockQ2K(
    public var scales: UByteArray = UByteArray(QK_K / 16),
    public var qs: UByteArray = UByteArray(QK_K / 4),
    public var d: F16 = F16(),
    public var dmin: F16 = F16(),
) : GgmlType<BlockQ2K, BlockQ8K> {
    public fun clone(): BlockQ2K = BlockQ2K(scales, qs, d, dmin)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ2K> =
            object : TypeLayout<BlockQ2K> {
                override val alignBytes: Long = 2L
                private val off1: Long = alignUpBytes(((QK_K / 16).toLong() * (PrimitiveLayouts.U8).strideBytes), 1L)
                private val off2: Long = alignUpBytes((off1 + ((QK_K / 4).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                private val off3: Long = alignUpBytes((off2 + 2L), 2L)
                override val sizeBytes: Long = alignUpBytes((off3 + 2L), 2L)
                override fun readNative(addr: Long): BlockQ2K =
                    BlockQ2K(
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 16).toInt())).readNative(addr),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).readNative(addr + off1),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + off2),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + off3),
                    )
                override fun writeNative(addr: Long, value: BlockQ2K) {
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 16).toInt())).writeNative(addr, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).writeNative(addr + off1, value.qs)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + off2, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + off3, value.dmin)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ2K =
                    BlockQ2K(
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 16).toInt())).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).readBytes(buf, offset + off1.toInt()),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + off2.toInt()),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + off3.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ2K) {
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 16).toInt())).writeBytes(buf, offset, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).writeBytes(buf, offset + off1.toInt(), value.qs)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + off2.toInt(), value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + off3.toInt(), value.dmin)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q2k

        public val BLCK_SIZE: Int = QK_K

        public fun vecDot(n: Int, xs: List<BlockQ2K>, ys: List<BlockQ8K>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ2kQ8k(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ2kQ8k(n, xs, ys)
            return io.github.kotlinmania.candle.quantized.simd128.vecDotQ2kQ8k(n, xs, ys)
            return BlockQ2K.vecDotUnopt(n, xs, ys)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ2K>, ys: List<BlockQ8K>): Float {
            check(n.isMultipleOf(QK_K)) { "vec_dot_q2k_q8k: $n is not divisible by $qkK" }
            var sumf = 0.0
            for ((x, y) in (xs.zip(ys))) {
                var q2: List<Any?> = x.qs
                var q8: List<Any?> = y.qs
                val sc = x.scales
                var summs = 0
                for ((bsum, scale) in (y.bsums.iter().zip(sc))) {
                    summs += bsum.toInt() * ((scale shr 4).toInt())
                }
                val dall = y.d * x.d.toF32()
                val dmin = y.d * x.dmin.toF32()
                var isum = 0
                var isMatch = 0
                for (unused in 0 until (QK_K / 128)) {
                    var shift = 0
                    for (unused1 in 0 until 4) {
                        val d = (sc[isMatch] and 0xF).toInt()
                        isMatch += 1
                        var isuml = 0
                        for (l in 0 until 16) {
                            isuml += q8[l].toInt() * (((q2[l] shr shift.toInt()) and 3).toInt())
                        }
                        isum += d * isuml
                        val d1 = (sc[isMatch] and 0xF).toInt()
                        isMatch += 1
                        isuml = 0
                        for (l1 in 16 until 32) {
                            isuml += q8[l1].toInt() * (((q2[l1] shr shift.toInt()) and 3).toInt())
                        }
                        isum += d1 * isuml
                        shift += 2
                        // adjust the indexing
                        q8 = ((q8).subList(32, (q8).size))
                    }
                    // adjust the indexing
                    q2 = ((q2).subList(32, (q2).size))
                }
                sumf += dall * isum.toFloat() - dmin * summs.toFloat()
            }
            return sumf
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L279
        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ2K>) {
            val Q4SCALE: Float = 15.0f
            for ((block, x) in groupForQuantization(xs, ys)) {
                // calculate scales and mins
                val mins: FloatArray = FloatArray(QK_K / 16) { 0.0f }
                val scales: FloatArray = FloatArray(QK_K / 16) { 0.0f }
                for ((j, xScaleSlice) in x.chunks(16).mapIndexed { index, item -> Pair(index, item) }) {
                    run { val (destructVal0, destructVal1) = makeQkx1Quants(3, 5, xScaleSlice); scales[j] = destructVal0; mins[j] = destructVal1 }
                }
                // get max scale and max min and ensure they are >= 0.0
                val maxScale = scales.fold(0.0, { max, value -> value.max(max) })
                val maxMin = mins.fold(0.0, { max, value -> value.max(max) })
                if (maxScale > 0.0) {
                    val iscale = Q4SCALE / maxScale
                    for ((j1, scale) in scales.mapIndexed { index, item -> Pair(index, item) }.take(QK_K / 16)) {
                        block.scales[j1] = nearestInt(iscale * scale).toUByte()
                    }
                    block.d = F16.fromF32(maxScale / Q4SCALE)
                } else {
                    for (j2 in 0 until QK_K / 16) {
                        block.scales[j2] = 0
                    }
                    block.d = F16.fromF32(0.0)
                }
                if (maxMin > 0.0) {
                    val iscale1 = Q4SCALE / maxMin
                    for ((j3, scale1) in block.scales.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                        val l = nearestInt(iscale1 * mins[j3]).toUByte()
                        scale1 = scale1 or ((l.toUInt() shl 4).toUByte())
                    }
                    block.dmin = F16.fromF32(maxMin / Q4SCALE)
                } else {
                    block.dmin = F16.fromF32(0.0)
                }
                val bigL: UByteArray = UByteArray(QK_K) { 0u.toUByte() }
                for (j4 in 0 until QK_K / 16) {
                    val d = block.d.toF32() * (block.scales[j4] and 0xF).toFloat()
                    if (d == 0.0f) {
                        continue
                    }
                    val dm = block.dmin.toF32() * (block.scales[j4] shr 4).toFloat()
                    for (ii in 0 until 16) {
                        val ll = nearestInt((x[16 * j4 + ii] + dm) / d).clamp(0, 3)
                        bigL[16 * j4 + ii] = ll.toUByte()
                    }
                }
                for (j5 in (0 until QK_K).stepBy(128)) {
                    for (ll1 in 0 until 32) {
                        block.qs[j5 / 4 + ll1] = bigL[j5 + ll1] or ((bigL[j5 + ll1 + 32].toUInt() shl 2).toUByte()) or ((bigL[j5 + ll1 + 64].toUInt() shl 4).toUByte()) or ((bigL[j5 + ll1 + 96].toUInt() shl 6).toUByte())
                    }
                }
            }
        }

        public fun fromFloatImatrix(xs: List<Float>, ys: MutableList<BlockQ2K>, imatrixWeights: List<Float>, nPerRow: Int) {
            for ((sblkIdx, block, x) in groupForQuantization(xs, ys).intoIter().mapIndexed { index, item -> Pair(index, item) }) {
                val mins: FloatArray = FloatArray(QK_K / 16) { 0.0f }
                val scales: FloatArray = FloatArray(QK_K / 16) { 0.0f }
                val weights: FloatArray = FloatArray(16) { 0.0f }
                val sw: FloatArray = FloatArray(QK_K / 16) { 0.0f }
                val ls: UByteArray = UByteArray(QK_K / 16) { 0u.toUByte() }
                val lm: UByteArray = UByteArray(QK_K / 16) { 0u.toUByte() }
                val sumX2 = x.iter().map({ x1 -> x1 * x1 }).sum<Float>()
                val sigma2 = sumX2 / QK_K.toFloat()
                val (xChunks, _) = x.asChunks(16)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    for ((l, wElem, xElem) in (weights.zip(xScaleSlice)).mapIndexed { index, item -> Pair(index, item) }) {
                        val imatrixRow = sblkIdx % (nPerRow / QK_K)
                        val imatrixW = imatrixWeights[imatrixRow * QK_K + 16 * j + l]
                        wElem = imatrixW * kmSqrtf32((sigma2 + xElem * xElem))
                    }
                    val sumw = weights.sum<Float>()
                    sw[j] = sumw
                    run { val (destructVal0, destructVal1) = makeQkx3Quants(3, xScaleSlice, weights, -0.9f, 0.05f, 36, false); scales[j] = destructVal0; mins[j] = destructVal1 }
                }
                val dBlock = makeQpQuants(QK_K / 16, 15u.toUByte(), scales, ls, sw)
                val mBlock = makeQpQuants(QK_K / 16, 15u.toUByte(), mins, lm, sw)
                block.d = F16.fromF32(dBlock)
                block.dmin = F16.fromF32(mBlock)
                for (j1 in 0 until QK_K / 16) {
                    block.scales[j1] = ls[j1] or ((lm[j1].toUInt() shl 4).toUByte())
                }
                val bigL: UByteArray = UByteArray(QK_K) { 0u.toUByte() }
                for (j2 in 0 until QK_K / 16) {
                    val d = block.d.toF32() * (block.scales[j2] and 0xF).toFloat()
                    if (d == 0.0f) {
                        continue
                    }
                    val dm = block.dmin.toF32() * (block.scales[j2] shr 4).toFloat()
                    for (ii in 0 until 16) {
                        val ll = nearestInt((x[16 * j2 + ii] + dm) / d).clamp(0, 3)
                        bigL[16 * j2 + ii] = ll.toUByte()
                    }
                }
                for (j3 in (0 until QK_K).stepBy(128)) {
                    for (ll1 in 0 until 32) {
                        block.qs[j3 / 4 + ll1] = bigL[j3 + ll1] or ((bigL[j3 + ll1 + 32].toUInt() shl 2).toUByte()) or ((bigL[j3 + ll1 + 64].toUInt() shl 4).toUByte()) or ((bigL[j3 + ll1 + 96].toUInt() shl 6).toUByte())
                    }
                }
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L354
        public fun toFloat(xs: List<BlockQ2K>, ys: MutableList<Float>) {
            for ((block, y) in groupForDequantization(xs, ys)) {
                val d = block.d.toF32()
                val min = block.dmin.toF32()
                var isMatch = 0
                val (yChunks, _) = y.asChunksMut(128)
                val (qsChunks, _) = block.qs.asChunks(32)
                for ((yBlock, qs) in (yChunks.iterMut().zip(qsChunks))) {
                    // Step by 32 over q.
                    var shift = 0
                    var yBlockIndex = 0
                    for (j in 0 until 4) {
                        val sc = block.scales[isMatch]
                        isMatch += 1
                        val dl = d * (sc and 0xF).toFloat()
                        val ml = min * (sc shr 4).toFloat()
                        for (q in ((qs).subList(0, 16))) {
                            val y1 = dl * ((q shr shift.toInt()) and 3).toFloat() - ml
                            yBlock[yBlockIndex] = y1
                            yBlockIndex += 1
                        }
                        val sc1 = block.scales[isMatch]
                        isMatch += 1
                        val dl1 = d * (sc1 and 0xF).toFloat()
                        val ml1 = min * (sc1 shr 4).toFloat()
                        for (q1 in ((qs).subList(16, (qs).size))) {
                            val y2 = dl1 * ((q1 shr shift.toInt()) and 3).toFloat() - ml1
                            yBlock[yBlockIndex] = y2
                            yBlockIndex += 1
                        }
                        shift += 2
                    }
                }
            }
        }
    }
}

public class BlockQ3K(
    public var hmask: UByteArray = UByteArray(QK_K / 8),
    public var qs: UByteArray = UByteArray(QK_K / 4),
    public var scales: UByteArray = UByteArray(12),
    public var d: F16 = F16(),
) : GgmlType<BlockQ3K, BlockQ8K> {
    public fun clone(): BlockQ3K = BlockQ3K(hmask, qs, scales, d)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ3K> =
            object : TypeLayout<BlockQ3K> {
                override val alignBytes: Long = 2L
                private val off1: Long = alignUpBytes(((QK_K / 8).toLong() * (PrimitiveLayouts.U8).strideBytes), 1L)
                private val off2: Long = alignUpBytes((off1 + ((QK_K / 4).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                private val off3: Long = alignUpBytes((off2 + 12L), 2L)
                override val sizeBytes: Long = alignUpBytes((off3 + 2L), 2L)
                override fun readNative(addr: Long): BlockQ3K =
                    BlockQ3K(
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).readNative(addr),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).readNative(addr + off1),
                        (PrimitiveArrayLayouts.uByteArray(12)).readNative(addr + off2),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + off3),
                    )
                override fun writeNative(addr: Long, value: BlockQ3K) {
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).writeNative(addr, value.hmask)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).writeNative(addr + off1, value.qs)
                    (PrimitiveArrayLayouts.uByteArray(12)).writeNative(addr + off2, value.scales)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + off3, value.d)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ3K =
                    BlockQ3K(
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).readBytes(buf, offset + off1.toInt()),
                        (PrimitiveArrayLayouts.uByteArray(12)).readBytes(buf, offset + off2.toInt()),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + off3.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ3K) {
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).writeBytes(buf, offset, value.hmask)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).writeBytes(buf, offset + off1.toInt(), value.qs)
                    (PrimitiveArrayLayouts.uByteArray(12)).writeBytes(buf, offset + off2.toInt(), value.scales)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + off3.toInt(), value.d)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q3k

        public val BLCK_SIZE: Int = QK_K

        public fun vecDot(n: Int, xs: List<BlockQ3K>, ys: List<BlockQ8K>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ3kQ8k(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ3kQ8k(n, xs, ys)
            return BlockQ3K.vecDotUnopt(n, xs, ys)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ3K>, ys: List<BlockQ8K>): Float {
            val KMASK1: UInt = 0x03030303u
            val KMASK2: UInt = 0x0f0f0f0fu
            check(n.isMultipleOf(QK_K)) { "vec_dot_q3k_q8k: $n is not divisible by $qkK" }
            val aux8: ByteArray = ByteArray(QK_K) { 0.toByte() }
            val aux16: ShortArray = ShortArray(8) { 0.toShort() }
            val sums: FloatArray = FloatArray(8) { 0.0f }
            val aux32: IntArray = IntArray(8) { 0 }
            val auxs: UIntArray = UIntArray(4) { 0u }
            for ((x, y) in (xs.zip(ys))) {
                var q3: List<UByte> = x.qs
                val hmask: List<UByte> = x.hmask
                var q8: List<Byte> = y.qs
                aux32.fill(0)
                var a = aux8
                var m = 1
                // Like the GGML original this is written this way to enable the compiler to vectorize it.
                for (unused in 0 until QK_K / 128) {
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, q3.size)) {
                            val q3Val = q3[i]
                            zipSlice0[i] = (q3Val and 3).toByte()
                        }
                    }
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, hmask.size)) {
                            val hmaskVal = hmask[i]
                            zipSlice0[i] -= if (hmaskVal and m != 0) {
                                0
                            } else {
                                4
                            }
                        }
                    }
                    a = ((a).sliceArray(32 until a.size))
                    m = m shl 1
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, q3.size)) {
                            val q3Val = q3[i]
                            zipSlice0[i] = ((q3Val shr 2) and 3).toByte()
                        }
                    }
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, hmask.size)) {
                            val hmaskVal = hmask[i]
                            zipSlice0[i] -= if (hmaskVal and m != 0) {
                                0
                            } else {
                                4
                            }
                        }
                    }
                    a = ((a).sliceArray(32 until a.size))
                    m = m shl 1
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, q3.size)) {
                            val q3Val = q3[i]
                            zipSlice0[i] = ((q3Val shr 4) and 3).toByte()
                        }
                    }
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, hmask.size)) {
                            val hmaskVal = hmask[i]
                            zipSlice0[i] -= if (hmaskVal and m != 0) {
                                0
                            } else {
                                4
                            }
                        }
                    }
                    a = ((a).sliceArray(32 until a.size))
                    m = m shl 1
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, q3.size)) {
                            val q3Val = q3[i]
                            zipSlice0[i] = ((q3Val shr 6) and 3).toByte()
                        }
                    }
                    run {
                        val zipSlice0 = a.iterMut().take(32)
                        for (i in 0 until minOf(zipSlice0.size, hmask.size)) {
                            val hmaskVal = hmask[i]
                            zipSlice0[i] -= if (hmaskVal and m != 0) {
                                0
                            } else {
                                4
                            }
                        }
                    }
                    a = ((a).sliceArray(32 until a.size))
                    m = m shl 1
                    q3 = ((q3).subList(32, (q3).size))
                }
                a = aux8
                run { val subSlice1 = auxs.sliceArray(0 until 3); val subCall0 = LittleEndian.readU32Into(x.scales, subSlice1); subSlice1.copyInto(auxs, destinationOffset = 0); subCall0 }
                val tmp = auxs[2]
                auxs[2] = ((auxs[0] shr 4) and KMASK2) or (((tmp shr 4) and KMASK1) shl 4)
                auxs[3] = ((auxs[1] shr 4) and KMASK2) or (((tmp shr 6) and KMASK1) shl 4)
                auxs[0] = (auxs[0] and KMASK2) or (((tmp) and KMASK1) shl 4)
                auxs[1] = (auxs[1] and KMASK2) or (((tmp shr 2) and KMASK1) shl 4)
                for (aux in auxs) {
                    for (scale in aux.toLeBytes()) {
                        val scale1 = ubyteArrayOf(scale)[0].toByte()
                        for (l in 0 until 8) {
                            aux16[l] = q8[l].toShort() * a[l].toShort()
                        }
                        for (l1 in 0 until 8) {
                            aux32[l1] += (scale1.toInt() - 32) * aux16[l1].toInt()
                        }
                        q8 = ((q8).subList(8, (q8).size))
                        a = ((a).sliceArray(8 until a.size))
                        for (l2 in 0 until 8) {
                            aux16[l2] = q8[l2].toShort() * a[l2].toShort()
                        }
                        for (l3 in 0 until 8) {
                            aux32[l3] += (scale1.toInt() - 32) * aux16[l3].toInt()
                        }
                        q8 = ((q8).subList(8, (q8).size))
                        a = ((a).sliceArray(8 until a.size))
                    }
                }
                val d = x.d.toF32() * y.d
                for (l4 in 0 until 8) {
                    sums[l4] += d * aux32[l4].toFloat()
                }
            }
            return sums.sum()
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ3K>) {
            for ((block, x) in groupForQuantization(xs, ys)) {
                val scales: FloatArray = FloatArray(QK_K / 16) { 0.0f }
                val (xChunks, _) = x.asChunks(16)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    scales[j] = makeQ3Quants(xScaleSlice, 4, true)
                }
                // Get max scale by absolute value.
                var maxScale: Float = 0.0f
                for (scale in scales) {
                    if (scale.abs() > kmFabsf32(maxScale)) {
                        maxScale = scale
                    }
                }
                block.scales.fill(0)
                if (maxScale != 0.0f) {
                    val iscale = -32.0f / maxScale
                    for ((j1, scale1) in scales.mapIndexed { index, item -> Pair(index, item) }) {
                        val lVal = nearestInt(iscale * scale1)
                        val lVal1 = lVal.clamp(-32, 31) + 32
                        if (j1 < 8) {
                            block.scales[j1] = (lVal1 and 0xF).toUByte()
                        } else {
                            block.scales[j1 - 8] = block.scales[j1 - 8] or (((lVal1 and 0xF) shl 4).toUByte())
                        }
                        val lVal2 = lVal1 shr 4
                        block.scales[j1 % 4 + 8] = block.scales[j1 % 4 + 8] or ((lVal2 shl (2 * (j1 / 4)).toInt()).toUByte())
                    }
                    block.d = F16.fromF32(1.0f / iscale)
                } else {
                    block.d = F16.fromF32(0.0)
                }
                val l: ByteArray = ByteArray(QK_K) { 0.toByte() }
                for (j2 in 0 until QK_K / 16) {
                    val sc =
                        if (j2 < 8) {
                            block.scales[j2] and 0xF
                        } else {
                            block.scales[j2 - 8] shr 4
                        }
                    val sc1 = (sc or (((block.scales[8 + j2 % 4] shr (2 * (j2 / 4)).toInt()) and 3) shl 4)).toByte() - 32
                    val d = block.d.toF32() * sc1.toFloat()
                    if (d != 0.0f) {
                        for (ii in 0 until 16) {
                            val lVal3 = nearestInt(x[16 * j2 + ii] / d)
                            l[16 * j2 + ii] = (lVal3.clamp(-4, 3) + 4).toByte()
                        }
                    }
                }
                block.hmask.fill(0)
                var m = 0
                var hm = 1
                for (idx in l.indices) {
                    if (l[idx] > 3.toByte()) {
                        block.hmask[m] = block.hmask[m] or hm
                        l[idx] -= 4
                    }
                    m += 1
                    if (m == QK_K / 8) {
                        m = 0
                        hm = hm shl 1
                    }
                }
                for (j3 in (0 until QK_K).stepBy(128)) {
                    for (lVal4 in 0 until 32) {
                        block.qs[j3 / 4 + lVal4] = ((((((l[j3 + lVal4].toInt() or ((l[j3 + lVal4 + 32].toInt() shl 2).toByte()).toInt()).toByte()).toInt() or ((l[j3 + lVal4 + 64].toInt() shl 4).toByte()).toInt()).toByte()).toInt() or ((l[j3 + lVal4 + 96].toInt() shl 6).toByte()).toInt()).toByte()).toUByte()
                    }
                }
            }
        }

        public fun fromFloatImatrix(xs: List<Float>, ys: MutableList<BlockQ3K>, imatrixWeights: List<Float>, nPerRow: Int) {
            for ((sblkIdx, block, x) in groupForQuantization(xs, ys).intoIter().mapIndexed { index, item -> Pair(index, item) }) {
                val localStorageL1281C12 = AddressableArrayLocal.fromFloatArray(FloatArray(QK_K / 16) { 0.0f })
                val scales by localStorageL1281C12
                val localStorageL1282C12 = AddressableArrayLocal.fromFloatArray(FloatArray(16) { 0.0f })
                val weights by localStorageL1282C12
                val localStorageL1283C12 = AddressableArrayLocal.fromFloatArray(FloatArray(QK_K / 16) { 0.0f })
                val sw by localStorageL1283C12
                val localStorageL1284C12 = AddressableArrayLocal.fromByteArray(ByteArray(QK_K / 16) { 0.toByte() })
                val ls by localStorageL1284C12
                val localStorageL1285C12 = AddressableArrayLocal.fromByteArray(ByteArray(QK_K) { 0.toByte() })
                val l by localStorageL1285C12
                val sumX2 = x.iter().map({ x1 -> x1 * x1 }).sum<Float>()
                val sigma2 = 2.0f * sumX2 / QK_K.toFloat()
                val (xChunks, _) = x.asChunks(16)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    for ((lIdx, wElem, xElem) in (weights.zip(xScaleSlice)).mapIndexed { index, item -> Pair(index, item) }) {
                        val imatrixRow = sblkIdx % (nPerRow / QK_K)
                        val imatrixW = imatrixWeights[imatrixRow * QK_K + 16 * j + lIdx]
                        wElem = imatrixW * kmSqrtf32((sigma2 + xElem * xElem))
                    }
                    val sumw = weights.sum<Float>()
                    sw[j] = sumw
                    scales[j] = makeQxQuants(16, 4, xScaleSlice.asPtr(), localStorageL1285C12.elementMutPtr(0).add((16 * j).toInt(), PrimitiveLayouts.I8), 1, localStorageL1282C12.elementConstPtr(0))
                }
                block.scales.fill(0)
                val dBlock = makeQxQuants(QK_K / 16, 32, localStorageL1281C12.elementConstPtr(0), localStorageL1284C12.elementMutPtr(0), 1, localStorageL1283C12.elementConstPtr(0))
                block.d = F16.fromF32(dBlock)
                for ((j1, lVal) in ls.mapIndexed { index, item -> Pair(index, item) }.take(QK_K / 16)) {
                    if (j1 < 8) {
                        block.scales[j1] = (lVal and 0xF).toUByte()
                    } else {
                        block.scales[j1 - 8] = block.scales[j1 - 8] or (((lVal and 0xF) shl 4).toUByte())
                    }
                    val lVal1 = lVal shr 4
                    block.scales[j1 % 4 + 8] = block.scales[j1 % 4 + 8] or ((lVal1 shl (2 * (j1 / 4)).toInt()).toUByte())
                }
                for (j2 in 0 until QK_K / 16) {
                    val sc =
                        if (j2 < 8) {
                            block.scales[j2] and 0xF
                        } else {
                            block.scales[j2 - 8] shr 4
                        }
                    val sc1 = (sc or (((block.scales[8 + j2 % 4] shr (2 * (j2 / 4)).toInt()) and 3) shl 4)).toByte() - 32
                    val d = block.d.toF32() * sc1.toFloat()
                    if (d != 0.0f) {
                        for (ii in 0 until 16) {
                            val lVal2 = nearestInt(x[16 * j2 + ii] / d)
                            l[16 * j2 + ii] = (lVal2.clamp(-4, 3) + 4).toByte()
                        }
                    }
                }
                block.hmask.fill(0)
                var m = 0
                var hm = 1
                for (idx in l.indices) {
                    if (l[idx] > 3.toByte()) {
                        block.hmask[m] = block.hmask[m] or hm
                        l[idx] -= 4
                    }
                    m += 1
                    if (m == QK_K / 8) {
                        m = 0
                        hm = hm shl 1
                    }
                }
                for (j3 in (0 until QK_K).stepBy(128)) {
                    for (lVal3 in 0 until 32) {
                        block.qs[j3 / 4 + lVal3] = ((((((l[j3 + lVal3].toInt() or ((l[j3 + lVal3 + 32].toInt() shl 2).toByte()).toInt()).toByte()).toInt() or ((l[j3 + lVal3 + 64].toInt() shl 4).toByte()).toInt()).toByte()).toInt() or ((l[j3 + lVal3 + 96].toInt() shl 6).toByte()).toInt()).toByte()).toUByte()
                    }
                }
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L533
        public fun toFloat(xs: List<BlockQ3K>, ys: MutableList<Float>) {
            val KMASK1: UInt = 0x03030303u
            val KMASK2: UInt = 0x0f0f0f0fu
            for ((block, y) in groupForDequantization(xs, ys)) {
                // Reconstruct the scales
                val localStorageL1384C12 = AddressableArrayLocal.fromIntArray(IntArray(4) { 0 })
                val aux by localStorageL1384C12
                run { val subSlice1 = aux.sliceArray(0 until 3); val subCall0 = LittleEndian.readU32Into(block.scales, subSlice1); subSlice1.copyInto(aux, destinationOffset = 0); subCall0 }
                val tmp = aux[2]
                aux[2] = ((aux[0] shr 4) and KMASK2) or (((tmp shr 4) and KMASK1) shl 4)
                aux[3] = ((aux[1] shr 4) and KMASK2) or (((tmp shr 6) and KMASK1) shl 4)
                aux[0] = (aux[0] and KMASK2) or (((tmp) and KMASK1) shl 4)
                aux[1] = (aux[1] and KMASK2) or (((tmp shr 2) and KMASK1) shl 4)
                // Transfer the scales into an i8 array
                val scales: MutableList<Byte> = linearMutSliceView((localStorageL1384C12.elementMutPtr(0)).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, 16, PrimitiveLayouts.I8)
                val dAll = block.d.toF32()
                var m = 1
                var isMatch = 0
                // Dequantize both 128 long blocks
                // 32 qs values per 128 long block
                // Each 16 elements get a scale
                val (yChunks, _) = y.asChunksMut(128)
                val (qsChunks, _) = block.qs.asChunks(32)
                for ((y1, qs) in (yChunks.iterMut().zip(qsChunks))) {
                    var shift = 0
                    val (scopedYChunks, _) = y1.asChunksMut(32)
                    for (shiftScopedY in scopedYChunks) {
                        val (shiftScopedChunks, _) = shiftScopedY.asChunksMut(16)
                        for ((scaleIndex, scaleScopedY) in shiftScopedChunks.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                            val dl = dAll * (scales[isMatch].toFloat() - 32.0f)
                            for ((i, innerY) in scaleScopedY.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                                val newY =
                                    dl *
                                        (((qs[i + 16 * scaleIndex] shr shift.toInt()) and 3).toByte() -
                                            if ((block.hmask[i + 16 * scaleIndex] and m) == 0) {
                                                4
                                            } else {
                                                0
                                            }).toFloat()
                                innerY = newY
                            }
                            // 16 block finished => advance scale index
                            isMatch += 1
                        }
                        // 32 block finished => increase shift and m
                        shift += 2
                        m = m shl 1
                    }
                }
            }
        }
    }
}

// https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/kQuants.h#L82
public class BlockQ4K(
    public var d: F16 = F16(),
    public var dmin: F16 = F16(),
    public var scales: UByteArray = UByteArray(K_SCALE_SIZE),
    public var qs: UByteArray = UByteArray(QK_K / 2),
) : GgmlType<BlockQ4K, BlockQ8K> {
    public fun clone(): BlockQ4K = BlockQ4K(d, dmin, scales, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ4K> =
            object : TypeLayout<BlockQ4K> {
                override val alignBytes: Long = 2L
                private val off3: Long = alignUpBytes((4L + ((K_SCALE_SIZE).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                override val sizeBytes: Long = alignUpBytes((off3 + ((QK_K / 2).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ4K =
                    BlockQ4K(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + 2L),
                        (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).readNative(addr + 4L),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).readNative(addr + off3),
                    )
                override fun writeNative(addr: Long, value: BlockQ4K) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + 2L, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).writeNative(addr + 4L, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).writeNative(addr + off3, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ4K =
                    BlockQ4K(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + 2),
                        (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).readBytes(buf, offset + 4),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).readBytes(buf, offset + off3.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ4K) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + 2, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).writeBytes(buf, offset + 4, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).writeBytes(buf, offset + off3.toInt(), value.qs)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q4k

        public val BLCK_SIZE: Int = QK_K

        public fun vecDot(n: Int, xs: List<BlockQ4K>, ys: List<BlockQ8K>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ4kQ8k(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ4kQ8k(n, xs, ys)
            return io.github.kotlinmania.candle.quantized.simd128.vecDotQ4kQ8k(n, xs, ys)
            return BlockQ4K.vecDotUnopt(n, xs, ys)
        }

        public fun vecDot4(n: Int, xs0: List<BlockQ4K>, xs1: List<BlockQ4K>, xs2: List<BlockQ4K>, xs3: List<BlockQ4K>, ys: List<BlockQ8K>): List<Any?> {
            return vecDot4Q4kQ8k(n, xs0, xs1, xs2, xs3, ys)
            val (d0, d1) = BlockQ4K.vecDot2(n, xs0, xs1, ys)
            val (d2, d3) = BlockQ4K.vecDot2(n, xs2, xs3, ys)
            return listOf(d0, d1, d2, d3)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ4K>, ys: List<BlockQ8K>): Float {
            val KMASK1: UInt = 0x3f3f3f3fu
            val KMASK2: UInt = 0x0f0f0f0fu
            val KMASK3: UInt = 0x03030303u
            check(n.isMultipleOf(QK_K)) { "vec_dot_q4k_q8k: $n is not divisible by $qkK" }
            val utmp: UIntArray = UIntArray(4) { 0u }
            val scales: UByteArray = UByteArray(8) { 0u.toUByte() }
            val mins: UByteArray = UByteArray(8) { 0u.toUByte() }
            val aux8: ByteArray = ByteArray(QK_K) { 0.toByte() }
            val aux16: ShortArray = ShortArray(8) { 0.toShort() }
            val sums: FloatArray = FloatArray(8) { 0.0f }
            val aux32: IntArray = IntArray(8) { 0 }
            var sumf = 0.0
            for ((y, x) in (ys.zip(xs))) {
                val q4 = x.qs
                val q8 = y.qs
                aux32.fill(0)
                var a = aux8
                var q41 = q4
                for (unused in 0 until QK_K / 64) {
                    for (l in 0 until 32) {
                        a[l] = (q41[l] and 0xF).toByte()
                    }
                    a = ((a).sliceArray(32 until a.size))
                    for (l1 in 0 until 32) {
                        a[l1] = (q41[l1] shr 4).toByte()
                    }
                    a = ((a).sliceArray(32 until a.size))
                    q41 = ((q41).subList(32, (q41).size))
                }
                run { val subSlice1 = utmp.sliceArray(0 until 3); val subCall0 = LittleEndian.readU32Into(x.scales, subSlice1); subSlice1.copyInto(utmp, destinationOffset = 0); subCall0 }
                utmp[3] = ((utmp[2] shr 4) and KMASK2) or (((utmp[1] shr 6) and KMASK3) shl 4)
                val uaux = utmp[1] and KMASK1
                utmp[1] = (utmp[2] and KMASK2) or (((utmp[0] shr 6) and KMASK3) shl 4)
                utmp[2] = uaux
                utmp[0] = utmp[0] and KMASK1
                // extract scales and mins
                LittleEndian.writeU32Into(((utmp).sliceArray(0 until 2)), scales)
                LittleEndian.writeU32Into(((utmp).sliceArray(2 until 4)), mins)
                var sumi = 0
                for (j in 0 until QK_K / 16) {
                    sumi += y.bsums[j].toInt() * mins[j / 2].toInt()
                }
                var a1 = aux8
                var q81 = q8
                for (scale in scales) {
                    val scale1 = scale.toInt()
                    for (unused1 in 0 until 4) {
                        for (l2 in 0 until 8) {
                            aux16[l2] = q81[l2].toShort() * a1[l2].toShort()
                        }
                        for (l3 in 0 until 8) {
                            aux32[l3] += scale1 * aux16[l3].toInt()
                        }
                        q81 = ((q81).subList(8, (q81).size))
                        a1 = ((a1).sliceArray(8 until a1.size))
                    }
                }
                val d = x.d.toF32() * y.d
                for (l4 in 0 until 8) {
                    sums[l4] += d * aux32[l4].toFloat()
                }
                val dmin = x.dmin.toF32() * y.d
                sumf -= dmin * sumi.toFloat()
            }
            return sumf + sums.sum<Float>()
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ4K>) {
            for ((block, x) in groupForQuantization(xs, ys)) {
                val mins: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val scales: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val (xChunks, _) = x.asChunks(32)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    run { val (destructVal0, destructVal1) = makeQkx1Quants(15, 5, xScaleSlice); scales[j] = destructVal0; mins[j] = destructVal1 }
                }
                // get max scale and max min and ensure they are >= 0.0
                val maxScale = scales.fold(0.0, { max, value -> value.max(max) })
                val maxMin = mins.fold(0.0, { max, value -> value.max(max) })
                val invScale =
                    if (maxScale > 0.0) {
                        63.0 / maxScale
                    } else {
                        0.0
                    }
                val invMin =
                    if (maxMin > 0.0) {
                        63.0 / maxMin
                    } else {
                        0.0
                    }
                for (j1 in 0 until QK_K / 32) {
                    val ls = nearestInt(invScale * scales[j1]).min(63).toUByte()
                    val lm = nearestInt(invMin * mins[j1]).min(63).toUByte()
                    if (j1 < 4) {
                        block.scales[j1] = ls
                        block.scales[j1 + 4] = lm
                    } else {
                        block.scales[j1 + 4] = (ls and 0xFu.toUByte()) or (((lm and 0xFu.toUByte()).toUInt() shl 4).toUByte())
                        block.scales[j1 - 4] = block.scales[j1 - 4] or ((((ls.toUInt() shr 4).toUByte()).toUInt() shl 6).toUByte())
                        block.scales[j1] = block.scales[j1] or ((((lm.toUInt() shr 4).toUByte()).toUInt() shl 6).toUByte())
                    }
                }
                block.d = F16.fromF32(maxScale / 63.0)
                block.dmin = F16.fromF32(maxMin / 63.0)
                val l: UByteArray = UByteArray(QK_K) { 0u.toUByte() }
                for (j2 in 0 until QK_K / 32) {
                    val (sc, m) = getScaleMinK4(j2, block.scales)
                    val d = block.d.toF32() * sc.toFloat()
                    if (d != 0.0f) {
                        val dm = block.dmin.toF32() * m.toFloat()
                        for (ii in 0 until 32) {
                            val lVal = nearestInt((x[32 * j2 + ii] + dm) / d)
                            l[32 * j2 + ii] = lVal.clamp(0, 15).toUByte()
                        }
                    }
                }
                val q = block.qs
                for (j3 in (0 until QK_K).stepBy(64)) {
                    for (lVal1 in 0 until 32) {
                        val offsetIndex = (j3 / 64) * 32 + lVal1
                        q[offsetIndex] = l[j3 + lVal1] or ((l[j3 + lVal1 + 32].toUInt() shl 4).toUByte())
                    }
                }
            }
        }

        public fun fromFloatImatrix(xs: List<Float>, ys: MutableList<BlockQ4K>, imatrixWeights: List<Float>, nPerRow: Int) {
            for ((sblkIdx, block, x) in groupForQuantization(xs, ys).intoIter().mapIndexed { index, item -> Pair(index, item) }) {
                val mins: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val scales: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val weights: FloatArray = FloatArray(32) { 0.0f }
                val sw: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val ls: UByteArray = UByteArray(QK_K / 32) { 0u.toUByte() }
                val lm: UByteArray = UByteArray(QK_K / 32) { 0u.toUByte() }
                val sumX2 = x.iter().map({ x1 -> x1 * x1 }).sum<Float>()
                val sigma2 = 2.0f * sumX2 / QK_K.toFloat()
                val (xChunks, _) = x.asChunks(32)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    for ((l, wElem, xElem) in (weights.zip(xScaleSlice)).mapIndexed { index, item -> Pair(index, item) }) {
                        val imatrixRow = sblkIdx % (nPerRow / QK_K)
                        val imatrixW = imatrixWeights[imatrixRow * QK_K + 32 * j + l]
                        wElem = imatrixW * kmSqrtf32((sigma2 + xElem * xElem))
                    }
                    val sumw = weights.sum<Float>()
                    sw[j] = sumw
                    run { val (destructVal0, destructVal1) = makeQkx3Quants(15, xScaleSlice, weights, -0.9f, 0.05f, 36, false); scales[j] = destructVal0; mins[j] = destructVal1 }
                }
                val dBlock = makeQpQuants(QK_K / 32, 63u.toUByte(), scales, ls, sw)
                val mBlock = makeQpQuants(QK_K / 32, 63u.toUByte(), mins, lm, sw)
                for (j1 in 0 until QK_K / 32) {
                    val lsVal = ls[j1]
                    val lmVal = lm[j1]
                    if (j1 < 4) {
                        block.scales[j1] = lsVal
                        block.scales[j1 + 4] = lmVal
                    } else {
                        block.scales[j1 + 4] = (lsVal and 0xFu.toUByte()) or (((lmVal and 0xFu.toUByte()).toUInt() shl 4).toUByte())
                        block.scales[j1 - 4] = block.scales[j1 - 4] or ((((lsVal.toUInt() shr 4).toUByte()).toUInt() shl 6).toUByte())
                        block.scales[j1] = block.scales[j1] or ((((lmVal.toUInt() shr 4).toUByte()).toUInt() shl 6).toUByte())
                    }
                }
                block.d = F16.fromF32(dBlock)
                block.dmin = F16.fromF32(mBlock)
                val l1: UByteArray = UByteArray(QK_K) { 0u.toUByte() }
                for (j2 in 0 until QK_K / 32) {
                    val (sc, m) = getScaleMinK4(j2, block.scales)
                    val d = block.d.toF32() * sc.toFloat()
                    if (d != 0.0f) {
                        val dm = block.dmin.toF32() * m.toFloat()
                        for (ii in 0 until 32) {
                            val lVal = nearestInt((x[32 * j2 + ii] + dm) / d)
                            l1[32 * j2 + ii] = lVal.clamp(0, 15).toUByte()
                        }
                    }
                }
                val q = block.qs
                for (j3 in (0 until QK_K).stepBy(64)) {
                    for (lVal1 in 0 until 32) {
                        val offsetIndex = (j3 / 64) * 32 + lVal1
                        q[offsetIndex] = l1[j3 + lVal1] or ((l1[j3 + lVal1 + 32].toUInt() shl 4).toUByte())
                    }
                }
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L735
        public fun toFloat(xs: List<BlockQ4K>, ys: MutableList<Float>) {
            for ((block, y) in groupForDequantization(xs, ys)) {
                val d = block.d.toF32()
                val min = block.dmin.toF32()
                val q = block.qs
                var isMatch = 0
                var ysIndex = 0
                for (j in (0 until QK_K).stepBy(64)) {
                    val q1 = ((q).subList(j / 2, j / 2 + 32))
                    val (sc, m) = getScaleMinK4(isMatch, block.scales)
                    val d1 = d * sc.toFloat()
                    val m1 = min * m.toFloat()
                    val (sc1, m1) = getScaleMinK4(isMatch + 1, block.scales)
                    val d2 = d * sc1.toFloat()
                    val m2 = min * m1
                    for (q2 in q1) {
                        y[ysIndex] = d1 * (q2 and 0xF).toFloat() - m1
                        ysIndex += 1
                    }
                    for (q3 in q1) {
                        y[ysIndex] = d2 * (q3 shr 4).toFloat() - m2
                        ysIndex += 1
                    }
                    isMatch += 2
                }
            }
        }
    }
}

public class BlockQ5K(
    public var d: F16 = F16(),
    public var dmin: F16 = F16(),
    public var scales: UByteArray = UByteArray(K_SCALE_SIZE),
    public var qh: UByteArray = UByteArray(QK_K / 8),
    public var qs: UByteArray = UByteArray(QK_K / 2),
) : GgmlType<BlockQ5K, BlockQ8K> {
    public fun clone(): BlockQ5K = BlockQ5K(d, dmin, scales, qh, qs)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ5K> =
            object : TypeLayout<BlockQ5K> {
                override val alignBytes: Long = 2L
                private val off3: Long = alignUpBytes((4L + ((K_SCALE_SIZE).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                private val off4: Long = alignUpBytes((off3 + ((QK_K / 8).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                override val sizeBytes: Long = alignUpBytes((off4 + ((QK_K / 2).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ5K =
                    BlockQ5K(
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + 2L),
                        (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).readNative(addr + 4L),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).readNative(addr + off3),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).readNative(addr + off4),
                    )
                override fun writeNative(addr: Long, value: BlockQ5K) {
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + 2L, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).writeNative(addr + 4L, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).writeNative(addr + off3, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).writeNative(addr + off4, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ5K =
                    BlockQ5K(
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + 2),
                        (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).readBytes(buf, offset + 4),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).readBytes(buf, offset + off3.toInt()),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).readBytes(buf, offset + off4.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ5K) {
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset, value.d)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + 2, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray((K_SCALE_SIZE).toInt())).writeBytes(buf, offset + 4, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 8).toInt())).writeBytes(buf, offset + off3.toInt(), value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).writeBytes(buf, offset + off4.toInt(), value.qs)
                }
            }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L928
        public val DTYPE: GgmlDType = GgmlDType.Q5k

        public val BLCK_SIZE: Int = QK_K

        public fun vecDot(n: Int, xs: List<BlockQ5K>, ys: List<BlockQ8K>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ5kQ8k(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ5kQ8k(n, xs, ys)
            return BlockQ5K.vecDotUnopt(n, xs, ys)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ5K>, ys: List<BlockQ8K>): Float {
            val KMASK1: UInt = 0x3f3f3f3fu
            val KMASK2: UInt = 0x0f0f0f0fu
            val KMASK3: UInt = 0x03030303u
            check(n.isMultipleOf(QK_K)) { "vec_dot_q5k_q8k: $n is not divisible by $qkK" }
            val utmp: UIntArray = UIntArray(4) { 0u }
            val scales: UByteArray = UByteArray(8) { 0u.toUByte() }
            val mins: UByteArray = UByteArray(8) { 0u.toUByte() }
            val aux8: ByteArray = ByteArray(QK_K) { 0.toByte() }
            val aux16: ShortArray = ShortArray(8) { 0.toShort() }
            val sums: FloatArray = FloatArray(8) { 0.0f }
            val aux32: IntArray = IntArray(8) { 0 }
            var sumf = 0.0
            for ((y, x) in (ys.zip(xs))) {
                val q5 = x.qs
                val hm = x.qh
                val q8 = y.qs
                aux32.fill(0)
                var a = aux8
                var q51 = q5
                var m = 1u.toUByte()
                for (unused in 0 until QK_K / 64) {
                    for (l in 0 until 32) {
                        a[l] = (q51[l] and 0xF).toByte()
                        a[l] +=
                            if (hm[l] and m != 0u.toUByte()) {
                                16
                            } else {
                                0
                            }
                    }
                    a = ((a).sliceArray(32 until a.size))
                    m = ((m).toUInt() shl 1).toUByte()
                    for (l1 in 0 until 32) {
                        a[l1] = (q51[l1] shr 4).toByte()
                        a[l1] +=
                            if (hm[l1] and m != 0u.toUByte()) {
                                16
                            } else {
                                0
                            }
                    }
                    a = ((a).sliceArray(32 until a.size))
                    m = ((m).toUInt() shl 1).toUByte()
                    q51 = ((q51).subList(32, (q51).size))
                }
                run { val subSlice1 = utmp.sliceArray(0 until 3); val subCall0 = LittleEndian.readU32Into(x.scales, subSlice1); subSlice1.copyInto(utmp, destinationOffset = 0); subCall0 }
                utmp[3] = ((utmp[2] shr 4) and KMASK2) or (((utmp[1] shr 6) and KMASK3) shl 4)
                val uaux = utmp[1] and KMASK1
                utmp[1] = (utmp[2] and KMASK2) or (((utmp[0] shr 6) and KMASK3) shl 4)
                utmp[2] = uaux
                utmp[0] = utmp[0] and KMASK1
                // extract scales and mins
                LittleEndian.writeU32Into(((utmp).sliceArray(0 until 2)), scales)
                LittleEndian.writeU32Into(((utmp).sliceArray(2 until 4)), mins)
                var sumi = 0
                for (j in 0 until QK_K / 16) {
                    sumi += y.bsums[j].toInt() * mins[j / 2].toInt()
                }
                var a1 = aux8
                var q81 = q8
                for (scale in scales) {
                    val scale1 = scale.toInt()
                    for (unused1 in 0 until 4) {
                        for (l2 in 0 until 8) {
                            aux16[l2] = q81[l2].toShort() * a1[l2].toShort()
                        }
                        for (l3 in 0 until 8) {
                            aux32[l3] += scale1 * aux16[l3].toInt()
                        }
                        q81 = ((q81).subList(8, (q81).size))
                        a1 = ((a1).sliceArray(8 until a1.size))
                    }
                }
                val d = x.d.toF32() * y.d
                for (l4 in 0 until 8) {
                    sums[l4] += d * aux32[l4].toFloat()
                }
                val dmin = x.dmin.toF32() * y.d
                sumf -= dmin * sumi.toFloat()
            }
            return sumf + sums.sum<Float>()
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L793
        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ5K>) {
            for ((block, x) in groupForQuantization(xs, ys)) {
                val mins: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val scales: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val (xChunks, _) = x.asChunks(32)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    run { val (destructVal0, destructVal1) = makeQkx1Quants(31, 5, xScaleSlice); scales[j] = destructVal0; mins[j] = destructVal1 }
                }
                // get max scale and max min and ensure they are >= 0.0
                val maxScale = scales.fold(0.0, { max, value -> value.max(max) })
                val maxMin = mins.fold(0.0, { max, value -> value.max(max) })
                val invScale =
                    if (maxScale > 0.0) {
                        63.0 / maxScale
                    } else {
                        0.0
                    }
                val invMin =
                    if (maxMin > 0.0) {
                        63.0 / maxMin
                    } else {
                        0.0
                    }
                for (j1 in 0 until QK_K / 32) {
                    val ls = nearestInt(invScale * scales[j1]).min(63).toUByte()
                    val lm = nearestInt(invMin * mins[j1]).min(63).toUByte()
                    if (j1 < 4) {
                        block.scales[j1] = ls
                        block.scales[j1 + 4] = lm
                    } else {
                        block.scales[j1 + 4] = (ls and 0xFu.toUByte()) or (((lm and 0xFu.toUByte()).toUInt() shl 4).toUByte())
                        block.scales[j1 - 4] = block.scales[j1 - 4] or ((((ls.toUInt() shr 4).toUByte()).toUInt() shl 6).toUByte())
                        block.scales[j1] = block.scales[j1] or ((((lm.toUInt() shr 4).toUByte()).toUInt() shl 6).toUByte())
                    }
                }
                block.d = F16.fromF32(maxScale / 63.0)
                block.dmin = F16.fromF32(maxMin / 63.0)
                val l: UByteArray = UByteArray(QK_K) { 0u.toUByte() }
                for (j2 in 0 until QK_K / 32) {
                    val (sc, m) = getScaleMinK4(j2, block.scales)
                    val d = block.d.toF32() * sc.toFloat()
                    if (d == 0.0f) {
                        continue
                    }
                    val dm = block.dmin.toF32() * m.toFloat()
                    for (ii in 0 until 32) {
                        val ll = nearestInt((x[32 * j2 + ii] + dm) / d)
                        l[32 * j2 + ii] = ll.clamp(0, 31).toUByte()
                    }
                }
                val qh = block.qh
                val ql = block.qs
                qh.fill(0)
                var m1 = 1
                var m2 = 2
                for (n in (0 until QK_K).stepBy(64)) {
                    val offset = (n / 64) * 32
                    for (j3 in 0 until 32) {
                        var l1 = l[n + j3]
                        if (l1 > 15u.toUByte()) {
                            l1 -= 16u.toUByte()
                            qh[j3] = qh[j3] or m1
                        }
                        var l2 = l[n + j3 + 32]
                        if (l2 > 15u.toUByte()) {
                            l2 -= 16u.toUByte()
                            qh[j3] = qh[j3] or m2
                        }
                        ql[offset + j3] = l1 or ((l2.toUInt() shl 4).toUByte())
                    }
                    m1 = m1 shl 2
                    m2 = m2 shl 2
                }
            }
        }

        public fun fromFloatImatrix(xs: List<Float>, ys: MutableList<BlockQ5K>, imatrixWeights: List<Float>, nPerRow: Int) {
            for ((sblkIdx, block, x) in groupForQuantization(xs, ys).intoIter().mapIndexed { index, item -> Pair(index, item) }) {
                val mins: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val scales: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val weights: FloatArray = FloatArray(32) { 0.0f }
                val sw: FloatArray = FloatArray(QK_K / 32) { 0.0f }
                val ls: UByteArray = UByteArray(QK_K / 32) { 0u.toUByte() }
                val lm: UByteArray = UByteArray(QK_K / 32) { 0u.toUByte() }
                val sumX2 = x.iter().map({ x1 -> x1 * x1 }).sum<Float>()
                val sigma2 = 2.0f * sumX2 / QK_K.toFloat()
                val (xChunks, _) = x.asChunks(32)
                for ((j, xScaleSlice) in xChunks.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    for ((l, wElem, xElem) in (weights.zip(xScaleSlice)).mapIndexed { index, item -> Pair(index, item) }) {
                        val imatrixRow = sblkIdx % (nPerRow / QK_K)
                        val imatrixW = imatrixWeights[imatrixRow * QK_K + 32 * j + l]
                        wElem = imatrixW * kmSqrtf32((sigma2 + xElem * xElem))
                    }
                    val sumw = weights.sum<Float>()
                    sw[j] = sumw
                    run { val (destructVal0, destructVal1) = makeQkx3Quants(31, xScaleSlice, weights, -0.9f, 0.05f, 36, false); scales[j] = destructVal0; mins[j] = destructVal1 }
                }
                val dBlock = makeQpQuants(QK_K / 32, 63u.toUByte(), scales, ls, sw)
                val mBlock = makeQpQuants(QK_K / 32, 63u.toUByte(), mins, lm, sw)
                for (j1 in 0 until QK_K / 32) {
                    val lsVal = ls[j1].min(63u.toUByte())
                    val lmVal = lm[j1].min(63u.toUByte())
                    if (j1 < 4) {
                        block.scales[j1] = lsVal
                        block.scales[j1 + 4] = lmVal
                    } else {
                        block.scales[j1 + 4] = (lsVal and 0xF) or ((lmVal and 0xF) shl 4)
                        block.scales[j1 - 4] = block.scales[j1 - 4] or ((lsVal shr 4) shl 6)
                        block.scales[j1] = block.scales[j1] or ((lmVal shr 4) shl 6)
                    }
                }
                block.d = F16.fromF32(dBlock)
                block.dmin = F16.fromF32(mBlock)
                var l1: UByteArray = UByteArray(QK_K) { 0u.toUByte() }
                for (j2 in 0 until QK_K / 32) {
                    val (sc, m) = getScaleMinK4(j2, block.scales)
                    val d = block.d.toF32() * sc.toFloat()
                    if (d != 0.0f) {
                        val dm = block.dmin.toF32() * m.toFloat()
                        for (ii in 0 until 32) {
                            val lVal = nearestInt((x[32 * j2 + ii] + dm) / d)
                            l1[32 * j2 + ii] = lVal.clamp(0, 31).toUByte()
                        }
                    }
                }
                val qh = block.qh
                val ql = block.qs
                qh.fill(0)
                var m1 = 1
                var m2 = 2
                for (n in (0 until QK_K).stepBy(64)) {
                    val offset = (n / 64) * 32
                    for (j3 in 0 until 32) {
                        var l1 = l1[n + j3]
                        if (l1 > 15u.toUByte()) {
                            l1 -= 16u.toUByte()
                            qh[j3] = qh[j3] or m1
                        }
                        var l2 = l1[n + j3 + 32]
                        if (l2 > 15) {
                            l2 -= 16
                            qh[j3] = qh[j3] or m2
                        }
                        ql[offset + j3] = l1 or ((l2.toUInt() shl 4).toUByte())
                    }
                    m1 = m1 shl 2
                    m2 = m2 shl 2
                }
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L928
        public fun toFloat(xs: List<BlockQ5K>, ys: MutableList<Float>) {
            for ((block, y) in groupForDequantization(xs, ys)) {
                val d = block.d.toF32()
                val min = block.dmin.toF32()
                val ql = block.qs
                val qh = block.qh
                var isMatch = 0
                var u1 = 1
                var u2 = 2
                var ysIndex = 0
                for (j in (0 until QK_K).stepBy(64)) {
                    val ql1 = ((ql).subList(j / 2, j / 2 + 32))
                    val (sc, m) = getScaleMinK4(isMatch, block.scales)
                    val d1 = d * sc.toFloat()
                    val m1 = min * m.toFloat()
                    val (sc1, m1) = getScaleMinK4(isMatch + 1, block.scales)
                    val d2 = d * sc1.toFloat()
                    val m2 = min * m1
                    for ((ql2, qh1) in (ql1.iter().zip(qh))) {
                        val toAdd =
                            if (qh1 and u1 != 0) {
                                16.0f
                            } else {
                                0.0f
                            }
                        y[ysIndex] = d1 * ((ql2 and 0xF).toFloat() + toAdd) - m1
                        ysIndex += 1
                    }
                    for ((ql3, qh2) in (ql1.iter().zip(qh))) {
                        val toAdd1 =
                            if (qh2 and u2 != 0) {
                                16.0f
                            } else {
                                0.0f
                            }
                        y[ysIndex] = d2 * ((ql3 shr 4).toFloat() + toAdd1) - m2
                        ysIndex += 1
                    }
                    isMatch += 2
                    u1 = u1 shl 2
                    u2 = u2 shl 2
                }
            }
        }
    }
}

public class BlockQ6K(
    public var ql: UByteArray = UByteArray(QK_K / 2),
    public var qh: UByteArray = UByteArray(QK_K / 4),
    public var scales: ByteArray = ByteArray(QK_K / 16),
    public var d: F16 = F16(),
) : GgmlType<BlockQ6K, BlockQ8K> {
    public fun clone(): BlockQ6K = BlockQ6K(ql, qh, scales, d)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ6K> =
            object : TypeLayout<BlockQ6K> {
                override val alignBytes: Long = 2L
                private val off1: Long = alignUpBytes(((QK_K / 2).toLong() * (PrimitiveLayouts.U8).strideBytes), 1L)
                private val off2: Long = alignUpBytes((off1 + ((QK_K / 4).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                private val off3: Long = alignUpBytes((off2 + ((QK_K / 16).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override val sizeBytes: Long = alignUpBytes((off3 + 2L), 2L)
                override fun readNative(addr: Long): BlockQ6K =
                    BlockQ6K(
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).readNative(addr),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).readNative(addr + off1),
                        (PrimitiveArrayLayouts.byteArray((QK_K / 16).toInt())).readNative(addr + off2),
                        (PrimitiveLayouts.F16_LAYOUT).readNative(addr + off3),
                    )
                override fun writeNative(addr: Long, value: BlockQ6K) {
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).writeNative(addr, value.ql)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).writeNative(addr + off1, value.qh)
                    (PrimitiveArrayLayouts.byteArray((QK_K / 16).toInt())).writeNative(addr + off2, value.scales)
                    (PrimitiveLayouts.F16_LAYOUT).writeNative(addr + off3, value.d)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ6K =
                    BlockQ6K(
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).readBytes(buf, offset + off1.toInt()),
                        (PrimitiveArrayLayouts.byteArray((QK_K / 16).toInt())).readBytes(buf, offset + off2.toInt()),
                        (PrimitiveLayouts.F16_LAYOUT).readBytes(buf, offset + off3.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ6K) {
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2).toInt())).writeBytes(buf, offset, value.ql)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4).toInt())).writeBytes(buf, offset + off1.toInt(), value.qh)
                    (PrimitiveArrayLayouts.byteArray((QK_K / 16).toInt())).writeBytes(buf, offset + off2.toInt(), value.scales)
                    (PrimitiveLayouts.F16_LAYOUT).writeBytes(buf, offset + off3.toInt(), value.d)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q6k

        public val BLCK_SIZE: Int = QK_K

        public fun vecDot(n: Int, xs: List<BlockQ6K>, ys: List<BlockQ8K>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ6kQ8k(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ6kQ8k(n, xs, ys)
            return io.github.kotlinmania.candle.quantized.simd128.vecDotQ6kQ8k(n, xs, ys)
            return BlockQ6K.vecDotUnopt(n, xs, ys)
        }

        public fun vecDot4(n: Int, xs0: List<BlockQ6K>, xs1: List<BlockQ6K>, xs2: List<BlockQ6K>, xs3: List<BlockQ6K>, ys: List<BlockQ8K>): List<Any?> {
            if (hasAvx2Fma()) {
                // Check the runtime feature set once for the whole output quad.
                return listOf(vecDotQ6kQ8k(n, xs0, ys), vecDotQ6kQ8k(n, xs1, ys), vecDotQ6kQ8k(n, xs2, ys), vecDotQ6kQ8k(n, xs3, ys))
            }
            return vecDot4Q6kQ8k(n, xs0, xs1, xs2, xs3, ys)
            val (d0, d1) = BlockQ6K.vecDot2(n, xs0, xs1, ys)
            val (d2, d3) = BlockQ6K.vecDot2(n, xs2, xs3, ys)
            return listOf(d0, d1, d2, d3)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ6K>, ys: List<BlockQ8K>): Float {
            check(n.isMultipleOf(QK_K)) { "vec_dot_q6k_q8k: $n is not divisible by $qkK" }
            val aux8 = ByteArray(QK_K) { 0 }
            val aux16 = ShortArray(8) { 0 }
            val sums = MutableList(8) { 0.0f }
            val aux32 = MutableList(8) { 0.0f }
            for ((x, y) in (xs.zip(ys))) {
                val q4 = x.ql
                val qh = x.qh
                val q8 = y.qs
                aux32.fill(0.0f)
                for (j in (0 until QK_K).stepBy(128)) {
                    val aux81 = ((aux8).sliceArray(j until aux8.size))
                    val q41 = ((q4).subList(j / 2, (q4).size))
                    val qh1 = ((qh).subList(j / 4, (qh).size))
                    for (l in 0 until 32) {
                        aux81[l] = (((q41[l] and 0xF) or ((qh1[l] and 3) shl 4)).toInt() - 32).toByte()
                        aux81[l + 32] = (((q41[l + 32] and 0xF) or (((qh1[l] shr 2) and 3) shl 4)).toInt() - 32).toByte()
                        aux81[l + 64] = (((q41[l] shr 4) or (((qh1[l] shr 4) and 3) shl 4)).toInt() - 32).toByte()
                        aux81[l + 96] = (((q41[l + 32] shr 4) or (((qh1[l] shr 6) and 3) shl 4)).toInt() - 32).toByte()
                    }
                }
                for ((j1, scale) in x.scales.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    val scale1 = scale.toFloat()
                    val q81 = ((q8).subList(16 * j1, (q8).size))
                    val aux82 = ((aux8).sliceArray(16 * j1 until aux8.size))
                    for (l1 in 0 until 8) {
                        aux16[l1] = q81[l1].toShort() * aux82[l1].toShort()
                    }
                    for (l2 in 0 until 8) {
                        aux32[l2] += scale1 * aux16[l2].toFloat()
                    }
                    val q82 = ((q81).subList(8, (q81).size))
                    val aux83 = ((aux82).subList(8, (aux82).size))
                    for (l3 in 0 until 8) {
                        aux16[l3] = q82[l3].toShort() * aux83[l3].toShort()
                    }
                    for (l4 in 0 until 8) {
                        aux32[l4] += scale1 * aux16[l4].toFloat()
                    }
                }
                val d = x.d.toF32() * y.d
                for ((sum, a) in (ArrayDeque(sums).zip(ArrayDeque(aux32)))) {
                    sum += a * d
                }
            }
            return ArrayDeque(sums).sum()
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ6K>) {
            check(xs.size == ys.size * BlockQ6K.BLCK_SIZE)
            val localStorageL2140C8 = AddressableArrayLocal.fromByteArray(ByteArray(QK_K) { 0 })
            val l by localStorageL2140C8
            val scales = MutableList(QK_K / 16) { 0.0f }
            var x = xs.asPtr()
            val l1 = localStorageL2140C8.elementMutPtr(0)
            for (y in ArrayDeque(ys)) {
                var maxScale = 0.0f
                var maxAbsScale = 0.0f
                for ((ib, scale) in ArrayDeque(scales).mapIndexed { index, item -> Pair(index, item) }) {
                    val scale = makeQxQuants(16, 32, x.add((16 * ib).toInt(), PrimitiveLayouts.F32), l1.add(16 * ib), 1, ConstPtr(0L))
                    scale = scale
                    val absScale = kmFabsf32(scale)
                    if (absScale > maxAbsScale) {
                        maxAbsScale = absScale
                        maxScale = scale
                    }
                }
                val iscale = -128.0f / maxScale
                y.d = F16.fromF32(1.0 / iscale)
                for ((yScale, scale1) in (y.scales.iterMut().zip(ArrayDeque(scales)))) {
                    yScale = nearestInt(iscale * scale1).min(127).toByte()
                }
                for ((j, yScale1) in y.scales.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    val d = y.d.toF32() * yScale1.toFloat()
                    if (d == 0.0f) {
                        continue
                    }
                    for (ii in 0 until 16) {
                        val ll = nearestInt((PrimitiveLayouts.F32).readNative((x.add((16.0f * j + ii).toInt(), PrimitiveLayouts.F32)).rawAddress) / d).clamp(-32, 31)
                        l1.add(16 * j + ii) = (ll + 32).toByte()
                    }
                }
                var ql = y.ql.asMutPtr()
                var qh = y.qh.asMutPtr()
                for (j1 in (0 until QK_K).stepBy(128)) {
                    for (lIdx in 0 until 32) {
                        val q1 = l1.add(j1 + lIdx) and 0xF
                        val q2 = l1.add(j1 + lIdx + 32) and 0xF
                        val q3 = l1.add(j1 + lIdx + 64) and 0xF
                        val q4 = l1.add(j1 + lIdx + 96) and 0xF
                        ql.add(lIdx) = (q1 or (q3 shl 4)).toUByte()
                        ql.add(lIdx + 32) = (q2 or (q4 shl 4)).toUByte()
                        qh.add(lIdx) = ((l1.add(j1 + lIdx) shr 4) or ((l1.add(j1 + lIdx + 32) shr 4) shl 2) or ((l1.add(j1 + lIdx + 64) shr 4) shl 4) or ((l1.add(j1 + lIdx + 96) shr 4) shl 6)).toUByte()
                    }
                    ql = ql.add(64)
                    qh = qh.add(32)
                }
                x = x.add(QK_K, PrimitiveLayouts.F32)
            }
        }

        public fun fromFloatImatrix(xs: List<Float>, ys: MutableList<BlockQ6K>, imatrixWeights: List<Float>, nPerRow: Int) {
            check(xs.size == ys.size * BlockQ6K.BLCK_SIZE)
            val localStorageL2212C8 = AddressableArrayLocal.fromByteArray(ByteArray(QK_K) { 0 })
            val l by localStorageL2212C8
            val scales = MutableList(QK_K / 16) { 0.0f }
            var x = xs.asPtr()
            val imatrixWeights1 = imatrixWeights.asPtr()
            val l1 = localStorageL2212C8.elementMutPtr(0)
            for ((sblkIdx, y) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                var maxScale = 0.0f
                var maxAbsScale = 0.0f
                for ((ib, scale) in ArrayDeque(scales).mapIndexed { index, item -> Pair(index, item) }) {
                    val imatrixRow = sblkIdx % (nPerRow / QK_K)
                    val scale = makeQxQuants(16, 32, x.add((16 * ib).toInt(), PrimitiveLayouts.F32), l1.add(16 * ib), 1, imatrixWeights1.add(QK_K * imatrixRow + 16 * ib))
                    scale = scale
                    val absScale = kmFabsf32(scale)
                    if (absScale > maxAbsScale) {
                        maxAbsScale = absScale
                        maxScale = scale
                    }
                }
                val iscale = -128.0f / maxScale
                y.d = F16.fromF32(1.0 / iscale)
                for ((yScale, scale1) in (y.scales.iterMut().zip(ArrayDeque(scales)))) {
                    yScale = nearestInt(iscale * scale1).min(127).toByte()
                }
                for ((j, yScale1) in y.scales.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    val d = y.d.toF32() * yScale1.toFloat()
                    if (d == 0.0f) {
                        continue
                    }
                    for (ii in 0 until 16) {
                        val ll = nearestInt((PrimitiveLayouts.F32).readNative((x.add((16.0f * j + ii).toInt(), PrimitiveLayouts.F32)).rawAddress) / d).clamp(-32, 31)
                        l1.add(16 * j + ii) = (ll + 32).toByte()
                    }
                }
                var ql = y.ql.asMutPtr()
                var qh = y.qh.asMutPtr()
                for (j1 in (0 until QK_K).stepBy(128)) {
                    for (lIdx in 0 until 32) {
                        val q1 = l1.add(j1 + lIdx) and 0xF
                        val q2 = l1.add(j1 + lIdx + 32) and 0xF
                        val q3 = l1.add(j1 + lIdx + 64) and 0xF
                        val q4 = l1.add(j1 + lIdx + 96) and 0xF
                        ql.add(lIdx) = (q1 or (q3 shl 4)).toUByte()
                        ql.add(lIdx + 32) = (q2 or (q4 shl 4)).toUByte()
                        qh.add(lIdx) = ((l1.add(j1 + lIdx) shr 4) or ((l1.add(j1 + lIdx + 32) shr 4) shl 2) or ((l1.add(j1 + lIdx + 64) shr 4) shl 4) or ((l1.add(j1 + lIdx + 96) shr 4) shl 6)).toUByte()
                    }
                    ql = ql.add(64)
                    qh = qh.add(32)
                }
                x = x.add(QK_K, PrimitiveLayouts.F32)
            }
        }

        // https://github.com/ggerganov/llama.cpp/blob/8183159cf3def112f6d1fe94815fce70e1bffa12/kQuants.c#L1067
        public fun toFloat(xs: List<BlockQ6K>, ys: MutableList<Float>) {
            val k = ys.size
            check(k.isMultipleOf(QK_K)) { "dequantize_row_q6k: $k is not divisible by $qkK" }
            for ((idxX, x) in xs.mapIndexed { index, item -> Pair(index, item) }) {
                val d = x.d.toF32()
                val ql = x.ql
                val qh = x.qh
                val sc = x.scales
                for (n in (0 until QK_K).stepBy(128)) {
                    val idx = n / 128
                    val ys1 = ys.subList(idxX * QK_K + n, ys.size)
                    val sc1 = ((sc).subList(8 * idx, (sc).size))
                    val ql1 = ((ql).subList(64 * idx, (ql).size))
                    val qh1 = ((qh).subList(32 * idx, (qh).size))
                    for (l in 0 until 32) {
                        val isMatch = l / 16
                        val q1 = ((ql1[l] and 0xF) or ((qh1[l] and 3) shl 4)).toByte() - 32
                        val q2 = ((ql1[l + 32] and 0xF) or (((qh1[l] shr 2) and 3) shl 4)).toByte() - 32
                        val q3 = ((ql1[l] shr 4) or (((qh1[l] shr 4) and 3) shl 4)).toByte() - 32
                        val q4 = ((ql1[l + 32] shr 4) or (((qh1[l] shr 6) and 3) shl 4)).toByte() - 32
                        ys1[l] = d * sc1[isMatch].toFloat() * q1.toFloat()
                        ys1[l + 32] = d * sc1[isMatch + 2].toFloat() * q2.toFloat()
                        ys1[l + 64] = d * sc1[isMatch + 4].toFloat() * q3.toFloat()
                        ys1[l + 96] = d * sc1[isMatch + 6].toFloat() * q4.toFloat()
                    }
                }
            }
        }
    }
}

public class BlockQ8K(
    public var d: Float = 0.0f,
    public var qs: ByteArray = ByteArray(QK_K),
    public var bsums: ShortArray = ShortArray(QK_K / 16),
) : GgmlType<BlockQ8K, BlockQ8K> {
    public fun clone(): BlockQ8K = BlockQ8K(d, qs, bsums)

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ8K> =
            object : TypeLayout<BlockQ8K> {
                override val alignBytes: Long = 4L
                private val off2: Long = alignUpBytes((4L + ((QK_K).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override val sizeBytes: Long = alignUpBytes((off2 + ((QK_K / 16).toLong() * (PrimitiveLayouts.I16).strideBytes)), 4L)
                override fun readNative(addr: Long): BlockQ8K =
                    BlockQ8K(
                        (PrimitiveLayouts.F32).readNative(addr),
                        (PrimitiveArrayLayouts.byteArray((QK_K).toInt())).readNative(addr + 4L),
                        (PrimitiveArrayLayouts.shortArray((QK_K / 16).toInt())).readNative(addr + off2),
                    )
                override fun writeNative(addr: Long, value: BlockQ8K) {
                    (PrimitiveLayouts.F32).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK_K).toInt())).writeNative(addr + 4L, value.qs)
                    (PrimitiveArrayLayouts.shortArray((QK_K / 16).toInt())).writeNative(addr + off2, value.bsums)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ8K =
                    BlockQ8K(
                        (PrimitiveLayouts.F32).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.byteArray((QK_K).toInt())).readBytes(buf, offset + 4),
                        (PrimitiveArrayLayouts.shortArray((QK_K / 16).toInt())).readBytes(buf, offset + off2.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ8K) {
                    (PrimitiveLayouts.F32).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK_K).toInt())).writeBytes(buf, offset + 4, value.qs)
                    (PrimitiveArrayLayouts.shortArray((QK_K / 16).toInt())).writeBytes(buf, offset + off2.toInt(), value.bsums)
                }
            }

        public val DTYPE: GgmlDType = GgmlDType.Q8k

        public val BLCK_SIZE: Int = QK_K

        public fun vecDot(n: Int, xs: List<BlockQ8K>, ys: List<BlockQ8K>): Float {
            if (hasAvx2Fma()) {
                return vecDotQ8kQ8k(n, xs, ys)
            }
            return io.github.kotlinmania.candle.quantized.neon.vecDotQ8kQ8k(n, xs, ys)
            return io.github.kotlinmania.candle.quantized.simd128.vecDotQ8kQ8k(n, xs, ys)
            return BlockQ8K.vecDotUnopt(n, xs, ys)
        }

        public fun vecDotUnopt(n: Int, xs: List<BlockQ8K>, ys: List<BlockQ8K>): Float {
            check(n.isMultipleOf(QK_K)) { "vec_dot_q8k_q8k: $n is not divisible by $qkK" }
            // Generic implementation.
            var sumf = 0.0f
            for ((xs1, ys1) in (xs.zip(ys))) {
                val sumI = (xs1.qs.iter().zip(ys1.qs.iter())).map({ (x, y) -> x.toInt() * y.toInt() }).sum<Int>()
                sumf += sumI.toFloat() * xs1.d * ys1.d
            }
            return sumf
        }

        public fun fromFloat(xs: List<Float>, ys: MutableList<BlockQ8K>) {
            return quantizeRowQ8k(xs, ys)
            val k = xs.size
            check(k.isMultipleOf(QK_K)) { "quantize_row_q8k: $k is not divisible by $qkK" }
            for ((i, y) in ys.mapIndexed { index, item -> Pair(index, item) }) {
                var max = 0.0f
                var amax = 0.0f
                val xs1 = ((xs).subList(i * QK_K, (i + 1) * QK_K))
                for (x in xs1.iter()) {
                    if (amax < x.abs()) {
                        amax = x.abs()
                        max = x
                    }
                }
                if (amax == 0.0f) {
                    y.d = 0.0f
                    y.qs.fill(0)
                    y.bsums.fill(0)
                } else {
                    val iscale = -127.0f / max
                    for ((j, q) in y.qs.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                        val v = (iscale * xs1[j]).round()
                        q = v.clamp(-128.0, 127.0).toByte()
                    }
                    for (j1 in 0 until QK_K / 16) {
                        var sum = 0
                        for (ii in 0 until 16) {
                            sum += y.qs[j1 * 16 + ii].toInt()
                        }
                        y.bsums[j1] = sum.toShort()
                    }
                    y.d = 1.0 / iscale
                }
            }
        }

        public fun toFloat(xs: List<BlockQ8K>, ys: MutableList<Float>) {
            val k = ys.size
            check(k.isMultipleOf(QK_K)) { "dequantize_row_q8k: $k is not divisible by $qkK" }
            for ((i, x) in xs.mapIndexed { index, item -> Pair(index, item) }) {
                for ((j, q) in x.qs.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    ys[i * QK_K + j] = x.d * q.toFloat()
                }
            }
        }
    }
}

/**
 * Number of lhs rows processed against each weight column quad before moving on to the next
 * quad in the generic (non-repacked) CPU matmul. With `m> 1` the quantized lhs tile stays in
 * cache while the rhs quad is streamed through once per tile instead of once per lhs row. This
 * matches the 16-row src1 blocking of `ggmlComputeForwardMulMat`.
 */
public val MATMUL_ROW_TILE: Int = 16

// https://github.com/ggml-org/llama.cpp/blob/aa3ee0eb0b80efca126cedf9bcb4fb5864b46ce3/ggml/src/ggml-cpu/ggml-cpu.c#L1205
public fun <VecDotType, T : GgmlType<T, VecDotType>> matmul(tupleArg0: Triple<Int, Int, Int>, lhs: List<Float>, rhsT: List<T>, dst: MutableList<Float>, vecDot4TFn: (Int, List<T>, List<T>, List<T>, List<T>, List<VecDotType>) -> List<Any?>, vecDot2TFn: (Int, List<T>, List<T>, List<VecDotType>) -> Pair<Float, Float>, vecDotTFn: (Int, List<T>, List<VecDotType>) -> Float): Result<Unit> {
    val (m, k, n) = tupleArg0
    check(T.BLCK_SIZE == T.VecDotType.BLCK_SIZE)
    // Real asserts rather than debug ones: the workers below write `dst` through a raw pointer,
    // so an undersized `dst` would otherwise be written out of bounds instead of panicking.
    check(m * k == lhs.size)
    check(dst.size >= m * n) { "dst too small: ${dst.size} < ${m * n}" }
    val kInBlocks = k.divCeil(T.BLCK_SIZE)
    // Thread-local scratch buffer reused across calls to avoid per-matmul
    // heap allocation of the quantized LHS.
    // Using u64 ensures sufficient alignment regardless of `T.VecDotType`.
    threadLocal(LHS_SCRATCH, std, cell, RefCell, Vec, std, cell, RefCell, new, Vec, new)
    val elemSize = sizeOf<VecDotType>(typeLayoutT = UnresolvedTypeLayout<VecDotType>())
    // Required scratch buffer length in u64
    val requiredScratchLen = (m * kInBlocks * elemSize).divCeil(8)
    return LHS_SCRATCH.with(closure@{ cell ->
        var scratch = cell.borrowMut()
        if (scratch.len() < requiredScratchLen) {
            scratch.resize(requiredScratchLen, 0)
        }
        // SAFETY: u64 ensures sufficient alignment. Resize ensures sufficient size.
        // All elements written before reading.
        val lhsB: MutableList<VecDotType> = linearMutSliceView(mutPtrFromRustCast(scratch.asMutPtr()), (m * kInBlocks).toInt(), UnresolvedTypeLayout<VecDotType>())
        // f32, f16, and bf16 support direct copy
        if (T.DIRECT_COPY) {
            T.VecDotType.directCopy(lhs, lhsB)
        } else {
            for (rowIdx in 0 until m) {
                val lhsBMut = lhsB.subList(rowIdx * kInBlocks, (rowIdx + 1) * kInBlocks)
                val lhs1 = ((lhs).subList(rowIdx * k, (rowIdx + 1) * k))
                T.VecDotType.fromFloat(lhs1, lhsBMut)
            }
        }
        val nQuad = n and 3.inv()
        val quadsTotal = nQuad / 4
        val nTail = n - nQuad
        // 0..=3
        val pool = barrierPool()
        val lhsB1: List<VecDotType> = lhsB
        val dstPtr = dst.asMutPtr().rawAddress.toInt()
        val lhsRow = { rowIdx1: Int -> ((lhsB1).subList(rowIdx1 * kInBlocks, (rowIdx1 + 1) * kInBlocks)) }
        // Four dot products of one lhs row against the column quad starting at `col`.
        // SAFETY (for the raw dst writes below): every (row, column) of dst is written by exactly
        // one work item, so concurrent workers never touch the same element.
        val dotQuad =
            { rowIdx1: Int, col: Int ->
                val (d0, d1, d2, d3) = vecDot4TFn(k, ((rhsT).subList(col * kInBlocks, (col + 1) * kInBlocks)), ((rhsT).subList((col + 1) * kInBlocks, (col + 2) * kInBlocks)), ((rhsT).subList((col + 2) * kInBlocks, (col + 3) * kInBlocks)), ((rhsT).subList((col + 3) * kInBlocks, (col + 4) * kInBlocks)), lhsRow(rowIdx1))
                run {
                    val base = (MutPtr(dstPtr.toLong())).add((rowIdx1 * n + col).toInt(), PrimitiveLayouts.F32)
                    (PrimitiveLayouts.F32).writeNative((base).rawAddress, d0)
                    (PrimitiveLayouts.F32).writeNative((base.add(1, PrimitiveLayouts.F32)).rawAddress, d1)
                    (PrimitiveLayouts.F32).writeNative((base.add(2, PrimitiveLayouts.F32)).rawAddress, d2)
                    (PrimitiveLayouts.F32).writeNative((base.add(3, PrimitiveLayouts.F32)).rawAddress, d3)
                }
            }
        // The 0..=3 columns left over after the quads.
        val dotTail =
            { rowIdx1: Int ->
                val dstRow = linearMutSliceView((MutPtr(dstPtr.toLong())).add((rowIdx1 * n + nQuad).toInt(), PrimitiveLayouts.F32), nTail.toInt(), PrimitiveLayouts.F32)
                if (nTail >= 2) {
                    val col = nQuad
                    val (d0, d1) = vecDot2TFn(k, ((rhsT).subList(col * kInBlocks, (col + 1) * kInBlocks)), ((rhsT).subList((col + 1) * kInBlocks, (col + 2) * kInBlocks)), lhsRow(rowIdx1))
                    dstRow[0] = d0
                    dstRow[1] = d1
                }
                if (nTail and 1 == 1) {
                    val col1 = n - 1
                    dstRow[nTail - 1] = vecDotTFn(k, ((rhsT).subList(col1 * kInBlocks, (col1 + 1) * kInBlocks)), lhsRow(rowIdx1))
                }
            }
        if (m == 1) {
            // Decode: a single row, the column quads are split across the pool.
            val dotRange =
                { range: IntRange ->
                    for (quadIdx in range) {
                        dotQuad(0, quadIdx * 4)
                    }
                }
            if (false && T.DTYPE == GgmlDType.Q6k) {
                // Compact Q6K GEMV has equal-sized dot products; static ranges
                // avoid the shared cursor overhead on this short decode path.
                pool.executeStatic(quadsTotal, dotRange)
            } else {
                pool.executeChunked(quadsTotal, dotRange)
            }
            dotTail(0)
            return@closure RustResult.Ok(Unit)
        }
        // Prefill: the work items are (row tile, column quad) pairs, row tile major, so that a
        // worker walking a range of items keeps one tile of quantized lhs rows hot in L1 and
        // reads each weight quad once per tile instead of once per row.
        val rowTiles = m.divCeil(MATMUL_ROW_TILE)
        pool.executeChunked(rowTiles * quadsTotal, { range ->
            for (item in range) {
                val rowStart = (item / quadsTotal) * MATMUL_ROW_TILE
                val rowEnd = m.min(rowStart + MATMUL_ROW_TILE)
                val col = (item % quadsTotal) * 4
                for (rowIdx1 in rowStart until rowEnd) {
                    dotQuad(rowIdx1, col)
                }
            }
        })
        if (nTail > 0) {
            pool.executeChunked(m, { rows ->
                for (rowIdx1 in rows) {
                    dotTail(rowIdx1)
                }
            })
        }
        RustResult.Ok(Unit)
    })
}

public fun matmulQ4kX8(tupleArg0: Triple<Int, Int, Int>, lhs: List<Float>, repacked: List<BlockQ4Kx8>, dst: MutableList<Float>): Result<Unit> {
    val (m, k, n) = tupleArg0
    check(n.isMultipleOf(8))
    val kInBlocks = k / QK_K
    val nGroups = n / 8
    threadLocal(LHS_SCRATCH, std, cell, RefCell, Vec, std, cell, RefCell, new, Vec, new)
    val elemSize = sizeOf<BlockQ8K>(typeLayoutT = BlockQ8K.typeLayout())
    val requiredLen = (m * kInBlocks * elemSize).divCeil(8)
    return LHS_SCRATCH.with(closure1@{ cell ->
        var scratch = cell.borrowMut()
        if (scratch.len() < requiredLen) {
            scratch.resize(requiredLen, 0)
        }
        val lhsB: MutableList<BlockQ8K> = linearMutSliceView(mutPtrFromRustCast(scratch.asMutPtr()), (m * kInBlocks).toInt(), BlockQ8K.typeLayout())
        for (rowIdx in 0 until m) {
            val lhsRow = ((lhs).subList(rowIdx * k, (rowIdx + 1) * k))
            val lhsBMut = lhsB.subList(rowIdx * kInBlocks, (rowIdx + 1) * kInBlocks)
            BlockQ8K.fromFloat(lhsRow, lhsBMut)
        }
        val pool = barrierPool()
        val lhsB1: List<BlockQ8K> = lhsB
        val repackedPtr = repacked.asPtr().rawAddress.toInt()
        val x8BlockBytes = sizeOf<BlockQ4Kx8>(typeLayoutT = UnresolvedTypeLayout<BlockQ4Kx8>())
        // equal-sized gemv units: a static split skips the shared cursor, which costs
        // several us per small decode matmul
        if (m == 1) {
            val lhsRowPtr = lhsB1.asPtr().rawAddress.toInt()
            val dstRowPtr = dst.asMutPtr().rawAddress.toInt()
            pool.executeStatic(nGroups, { range ->
                val lhsRow1: List<BlockQ8K> = linearSliceView(ConstPtr(lhsRowPtr.toLong()), kInBlocks.toInt(), BlockQ8K.typeLayout())
                val dstPtr = MutPtr(dstRowPtr.toLong())
                for (g in range) {
                    val xs = linearSliceView(ConstPtr((repackedPtr + g * kInBlocks * x8BlockBytes).toLong()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ4Kx8>())
                    val results = vecDot8Q4kQ8k(k, xs, lhsRow1)
                    run {
                        copyNonoverlapping(results.asPtr(), dstPtr.add((g * 8).toInt(), PrimitiveLayouts.F32), 8)
                    }
                }
            })
            return@closure1 RustResult.Ok(Unit)
        }
        for (rowIdx1 in 0 until m) {
            val lhsRow1 = ((lhsB1).subList(rowIdx1 * kInBlocks, (rowIdx1 + 1) * kInBlocks))
            val lhsRowPtr1 = lhsRow1.asPtr().rawAddress.toInt()
            val dstRowPtr1 = ((dst).subList(rowIdx1 * n, (rowIdx1 + 1) * n)).asMutPtr().rawAddress.toInt()
            pool.executeStatic(nGroups, { range ->
                val lhsRow2: List<BlockQ8K> = linearSliceView(ConstPtr(lhsRowPtr1.toLong()), kInBlocks.toInt(), BlockQ8K.typeLayout())
                val dstPtr = MutPtr(dstRowPtr1.toLong())
                for (g in range) {
                    val xs = linearSliceView(ConstPtr((repackedPtr + g * kInBlocks * x8BlockBytes).toLong()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ4Kx8>())
                    val results = vecDot8Q4kQ8k(k, xs, lhsRow2)
                    run {
                        copyNonoverlapping(results.asPtr(), dstPtr.add((g * 8).toInt(), PrimitiveLayouts.F32), 8)
                    }
                }
            })
        }
        RustResult.Ok(Unit)
    })
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> matmulF16(mkn: Triple<Int, Int, Int>, lhs: List<F16>, rhsT: List<T>, dst: MutableList<F16>, vecDotTFn: (Int, List<T>, List<VecDotType>) -> Float): Result<Unit> {
    val dst1 = dst
    val (m, k, n) = mkn
    if (m * k != lhs.size) {
        return RustResult.Err(Error.Msg("unexpected lhs length ${lhs.size} $mkn".into()).bt())
    }
    val kInLhsBlocks = k.divCeil(T.BLCK_SIZE)
    val kInRhsBlocks = k.divCeil(T.VecDotType.BLCK_SIZE)
    val lhsB = run { val repeatElem2 = T.VecDotType.zeros(); MutableList(m * kInLhsBlocks) { repeatElem2 } }
    for (rowIdx in 0 until m) {
        val lhsB1 = lhsB.subList(rowIdx * kInLhsBlocks, (rowIdx + 1) * kInLhsBlocks)
        val lhs1 = ((lhs).subList(rowIdx * k, (rowIdx + 1) * k))
        val lhsF32: Vec = lhs1.iter().map({ x -> x.toF32() }).collect()
        T.VecDotType.fromFloat(lhsF32, lhsB1)
    }
    val lhsB2 = lhsB.asSlice()
    for (rowIdx1 in 0 until m) {
        val lhsRow = ((lhsB2).subList(rowIdx1 * kInLhsBlocks, (rowIdx1 + 1) * kInLhsBlocks))
        val dstRow = dst1.subList(rowIdx1 * n, (rowIdx1 + 1) * n)
        for ((colIdx, dst2) in dstRow.mapIndexed { index, item -> Pair(index, item) }) {
            val rhsCol = ((rhsT).subList(colIdx * kInRhsBlocks, (colIdx + 1) * kInRhsBlocks))
            val value = vecDotTFn(k, rhsCol, lhsRow)
            dst2 = F16.fromF32(value)
        }
    }
    return RustResult.Ok<Unit, Error>(Unit)
}

public val DTYPE: GgmlDType = GgmlDType.F32

public val BLCK_SIZE: Int = 1

public val DIRECT_COPY: Boolean = true

public fun ggmlTypeVecDotFloat(n: Int, xs: List<Float>, ys: List<Float>): Float = Float.vecDotUnopt(n, xs, ys)

public fun ggmlTypeVecDotUnoptFloat(n: Int, xs: List<Float>, ys: List<Float>): Float {
    check(xs.size >= n) { "size mismatch xs ${xs.size} < $n" }
    check(ys.size >= n) { "size mismatch ys ${ys.size} < $n" }
    val res = 0.0f
    vecDotF32(xs.asPtr(), ys.asPtr(), res, n)
    return res
}

public fun ggmlTypeFromFloatFloat(xs: List<Float>, ys: MutableList<Float>) {
    check(xs.size == ys.size)
    run { val dstTmp3 = ys; val srcTmp3 = xs; for (idxTmp3 in srcTmp3.indices) dstTmp3[idxTmp3] = srcTmp3[idxTmp3] }
}

public fun ggmlTypeToFloatFloat(xs: List<Float>, ys: MutableList<Float>) {
    check(xs.size == ys.size)
    run { val dstTmp4 = ys; val srcTmp4 = xs; for (idxTmp4 in srcTmp4.indices) dstTmp4[idxTmp4] = srcTmp4[idxTmp4] }
}

public fun ggmlTypeDirectCopyFloat(xs: List<Float>, ys: MutableList<Float>) {
    Float.fromFloat(xs, ys)
}

public val DTYPE1: GgmlDType = GgmlDType.F16

public val BLCK_SIZE1: Int = 1

public val DIRECT_COPY1: Boolean = true

public fun ggmlTypeVecDotF16(n: Int, xs: List<F16>, ys: List<F16>): Float = F16.vecDotUnopt(n, xs, ys)

public fun ggmlTypeVecDotUnoptF16(n: Int, xs: List<F16>, ys: List<F16>): Float {
    check(xs.size >= n) { "size mismatch xs ${xs.size} < $n" }
    check(ys.size >= n) { "size mismatch ys ${ys.size} < $n" }
    val res = 0.0f
    vecDotF16(xs.asPtr(), ys.asPtr(), res, n)
    return res
}

public fun ggmlTypeFromFloatF16(xs: List<Float>, ys: MutableList<F16>) {
    check(xs.size == ys.size)
    ys.convertFromF32Slice(xs)
}

public fun ggmlTypeToFloatF16(xs: List<F16>, ys: MutableList<Float>) {
    check(xs.size == ys.size)
    xs.convertToF32Slice(ys)
}

public fun ggmlTypeDirectCopyF16(xs: List<Float>, ys: MutableList<F16>) {
    F16.fromFloat(xs, ys)
}

public val DTYPE2: GgmlDType = GgmlDType.Bf16

public val BLCK_SIZE2: Int = 1

public val DIRECT_COPY2: Boolean = true

public fun ggmlTypeVecDotBf16(n: Int, xs: List<Bf16>, ys: List<Bf16>): Float = Bf16.vecDotUnopt(n, xs, ys)

public fun ggmlTypeVecDotUnoptBf16(n: Int, xs: List<Bf16>, ys: List<Bf16>): Float {
    check(xs.size >= n) { "size mismatch xs ${xs.size} < $n" }
    check(ys.size >= n) { "size mismatch ys ${ys.size} < $n" }
    val res = 0.0f
    vecDotBf16(xs.asPtr(), ys.asPtr(), res, n)
    return res
}

public fun ggmlTypeFromFloatBf16(xs: List<Float>, ys: MutableList<Bf16>) {
    check(xs.size == ys.size)
    ys.convertFromF32Slice(xs)
}

public fun ggmlTypeToFloatBf16(xs: List<Bf16>, ys: MutableList<Float>) {
    check(xs.size == ys.size)
    xs.convertToF32Slice(ys)
}

public fun ggmlTypeDirectCopyBf16(xs: List<Float>, ys: MutableList<Bf16>) {
    Bf16.fromFloat(xs, ys)
}
