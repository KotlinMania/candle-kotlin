// port-lint: source quantized/repack.rs
@file:OptIn(ExperimentalUnsignedTypes::class)

package io.github.kotlinmania.candle.quantized.repack

import io.github.kotlinmania.candle.cpu.features.get
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.candle.quantized.QuantizedType
import io.github.kotlinmania.candle.quantized.kquants.BlockQ40
import io.github.kotlinmania.candle.quantized.kquants.BlockQ4K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ5K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ6K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ80
import io.github.kotlinmania.candle.quantized.kquants.BlockQ8K
import io.github.kotlinmania.candle.quantized.kquants.QK4_0
import io.github.kotlinmania.candle.quantized.kquants.QK8_0
import io.github.kotlinmania.candle.quantized.kquants.QK_K
import io.github.kotlinmania.candle.quantized.kquants.matmulQ4kX8
import io.github.kotlinmania.candle.quantized.neon.matmulQ40X4
import io.github.kotlinmania.candle.quantized.neon.matmulQ40X4I8mm
import io.github.kotlinmania.candle.quantized.neon.matmulQ4kX8I8mm
import io.github.kotlinmania.candle.quantized.neon.matmulQ5kX8
import io.github.kotlinmania.candle.quantized.neon.matmulQ6kX8
import io.github.kotlinmania.candle.quantized.neon.matmulQ80X4
import io.github.kotlinmania.candle.quantized.neon.matmulQ80X4I8mm
import io.github.kotlinmania.candle.quantized.neon.vecDot4Q80x4Q80
import io.github.kotlinmania.candle.quantized.neon.vecDot8Q4kQ8k
import io.github.kotlinmania.candle.quantized.neon.vecDot8Q6kx8Q8k
import io.github.kotlinmania.candle.quantized.repackx86.PackedX86
import io.github.kotlinmania.candle.quantized.repackx86.TileQ4KAmx
import io.github.kotlinmania.candle.quantized.repackx86.amxAvailable
import io.github.kotlinmania.candle.quantized.repackx86.matmulAmxQ4k
import io.github.kotlinmania.candle.quantized.repackx86.matmulTiles
import io.github.kotlinmania.candle.quantized.repackx86.pack
import io.github.kotlinmania.candle.quantized.repackx86.packQ4kAmx
import io.github.kotlinmania.candle.quantized.repackx86.quantizeLhs
import io.github.kotlinmania.candle.quantized.repackx86.select
import io.github.kotlinmania.candle.utils.barrierPool
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.cell.RefCell
import io.github.kotlinmania.rustlang.core.mem.PrimitiveArrayLayouts
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.alignUpBytes
import io.github.kotlinmania.rustlang.core.mem.constPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.fixedListTypeLayout
import io.github.kotlinmania.rustlang.core.mem.linearMutSliceView
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.mutPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.num.divCeil
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.num.nextMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.len
import io.github.kotlinmania.rustlang.core.ptr.copyNonoverlapping
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.len
import io.github.kotlinmania.rustlang.core.ptr.mutptr.splitAtMut
import io.github.kotlinmania.rustlang.core.ptr.mutptr.writeBytes
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.slice.splitAt
import io.github.kotlinmania.rustlang.core.slice.splitAtMut
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.str.splitAt
import io.github.kotlinmania.rustlang.std.sync.oncelock.OnceLock
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public enum class PackedKind(
    public val value: UInt,
) {
    Q40x4(0u),
    Q4Kx8(1u),
    Q5Kx8(2u),
    Q6Kx8(3u),
    Q80x4(4u);

    public fun pack(storage: QuantizedType, n: Int): PackedStorage {
        val interleave =
            if (get().i8mm) {
                8
            } else {
                4
            }
        return when (this) {
            PackedKind.Q40x4 -> {
                val totalBlocks = storage.storageSizeInBytes() / sizeOf<BlockQ40>(typeLayoutT = UnresolvedTypeLayout<BlockQ40>())
                val blocks = linearSliceView(constPtrFromRustCast(storage.asPtr()), totalBlocks.toInt(), UnresolvedTypeLayout<BlockQ40>())
                PackedStorage.Q40x4(packToQ40x4(blocks, n, interleave))
            }
            PackedKind.Q4Kx8 -> {
                val totalBlocks1 = storage.storageSizeInBytes() / sizeOf<BlockQ4K>(typeLayoutT = UnresolvedTypeLayout<BlockQ4K>())
                val blocks1 = linearSliceView(constPtrFromRustCast(storage.asPtr()), totalBlocks1.toInt(), UnresolvedTypeLayout<BlockQ4K>())
                PackedStorage.Q4Kx8(packToQ4kx8(blocks1, n))
            }
            PackedKind.Q5Kx8 -> {
                val totalBlocks2 = storage.storageSizeInBytes() / sizeOf<BlockQ5K>(typeLayoutT = UnresolvedTypeLayout<BlockQ5K>())
                val blocks2 = linearSliceView(constPtrFromRustCast(storage.asPtr()), totalBlocks2.toInt(), UnresolvedTypeLayout<BlockQ5K>())
                PackedStorage.Q5Kx8(packToQ5kx8(blocks2, n, interleave))
            }
            PackedKind.Q6Kx8 -> {
                val totalBlocks3 = storage.storageSizeInBytes() / sizeOf<BlockQ6K>(typeLayoutT = UnresolvedTypeLayout<BlockQ6K>())
                val blocks3 = linearSliceView(constPtrFromRustCast(storage.asPtr()), totalBlocks3.toInt(), UnresolvedTypeLayout<BlockQ6K>())
                PackedStorage.Q6Kx8(packToQ6kx8(blocks3, n, interleave))
            }
            PackedKind.Q80x4 -> {
                val totalBlocks4 = storage.storageSizeInBytes() / sizeOf<BlockQ80>(typeLayoutT = UnresolvedTypeLayout<BlockQ80>())
                val blocks4 = linearSliceView(constPtrFromRustCast(storage.asPtr()), totalBlocks4.toInt(), UnresolvedTypeLayout<BlockQ80>())
                PackedStorage.Q80x4(packToQ80x4(blocks4, n, interleave))
            }
        }
    }

    // matmul against one expert's row block inside stacked packed storage; subslices
    // per arm so nothing is copied
    public fun matmulExpertRange(mkn: Triple<Int, Int, Int>, lhs: List<Float>, packed: PackedStorage, expert: Int, dst: MutableList<Float>): Result<Unit> {
        val (m, k, nOut) = mkn
        val features = get()
        return run {
            val matchVal = Pair(this, packed)
            when {
                matchVal.first == PackedKind.Q4Kx8 && matchVal.second is PackedStorage.Q4Kx8 -> {
                    val (v) = matchVal.second as PackedStorage.Q4Kx8
                    val p = run {
                        val kb = k / QK_K
                        val groups = nOut / 8
                        ((v).subList(expert * groups * kb, (expert + 1) * groups * kb))
                    }
                    if (features.i8mm && mkn.first >= 4 && mkn.first.isMultipleOf(4)) {
                        matmulQ4kX8I8mm(mkn, lhs, p, dst)
                    } else {
                        matmulQ4kX8(mkn, lhs, p, dst)
                    }
                }
                matchVal.first == PackedKind.Q6Kx8 && matchVal.second is PackedStorage.Q6Kx8 -> {
                    val (v1) = matchVal.second as PackedStorage.Q6Kx8
                    matmulQ6kX8(mkn, lhs, run {
                        val kb1 = k / QK_K
                        val groups1 = nOut / 8
                        ((v1).subList(expert * groups1 * kb1, (expert + 1) * groups1 * kb1))
                    }, dst)
                }
                matchVal.first == PackedKind.Q80x4 && matchVal.second is PackedStorage.Q80x4 -> {
                    val (v2) = matchVal.second as PackedStorage.Q80x4
                    val p1 = run {
                        val kb2 = k / QK8_0
                        val groups2 = nOut / 4
                        ((v2).subList(expert * groups2 * kb2, (expert + 1) * groups2 * kb2))
                    }
                    if (features.i8mm && mkn.first >= 4 && mkn.first.isMultipleOf(4)) {
                        matmulQ80X4I8mm(mkn, lhs, p1, dst)
                    } else {
                        matmulQ80X4(mkn, lhs, p1, dst)
                    }
                }
                else -> { return RustResult.Err(Error.Msg("unsupported expert-range kind".into()).bt()) }
            }
        }
    }

    public fun matmul(mkn: Triple<Int, Int, Int>, lhs: List<Float>, packed: PackedStorage, dst: MutableList<Float>): Result<Unit> {
        val features = get()
        return run {
            val matchVal = Pair(this, packed)
            when {
                matchVal.first == PackedKind.Q40x4 && matchVal.second is PackedStorage.Q40x4 -> {
                    val (packed1) = matchVal.second as PackedStorage.Q40x4
                    if (features.i8mm && mkn.first >= 4) {
                        matmulQ40X4I8mm(mkn, lhs, packed1, dst)
                    } else {
                        matmulQ40X4(mkn, lhs, packed1, dst)
                    }
                }
                matchVal.first == PackedKind.Q4Kx8 && matchVal.second is PackedStorage.Q4Kx8 -> {
                    val (packed2) = matchVal.second as PackedStorage.Q4Kx8
                    if (features.i8mm && mkn.first >= 4) {
                        matmulQ4kX8I8mm(mkn, lhs, packed2, dst)
                    } else {
                        matmulQ4kX8(mkn, lhs, packed2, dst)
                    }
                }
                matchVal.first == PackedKind.Q5Kx8 && matchVal.second is PackedStorage.Q5Kx8 -> {
                    val (packed3) = matchVal.second as PackedStorage.Q5Kx8
                    matmulQ5kX8(mkn, lhs, packed3, dst)
                }
                matchVal.first == PackedKind.Q6Kx8 && matchVal.second is PackedStorage.Q6Kx8 -> {
                    val (packed4) = matchVal.second as PackedStorage.Q6Kx8
                    matmulQ6kX8(mkn, lhs, packed4, dst)
                }
                matchVal.first == PackedKind.Q80x4 && matchVal.second is PackedStorage.Q80x4 -> {
                    val (packed5) = matchVal.second as PackedStorage.Q80x4
                    if (features.i8mm && mkn.first >= 4) {
                        matmulQ80X4I8mm(mkn, lhs, packed5, dst)
                    } else {
                        matmulQ80X4(mkn, lhs, packed5, dst)
                    }
                }
                else -> { return RustResult.Err<Unit, Error>(Error.Msg("packed storage kind mismatch".into()).bt()) }
            }
        }
    }

    public companion object {
        public fun select(dtype: GgmlDType, tupleArg1: Triple<Int, Int, Int>): PackedKind? {
            val (m, k, n) = tupleArg1
            val features = get()
            val hasDotprodGemv = features.dotprod && m == 1
            val hasTiledMatmul = (features.dotprod || features.i8mm) && m >= 4 && m.isMultipleOf(4)
            return when {
                dtype == GgmlDType.Q40 && (n.isMultipleOf(4) && (hasDotprodGemv || hasTiledMatmul)) -> {
                    PackedKind.Q40x4
                }
                dtype == GgmlDType.Q4k && (n.isMultipleOf(8) && (hasDotprodGemv || hasTiledMatmul)) -> {
                    PackedKind.Q4Kx8
                }
                dtype == GgmlDType.Q5k && (n.isMultipleOf(8) && (hasDotprodGemv || hasTiledMatmul)) -> {
                    PackedKind.Q5Kx8
                }
                dtype == GgmlDType.Q6k && (n.isMultipleOf(8) && (hasDotprodGemv || hasTiledMatmul)) -> {
                    PackedKind.Q6Kx8
                }
                dtype == GgmlDType.Q80 && (n.isMultipleOf(4) && (hasDotprodGemv || hasTiledMatmul)) -> {
                    PackedKind.Q80x4
                }
                else -> null
            }
        }
    }
}

public sealed class PackedStorage {
    public data class Q40x4(public var value: List<BlockQ40x4>) : PackedStorage()
    public data class Q4Kx8(public var value: List<BlockQ4Kx8>) : PackedStorage()
    public data class Q5Kx8(public var value: List<BlockQ5Kx8>) : PackedStorage()
    public data class Q6Kx8(public var value: List<BlockQ6Kx8>) : PackedStorage()
    public data class Q80x4(public var value: List<BlockQ80x4>) : PackedStorage()
}

public class PackedCache internal constructor(
    x86CtorArg: OnceLock<PackedX86>,
    x86AmxCtorArg: OnceLock<List<TileQ4KAmx>>,
    q40x4CtorArg: OnceLock<PackedStorage>,
    q4kx8CtorArg: OnceLock<PackedStorage>,
    q5kx8CtorArg: OnceLock<PackedStorage>,
    q6kx8CtorArg: OnceLock<PackedStorage>,
    q80x4CtorArg: OnceLock<PackedStorage>,
) {
    public var x86: OnceLock<PackedX86> = x86CtorArg
        internal set

    public var x86Amx: OnceLock<List<TileQ4KAmx>> = x86AmxCtorArg
        internal set

    public var q40x4: OnceLock<PackedStorage> = q40x4CtorArg
        internal set

    public var q4kx8: OnceLock<PackedStorage> = q4kx8CtorArg
        internal set

    public var q5kx8: OnceLock<PackedStorage> = q5kx8CtorArg
        internal set

    public var q6kx8: OnceLock<PackedStorage> = q6kx8CtorArg
        internal set

    public var q80x4: OnceLock<PackedStorage> = q80x4CtorArg
        internal set

    public constructor() : this(
        x86CtorArg = OnceLock<PackedX86>(),
        x86AmxCtorArg = OnceLock<List<TileQ4KAmx>>(),
        q40x4CtorArg = OnceLock<PackedStorage>(),
        q4kx8CtorArg = OnceLock<PackedStorage>(),
        q5kx8CtorArg = OnceLock<PackedStorage>(),
        q6kx8CtorArg = OnceLock<PackedStorage>(),
        q80x4CtorArg = OnceLock<PackedStorage>(),
    )

    public operator fun component1(): OnceLock<PackedX86> = this.x86

    public operator fun component2(): OnceLock<List<TileQ4KAmx>> = this.x86Amx

    public operator fun component3(): OnceLock<PackedStorage> = this.q40x4

    public operator fun component4(): OnceLock<PackedStorage> = this.q4kx8

    public operator fun component5(): OnceLock<PackedStorage> = this.q5kx8

    public operator fun component6(): OnceLock<PackedStorage> = this.q6kx8

    public operator fun component7(): OnceLock<PackedStorage> = this.q80x4

    public fun copy(x86: OnceLock<PackedX86> = this.x86, x86Amx: OnceLock<List<TileQ4KAmx>> = this.x86Amx, q40x4: OnceLock<PackedStorage> = this.q40x4, q4kx8: OnceLock<PackedStorage> = this.q4kx8, q5kx8: OnceLock<PackedStorage> = this.q5kx8, q6kx8: OnceLock<PackedStorage> = this.q6kx8, q80x4: OnceLock<PackedStorage> = this.q80x4): PackedCache = PackedCache(x86CtorArg = x86, x86AmxCtorArg = x86Amx, q40x4CtorArg = q40x4, q4kx8CtorArg = q4kx8, q5kx8CtorArg = q5kx8, q6kx8CtorArg = q6kx8, q80x4CtorArg = q80x4)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PackedCache) return false
        if (this.x86 != other.x86) return false
        if (this.x86Amx != other.x86Amx) return false
        if (this.q40x4 != other.q40x4) return false
        if (this.q4kx8 != other.q4kx8) return false
        if (this.q5kx8 != other.q5kx8) return false
        if (this.q6kx8 != other.q6kx8) return false
        if (this.q80x4 != other.q80x4) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.x86.hashCode()
        result = 31 * result + this.x86Amx.hashCode()
        result = 31 * result + this.q40x4.hashCode()
        result = 31 * result + this.q4kx8.hashCode()
        result = 31 * result + this.q5kx8.hashCode()
        result = 31 * result + this.q6kx8.hashCode()
        result = 31 * result + this.q80x4.hashCode()
        return result
    }

    public fun x86GetOrInit(init: () -> PackedX86): PackedX86 = this.x86.getOrInit(init)

    public fun getOrInit(kind: PackedKind, init: () -> PackedStorage): PackedStorage =
        when (kind) {
            PackedKind.Q40x4 -> this.q40x4.getOrInit(init)
            PackedKind.Q4Kx8 -> this.q4kx8.getOrInit(init)
            PackedKind.Q5Kx8 -> this.q5kx8.getOrInit(init)
            PackedKind.Q6Kx8 -> this.q6kx8.getOrInit(init)
            PackedKind.Q80x4 -> this.q80x4.getOrInit(init)
        }

    public companion object {
        public operator fun invoke(
            x86: OnceLock<PackedX86> = OnceLock<PackedX86>(),
            x86Amx: OnceLock<List<TileQ4KAmx>> = OnceLock<List<TileQ4KAmx>>(),
            q40x4: OnceLock<PackedStorage> = OnceLock<PackedStorage>(),
            q4kx8: OnceLock<PackedStorage> = OnceLock<PackedStorage>(),
            q5kx8: OnceLock<PackedStorage> = OnceLock<PackedStorage>(),
            q6kx8: OnceLock<PackedStorage> = OnceLock<PackedStorage>(),
            q80x4: OnceLock<PackedStorage> = OnceLock<PackedStorage>(),
        ): PackedCache = PackedCache(
            x86CtorArg = x86,
            x86AmxCtorArg = x86Amx,
            q40x4CtorArg = q40x4,
            q4kx8CtorArg = q4kx8,
            q5kx8CtorArg = q5kx8,
            q6kx8CtorArg = q6kx8,
            q80x4CtorArg = q80x4,
        )

        public fun new(): PackedCache = PackedCache(x86 = OnceLock.new(), x86Amx = OnceLock.new(), q40x4 = OnceLock.new(), q4kx8 = OnceLock.new(), q5kx8 = OnceLock.new(), q6kx8 = OnceLock.new(), q80x4 = OnceLock.new())
    }
}

public data class BlockQ80x4(
    public var d: List<F16> = List(4) { F16() },
    public var qs: ByteArray = ByteArray(QK8_0 * 4),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlockQ80x4) return false
        if (this.d != other.d) return false
        if (!this.qs.contentEquals(other.qs)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.d.hashCode()
        result = 31 * result + this.qs.contentHashCode()
        return result
    }

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ80x4> =
            object : TypeLayout<BlockQ80x4> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((8L + ((QK8_0 * 4).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ80x4 =
                    BlockQ80x4(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).readNative(addr),
                        (PrimitiveArrayLayouts.byteArray((QK8_0 * 4).toInt())).readNative(addr + 8L),
                    )
                override fun writeNative(addr: Long, value: BlockQ80x4) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK8_0 * 4).toInt())).writeNative(addr + 8L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ80x4 =
                    BlockQ80x4(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.byteArray((QK8_0 * 4).toInt())).readBytes(buf, offset + 8),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ80x4) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK8_0 * 4).toInt())).writeBytes(buf, offset + 8, value.qs)
                }
            }
    }
}

public data class BlockQ40x4(
    public var d: List<F16> = List(4) { F16() },
    public var qs: ByteArray = ByteArray(QK4_0 * 2),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlockQ40x4) return false
        if (this.d != other.d) return false
        if (!this.qs.contentEquals(other.qs)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.d.hashCode()
        result = 31 * result + this.qs.contentHashCode()
        return result
    }

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ40x4> =
            object : TypeLayout<BlockQ40x4> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = alignUpBytes((8L + ((QK4_0 * 2).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ40x4 =
                    BlockQ40x4(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).readNative(addr),
                        (PrimitiveArrayLayouts.byteArray((QK4_0 * 2).toInt())).readNative(addr + 8L),
                    )
                override fun writeNative(addr: Long, value: BlockQ40x4) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK4_0 * 2).toInt())).writeNative(addr + 8L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ40x4 =
                    BlockQ40x4(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.byteArray((QK4_0 * 2).toInt())).readBytes(buf, offset + 8),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ40x4) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 4)).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK4_0 * 2).toInt())).writeBytes(buf, offset + 8, value.qs)
                }
            }
    }
}

public data class BlockQ4Kx8(
    public var d: List<F16> = List(8) { F16() },
    public var dmin: List<F16> = List(8) { F16() },
    public var scales: UByteArray = UByteArray(96),
    public var qs: UByteArray = UByteArray(1024),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlockQ4Kx8) return false
        if (this.d != other.d) return false
        if (this.dmin != other.dmin) return false
        if (!this.scales.contentEquals(other.scales)) return false
        if (!this.qs.contentEquals(other.qs)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.d.hashCode()
        result = 31 * result + this.dmin.hashCode()
        result = 31 * result + this.scales.contentHashCode()
        result = 31 * result + this.qs.contentHashCode()
        return result
    }

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ4Kx8> =
            object : TypeLayout<BlockQ4Kx8> {
                override val alignBytes: Long = 2L
                override val sizeBytes: Long = 1152L
                override fun readNative(addr: Long): BlockQ4Kx8 =
                    BlockQ4Kx8(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readNative(addr),
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readNative(addr + 16L),
                        (PrimitiveArrayLayouts.uByteArray(96)).readNative(addr + 32L),
                        (PrimitiveArrayLayouts.uByteArray(1024)).readNative(addr + 128L),
                    )
                override fun writeNative(addr: Long, value: BlockQ4Kx8) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeNative(addr, value.d)
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeNative(addr + 16L, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray(96)).writeNative(addr + 32L, value.scales)
                    (PrimitiveArrayLayouts.uByteArray(1024)).writeNative(addr + 128L, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ4Kx8 =
                    BlockQ4Kx8(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readBytes(buf, offset),
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readBytes(buf, offset + 16),
                        (PrimitiveArrayLayouts.uByteArray(96)).readBytes(buf, offset + 32),
                        (PrimitiveArrayLayouts.uByteArray(1024)).readBytes(buf, offset + 128),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ4Kx8) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeBytes(buf, offset, value.d)
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeBytes(buf, offset + 16, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray(96)).writeBytes(buf, offset + 32, value.scales)
                    (PrimitiveArrayLayouts.uByteArray(1024)).writeBytes(buf, offset + 128, value.qs)
                }
            }
    }
}

public data class BlockQ5Kx8(
    public var d: List<F16> = List(8) { F16() },
    public var dmin: List<F16> = List(8) { F16() },
    public var scales: UByteArray = UByteArray(96),
    public var qh: UByteArray = UByteArray(QK_K),
    public var qs: UByteArray = UByteArray(QK_K / 2 * 8),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlockQ5Kx8) return false
        if (this.d != other.d) return false
        if (this.dmin != other.dmin) return false
        if (!this.scales.contentEquals(other.scales)) return false
        if (!this.qh.contentEquals(other.qh)) return false
        if (!this.qs.contentEquals(other.qs)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.d.hashCode()
        result = 31 * result + this.dmin.hashCode()
        result = 31 * result + this.scales.contentHashCode()
        result = 31 * result + this.qh.contentHashCode()
        result = 31 * result + this.qs.contentHashCode()
        return result
    }

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ5Kx8> =
            object : TypeLayout<BlockQ5Kx8> {
                override val alignBytes: Long = 2L
                private val off4: Long = alignUpBytes((128L + ((QK_K).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                override val sizeBytes: Long = alignUpBytes((off4 + ((QK_K / 2 * 8).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ5Kx8 =
                    BlockQ5Kx8(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readNative(addr),
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readNative(addr + 16L),
                        (PrimitiveArrayLayouts.uByteArray(96)).readNative(addr + 32L),
                        (PrimitiveArrayLayouts.uByteArray((QK_K).toInt())).readNative(addr + 128L),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).readNative(addr + off4),
                    )
                override fun writeNative(addr: Long, value: BlockQ5Kx8) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeNative(addr, value.d)
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeNative(addr + 16L, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray(96)).writeNative(addr + 32L, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K).toInt())).writeNative(addr + 128L, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).writeNative(addr + off4, value.qs)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ5Kx8 =
                    BlockQ5Kx8(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readBytes(buf, offset),
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readBytes(buf, offset + 16),
                        (PrimitiveArrayLayouts.uByteArray(96)).readBytes(buf, offset + 32),
                        (PrimitiveArrayLayouts.uByteArray((QK_K).toInt())).readBytes(buf, offset + 128),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).readBytes(buf, offset + off4.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ5Kx8) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeBytes(buf, offset, value.d)
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeBytes(buf, offset + 16, value.dmin)
                    (PrimitiveArrayLayouts.uByteArray(96)).writeBytes(buf, offset + 32, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K).toInt())).writeBytes(buf, offset + 128, value.qh)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).writeBytes(buf, offset + off4.toInt(), value.qs)
                }
            }
    }
}

public data class BlockQ6Kx8(
    public var d: List<F16> = List(8) { F16() },
    public var scales: ByteArray = ByteArray(QK_K / 16 * 8),
    public var ql: UByteArray = UByteArray(QK_K / 2 * 8),
    public var qh: UByteArray = UByteArray(QK_K / 4 * 8),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlockQ6Kx8) return false
        if (this.d != other.d) return false
        if (!this.scales.contentEquals(other.scales)) return false
        if (!this.ql.contentEquals(other.ql)) return false
        if (!this.qh.contentEquals(other.qh)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.d.hashCode()
        result = 31 * result + this.scales.contentHashCode()
        result = 31 * result + this.ql.contentHashCode()
        result = 31 * result + this.qh.contentHashCode()
        return result
    }

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ6Kx8> =
            object : TypeLayout<BlockQ6Kx8> {
                override val alignBytes: Long = 2L
                private val off2: Long = alignUpBytes((16L + ((QK_K / 16 * 8).toLong() * (PrimitiveLayouts.I8).strideBytes)), 1L)
                private val off3: Long = alignUpBytes((off2 + ((QK_K / 2 * 8).toLong() * (PrimitiveLayouts.U8).strideBytes)), 1L)
                override val sizeBytes: Long = alignUpBytes((off3 + ((QK_K / 4 * 8).toLong() * (PrimitiveLayouts.U8).strideBytes)), 2L)
                override fun readNative(addr: Long): BlockQ6Kx8 =
                    BlockQ6Kx8(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readNative(addr),
                        (PrimitiveArrayLayouts.byteArray((QK_K / 16 * 8).toInt())).readNative(addr + 16L),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).readNative(addr + off2),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4 * 8).toInt())).readNative(addr + off3),
                    )
                override fun writeNative(addr: Long, value: BlockQ6Kx8) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK_K / 16 * 8).toInt())).writeNative(addr + 16L, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).writeNative(addr + off2, value.ql)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4 * 8).toInt())).writeNative(addr + off3, value.qh)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ6Kx8 =
                    BlockQ6Kx8(
                        (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.byteArray((QK_K / 16 * 8).toInt())).readBytes(buf, offset + 16),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).readBytes(buf, offset + off2.toInt()),
                        (PrimitiveArrayLayouts.uByteArray((QK_K / 4 * 8).toInt())).readBytes(buf, offset + off3.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ6Kx8) {
                    (fixedListTypeLayout(PrimitiveLayouts.F16_LAYOUT, 8)).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK_K / 16 * 8).toInt())).writeBytes(buf, offset + 16, value.scales)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 2 * 8).toInt())).writeBytes(buf, offset + off2.toInt(), value.ql)
                    (PrimitiveArrayLayouts.uByteArray((QK_K / 4 * 8).toInt())).writeBytes(buf, offset + off3.toInt(), value.qh)
                }
            }
    }
}

public data class BlockQ8Kx4(
    public var d: FloatArray = FloatArray(4),
    public var qs: ByteArray = ByteArray(QK_K * 4),
    public var bsums: ShortArray = ShortArray(QK_K / 4),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlockQ8Kx4) return false
        if (!this.d.contentEquals(other.d)) return false
        if (!this.qs.contentEquals(other.qs)) return false
        if (!this.bsums.contentEquals(other.bsums)) return false
        return true
    }

    override fun hashCode(): Int {
        var result = this.d.contentHashCode()
        result = 31 * result + this.qs.contentHashCode()
        result = 31 * result + this.bsums.contentHashCode()
        return result
    }

    public companion object {
        public fun typeLayout(): TypeLayout<BlockQ8Kx4> =
            object : TypeLayout<BlockQ8Kx4> {
                override val alignBytes: Long = 4L
                private val off2: Long = alignUpBytes((16L + ((QK_K * 4).toLong() * (PrimitiveLayouts.I8).strideBytes)), 2L)
                override val sizeBytes: Long = alignUpBytes((off2 + ((QK_K / 4).toLong() * (PrimitiveLayouts.I16).strideBytes)), 4L)
                override fun readNative(addr: Long): BlockQ8Kx4 =
                    BlockQ8Kx4(
                        (PrimitiveArrayLayouts.floatArray(4)).readNative(addr),
                        (PrimitiveArrayLayouts.byteArray((QK_K * 4).toInt())).readNative(addr + 16L),
                        (PrimitiveArrayLayouts.shortArray((QK_K / 4).toInt())).readNative(addr + off2),
                    )
                override fun writeNative(addr: Long, value: BlockQ8Kx4) {
                    (PrimitiveArrayLayouts.floatArray(4)).writeNative(addr, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK_K * 4).toInt())).writeNative(addr + 16L, value.qs)
                    (PrimitiveArrayLayouts.shortArray((QK_K / 4).toInt())).writeNative(addr + off2, value.bsums)
                }
                override fun readBytes(buf: ByteArray, offset: Int): BlockQ8Kx4 =
                    BlockQ8Kx4(
                        (PrimitiveArrayLayouts.floatArray(4)).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.byteArray((QK_K * 4).toInt())).readBytes(buf, offset + 16),
                        (PrimitiveArrayLayouts.shortArray((QK_K / 4).toInt())).readBytes(buf, offset + off2.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: BlockQ8Kx4) {
                    (PrimitiveArrayLayouts.floatArray(4)).writeBytes(buf, offset, value.d)
                    (PrimitiveArrayLayouts.byteArray((QK_K * 4).toInt())).writeBytes(buf, offset + 16, value.qs)
                    (PrimitiveArrayLayouts.shortArray((QK_K / 4).toInt())).writeBytes(buf, offset + off2.toInt(), value.bsums)
                }
            }
    }
}

public fun tryMatmulF32(storage: QuantizedType, packed: PackedCache, mkn: Triple<Int, Int, Int>, lhs: List<Float>, dst: MutableList<Float>): Result<Boolean> {
    run {
        val (m, k, n) = mkn
        val dtype = storage.dtype()
        when (val matchVal = PackedKind.select(dtype, mkn)) {
            null -> {}
            else -> {
                val kind = matchVal
                val packed1 = packed.getOrInit(kind, { kind.pack(storage, n) })
                when (val tryResult = kind.matmul(mkn, lhs, packed1, dst)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                return RustResult.Ok<Boolean, Error>(true)
            }
        }
        // tiled kernels need m % 4 == 0: run the aligned rows tiled and the tail rows as
        // gemvs on the same packing instead of dropping the whole matmul to the unpacked path
        val kind1 = PackedKind.select(dtype, Triple(1, k, n)) ?: return RustResult.Ok<Boolean, Error>(false)
        val mTiled = m and 3.inv()
        if (mTiled > 0 && PackedKind.select(dtype, Triple(mTiled, k, n)) != kind1) {
            return RustResult.Ok<Boolean, Error>(false)
        }
        val packed2 = packed.getOrInit(kind1, { kind1.pack(storage, n) })
        val (lhsTiled, lhsTail) = lhs.splitAt(mTiled * k)
        val (dstTiled, dstTail) = dst.splitAtMut(mTiled * n)
        if (mTiled > 0) {
            when (val tryResult = kind1.matmul(Triple(mTiled, k, n), lhsTiled, packed2, dstTiled)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
        }
        for ((lhsRow, dstRow) in (lhsTail.chunksExact(k).zip(dstTail.chunksExactMut(n)))) {
            when (val tryResult = kind1.matmul(Triple(1, k, n), lhsRow, packed2, dstRow)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
        }
        RustResult.Ok<Boolean, Error>(true)
    }
    run {
        val (m1, k1, n1) = mkn
        if (!select(storage.dtype(), m1, n1, k1)) {
            return RustResult.Ok<Boolean, Error>(false)
        }
        val dtype1 = storage.dtype()
        val lhsQ = quantizeLhs(lhs, m1, k1)
        if (m1 >= 32 && dtype1 == GgmlDType.Q4k && amxAvailable()) {
            val tiles = packed.x86Amx.getOrInit({ packQ4kAmx(storage, n1, k1) })
            matmulAmxQ4k(tiles, lhsQ, m1, k1, n1, dst)
            return RustResult.Ok<Boolean, Error>(true)
        }
        val tiles1 = packed.x86.getOrInit({ pack(dtype1, storage, n1, k1) })
        matmulTiles(tiles1, lhsQ, m1, k1, n1, dst)
        RustResult.Ok<Boolean, Error>(true)
    }
    return run {
        RustResult.Ok<Boolean, Error>(false)
    }
}

public fun packToQ4kx8(blocks: List<BlockQ4K>, n: Int): List<BlockQ4Kx8> {
    check(n.isMultipleOf(8))
    check(blocks.size % n == 0)
    val kBlocks = blocks.size / n
    val nGroups = n / 8
    val packed = ArrayList<BlockQ4Kx8>(nGroups * kBlocks)
    for (g in 0 until nGroups) {
        for (b in 0 until kBlocks) {
            val src: List<BlockQ4K> = fromFn({ i -> blocks[(g * 8 + i) * kBlocks + b] })
            val p = BlockQ4Kx8(d = List(8) { F16.ZERO }, dmin = List(8) { F16.ZERO }, scales = UByteArray(96) { 0u.toUByte() }, qs = UByteArray(1024) { 0u.toUByte() })
            for ((i, s) in src.mapIndexed { index, item -> Pair(index, item) }) {
                p.d[i] = s.d
                p.dmin[i] = s.dmin
            }
            for (i1 in 0 until 128) {
                val srcId = i1 % 8
                val srcOffset = (i1 / 8) * 8
                val dstOffset = i1 * 8
                ((src[srcId].qs).sliceArray(srcOffset until srcOffset + 8)).copyInto(p.qs, destinationOffset = dstOffset)
            }
            packKScaleMinX8(src.map({ s1 -> s1.scales }), p.scales)
            packed.add(p)
        }
    }
    return packed
}

public fun packToQ5kx8(blocks: List<BlockQ5K>, n: Int, blockLen: Int): List<BlockQ5Kx8> {
    check(n.isMultipleOf(8))
    check((QK_K / 2).isMultipleOf(blockLen))
    check((QK_K / 8).isMultipleOf(blockLen))
    check(blocks.size % n == 0)
    val kBlocks = blocks.size / n
    val nGroups = n / 8
    val packed = ArrayList<BlockQ5Kx8>(nGroups * kBlocks)
    for (g in 0 until nGroups) {
        for (b in 0 until kBlocks) {
            val src: List<BlockQ5K> = fromFn({ i -> blocks[(g * 8 + i) * kBlocks + b] })
            val p = BlockQ5Kx8(d = List(8) { F16.ZERO }, dmin = List(8) { F16.ZERO }, scales = UByteArray(96) { 0u.toUByte() }, qh = UByteArray(QK_K) { 0u.toUByte() }, qs = UByteArray(QK_K / 2 * 8) { 0u.toUByte() })
            for ((i, s) in src.mapIndexed { index, item -> Pair(index, item) }) {
                p.d[i] = s.d
                p.dmin[i] = s.dmin
            }
            for (i1 in 0 until (QK_K / 2 * 8) / blockLen) {
                val srcId = i1 % 8
                val srcOffset = (i1 / 8) * blockLen
                val dstOffset = i1 * blockLen
                ((src[srcId].qs).sliceArray(srcOffset until srcOffset + blockLen)).copyInto(p.qs, destinationOffset = dstOffset)
            }
            for (i2 in 0 until (QK_K / 8 * 8) / blockLen) {
                val srcId1 = i2 % 8
                val srcOffset1 = (i2 / 8) * blockLen
                val dstOffset1 = i2 * blockLen
                ((src[srcId1].qh).sliceArray(srcOffset1 until srcOffset1 + blockLen)).copyInto(p.qh, destinationOffset = dstOffset1)
            }
            packKScaleMinX8(src.map({ s1 -> s1.scales }), p.scales)
            packed.add(p)
        }
    }
    return packed
}

public fun packToQ6kx8(blocks: List<BlockQ6K>, n: Int, blockLen: Int): List<BlockQ6Kx8> {
    check(n.isMultipleOf(8))
    check((QK_K / 2).isMultipleOf(blockLen))
    check((QK_K / 4).isMultipleOf(blockLen))
    check(blocks.size % n == 0)
    val kBlocks = blocks.size / n
    val nGroups = n / 8
    val packed = ArrayList<BlockQ6Kx8>(nGroups * kBlocks)
    for (g in 0 until nGroups) {
        for (b in 0 until kBlocks) {
            val src: List<BlockQ6K> = fromFn({ i -> blocks[(g * 8 + i) * kBlocks + b] })
            val p = BlockQ6Kx8(d = List(8) { F16.ZERO }, scales = ByteArray(QK_K / 16 * 8) { 0.toByte() }, ql = UByteArray(QK_K / 2 * 8) { 0u.toUByte() }, qh = UByteArray(QK_K / 4 * 8) { 0u.toUByte() })
            for ((i, s) in src.mapIndexed { index, item -> Pair(index, item) }) {
                p.d[i] = s.d
            }
            for (i1 in 0 until (QK_K / 2 * 8) / blockLen) {
                val srcId = i1 % 8
                val srcOffset = (i1 / 8) * blockLen
                val dstOffset = i1 * blockLen
                ((src[srcId].ql).sliceArray(srcOffset until srcOffset + blockLen)).copyInto(p.ql, destinationOffset = dstOffset)
            }
            for (i2 in 0 until (QK_K / 4 * 8) / blockLen) {
                val srcId1 = i2 % 8
                val srcOffset1 = (i2 / 8) * blockLen
                val dstOffset1 = i2 * blockLen
                ((src[srcId1].qh).sliceArray(srcOffset1 until srcOffset1 + blockLen)).copyInto(p.qh, destinationOffset = dstOffset1)
            }
            for ((col, s1) in src.mapIndexed { index, item -> Pair(index, item) }) {
                for (j in 0 until QK_K / 16) {
                    p.scales[j * 8 + col] = s1.scales[j]
                }
            }
            packed.add(p)
        }
    }
    return packed
}

public fun packKScaleMinX8(src: List<UByteArray>, dst: UByteArray) {
    for (i in 0 until 4) {
        val s = UByteArray(8) { 0u.toUByte() }
        val m = UByteArray(8) { 0u.toUByte() }
        for (j in 0 until 8) {
            s[j] = src[j][i] and 63u.toUByte()
            m[j] = src[j][i + 4] and 63u.toUByte()
        }
        val b12 = i * 12
        dst[b12] = ((s[0] and 63u.toUByte()) + (((s[4] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 1] = ((s[1] and 63u.toUByte()) + (((s[5] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 2] = ((s[2] and 63u.toUByte()) + (((s[6] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 3] = ((s[3] and 63u.toUByte()) + (((s[7] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 4] = ((m[0] and 63u.toUByte()) + (((m[4] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 5] = ((m[1] and 63u.toUByte()) + (((m[5] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 6] = ((m[2] and 63u.toUByte()) + (((m[6] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 7] = ((m[3] and 63u.toUByte()) + (((m[7] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b12 + 8] = ((s[4] and 15u.toUByte()) + (((m[4] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
        dst[b12 + 9] = ((s[5] and 15u.toUByte()) + (((m[5] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
        dst[b12 + 10] = ((s[6] and 15u.toUByte()) + (((m[6] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
        dst[b12 + 11] = ((s[7] and 15u.toUByte()) + (((m[7] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
    }
    for (i1 in 0 until 4) {
        val s1 = UByteArray(8) { 0u.toUByte() }
        val m1 = UByteArray(8) { 0u.toUByte() }
        for (j1 in 0 until 8) {
            s1[j1] = (((src[j1][i1] and 192u.toUByte()).toUInt() shr 2).toUByte()) or (src[j1][i1 + 8] and 15u.toUByte())
            m1[j1] = (((src[j1][i1 + 4] and 192u.toUByte()).toUInt() shr 2).toUByte()) or (((src[j1][i1 + 8] and 240u.toUByte()).toUInt() shr 4).toUByte())
        }
        val b121 = i1 * 12 + 48
        dst[b121] = ((s1[0] and 63u.toUByte()) + (((s1[4] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 1] = ((s1[1] and 63u.toUByte()) + (((s1[5] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 2] = ((s1[2] and 63u.toUByte()) + (((s1[6] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 3] = ((s1[3] and 63u.toUByte()) + (((s1[7] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 4] = ((m1[0] and 63u.toUByte()) + (((m1[4] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 5] = ((m1[1] and 63u.toUByte()) + (((m1[5] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 6] = ((m1[2] and 63u.toUByte()) + (((m1[6] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 7] = ((m1[3] and 63u.toUByte()) + (((m1[7] and 48u.toUByte()).toUInt() shl 2).toUByte())).toUByte()
        dst[b121 + 8] = ((s1[4] and 15u.toUByte()) + (((m1[4] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
        dst[b121 + 9] = ((s1[5] and 15u.toUByte()) + (((m1[5] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
        dst[b121 + 10] = ((s1[6] and 15u.toUByte()) + (((m1[6] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
        dst[b121 + 11] = ((s1[7] and 15u.toUByte()) + (((m1[7] and 15u.toUByte()).toUInt() shl 4).toUByte())).toUByte()
    }
}

public fun packToQ40x4(blocks: List<BlockQ40>, n: Int, blockLen: Int): List<BlockQ40x4> {
    check(n.isMultipleOf(4))
    check((QK4_0 / 2).isMultipleOf(blockLen))
    check(blocks.size % n == 0)
    val kBlocks = blocks.size / n
    val nGroups = n / 4
    val packed = ArrayList<BlockQ40x4>(nGroups * kBlocks)
    for (g in 0 until nGroups) {
        for (b in 0 until kBlocks) {
            val src: List<BlockQ40> = fromFn({ i -> blocks[(g * 4 + i) * kBlocks + b] })
            val p = BlockQ40x4(d = List(4) { F16.ZERO }, qs = ByteArray(QK4_0 * 2) { 0.toByte() })
            for ((i, s) in src.mapIndexed { index, item -> Pair(index, item) }) {
                p.d[i] = s.d
            }
            for (i1 in 0 until (QK4_0 / 2) / blockLen) {
                val offset = i1 * blockLen
                val dstOffset = i1 * blockLen * 4
                for ((j, s1) in src.mapIndexed { index, item -> Pair(index, item) }) {
                    val dstOffset1 = dstOffset + j * blockLen
                    for (k in 0 until blockLen) {
                        p.qs[dstOffset1 + k] = (s1.qs[offset + k] xor 0x88).toByte()
                    }
                }
            }
            packed.add(p)
        }
    }
    return packed
}

public fun packToQ80x4(blocks: List<BlockQ80>, n: Int, blockLen: Int): List<BlockQ80x4> {
    check(n.isMultipleOf(4))
    check(QK8_0.isMultipleOf(blockLen))
    check(blocks.size % n == 0)
    val kBlocks = blocks.size / n
    val nGroups = n / 4
    val packed = ArrayList<BlockQ80x4>(nGroups * kBlocks)
    for (g in 0 until nGroups) {
        for (b in 0 until kBlocks) {
            val src: List<BlockQ80> = fromFn({ i -> blocks[(g * 4 + i) * kBlocks + b] })
            val p = BlockQ80x4(d = List(4) { F16.ZERO }, qs = ByteArray(QK8_0 * 4) { 0.toByte() })
            for ((i, s) in src.mapIndexed { index, item -> Pair(index, item) }) {
                p.d[i] = s.d
            }
            for (i1 in 0 until QK8_0 / blockLen) {
                val offset = i1 * blockLen
                val dstOffset = i1 * blockLen * 4
                for ((j, s1) in src.mapIndexed { index, item -> Pair(index, item) }) {
                    val dstOffset1 = dstOffset + j * blockLen
                    run { val dstTmp0 = p.qs; val srcTmp0 = ((s1.qs).subList(offset, offset + blockLen)); for (idxTmp0 in srcTmp0.indices) dstTmp0[(dstOffset1) + idxTmp0] = srcTmp0[idxTmp0] }
                }
            }
            packed.add(p)
        }
    }
    return packed
}

public fun gemvFusedQ4k(kind: PackedKind, k: Int, lhs: List<Float>, parts: List<Pair<QuantizedType, PackedCache>>, dsts: MutableList<List<Float>>) {
    val kInBlocks = k / QK_K
    threadLocal(FUSED_LHS_SCRATCH, std, cell, RefCell, Vec, std, cell, RefCell, new, Vec, new)
    FUSED_LHS_SCRATCH.with(closure1@{ cell ->
        var scratch = cell.borrowMut()
        val elemSize = sizeOf<BlockQ8K>(typeLayoutT = UnresolvedTypeLayout<BlockQ8K>())
        val requiredLen = (kInBlocks * elemSize).divCeil(8)
        if (scratch.len() < requiredLen) {
            scratch.resize(requiredLen, 0)
        }
        val lhsB: MutableList<BlockQ8K> = linearMutSliceView(mutPtrFromRustCast(scratch.asMutPtr()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
        BlockQ8K.fromFloat(lhs, lhsB)
        var metas: List<List<Any?>> = ArrayList(parts.size)
        var total = 0
        for ((i, storage, cache) in parts.mapIndexed { index, item -> Pair(index, item) }) {
            val n = dsts[i].size
            val ps = cache.getOrInit(kind, { kind.pack(storage, n) })
            val v = ps ?: return@closure1
            metas.add(listOf(v.asPtr().toInt(), n / 8, dsts[i].asMutPtr().rawAddress.toInt(), total))
            total += n / 8
        }
        val blkBytes = sizeOf<BlockQ4Kx8>(typeLayoutT = BlockQ4Kx8.typeLayout())
        val lhsPtr = lhsB.asPtr().rawAddress.toInt()
        val pool = barrierPool()
        pool.executeStatic(total, { range ->
            val lhsRow: List<BlockQ8K> = linearSliceView(ConstPtr(lhsPtr.toLong()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
            for (gg in range) {
                val (pptr, ng, dptr, off) = (metas.indexOf({ (_, ng, _, off) -> gg < off + ng }).takeIf { it >= 0 })!!
                val g = gg - off
                val xs = linearSliceView(ConstPtr((pptr + g * kInBlocks * blkBytes).toLong()), kInBlocks.toInt(), BlockQ4Kx8.typeLayout())
                val r = vecDot8Q4kQ8k(k, xs, lhsRow)
                run {
                    copyNonoverlapping(r.asPtr(), (mutPtrFromRustCast(dptr)).add((g * 8).toInt(), PrimitiveLayouts.F32), 8)
                }
            }
        })
    })
}

public fun gemvFusedQ6k(kind: PackedKind, k: Int, lhs: List<Float>, parts: List<Pair<QuantizedType, PackedCache>>, dsts: MutableList<List<Float>>) {
    val kInBlocks = k / QK_K
    threadLocal(FUSED_LHS_SCRATCH, std, cell, RefCell, Vec, std, cell, RefCell, new, Vec, new)
    FUSED_LHS_SCRATCH.with(closure2@{ cell ->
        var scratch = cell.borrowMut()
        val elemSize = sizeOf<BlockQ8K>(typeLayoutT = UnresolvedTypeLayout<BlockQ8K>())
        val requiredLen = (kInBlocks * elemSize).divCeil(8)
        if (scratch.len() < requiredLen) {
            scratch.resize(requiredLen, 0)
        }
        val lhsB: MutableList<BlockQ8K> = linearMutSliceView(mutPtrFromRustCast(scratch.asMutPtr()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
        BlockQ8K.fromFloat(lhs, lhsB)
        var metas: List<List<Any?>> = ArrayList(parts.size)
        var total = 0
        for ((i, storage, cache) in parts.mapIndexed { index, item -> Pair(index, item) }) {
            val n = dsts[i].size
            val ps = cache.getOrInit(kind, { kind.pack(storage, n) })
            val v = ps ?: return@closure2
            metas.add(listOf(v.asPtr().toInt(), n / 8, dsts[i].asMutPtr().rawAddress.toInt(), total))
            total += n / 8
        }
        val blkBytes = sizeOf<BlockQ6Kx8>(typeLayoutT = BlockQ6Kx8.typeLayout())
        val lhsPtr = lhsB.asPtr().rawAddress.toInt()
        val pool = barrierPool()
        pool.executeStatic(total, { range ->
            val lhsRow: List<BlockQ8K> = linearSliceView(ConstPtr(lhsPtr.toLong()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
            for (gg in range) {
                val (pptr, ng, dptr, off) = (metas.indexOf({ (_, ng, _, off) -> gg < off + ng }).takeIf { it >= 0 })!!
                val g = gg - off
                val xs = linearSliceView(ConstPtr((pptr + g * kInBlocks * blkBytes).toLong()), kInBlocks.toInt(), BlockQ6Kx8.typeLayout())
                val r = vecDot8Q6kx8Q8k(k, xs, lhsRow)
                run {
                    copyNonoverlapping(r.asPtr(), (mutPtrFromRustCast(dptr)).add((g * 8).toInt(), PrimitiveLayouts.F32), 8)
                }
            }
        })
    })
}

public fun gemvFusedQ80(kind: PackedKind, k: Int, lhs: List<Float>, parts: List<Pair<QuantizedType, PackedCache>>, dsts: MutableList<List<Float>>) {
    val kInBlocks = k / QK8_0
    threadLocal(FUSED_LHS_SCRATCH, std, cell, RefCell, Vec, std, cell, RefCell, new, Vec, new)
    FUSED_LHS_SCRATCH.with(closure3@{ cell ->
        var scratch = cell.borrowMut()
        val elemSize = sizeOf<BlockQ80>(typeLayoutT = UnresolvedTypeLayout<BlockQ80>())
        val requiredLen = (kInBlocks * elemSize).divCeil(8)
        if (scratch.len() < requiredLen) {
            scratch.resize(requiredLen, 0)
        }
        val lhsB: MutableList<BlockQ80> = linearMutSliceView(mutPtrFromRustCast(scratch.asMutPtr()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ80>())
        BlockQ80.fromFloat(lhs, lhsB)
        var metas: List<List<Any?>> = ArrayList(parts.size)
        var total = 0
        for ((i, storage, cache) in parts.mapIndexed { index, item -> Pair(index, item) }) {
            val n = dsts[i].size
            val ps = cache.getOrInit(kind, { kind.pack(storage, n) })
            val v = ps ?: return@closure3
            metas.add(listOf(v.asPtr().toInt(), n / 4, dsts[i].asMutPtr().rawAddress.toInt(), total))
            total += n / 4
        }
        val blkBytes = sizeOf<BlockQ80x4>(typeLayoutT = BlockQ80x4.typeLayout())
        val lhsPtr = lhsB.asPtr().rawAddress.toInt()
        val pool = barrierPool()
        pool.executeStatic(total, { range ->
            val lhsRow: List<BlockQ80> = linearSliceView(ConstPtr(lhsPtr.toLong()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ80>())
            for (gg in range) {
                val (pptr, ng, dptr, off) = (metas.indexOf({ (_, ng, _, off) -> gg < off + ng }).takeIf { it >= 0 })!!
                val g = gg - off
                val xs = linearSliceView(ConstPtr((pptr + g * kInBlocks * blkBytes).toLong()), kInBlocks.toInt(), BlockQ80x4.typeLayout())
                val r = vecDot4Q80x4Q80(k, xs, lhsRow)
                run {
                    copyNonoverlapping(r.asPtr(), (mutPtrFromRustCast(dptr)).add((g * 4).toInt(), PrimitiveLayouts.F32), 4)
                }
            }
        })
    })
}

public fun tryGemvFused(k: Int, lhs: List<Float>, parts: List<Pair<QuantizedType, PackedCache>>, dsts: MutableList<List<Float>>): Result<Boolean> {
    return run {
        if (parts.isEmpty() || parts.size != dsts.size) {
            return RustResult.Ok<Boolean, Error>(false)
        }
        val features = get()
        if (!features.dotprod) {
            return RustResult.Ok<Boolean, Error>(false)
        }
        val dtype = parts[0].first.dtype()
        if (parts.any({ (s, _) -> s.dtype() != dtype })) {
            return RustResult.Ok<Boolean, Error>(false)
        }
        val kind = PackedKind.select(dtype, Triple(1, k, dsts[0].size)) ?: return RustResult.Ok<Boolean, Error>(false)
        for (d in ArrayDeque(dsts)) {
            if (PackedKind.select(dtype, Triple(1, k, d.len())) != kind) {
                return RustResult.Ok<Boolean, Error>(false)
            }
        }
        when {
            kind == PackedKind.Q4Kx8 && k.isMultipleOf(QK_K) -> {
                gemvFusedQ4k(kind, k, lhs, parts, dsts)
                RustResult.Ok<Boolean, Error>(true)
            }
            kind == PackedKind.Q6Kx8 && k.isMultipleOf(QK_K) -> {
                gemvFusedQ6k(kind, k, lhs, parts, dsts)
                RustResult.Ok<Boolean, Error>(true)
            }
            kind == PackedKind.Q80x4 && k.isMultipleOf(QK8_0) -> {
                gemvFusedQ80(kind, k, lhs, parts, dsts)
                RustResult.Ok<Boolean, Error>(true)
            }
            else -> RustResult.Ok<Boolean, Error>(false)
        }
    }
}

public fun indexedGemvQ4k(kind: PackedKind, storage: QuantizedType, cache: PackedCache, nExperts: Int, nOut: Int, k: Int, lhs: List<Float>, nRows: Int, ids: List<UInt>, topk: Int, dst: MutableList<Float>) {
    val kInBlocks = k / QK_K
    val totalRows = nExperts * nOut
    val ps = cache.getOrInit(kind, { kind.pack(storage, totalRows) })
    val packed = ps ?: return
    val lhsQ: List<BlockQ8K> = ArrayList(nRows * kInBlocks)
    lhsQ.setLen(nRows * kInBlocks)
    val lhsQPtr = lhsQ.asMutPtr().rawAddress.toInt()
    val pool = barrierPool()
    pool.executeChunked(nRows, { range ->
        val lhsQPtr1 = MutPtr(lhsQPtr.toLong())
        for (r in range) {
            val row = ((lhs).subList(r * k, (r + 1) * k))
            val out = linearMutSliceView(lhsQPtr1.add(r * kInBlocks, UnresolvedTypeLayout<BlockQ8K>()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
            BlockQ8K.fromFloat(row, out)
        }
    })
    val groupsPerExpert = nOut / 8
    val nPairs = ids.size
    val totalUnits = nPairs * groupsPerExpert
    val packedPtr = packed.asPtr().toInt()
    val lhsQPtr1 = lhsQ.asPtr().rawAddress.toInt()
    val dstPtr = dst.asMutPtr().rawAddress.toInt()
    val blkBytes = sizeOf<BlockQ4Kx8>(typeLayoutT = BlockQ4Kx8.typeLayout())
    pool.executeChunked(totalUnits, { range ->
        val packedPtr1 = ConstPtr(packedPtr.toLong())
        val lhsQPtr2 = ConstPtr(lhsQPtr1.toLong())
        val dstPtr1 = MutPtr(dstPtr.toLong())
        for (unit in range) {
            val pair = unit / groupsPerExpert
            val g = unit % groupsPerExpert
            val expert = ids[pair].toInt()
            val row =
                if (nRows == nPairs) {
                    pair
                } else {
                    pair / topk
                }
            val lhsRow = linearSliceView(lhsQPtr2.add(row * kInBlocks, UnresolvedTypeLayout<BlockQ8K>()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
            val groupGlobal = expert * groupsPerExpert + g
            val xs = linearSliceView((packedPtr1.add(groupGlobal * kInBlocks * blkBytes, PrimitiveLayouts.U8)).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, kInBlocks.toInt(), BlockQ4Kx8.typeLayout())
            val r = vecDot8Q4kQ8k(k, xs, lhsRow)
            run {
                copyNonoverlapping(r.asPtr(), dstPtr1.add(pair * nOut + g * 8, PrimitiveLayouts.F32), 8)
            }
        }
    })
}

public fun indexedGemvQ6k(kind: PackedKind, storage: QuantizedType, cache: PackedCache, nExperts: Int, nOut: Int, k: Int, lhs: List<Float>, nRows: Int, ids: List<UInt>, topk: Int, dst: MutableList<Float>) {
    val kInBlocks = k / QK_K
    val totalRows = nExperts * nOut
    val ps = cache.getOrInit(kind, { kind.pack(storage, totalRows) })
    val packed = ps ?: return
    val lhsQ: List<BlockQ8K> = ArrayList(nRows * kInBlocks)
    lhsQ.setLen(nRows * kInBlocks)
    val lhsQPtr = lhsQ.asMutPtr().rawAddress.toInt()
    val pool = barrierPool()
    pool.executeChunked(nRows, { range ->
        val lhsQPtr1 = MutPtr(lhsQPtr.toLong())
        for (r in range) {
            val row = ((lhs).subList(r * k, (r + 1) * k))
            val out = linearMutSliceView(lhsQPtr1.add(r * kInBlocks, UnresolvedTypeLayout<BlockQ8K>()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
            BlockQ8K.fromFloat(row, out)
        }
    })
    val groupsPerExpert = nOut / 8
    val nPairs = ids.size
    val totalUnits = nPairs * groupsPerExpert
    val packedPtr = packed.asPtr().toInt()
    val lhsQPtr1 = lhsQ.asPtr().rawAddress.toInt()
    val dstPtr = dst.asMutPtr().rawAddress.toInt()
    val blkBytes = sizeOf<BlockQ6Kx8>(typeLayoutT = BlockQ6Kx8.typeLayout())
    pool.executeChunked(totalUnits, { range ->
        val packedPtr1 = ConstPtr(packedPtr.toLong())
        val lhsQPtr2 = ConstPtr(lhsQPtr1.toLong())
        val dstPtr1 = MutPtr(dstPtr.toLong())
        for (unit in range) {
            val pair = unit / groupsPerExpert
            val g = unit % groupsPerExpert
            val expert = ids[pair].toInt()
            val row =
                if (nRows == nPairs) {
                    pair
                } else {
                    pair / topk
                }
            val lhsRow = linearSliceView(lhsQPtr2.add(row * kInBlocks, UnresolvedTypeLayout<BlockQ8K>()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ8K>())
            val groupGlobal = expert * groupsPerExpert + g
            val xs = linearSliceView((packedPtr1.add(groupGlobal * kInBlocks * blkBytes, PrimitiveLayouts.U8)).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, kInBlocks.toInt(), BlockQ6Kx8.typeLayout())
            val r = vecDot8Q6kx8Q8k(k, xs, lhsRow)
            run {
                copyNonoverlapping(r.asPtr(), dstPtr1.add(pair * nOut + g * 8, PrimitiveLayouts.F32), 8)
            }
        }
    })
}

public fun indexedGemvQ80(kind: PackedKind, storage: QuantizedType, cache: PackedCache, nExperts: Int, nOut: Int, k: Int, lhs: List<Float>, nRows: Int, ids: List<UInt>, topk: Int, dst: MutableList<Float>) {
    val kInBlocks = k / QK8_0
    val totalRows = nExperts * nOut
    val ps = cache.getOrInit(kind, { kind.pack(storage, totalRows) })
    val packed = ps ?: return
    val lhsQ: List<BlockQ80> = ArrayList(nRows * kInBlocks)
    lhsQ.setLen(nRows * kInBlocks)
    val lhsQPtr = lhsQ.asMutPtr().rawAddress.toInt()
    val pool = barrierPool()
    pool.executeChunked(nRows, { range ->
        val lhsQPtr1 = MutPtr(lhsQPtr.toLong())
        for (r in range) {
            val row = ((lhs).subList(r * k, (r + 1) * k))
            val out = linearMutSliceView(lhsQPtr1.add(r * kInBlocks, UnresolvedTypeLayout<BlockQ80>()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ80>())
            BlockQ80.fromFloat(row, out)
        }
    })
    val groupsPerExpert = nOut / 4
    val nPairs = ids.size
    val totalUnits = nPairs * groupsPerExpert
    val packedPtr = packed.asPtr().toInt()
    val lhsQPtr1 = lhsQ.asPtr().rawAddress.toInt()
    val dstPtr = dst.asMutPtr().rawAddress.toInt()
    val blkBytes = sizeOf<BlockQ80x4>(typeLayoutT = BlockQ80x4.typeLayout())
    pool.executeChunked(totalUnits, { range ->
        val packedPtr1 = ConstPtr(packedPtr.toLong())
        val lhsQPtr2 = ConstPtr(lhsQPtr1.toLong())
        val dstPtr1 = MutPtr(dstPtr.toLong())
        for (unit in range) {
            val pair = unit / groupsPerExpert
            val g = unit % groupsPerExpert
            val expert = ids[pair].toInt()
            val row =
                if (nRows == nPairs) {
                    pair
                } else {
                    pair / topk
                }
            val lhsRow = linearSliceView(lhsQPtr2.add(row * kInBlocks, UnresolvedTypeLayout<BlockQ80>()), kInBlocks.toInt(), UnresolvedTypeLayout<BlockQ80>())
            val groupGlobal = expert * groupsPerExpert + g
            val xs = linearSliceView((packedPtr1.add(groupGlobal * kInBlocks * blkBytes, PrimitiveLayouts.U8)).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, kInBlocks.toInt(), BlockQ80x4.typeLayout())
            val r = vecDot4Q80x4Q80(k, xs, lhsRow)
            run {
                copyNonoverlapping(r.asPtr(), dstPtr1.add(pair * nOut + g * 4, PrimitiveLayouts.F32), 4)
            }
        }
    })
}

public val INDEXED_BUCKET_MIN_PAIRS: Int = 32

public fun tryIndexedGemv(storage: QuantizedType, cache: PackedCache, nExperts: Int, nOut: Int, k: Int, lhs: List<Float>, nRows: Int, ids: List<UInt>, topk: Int, dst: MutableList<Float>): Result<Boolean> {
    return run {
        val features = get()
        if (!features.dotprod) {
            return RustResult.Ok<Boolean, Error>(false)
        }
        val kind = PackedKind.select(storage.dtype(), Triple(1, k, nExperts * nOut)) ?: return RustResult.Ok<Boolean, Error>(false)
        // prefill: bucket pairs by expert and run one tiled matmul per expert instead
        // of a gemv per (token, expert) pair
        if (ids.size >= INDEXED_BUCKET_MIN_PAIRS &&
            when (kind) {
                PackedKind.Q4Kx8, PackedKind.Q6Kx8, PackedKind.Q80x4 -> true
                else -> false
            }) {
            val ps = cache.getOrInit(kind, { kind.pack(storage, nExperts * nOut) })
            val nPairs = ids.size
            val buckets: List<List<Int>> = run { val repeatElem4 = mutableListOf(); MutableList(nExperts) { repeatElem4 } }
            for ((pair, e) in ids.mapIndexed { index, item -> Pair(index, item) }) {
                buckets[e.toInt()].push(pair)
            }
            val gathered: List<Float> = mutableListOf()
            val scratch: List<Float> = mutableListOf()
            for ((e1, bucket) in buckets.mapIndexed { index, item -> Pair(index, item) }) {
                if (bucket.isEmpty()) {
                    continue
                }
                val cnt = bucket.len()
                val cntPad = cnt.nextMultipleOf(4)
                gathered.clear()
                gathered.resize(cntPad * k, 0.0)
                for ((i, pair1) in bucket.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    val row =
                        if (nRows == nPairs) {
                            pair1
                        } else {
                            pair1 / topk
                        }
                    run { val dstTmp5 = gathered; val srcTmp5 = ((lhs).subList(row * k, (row + 1) * k)); for (idxTmp5 in srcTmp5.indices) dstTmp5[(i * k) + idxTmp5] = srcTmp5[idxTmp5] }
                }
                scratch.clear()
                scratch.resize(cntPad * nOut, 0.0)
                when (val tryResult = kind.matmulExpertRange(Triple(cntPad, k, nOut), gathered, ps, e1, scratch)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                for ((i1, pair2) in bucket.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    run { val dstTmp6 = dst; val srcTmp6 = ((scratch).subList(i1 * nOut, (i1 + 1) * nOut)); for (idxTmp6 in srcTmp6.indices) dstTmp6[(pair2 * nOut) + idxTmp6] = srcTmp6[idxTmp6] }
                }
            }
            return RustResult.Ok<Boolean, Error>(true)
        }
        when {
            kind == PackedKind.Q4Kx8 && k.isMultipleOf(QK_K) && nOut.isMultipleOf(8) -> {
                indexedGemvQ4k(kind, storage, cache, nExperts, nOut, k, lhs, nRows, ids, topk, dst)
                RustResult.Ok<Boolean, Error>(true)
            }
            kind == PackedKind.Q6Kx8 && k.isMultipleOf(QK_K) && nOut.isMultipleOf(8) -> {
                indexedGemvQ6k(kind, storage, cache, nExperts, nOut, k, lhs, nRows, ids, topk, dst)
                RustResult.Ok<Boolean, Error>(true)
            }
            kind == PackedKind.Q80x4 && k.isMultipleOf(QK8_0) && nOut.isMultipleOf(4) -> {
                indexedGemvQ80(kind, storage, cache, nExperts, nOut, k, lhs, nRows, ids, topk, dst)
                RustResult.Ok<Boolean, Error>(true)
            }
            else -> RustResult.Ok<Boolean, Error>(false)
        }
    }
}
