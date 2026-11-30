// port-lint: source cpu/features.rs
package io.github.kotlinmania.candle.cpu.features

import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.std.sync.oncelock.OnceLock

public data class CpuFeatures(
    public var avx: Boolean = false,
    public var avx2: Boolean = false,
    public var fma: Boolean = false,
    public var f16c: Boolean = false,
    public var avx512f: Boolean = false,
    public var avx512bw: Boolean = false,
    public var avx512vl: Boolean = false,
    public var avx512bf16: Boolean = false,
    public var avx512vnni: Boolean = false,
    public var neon: Boolean = false,
    public var dotprod: Boolean = false,
    public var i8mm: Boolean = false,
    public var fp16: Boolean = false,
    public var bf16: Boolean = false,
) {
    public companion object {
        public fun typeLayout(): TypeLayout<CpuFeatures> =
            object : TypeLayout<CpuFeatures> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 14L
                override fun readNative(addr: Long): CpuFeatures =
                    CpuFeatures(
                        (PrimitiveLayouts.BOOL).readNative(addr),
                        (PrimitiveLayouts.BOOL).readNative(addr + 1L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 2L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 3L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 4L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 5L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 6L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 7L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 8L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 9L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 10L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 11L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 12L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 13L),
                    )
                override fun writeNative(addr: Long, value: CpuFeatures) {
                    (PrimitiveLayouts.BOOL).writeNative(addr, value.avx)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 1L, value.avx2)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 2L, value.fma)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 3L, value.f16c)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 4L, value.avx512f)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 5L, value.avx512bw)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 6L, value.avx512vl)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 7L, value.avx512bf16)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 8L, value.avx512vnni)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 9L, value.neon)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 10L, value.dotprod)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 11L, value.i8mm)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 12L, value.fp16)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 13L, value.bf16)
                }
                override fun readBytes(buf: ByteArray, offset: Int): CpuFeatures =
                    CpuFeatures(
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 1),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 2),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 3),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 5),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 6),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 7),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 9),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 10),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 11),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 12),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 13),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: CpuFeatures) {
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset, value.avx)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 1, value.avx2)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 2, value.fma)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 3, value.f16c)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 4, value.avx512f)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 5, value.avx512bw)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 6, value.avx512vl)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 7, value.avx512bf16)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 8, value.avx512vnni)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 9, value.neon)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 10, value.dotprod)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 11, value.i8mm)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 12, value.fp16)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 13, value.bf16)
                }
            }
    }
}

public fun get(): CpuFeatures {
    val FEATURES: OnceLock<CpuFeatures> = OnceLock.new()
    return FEATURES.getOrInit(::detect)
}

public fun detect(): CpuFeatures = CpuFeatures.default().copy(avx = isX86FeatureDetected("avx"), avx2 = isX86FeatureDetected("avx2"), fma = isX86FeatureDetected("fma"), f16c = isX86FeatureDetected("f16c"), avx512f = isX86FeatureDetected("avx512f"), avx512bw = isX86FeatureDetected("avx512bw"), avx512vl = isX86FeatureDetected("avx512vl"), avx512bf16 = isX86FeatureDetected("avx512bf16"), avx512vnni = isX86FeatureDetected("avx512vnni"))
