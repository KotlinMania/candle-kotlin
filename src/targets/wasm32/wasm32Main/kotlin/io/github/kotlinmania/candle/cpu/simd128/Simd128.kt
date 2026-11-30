// port-lint: source cpu/simd128.rs
package io.github.kotlinmania.candle.cpu.simd128

import io.github.kotlinmania.candle.cpu.Cpu
import io.github.kotlinmania.candle.cpu.CpuBF16
import io.github.kotlinmania.candle.cpu.CpuF16
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.cast
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.cast
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr

public class CurrentCpu : Cpu<V128, List<V128>> {
    public companion object {
        public fun typeLayout(): TypeLayout<CurrentCpu> =
            object : TypeLayout<CurrentCpu> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CurrentCpu =
                    CurrentCpu()
                override fun writeNative(addr: Long, value: CurrentCpu) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CurrentCpu =
                    CurrentCpu()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CurrentCpu) {
                }
            }

        public val STEP: Int = STEP

        public val EPR: Int = EPR

        public val ARR: Int = ARR

        public fun zero(): V128 = f32x4Splat(0.0)

        public fun zeroArray(): List<V128> = run { val repeatElem0 = CurrentCpu.zero(); List(ARR) { repeatElem0 } }

        public fun fromF32(v: Float): V128 = f32x4Splat(v)

        public fun load(memAddr: ConstPtr): V128 = v128Load(MutPtr(memAddr.rawAddress, memAddr.rawMeta))

        public fun vecAdd(a: V128, b: V128): V128 = f32x4Add(a, b)

        public fun vecFma(a: V128, b: V128, c: V128): V128 = f32x4Add(f32x4Mul(b, c), a)

        public fun vecStore(memAddr: MutPtr, a: V128) {
            v128Store(MutPtr(memAddr.rawAddress, memAddr.rawMeta), a)
        }

        public fun vecReduce(x: List<V128>, y: MutPtr) {
            val y1 = y
            for (i in 0 until ARR / 2) {
                x[2 * i] = f32x4Add(x[2 * i], x[2 * i + 1])
            }
            for (i1 in 0 until ARR / 4) {
                x[4 * i1] = f32x4Add(x[4 * i1], x[4 * i1 + 2])
            }
            for (i2 in 0 until ARR / 8) {
                x[8 * i2] = f32x4Add(x[8 * i2], x[8 * i2 + 4])
            }
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, f32x4ExtractLane(x[0], 0) + f32x4ExtractLane(x[0], 1) + f32x4ExtractLane(x[0], 2) + f32x4ExtractLane(x[0], 3))
        }
    }
}

public val STEP: Int = 16

public val EPR: Int = 4

public val ARR: Int = STEP / EPR

// WebAssembly SIMD has no half-precision arithmetic, so widen f16 lanes to
// f32x4 as the AVX software fallback and the NEON fallback do.
public class CurrentCpuF16 : CpuF16<V128, List<V128>> {
    public companion object {
        public fun typeLayout(): TypeLayout<CurrentCpuF16> =
            object : TypeLayout<CurrentCpuF16> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CurrentCpuF16 =
                    CurrentCpuF16()
                override fun writeNative(addr: Long, value: CurrentCpuF16) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CurrentCpuF16 =
                    CurrentCpuF16()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CurrentCpuF16) {
                }
            }

        public val STEP: Int = STEP

        public val EPR: Int = EPR

        public val ARR: Int = ARR

        public fun zero(): V128 = CurrentCpu.zero()

        public fun zeroArray(): List<V128> = CurrentCpu.zeroArray()

        public fun fromF32(v: Float): V128 = CurrentCpu.fromF32(v)

        public fun load(memAddr: ConstPtr): V128 {
            val values = listOf((PrimitiveLayouts.F16_LAYOUT).readNative((memAddr).rawAddress).toF32(), (PrimitiveLayouts.F16_LAYOUT).readNative((memAddr.add(1, PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32(), (PrimitiveLayouts.F16_LAYOUT).readNative((memAddr.add(2, PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32(), (PrimitiveLayouts.F16_LAYOUT).readNative((memAddr.add(3, PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32())
            return v128Load(values.asPtr().cast())
        }

        public fun vecAdd(a: V128, b: V128): V128 = CurrentCpu.vecAdd(a, b)

        public fun vecFma(a: V128, b: V128, c: V128): V128 = CurrentCpu.vecFma(a, b, c)

        public fun vecStore(memAddr: MutPtr, a: V128) {
            val values = MutableList(EPR) { 0.0f }
            v128Store(values.asMutPtr().cast(), a)
            for ((i, value) in ArrayDeque(values).mapIndexed { index, item -> Pair(index, item) }) {
                (PrimitiveLayouts.F16_LAYOUT).writeNative((memAddr.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress, F16.fromF32(value))
            }
        }

        public fun vecReduce(x: List<V128>, y: MutPtr) {
            CurrentCpu.vecReduce(x, y)
        }
    }
}

// bf16 is the upper half of an f32. Widen its bits before doing arithmetic in
// f32x4, then use half's scalar conversion to preserve round-to-even on store.
public class CurrentCpuBF16 : CpuBF16<V128, List<V128>> {
    public companion object {
        public fun typeLayout(): TypeLayout<CurrentCpuBF16> =
            object : TypeLayout<CurrentCpuBF16> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CurrentCpuBF16 =
                    CurrentCpuBF16()
                override fun writeNative(addr: Long, value: CurrentCpuBF16) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CurrentCpuBF16 =
                    CurrentCpuBF16()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CurrentCpuBF16) {
                }
            }

        public val STEP: Int = STEP

        public val EPR: Int = EPR

        public val ARR: Int = ARR

        public fun zero(): V128 = CurrentCpu.zero()

        public fun zeroArray(): List<V128> = CurrentCpu.zeroArray()

        public fun fromF32(v: Float): V128 = CurrentCpu.fromF32(v)

        public fun load(memAddr: ConstPtr): V128 {
            val values = v128Load64Zero(memAddr)
            return u32x4Shl(u32x4ExtendLowU16x8(values), 16)
        }

        public fun vecAdd(a: V128, b: V128): V128 = CurrentCpu.vecAdd(a, b)

        public fun vecFma(a: V128, b: V128, c: V128): V128 = CurrentCpu.vecFma(a, b, c)

        public fun vecStore(memAddr: MutPtr, a: V128) {
            val values = MutableList(EPR) { 0.0f }
            v128Store(values.asMutPtr().cast(), a)
            for ((i, value) in ArrayDeque(values).mapIndexed { index, item -> Pair(index, item) }) {
                (UnresolvedTypeLayout<Bf16>()).writeNative((memAddr.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, Bf16.fromF32(value))
            }
        }

        public fun vecReduce(x: List<V128>, y: MutPtr) {
            CurrentCpu.vecReduce(x, y)
        }
    }
}

public fun vecDotF32(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    val c1 = c
    val sum = CurrentCpu.zeroArray()
    var i = 0
    while (i + CurrentCpu.STEP <= k) {
        for (j in 0 until CurrentCpu.ARR) {
            sum[j] = CurrentCpu.vecFma(sum[j], CurrentCpu.load(aRow.add(i + j * CurrentCpu.EPR, PrimitiveLayouts.F32)), CurrentCpu.load(bRow.add(i + j * CurrentCpu.EPR, PrimitiveLayouts.F32)))
        }
        i += CurrentCpu.STEP
    }
    CurrentCpu.vecReduce(sum, c1)
    while (i < k) {
        (c1).let { targetPtr -> val targetLayout = PrimitiveLayouts.F32; var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += ((PrimitiveLayouts.F32).readNative((aRow.add(i, PrimitiveLayouts.F32)).rawAddress) * (PrimitiveLayouts.F32).readNative((bRow.add(i, PrimitiveLayouts.F32)).rawAddress)); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
        i += 1
    }
}

public fun vecSum(row: ConstPtr, b: MutPtr, k: Int) {
    val b1 = b
    val np = k and (CurrentCpu.STEP - 1).inv()
    val sum = CurrentCpu.zeroArray()
    val x = CurrentCpu.zeroArray()
    for (i in (0 until np).stepBy(CurrentCpu.STEP)) {
        for (j in 0 until CurrentCpu.ARR) {
            x[j] = CurrentCpu.load(row.add((i + j * CurrentCpu.EPR).toInt(), PrimitiveLayouts.F32))
            sum[j] = CurrentCpu.vecAdd(sum[j], x[j])
        }
    }
    CurrentCpu.vecReduce(sum, b1)
    for (i1 in np until k) {
        (b1).let { targetPtr -> val targetLayout = PrimitiveLayouts.F32; var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += ((PrimitiveLayouts.F32).readNative((row.add(i1.toInt(), PrimitiveLayouts.F32)).rawAddress)); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
    }
}

public fun vecAddF16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    var i = 0
    while (i + CurrentCpuF16.STEP <= k) {
        for (j in 0 until CurrentCpuF16.ARR) {
            CurrentCpuF16.vecStore(c.add((i + j * CurrentCpuF16.EPR).toInt(), PrimitiveLayouts.F16_LAYOUT), CurrentCpuF16.vecAdd(CurrentCpuF16.load(aRow.add((i + j * CurrentCpuF16.EPR).toInt(), PrimitiveLayouts.F16_LAYOUT)), CurrentCpuF16.load(bRow.add((i + j * CurrentCpuF16.EPR).toInt(), PrimitiveLayouts.F16_LAYOUT))))
        }
        i += CurrentCpuF16.STEP
    }
    for (j1 in i until k) {
        (PrimitiveLayouts.F16_LAYOUT).writeNative((c.add(j1.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress, (PrimitiveLayouts.F16_LAYOUT).readNative((aRow.add(j1.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress) + (PrimitiveLayouts.F16_LAYOUT).readNative((bRow.add(j1.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress))
    }
}

public fun vecAddBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    var i = 0
    while (i + CurrentCpuBF16.STEP <= k) {
        for (j in 0 until CurrentCpuBF16.ARR) {
            CurrentCpuBF16.vecStore(c.add((i + j * CurrentCpuBF16.EPR).toInt(), UnresolvedTypeLayout<Bf16>()), CurrentCpuBF16.vecAdd(CurrentCpuBF16.load(aRow.add((i + j * CurrentCpuBF16.EPR).toInt(), UnresolvedTypeLayout<Bf16>())), CurrentCpuBF16.load(bRow.add((i + j * CurrentCpuBF16.EPR).toInt(), UnresolvedTypeLayout<Bf16>()))))
        }
        i += CurrentCpuBF16.STEP
    }
    for (j1 in i until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((c.add(j1.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(j1.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) + (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(j1.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress))
    }
}

public fun vecScalarAddF16(scalar: F16, xs: ConstPtr, ys: MutPtr, k: Int) {
    val sv = CurrentCpuF16.fromF32(scalar.toF32())
    var i = 0
    while (i + CurrentCpuF16.STEP <= k) {
        for (j in 0 until CurrentCpuF16.ARR) {
            CurrentCpuF16.vecStore(ys.add((i + j * CurrentCpuF16.EPR).toInt(), PrimitiveLayouts.F16_LAYOUT), CurrentCpuF16.vecAdd(CurrentCpuF16.load(xs.add((i + j * CurrentCpuF16.EPR).toInt(), PrimitiveLayouts.F16_LAYOUT)), sv))
        }
        i += CurrentCpuF16.STEP
    }
    for (j1 in i until k) {
        (PrimitiveLayouts.F16_LAYOUT).writeNative((ys.add(j1.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress, (PrimitiveLayouts.F16_LAYOUT).readNative((xs.add(j1.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress) + scalar)
    }
}

public fun vecScalarAddBf16(scalar: Bf16, xs: ConstPtr, ys: MutPtr, k: Int) {
    val sv = CurrentCpuBF16.fromF32(scalar.toF32())
    var i = 0
    while (i + CurrentCpuBF16.STEP <= k) {
        for (j in 0 until CurrentCpuBF16.ARR) {
            CurrentCpuBF16.vecStore(ys.add((i + j * CurrentCpuBF16.EPR).toInt(), UnresolvedTypeLayout<Bf16>()), CurrentCpuBF16.vecAdd(CurrentCpuBF16.load(xs.add((i + j * CurrentCpuBF16.EPR).toInt(), UnresolvedTypeLayout<Bf16>())), sv))
        }
        i += CurrentCpuBF16.STEP
    }
    for (j1 in i until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((ys.add(j1.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((xs.add(j1.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) + scalar)
    }
}
