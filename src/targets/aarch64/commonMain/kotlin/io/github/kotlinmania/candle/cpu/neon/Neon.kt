// port-lint: source cpu/neon.rs
package io.github.kotlinmania.candle.cpu.neon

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
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.writeBytes

public class CurrentCpu : Cpu<Float32x4T, List<Float32x4T>> {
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

        public fun reduceOne(x: Float32x4T): Float = vaddvqF32(x)

        public val STEP: Int = 32

        public val EPR: Int = 4

        public fun zero(): Float32x4T = vdupqNF32(0.0)

        public fun fromF32(x: Float): Float32x4T = vdupqNF32(x)

        public fun zeroArray(): List<Float32x4T> = run { val repeatElem0 = CurrentCpu.zero(); List((CurrentCpu.ARR).toInt()) { repeatElem0 } }

        public fun load(memAddr: ConstPtr): Float32x4T = vld1qF32(memAddr)

        public fun vecAdd(a: Float32x4T, b: Float32x4T): Float32x4T = vaddqF32(a, b)

        public fun vecFma(a: Float32x4T, b: Float32x4T, c: Float32x4T): Float32x4T = vfmaqF32(a, b, c)

        public fun vecStore(memAddr: MutPtr, a: Float32x4T) {
            vst1qF32(memAddr, a)
        }

        public fun vecReduce(x: List<Float32x4T>, y: MutPtr) {
            val y1 = y
            for (i in 0 until CurrentCpu.ARR / 2) {
                x[2 * i] = vaddqF32(x[2 * i], x[2 * i + 1])
            }
            for (i1 in 0 until CurrentCpu.ARR / 4) {
                x[4 * i1] = vaddqF32(x[4 * i1], x[4 * i1 + 2])
            }
            for (i2 in 0 until CurrentCpu.ARR / 8) {
                x[8 * i2] = vaddqF32(x[8 * i2], x[8 * i2 + 4])
            }
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, CurrentCpu.reduceOne(x[0]))
        }
    }
}

public class CurrentCpuF16 : CpuF16<Float32x4T, List<Float32x4T>> {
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

        public val STEP: Int = 32

        public val EPR: Int = 4

        public fun zero(): Float32x4T = vdupqNF32(0.0)

        public fun zeroArray(): List<Float32x4T> = run { val repeatElem1 = CurrentCpuF16.zero(); List((CurrentCpuF16.ARR).toInt()) { repeatElem1 } }

        public fun load(memAddr: ConstPtr): Float32x4T {
            vld1U16(ConstPtr(memAddr.rawAddress, memAddr.rawMeta))
            val result: Float32x4T
            Unit
            return result
        }

        public fun vecAdd(a: Float32x4T, b: Float32x4T): Float32x4T = vaddqF32(a, b)

        public fun vecFma(a: Float32x4T, b: Float32x4T, c: Float32x4T): Float32x4T = vfmaqF32(a, b, c)

        public fun vecReduce(x: List<Float32x4T>, y: MutPtr) {
            val y1 = y
            for (i in 0 until CurrentCpuF16.ARR / 2) {
                x[2 * i] = vaddqF32(x[2 * i], x[2 * i + 1])
            }
            for (i1 in 0 until CurrentCpuF16.ARR / 4) {
                x[4 * i1] = vaddqF32(x[4 * i1], x[4 * i1 + 2])
            }
            for (i2 in 0 until CurrentCpuF16.ARR / 8) {
                x[8 * i2] = vaddqF32(x[8 * i2], x[8 * i2 + 4])
            }
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, vaddvqF32(x[0]))
        }

        public fun fromF32(v: Float): Float32x4T = vdupqNF32(v)

        public fun vecStore(memAddr: MutPtr, a: Float32x4T) {
            val bits: Uint16x4T
            Unit
            vst1U16(MutPtr(memAddr.rawAddress, memAddr.rawMeta), bits)
        }
    }
}

public class CurrentCpuBF16 : CpuBF16<Float32x4T, List<Float32x4T>> {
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

        public val STEP: Int = 32

        public val EPR: Int = 4

        public fun zero(): Float32x4T = vdupqNF32(0.0)

        public fun zeroArray(): List<Float32x4T> = run { val repeatElem2 = CurrentCpuBF16.zero(); List((CurrentCpuBF16.ARR).toInt()) { repeatElem2 } }

        public fun load(memAddr: ConstPtr): Float32x4T {
            // bf16 is the top 16 bits of f32; shift left by 16 to reconstruct f32 bits.
            val i = vld1U16(ConstPtr(memAddr.rawAddress, memAddr.rawMeta))
            val s = vshllNU16(i, 16)
            return vreinterpretqF32U32(s)
        }

        public fun vecAdd(a: Float32x4T, b: Float32x4T): Float32x4T = vaddqF32(a, b)

        public fun vecFma(a: Float32x4T, b: Float32x4T, c: Float32x4T): Float32x4T = vfmaqF32(a, b, c)

        public fun vecReduce(x: List<Float32x4T>, y: MutPtr) {
            val y1 = y
            for (i in 0 until CurrentCpuBF16.ARR / 2) {
                x[2 * i] = vaddqF32(x[2 * i], x[2 * i + 1])
            }
            for (i1 in 0 until CurrentCpuBF16.ARR / 4) {
                x[4 * i1] = vaddqF32(x[4 * i1], x[4 * i1 + 2])
            }
            for (i2 in 0 until CurrentCpuBF16.ARR / 8) {
                x[8 * i2] = vaddqF32(x[8 * i2], x[8 * i2 + 4])
            }
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, vaddvqF32(x[0]))
        }

        public fun fromF32(v: Float): Float32x4T = vdupqNF32(v)

        public fun vecStore(memAddr: MutPtr, a: Float32x4T) {
            // Extract top 16 bits of each f32 lane, which is the bf16 representation.
            val s = vreinterpretqU32F32(a)
            val h = vshrnNU32(s, 16)
            vst1U16(MutPtr(memAddr.rawAddress, memAddr.rawMeta), h)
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

public fun vecDotF16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    val c1 = c
    var sumf = 0.0f
    var sum = CurrentCpuF16.zeroArray()
    var stepsSinceFlush = 0
    var i = 0
    while (i + CurrentCpuF16.STEP <= k) {
        for (j in 0 until CurrentCpuF16.ARR) {
            sum[j] = CurrentCpuF16.vecFma(sum[j], CurrentCpuF16.load(aRow.add(i + j * CurrentCpuF16.EPR, PrimitiveLayouts.F16_LAYOUT)), CurrentCpuF16.load(bRow.add(i + j * CurrentCpuF16.EPR, PrimitiveLayouts.F16_LAYOUT)))
        }
        stepsSinceFlush += 1
        if (stepsSinceFlush == CurrentCpuF16.FLUSH_INTERVAL) {
            val partial = 0.0f
            CurrentCpuF16.vecReduce(sum, partial)
            sumf += partial
            sum = CurrentCpuF16.zeroArray()
            stepsSinceFlush = 0
        }
        i += CurrentCpuF16.STEP
    }
    val partial1 = 0.0f
    CurrentCpuF16.vecReduce(sum, partial1)
    sumf += partial1
    while (i < k) {
        sumf += (PrimitiveLayouts.F16_LAYOUT).readNative((aRow.add(i, PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32() * (PrimitiveLayouts.F16_LAYOUT).readNative((bRow.add(i, PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32()
        i += 1
    }
    (PrimitiveLayouts.F32).writeNative((c1).rawAddress, sumf)
}

public fun vecDotBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    val c1 = c
    val sum = CurrentCpuBF16.zeroArray()
    var i = 0
    while (i + CurrentCpuBF16.STEP <= k) {
        for (j in 0 until CurrentCpuBF16.ARR) {
            sum[j] = CurrentCpuBF16.vecFma(sum[j], CurrentCpuBF16.load(aRow.add(i + j * CurrentCpuBF16.EPR, UnresolvedTypeLayout<Bf16>())), CurrentCpuBF16.load(bRow.add(i + j * CurrentCpuBF16.EPR, UnresolvedTypeLayout<Bf16>())))
        }
        i += CurrentCpuBF16.STEP
    }
    CurrentCpuBF16.vecReduce(sum, c1)
    while (i < k) {
        (c1).let { targetPtr -> val targetLayout = PrimitiveLayouts.F32; var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += ((UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(i, UnresolvedTypeLayout<Bf16>())).rawAddress).toF32() * (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(i, UnresolvedTypeLayout<Bf16>())).rawAddress).toF32()); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
        i += 1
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
    // Widen to f32, add, narrow. The bfdot-specialized CurrentCpuBF16 keeps raw bf16 bits in
    // its Unit and its vecAdd interprets them as f32 lanes, so it must not be used here.
    var i = 0
    while (i + 8 <= k) {
        val a = vld1qU16((aRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) })
        val b = vld1qU16((bRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) })
        val aLo = vreinterpretqF32U32(vshllNU16(vgetLowU16(a), 16))
        val aHi = vreinterpretqF32U32(vshllHighNU16(a, 16))
        val bLo = vreinterpretqF32U32(vshllNU16(vgetLowU16(b), 16))
        val bHi = vreinterpretqF32U32(vshllHighNU16(b, 16))
        val lo = vshrnNU32(vreinterpretqU32F32(vaddqF32(aLo, bLo)), 16)
        val hi = vshrnNU32(vreinterpretqU32F32(vaddqF32(aHi, bHi)), 16)
        vst1qU16((c.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, vcombineU16(lo, hi))
        i += 8
    }
    for (j in i until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((c.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) + (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress))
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

public fun vecMulBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    var i = 0
    while (i + 8 <= k) {
        val a = vld1qU16((aRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) })
        val b = vld1qU16((bRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) })
        val aLo = vreinterpretqF32U32(vshllNU16(vgetLowU16(a), 16))
        val aHi = vreinterpretqF32U32(vshllHighNU16(a, 16))
        val bLo = vreinterpretqF32U32(vshllNU16(vgetLowU16(b), 16))
        val bHi = vreinterpretqF32U32(vshllHighNU16(b, 16))
        val lo = vshrnNU32(vreinterpretqU32F32(vmulqF32(aLo, bLo)), 16)
        val hi = vshrnNU32(vreinterpretqU32F32(vmulqF32(aHi, bHi)), 16)
        vst1qU16((c.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, vcombineU16(lo, hi))
        i += 8
    }
    for (j in i until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((c.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) * (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress))
    }
}

public fun vecScalarAddBf16(scalar: Bf16, xs: ConstPtr, ys: MutPtr, k: Int) {
    val sv = vdupqNF32(scalar.toF32())
    var i = 0
    while (i + 8 <= k) {
        val x = vld1qU16((xs.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> ConstPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) })
        val xLo = vreinterpretqF32U32(vshllNU16(vgetLowU16(x), 16))
        val xHi = vreinterpretqF32U32(vshllHighNU16(x, 16))
        val lo = vshrnNU32(vreinterpretqU32F32(vaddqF32(xLo, sv)), 16)
        val hi = vshrnNU32(vreinterpretqU32F32(vaddqF32(xHi, sv)), 16)
        vst1qU16((ys.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).let { ptrSrc -> MutPtr(ptrSrc.rawAddress, ptrSrc.rawMeta) }, vcombineU16(lo, hi))
        i += 8
    }
    for (j in i until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((ys.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((xs.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) + scalar)
    }
}
