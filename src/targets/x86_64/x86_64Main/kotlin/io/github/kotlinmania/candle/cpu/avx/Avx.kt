// port-lint: source cpu/avx.rs
package io.github.kotlinmania.candle.cpu.avx

import io.github.kotlinmania.candle.cpu.Cpu
import io.github.kotlinmania.candle.cpu.CpuBF16
import io.github.kotlinmania.candle.cpu.CpuF16
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.mem.AddressableLocal
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.asMutPtr
import io.github.kotlinmania.rustlang.core.mem.asPtr
import io.github.kotlinmania.rustlang.core.mem.transmuteWithLayouts
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.writeBytes

public class CurrentCpu : Cpu<M256, List<M256>> {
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

        public fun zero(): M256 = mm256SetzeroPs()

        public fun zeroArray(): List<M256> = run { val repeatElem0 = CurrentCpu.zero(); List(ARR) { repeatElem0 } }

        public fun fromF32(v: Float): M256 = mm256Set1Ps(v)

        public fun load(memAddr: ConstPtr): M256 = mm256LoaduPs(memAddr)

        public fun vecAdd(a: M256, b: M256): M256 = mm256AddPs(a, b)

        public fun vecFma(a: M256, b: M256, c: M256): M256 = mm256AddPs(mm256MulPs(b, c), a)

        public fun vecStore(memAddr: MutPtr, a: M256) {
            mm256StoreuPs(memAddr, a)
        }

        public fun vecReduce(x: List<M256>, y: MutPtr) {
            val y1 = y
            for (i in 0 until ARR / 2) {
                x[2 * i] = mm256AddPs(x[2 * i], x[2 * i + 1])
            }
            for (i1 in 0 until ARR / 4) {
                x[4 * i1] = mm256AddPs(x[4 * i1], x[4 * i1 + 2])
            }
            for (i2 in 0 until ARR / 8) {
                x[8 * i2] = mm256AddPs(x[8 * i2], x[8 * i2 + 4])
            }
            val t0 = mmAddPs(mm256Castps256Ps128(x[0]), mm256Extractf128Ps(x[0], 1))
            val t1 = mmHaddPs(t0, t0)
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, mmCvtssF32(mmHaddPs(t1, t1)))
        }
    }
}

public val STEP: Int = 32

public val EPR: Int = 8

public val ARR: Int = STEP / EPR

public class CurrentCpuF16 : CpuF16<M256, List<M256>> {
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

        public fun zero(): M256 = mm256SetzeroPs()

        public fun zeroArray(): List<M256> = run { val repeatElem1 = CurrentCpuF16.zero(); List(ARR) { repeatElem1 } }

        public fun fromF32(v: Float): M256 = mm256Set1Ps(v)

        public fun load(memAddr: ConstPtr): M256 = mm256CvtphPs(mmLoaduSi128(ConstPtr(memAddr.rawAddress, memAddr.rawMeta)))

        public fun loadCpuF16(memAddr: ConstPtr): M256 {
            val tmp = FloatArray(8) { 0.0f }
            for (i in 0 until 8) {
                tmp[i] = (PrimitiveLayouts.F16_LAYOUT).readNative((memAddr.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32()
            }
            return mm256LoaduPs(tmp.asPtr())
        }

        public fun vecAdd(a: M256, b: M256): M256 = mm256AddPs(a, b)

        public fun vecFma(a: M256, b: M256, c: M256): M256 = mm256AddPs(mm256MulPs(b, c), a)

        public fun vecStore(memAddr: MutPtr, a: M256) {
            mmStoreuSi128(MutPtr(memAddr.rawAddress, memAddr.rawMeta), mm256CvtpsPh(a, 0))
        }

        public fun vecStoreCpuF16(memAddr: MutPtr, a: M256) {
            val tmp = FloatArray(8) { 0.0f }
            mm256StoreuPs(tmp.asMutPtr(), a)
            for (i in 0 until 8) {
                (PrimitiveLayouts.F16_LAYOUT).writeNative((memAddr.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress, F16.fromF32(tmp[i]))
            }
        }

        public fun vecReduce(x: List<M256>, y: MutPtr) {
            val y1 = y
            var offset = ARR shr 1
            for (i in 0 until offset) {
                x[i] = mm256AddPs(x[i], x[offset + i])
            }
            offset = offset shr 1
            for (i1 in 0 until offset) {
                x[i1] = mm256AddPs(x[i1], x[offset + i1])
            }
            offset = offset shr 1
            for (i2 in 0 until offset) {
                x[i2] = mm256AddPs(x[i2], x[offset + i2])
            }
            val t0 = mmAddPs(mm256Castps256Ps128(x[0]), mm256Extractf128Ps(x[0], 1))
            val t1 = mmHaddPs(t0, t0)
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, mmCvtssF32(mmHaddPs(t1, t1)))
        }
    }
}

public class CurrentCpuBF16 : CpuBF16<M256, List<M256>> {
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

        public fun zero(): M256 = mm256SetzeroPs()

        public fun zeroArray(): List<M256> = run { val repeatElem2 = CurrentCpuBF16.zero(); List(ARR) { repeatElem2 } }

        public fun fromF32(v: Float): M256 = mm256Set1Ps(v)

        public fun load(memAddr: ConstPtr): M256 =
            if (isX86FeatureDetected("avx512bf16") && isX86FeatureDetected("avx512vl")) {
                mm256CvtpbhPs(transmuteWithLayouts<M128i, M128bh>(mmLoaduSi128(ConstPtr(memAddr.rawAddress, memAddr.rawMeta)), UnresolvedTypeLayout<M128i>(), UnresolvedTypeLayout<M128bh>()))
            } else {
                val tmp = FloatArray(8) { 0.0f }
                for (i in 0 until 8) {
                    tmp[i] = (UnresolvedTypeLayout<Bf16>()).readNative((memAddr.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress).toF32()
                }
                mm256LoaduPs(tmp.asPtr())
            }

        public fun vecAdd(a: M256, b: M256): M256 = mm256AddPs(a, b)

        public fun vecFma(a: M256, b: M256, c: M256): M256 = mm256AddPs(mm256MulPs(b, c), a)

        public fun vecStore(memAddr: MutPtr, a: M256) {
            if (isX86FeatureDetected("avx512bf16") && isX86FeatureDetected("avx512vl")) {
                mmStoreuSi128(MutPtr(memAddr.rawAddress, memAddr.rawMeta), transmuteWithLayouts<M128bh, M128i>(mm256CvtnepsPbh(a), UnresolvedTypeLayout<M128bh>(), UnresolvedTypeLayout<M128i>()))
            } else {
                val tmp = FloatArray(8) { 0.0f }
                mm256StoreuPs(tmp.asMutPtr(), a)
                for (i in 0 until 8) {
                    (UnresolvedTypeLayout<Bf16>()).writeNative((memAddr.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, Bf16.fromF32(tmp[i]))
                }
            }
        }

        public fun vecReduce(x: List<M256>, y: MutPtr) {
            val y1 = y
            var offset = ARR shr 1
            for (i in 0 until offset) {
                x[i] = mm256AddPs(x[i], x[offset + i])
            }
            offset = offset shr 1
            for (i1 in 0 until offset) {
                x[i1] = mm256AddPs(x[i1], x[offset + i1])
            }
            offset = offset shr 1
            for (i2 in 0 until offset) {
                x[i2] = mm256AddPs(x[i2], x[offset + i2])
            }
            val t0 = mmAddPs(mm256Castps256Ps128(x[0]), mm256Extractf128Ps(x[0], 1))
            val t1 = mmHaddPs(t0, t0)
            (PrimitiveLayouts.F32).writeNative((y1).rawAddress, mmCvtssF32(mmHaddPs(t1, t1)))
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
            val localStorageL275C12 = AddressableLocal(0.0f, UnresolvedTypeLayout<Any?>())
            val partial by localStorageL275C12
            CurrentCpuF16.vecReduce(sum, localStorageL275C12.asMutPtr())
            sumf += partial
            sum = CurrentCpuF16.zeroArray()
            stepsSinceFlush = 0
        }
        i += CurrentCpuF16.STEP
    }
    val localStorageL283C4 = AddressableLocal(0.0f, UnresolvedTypeLayout<Any?>())
    val partial1 by localStorageL283C4
    CurrentCpuF16.vecReduce(sum, localStorageL283C4.asMutPtr())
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
