package io.github.kotlinmania.candle.cpu

import io.github.kotlinmania.candle.cpu.features.get
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add

public fun scalarVecDotF32(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    val c1 = c
    for (i in 0 until k) {
        (c1).let { targetPtr -> val targetLayout = PrimitiveLayouts.F32; var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += ((PrimitiveLayouts.F32).readNative((aRow.add(i.toInt(), PrimitiveLayouts.F32)).rawAddress) * (PrimitiveLayouts.F32).readNative((bRow.add(i.toInt(), PrimitiveLayouts.F32)).rawAddress)); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
    }
}

public fun scalarVecSum(row: ConstPtr, b: MutPtr, k: Int) {
    val b1 = b
    (PrimitiveLayouts.F32).writeNative((b1).rawAddress, 0.0f)
    for (i in 0 until k) {
        (b1).let { targetPtr -> val targetLayout = PrimitiveLayouts.F32; var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += ((PrimitiveLayouts.F32).readNative((row.add(i.toInt(), PrimitiveLayouts.F32)).rawAddress)); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
    }
}

public fun scalarVecDotF16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    val c1 = c
    var sum = 0.0
    for (i in 0 until k) {
        sum += (PrimitiveLayouts.F16_LAYOUT).readNative((aRow.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32() * (PrimitiveLayouts.F16_LAYOUT).readNative((bRow.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress).toF32()
    }
    (PrimitiveLayouts.F32).writeNative((c1).rawAddress, sum)
}

public fun scalarVecDotBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    val c1 = c
    var sum = 0.0
    for (i in 0 until k) {
        sum += (UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress).toF32() * (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress).toF32()
    }
    (PrimitiveLayouts.F32).writeNative((c1).rawAddress, sum)
}

public fun scalarVecAddF16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    for (i in 0 until k) {
        (PrimitiveLayouts.F16_LAYOUT).writeNative((c.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress, (PrimitiveLayouts.F16_LAYOUT).readNative((aRow.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress) + (PrimitiveLayouts.F16_LAYOUT).readNative((bRow.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress))
    }
}

public fun scalarVecAddBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    for (i in 0 until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((c.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) + (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress))
    }
}

public fun scalarVecScalarAddF16(scalar: F16, xs: ConstPtr, ys: MutPtr, k: Int) {
    for (i in 0 until k) {
        (PrimitiveLayouts.F16_LAYOUT).writeNative((ys.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress, (PrimitiveLayouts.F16_LAYOUT).readNative((xs.add(i.toInt(), PrimitiveLayouts.F16_LAYOUT)).rawAddress) + scalar)
    }
}

public fun scalarVecScalarAddBf16(scalar: Bf16, xs: ConstPtr, ys: MutPtr, k: Int) {
    for (i in 0 until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((ys.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((xs.add(i.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) + scalar)
    }
}

public fun useAvx2(): Boolean = get().avx2

public fun useNeon(): Boolean = get().neon

public fun useAvx2F16(): Boolean {
    val features = get()
    return features.avx2 && (!false || features.f16c)
}

public fun useNeonF16(): Boolean {
    val features = get()
    return features.neon && (!false || features.fp16)
}

public fun useNeonBf16(): Boolean {
    val features = get()
    return features.neon && (!false || features.bf16)
}

public fun vecDotF32(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    if (useAvx2()) {
        return io.github.kotlinmania.candle.cpu.avx.vecDotF32(aRow, bRow, c, k)
    }
    if (useNeon()) {
        return io.github.kotlinmania.candle.cpu.neon.vecDotF32(aRow, bRow, c, k)
    }
    scalarVecDotF32(aRow, bRow, c, k)
}

public fun vecSum(row: ConstPtr, b: MutPtr, k: Int) {
    if (useAvx2()) {
        return io.github.kotlinmania.candle.cpu.avx.vecSum(row, b, k)
    }
    if (useNeon()) {
        return io.github.kotlinmania.candle.cpu.neon.vecSum(row, b, k)
    }
    scalarVecSum(row, b, k)
}

public fun vecDotF16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    if (useAvx2F16()) {
        return io.github.kotlinmania.candle.cpu.avx.vecDotF16(aRow, bRow, c, k)
    }
    if (useNeonF16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecDotF16(aRow, bRow, c, k)
    }
    scalarVecDotF16(aRow, bRow, c, k)
}

public fun vecDotBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    if (useAvx2()) {
        return io.github.kotlinmania.candle.cpu.avx.vecDotBf16(aRow, bRow, c, k)
    }
    if (useNeonBf16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecDotBf16(aRow, bRow, c, k)
    }
    scalarVecDotBf16(aRow, bRow, c, k)
}

public fun vecAddF16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    if (useAvx2F16()) {
        return io.github.kotlinmania.candle.cpu.avx.vecAddF16(aRow, bRow, c, k)
    }
    if (useNeonF16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecAddF16(aRow, bRow, c, k)
    }
    scalarVecAddF16(aRow, bRow, c, k)
}

public fun vecAddBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    if (useAvx2()) {
        return io.github.kotlinmania.candle.cpu.avx.vecAddBf16(aRow, bRow, c, k)
    }
    if (useNeonBf16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecAddBf16(aRow, bRow, c, k)
    }
    scalarVecAddBf16(aRow, bRow, c, k)
}

public fun vecScalarAddF16(scalar: F16, xs: ConstPtr, ys: MutPtr, k: Int) {
    if (useAvx2F16()) {
        return io.github.kotlinmania.candle.cpu.avx.vecScalarAddF16(scalar, xs, ys, k)
    }
    if (useNeonF16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecScalarAddF16(scalar, xs, ys, k)
    }
    scalarVecScalarAddF16(scalar, xs, ys, k)
}

public fun vecMulBf16(aRow: ConstPtr, bRow: ConstPtr, c: MutPtr, k: Int) {
    if (useNeonBf16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecMulBf16(aRow, bRow, c, k)
    }
    for (j in 0 until k) {
        (UnresolvedTypeLayout<Bf16>()).writeNative((c.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress, (UnresolvedTypeLayout<Bf16>()).readNative((aRow.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress) * (UnresolvedTypeLayout<Bf16>()).readNative((bRow.add(j.toInt(), UnresolvedTypeLayout<Bf16>())).rawAddress))
    }
}

public fun vecScalarAddBf16(scalar: Bf16, xs: ConstPtr, ys: MutPtr, k: Int) {
    if (useAvx2()) {
        return io.github.kotlinmania.candle.cpu.avx.vecScalarAddBf16(scalar, xs, ys, k)
    }
    if (useNeonBf16()) {
        return io.github.kotlinmania.candle.cpu.neon.vecScalarAddBf16(scalar, xs, ys, k)
    }
    scalarVecScalarAddBf16(scalar, xs, ys, k)
}
