package io.github.kotlinmania.candle.cpubackend

import io.github.kotlinmania.candle.dtype.IntDType
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.nditer.NdIter
import io.github.kotlinmania.candle.stridedindex.StridedBlocks
import io.github.kotlinmania.numtraits.float.Float
import io.github.kotlinmania.rand.prelude.*
import io.github.kotlinmania.rayon.prelude.*
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len

public fun <I, T> whereImpl(ndIter: NdIter, ysToSet: MutableList<T>, pred: List<I>, t: List<T>, f: List<T>, predFn: (Int, Int, Int) -> Int, tFn: (Int, Int, Int) -> Int, fFn: (Int, Int, Int) -> Int) where I : IntDType<I> {
    val innerSize = ndIter.innerSize
    val (innerPs, innerTs, innerFs) = ndIter.innerStrides
    var dstOff = 0
    for ((pOff, tOff, fOff) in ndIter) {
        for (i in 0 until innerSize) {
            val ep = pred[predFn(pOff, i, innerPs)]
            val et = t[tFn(tOff, i, innerTs)]
            val ef = f[fFn(fOff, i, innerFs)]
            ysToSet[dstOff + i] = if (ep.isTrue()) {
                et
            } else {
                ef
            }
        }
        dstOff += innerSize
    }
}

public fun <T> copy2d(src: List<T>, dst: MutableList<T>, d1: Int, d2: Int, srcStride1: Int, dstStride1: Int, srcOffset: Int, dstOffset: Int) {
    // Both are contiguous - one memcpy covers everything.
    if (srcStride1 == d2 && dstStride1 == d2) {
        val srcStart = srcOffset
        val dstStart = dstOffset
        run { val dstTmp0 = dst; val srcTmp0 = ((src).subList(srcStart, srcStart + d1 * d2)); for (idxTmp0 in srcTmp0.indices) dstTmp0[(dstStart) + idxTmp0] = srcTmp0[idxTmp0] }
        return
    }
    var srcIdx = srcOffset
    var dstIdx = dstOffset
    for (unused in 0 until d1) {
        run { val dstTmp1 = dst; val srcTmp1 = ((src).subList(srcIdx, srcIdx + d2)); for (idxTmp1 in srcTmp1.indices) dstTmp1[(dstIdx) + idxTmp1] = srcTmp1[idxTmp1] }
        srcIdx += srcStride1
        dstIdx += dstStride1
    }
}

public fun <T> copyStridedSrc(src: List<T>, dst: MutableList<T>, dstOffset: Int, srcL: Layout) {
    run {
        val matchVal = srcL.stridedBlocks()
        when {
            matchVal is StridedBlocks.SingleBlock -> {
                val startOffset = matchVal.startOffset
                val len = matchVal.len
                run { val dstTmp2 = dst; val srcTmp2 = ((src).subList(startOffset, startOffset + len)); for (idxTmp2 in srcTmp2.indices) dstTmp2[(dstOffset) + idxTmp2] = srcTmp2[idxTmp2] }
            }
            matchVal is StridedBlocks.UniformBlocks -> {
                val startOffset1 = matchVal.startOffset
                val blockLen = matchVal.blockLen
                val count = matchVal.count
                val srcStride = matchVal.srcStride
                copy2d(src, dst, count, blockLen, srcStride, blockLen, startOffset1, dstOffset)
            }
            matchVal is StridedBlocks.MultipleBlocks && matchVal.blockLen == 1 -> {
                val blockStartIndex = matchVal.blockStartIndex
                val n = blockStartIndex.len()
                val dst1 = dst.subList(dstOffset, dstOffset + n)
                for ((dstElem, srcIndex) in (dst1.iterMut().zip(blockStartIndex))) {
                    dstElem = src[srcIndex]
                }
            }
            else -> {
                val blockStartIndex1 = (matchVal as StridedBlocks.MultipleBlocks).blockStartIndex
                val blockLen1 = (matchVal as StridedBlocks.MultipleBlocks).blockLen
                val nBlocks = blockStartIndex1.len()
                val dst2 = dst.subList(dstOffset, dstOffset + nBlocks * blockLen1)
                var dstIndex = 0
                for (srcIndex1 in blockStartIndex1) {
                    run { val dstTmp3 = dst2; val srcTmp3 = ((src).subList(srcIndex1, srcIndex1 + blockLen1)); for (idxTmp3 in srcTmp3.indices) dstTmp3[(dstIndex) + idxTmp3] = srcTmp3[idxTmp3] }
                    dstIndex += blockLen1
                }
            }
        }
    }
}

public fun <T : io.github.kotlinmania.numtraits.float.Float> elu(v: T, alpha: T, oneTFn: () -> T): T =
    if (v.isSignPositive()) {
        v
    } else {
        (v.exp() - oneTFn()) * alpha
    }

private const val MAP_DTYPE_TEMPLATE: String = "when \$storage { \$(CpuStorage.\$dtypes(e) -> CpuStorage.\$dtypes(\$fn(e)),) * s -> Err(Error.UnsupportedDTypeForOp(s.dtype(), \$name).bt()) ?, }"

public fun mapDtype(name: String = "", storage: String = "", fn: String = "", dtypes: String = ""): String =
    arrayOf("\$name" to name, "\$storage" to storage, "\$fn" to fn, "\$dtypes" to dtypes).fold(MAP_DTYPE_TEMPLATE) { acc0, (k0, v0) -> acc0.replace(k0, v0) }
