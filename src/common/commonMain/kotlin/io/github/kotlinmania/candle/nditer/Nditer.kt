// port-lint: source nditer.rs
package io.github.kotlinmania.candle.nditer

import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.rustlang.core.mem.PrimitiveArrayLayouts
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.alignUpBytes
import io.github.kotlinmania.rustlang.core.mem.fixedListTypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len

/**
 * Maximum tensor rank supported by [NdIter].
 */
public val MAX_DIMS: Int = 8

/**
 * Multi-dimensional iterator that walks `N` tensor layouts simultaneously.
 *
 * Internally, adjacent dimensions are merged whenever their strides allow it,
 * reducing the number of outer iterations. Each call to [Iterator.next] yields
 * `[Int; N]`, one base offset per layout, for one inner slice of `innerSize`
 * elements. Callers iterate that slice using `innerStrides`:
 *
 * ```ignore
 * let ndIter = NdIter.new([lhsL, rhsL]);
 * let innerSize = ndIter.innerSize;
 * let [innerLs, innerRs] = ndIter.innerStrides;
 * for [lhsOff, rhsOff] in ndIter {
 *     for i in 0..innerSize {
 *         let lhs = lhsBuf[lhsOff + i * innerLs];
 *         let rhs = rhsBuf[rhsOff + i * innerRs];
 *         ...
 *     }
 * }
 * ```
 *
 * Note: `innerStrides[n]` can be 1 contiguous, but also 0 (broadcast/scalar) or > 1 (non-contiguous),
 * so callers must not assume contiguous element access within a slice.
 */
public class NdIter(
    public var innerSize: Int = 0,
    /**
     * Per-layout element stride within each inner slice: `elementOffset = base + i * stride`.
     */
    public var innerStrides: IntArray = IntArray((N).toInt()),
    public var outerDims: IntArray = IntArray(MAX_DIMS),
    public var outerStrides: List<IntArray> = List((N).toInt()) { IntArray(0) },
    public var outerLen: Int = 0,
    public var startOffsets: IntArray = IntArray((N).toInt()),
    public var offsets: IntArray = IntArray((N).toInt()),
    public var coords: IntArray = IntArray(MAX_DIMS),
    public var remaining: Int = 0,
) : Iterable<IntArray> {
    public val n: Int = 0

    override fun iterator(): Iterator<IntArray> = object : AbstractIterator<IntArray>() {
        override fun computeNext() {
            when (val v = this@NdIter.next()) {
                null -> done()
                else -> setNext(v)
            }
        }
    }

    public fun next(): IntArray? {
        if (this.remaining == 0) {
            return null
        }
        val item = this.offsets
        this.remaining -= 1
        for (k in (0 until this.outerLen).rev()) {
            this.coords[k] += 1
            for (n in 0 until N) {
                this.offsets[n] += this.outerStrides[n][k]
            }
            if (this.coords[k] < this.outerDims[k]) {
                break
            }
            this.coords[k] = 0
            for (n1 in 0 until N) {
                this.offsets[n1] -= this.outerDims[k] * this.outerStrides[n1][k]
            }
        }
        return item
    }

    public fun nth(n: Int): IntArray? {
        if (n >= this.remaining) {
            this.remaining = 0
            return null
        }
        val total = ((this.outerDims).sliceArray(0 until this.outerLen)).iter().product<Int>()
        var position = total - this.remaining + n
        this.offsets = this.startOffsets
        this.coords = IntArray(MAX_DIMS) { 0 }
        for (k in (0 until this.outerLen).rev()) {
            val coord = position % this.outerDims[k]
            position /= this.outerDims[k]
            this.coords[k] = coord
            for (layout in 0 until N) {
                this.offsets[layout] += coord * this.outerStrides[layout][k]
            }
        }
        this.remaining -= n
        return this.next()
    }

    public fun sizeHint(): Pair<Int, Int?> = Pair(this.remaining, this.remaining)

    public companion object {
        public fun typeLayout(n: Int = 0): TypeLayout<NdIter> =
            object : TypeLayout<NdIter> {
                override val alignBytes: Long = 4L
                private val off2: Long = alignUpBytes((4L + ((n).toLong() * (PrimitiveLayouts.USIZE32).strideBytes)), 4L)
                private val off3: Long = alignUpBytes((off2 + ((MAX_DIMS).toLong() * (PrimitiveLayouts.USIZE32).strideBytes)), 4L)
                private val off4: Long = alignUpBytes((off3 + ((n).toLong() * (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).strideBytes)), 4L)
                private val off5: Long = alignUpBytes((off4 + 4L), 4L)
                private val off6: Long = alignUpBytes((off5 + ((n).toLong() * (PrimitiveLayouts.USIZE32).strideBytes)), 4L)
                private val off7: Long = alignUpBytes((off6 + ((n).toLong() * (PrimitiveLayouts.USIZE32).strideBytes)), 4L)
                private val off8: Long = alignUpBytes((off7 + ((MAX_DIMS).toLong() * (PrimitiveLayouts.USIZE32).strideBytes)), 4L)
                override val sizeBytes: Long = alignUpBytes((off8 + 4L), 4L)
                override fun readNative(addr: Long): NdIter =
                    NdIter(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveArrayLayouts.intArray((n).toInt())).readNative(addr + 4L),
                        (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).readNative(addr + off2),
                        (fixedListTypeLayout(PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt()), (n).toInt())).readNative(addr + off3),
                        (PrimitiveLayouts.USIZE32).readNative(addr + off4),
                        (PrimitiveArrayLayouts.intArray((n).toInt())).readNative(addr + off5),
                        (PrimitiveArrayLayouts.intArray((n).toInt())).readNative(addr + off6),
                        (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).readNative(addr + off7),
                        (PrimitiveLayouts.USIZE32).readNative(addr + off8),
                    )
                override fun writeNative(addr: Long, value: NdIter) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.innerSize)
                    (PrimitiveArrayLayouts.intArray((n).toInt())).writeNative(addr + 4L, value.innerStrides)
                    (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).writeNative(addr + off2, value.outerDims)
                    (fixedListTypeLayout(PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt()), (n).toInt())).writeNative(addr + off3, value.outerStrides)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + off4, value.outerLen)
                    (PrimitiveArrayLayouts.intArray((n).toInt())).writeNative(addr + off5, value.startOffsets)
                    (PrimitiveArrayLayouts.intArray((n).toInt())).writeNative(addr + off6, value.offsets)
                    (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).writeNative(addr + off7, value.coords)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + off8, value.remaining)
                }
                override fun readBytes(buf: ByteArray, offset: Int): NdIter =
                    NdIter(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveArrayLayouts.intArray((n).toInt())).readBytes(buf, offset + 4),
                        (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).readBytes(buf, offset + off2.toInt()),
                        (fixedListTypeLayout(PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt()), (n).toInt())).readBytes(buf, offset + off3.toInt()),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + off4.toInt()),
                        (PrimitiveArrayLayouts.intArray((n).toInt())).readBytes(buf, offset + off5.toInt()),
                        (PrimitiveArrayLayouts.intArray((n).toInt())).readBytes(buf, offset + off6.toInt()),
                        (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).readBytes(buf, offset + off7.toInt()),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + off8.toInt()),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: NdIter) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.innerSize)
                    (PrimitiveArrayLayouts.intArray((n).toInt())).writeBytes(buf, offset + 4, value.innerStrides)
                    (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).writeBytes(buf, offset + off2.toInt(), value.outerDims)
                    (fixedListTypeLayout(PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt()), (n).toInt())).writeBytes(buf, offset + off3.toInt(), value.outerStrides)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + off4.toInt(), value.outerLen)
                    (PrimitiveArrayLayouts.intArray((n).toInt())).writeBytes(buf, offset + off5.toInt(), value.startOffsets)
                    (PrimitiveArrayLayouts.intArray((n).toInt())).writeBytes(buf, offset + off6.toInt(), value.offsets)
                    (PrimitiveArrayLayouts.intArray((MAX_DIMS).toInt())).writeBytes(buf, offset + off7.toInt(), value.coords)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + off8.toInt(), value.remaining)
                }
            }

        public fun new(layouts: List<Layout>, n: Int = layouts.size): NdIter {
            val dims = layouts[0].dims()
            check(dims.len() <= MAX_DIMS) { "rank ${dims.len()} exceeds MAX_DIMS=$MAX_DIMS" }
            for (l in layouts) {
                check(l.dims() == dims)
            }
            val rank = dims.len()
            val outDims = IntArray(MAX_DIMS) { 0 }
            val outStrides = run { val repeatElem0 = IntArray(MAX_DIMS) { 0 }; MutableList(n) { repeatElem0 } }
            var outLen: Any?
            if (rank == 0) {
                outDims[0] = 1
                outLen = 1
            } else {
                outDims[0] = dims[0]
                for (n in 0 until n) {
                    outStrides[n][0] = layouts[n].stride()[0]
                }
                outLen = 1
                for ((i, d) in dims.iter().mapIndexed { index, item -> Pair(index, item) }.take(rank).skip(1)) {
                    val top = outLen - 1
                    val lastD = outDims[top]
                    val (canMerge1, useInner) =
                        if (lastD == 1) {
                            Pair(true, true)
                        } else if (d == 1) {
                            Pair(true, false)
                        } else {
                            val canMerge = (0 until n).all({ n1 -> outStrides[n1][top] == layouts[n1].stride()[i] * d })
                            Pair(canMerge, true)
                        }
                    if (canMerge1) {
                        outDims[top] = lastD * d
                        if (useInner) {
                            for (n1 in 0 until n) {
                                outStrides[n1][top] = layouts[n1].stride()[i]
                            }
                        }
                    } else {
                        outDims[outLen] = d
                        for (n2 in 0 until n) {
                            outStrides[n2][outLen] = layouts[n2].stride()[i]
                        }
                        outLen += 1
                    }
                }
            }
            // Update inner strides
            val innerIdx = outLen - 1
            val innerSize = outDims[innerIdx]
            var innerStrides = IntArray(n) { 0 }
            for (n3 in 0 until n) {
                innerStrides[n3] = outStrides[n3][innerIdx]
            }
            // Update outer dims
            val outerLen = innerIdx
            var outerDims = IntArray(MAX_DIMS) { 0 }
            ((outDims).sliceArray(0 until outerLen)).copyInto(outerDims, destinationOffset = 0)
            // Update outer strides
            var outerStrides = run { val repeatElem1 = IntArray(MAX_DIMS) { 0 }; MutableList(n) { repeatElem1 } }
            for (n4 in 0 until n) {
                ((outStrides[n4]).sliceArray(0 until outerLen)).copyInto(outerStrides[n4], destinationOffset = 0)
            }
            // Update offsets
            var offsets = IntArray(n) { 0 }
            for (n5 in 0 until n) {
                offsets[n5] = layouts[n5].startOffset()
            }
            // Number of outer blocks (product of all dims except the innermost).
            val remaining = ((outDims).sliceArray(0 until outerLen)).iter().product()
            return NdIter(innerSize = innerSize, innerStrides = innerStrides, outerDims = outerDims, outerStrides = outerStrides, outerLen = outerLen, startOffsets = offsets, offsets = offsets, coords = IntArray(MAX_DIMS) { 0 }, remaining = remaining)
        }
    }
}
