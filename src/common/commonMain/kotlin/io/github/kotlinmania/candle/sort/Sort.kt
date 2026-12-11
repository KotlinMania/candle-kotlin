// port-lint: source sort.rs
package io.github.kotlinmania.candle.sort

import io.github.kotlinmania.candle.cpubackend.Cmp
import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.customop.CustomOp1
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.rayon.prelude.*
import io.github.kotlinmania.rustlang.core.F16
import io.github.kotlinmania.rustlang.core.cmp.Ordering
import io.github.kotlinmania.rustlang.core.cmp.Ordering.Greater
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public class ArgSort(
    public var asc: Boolean = false,
    public var lastDim: Int = 0,
) : CustomOp1 {
    public fun clone(): ArgSort = ArgSort(asc, lastDim)

    public fun <T : WithDType<T>> asort(vs: List<T>, layout: Layout): Result<List<UInt>> {
        val vs1 =
            when (val matchVal = layout.contiguousOffsets()) {
                null -> { return RustResult.Err(Error.Msg("input has to be contiguous".into()).bt()) }
                else -> {
                    val o1 = matchVal.first
                    val o2 = matchVal.second
                    ((vs).subList(o1, o2))
                }
            }
        var sortIndexes =
            run {
                val elCount = layout.shape().elemCount()
                val v = ArrayList<UInt>(elCount)
                v.setLen(elCount)
                v
            }
        if (this.asc) {
            (sortIndexes.parChunksExactMut(this.lastDim).zip(vs1.parChunksExact(this.lastDim))).forEach({ (indexes, vs2) ->
                indexes.iterMut().mapIndexed { index, item -> Pair(index, item) }.forEach({ (i, v1) -> v1 = i.toUInt() })
                indexes.sortBy({ i, j ->
                    vs2[i.toInt()].partialCmp(vs2[j.toInt()]).unwrapOr(Cmp.Ordering.Greater)
                })
            })
        } else {
            (sortIndexes.parChunksExactMut(this.lastDim).zip(vs.parChunksExact(this.lastDim))).forEach({ (indexes, vs2) ->
                indexes.iterMut().mapIndexed { index, item -> Pair(index, item) }.forEach({ (i, v1) -> v1 = i.toUInt() })
                indexes.sortBy({ j, i ->
                    vs2[i.toInt()].partialCmp(vs2[j.toInt()]).unwrapOr(Cmp.Ordering.Greater)
                })
            })
        }
        return RustResult.Ok<List<UInt>, Error>(sortIndexes)
    }

    public override fun name(): String = "argsort"

    public override fun cpuFwd(storage: CpuStorage, layout: Layout): Result<Pair<CpuStorage, Shape>> {
        val sortIndexes =
            when (storage) {
                is CpuStorage.U8 -> {
                    val (vs) = storage
                    when (val tryResult = this.asort(vs, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.U32 -> {
                    val (vs1) = storage
                    when (val tryResult = this.asort(vs1, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.I16 -> {
                    val (vs2) = storage
                    when (val tryResult = this.asort(vs2, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.I32 -> {
                    val (vs3) = storage
                    when (val tryResult = this.asort(vs3, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.I64 -> {
                    val (vs4) = storage
                    when (val tryResult = this.asort(vs4, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.Bf16 -> {
                    val (vs5) = storage
                    when (val tryResult = this.asort(vs5, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.F16 -> {
                    val (vs6) = storage
                    when (val tryResult = this.asort(vs6, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.F32 -> {
                    val (vs7) = storage
                    when (val tryResult = this.asort(vs7, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.F64 -> {
                    val (vs8) = storage
                    when (val tryResult = this.asort(vs8, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                is CpuStorage.F8e4m3 -> {
                    val (vs9) = storage
                    when (val tryResult = this.asort(vs9, layout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<CpuStorage, Shape>, Error>(tryResult.errValue()) }
                }
                // Dummy types don't support sorting
                is CpuStorage.F6e2m3 -> {
                    return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.UnsupportedDTypeForOp(DType.F6e2m3, "argsort").bt())
                }
                is CpuStorage.F6e3m2 -> {
                    return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.UnsupportedDTypeForOp(DType.F6e3m2, "argsort").bt())
                }
                is CpuStorage.F4 -> {
                    return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.UnsupportedDTypeForOp(DType.F4, "argsort").bt())
                }
                is CpuStorage.F8e8m0 -> {
                    return RustResult.Err<Pair<CpuStorage, Shape>, Error>(Error.UnsupportedDTypeForOp(DType.F8e8m0, "argsort").bt())
                }
            }
        val sortIndexes1 = CpuStorage.U32(sortIndexes)
        return RustResult.Ok<Pair<CpuStorage, Shape>, Error>(Pair(sortIndexes1, layout.shape().into()))
    }

    public companion object {
        public fun typeLayout(): TypeLayout<ArgSort> =
            object : TypeLayout<ArgSort> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 8L
                override fun readNative(addr: Long): ArgSort =
                    ArgSort(
                        (PrimitiveLayouts.BOOL).readNative(addr),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 4L),
                    )
                override fun writeNative(addr: Long, value: ArgSort) {
                    (PrimitiveLayouts.BOOL).writeNative(addr, value.asc)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 4L, value.lastDim)
                }
                override fun readBytes(buf: ByteArray, offset: Int): ArgSort =
                    ArgSort(
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 4),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: ArgSort) {
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset, value.asc)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 4, value.lastDim)
                }
            }
    }
}

public fun nextPowerOf2(x: Int): Int {
    var n = 1
    while (n < x) {
        n *= 2
    }
    return n
}

/**
 * Returns the indices that sort the tensor along the last dimension.
 *
 * If `asc` is `true`, sorting is in ascending order. Otherwise sorting is performed in
 * descending order. The sort is unstable so there is no guarantees on the final order when it
 * comes to ties.
 */
public fun Tensor.argSortLastDim(asc: Boolean): Result<Tensor> {
    if (!this.isContiguous()) {
        return RustResult.Err<Tensor, Error>(Error.RequiresContiguous(op = "arg_sort_last_dim"))
    }
    val lastDim1 =
        when (val matchVal = this.dims().last()) {
            null -> { return RustResult.Err<Tensor, Error>(Error.Msg("empty last-dim in arg-sort".into()).bt()) }
            else -> {
                val lastDim = matchVal
                lastDim
            }
        }
    // No need for a backward pass for arg sort.
    return this.applyOp1NoBwd(ArgSort(asc = asc, lastDim = lastDim1))
}

/**
 * Sorts the tensor along the last dimension, returns the sorted tensor together with the
 * sorted indexes.
 *
 * If `asc` is `true`, sorting is in ascending order. Otherwise sorting is performed in
 * descending order. The sort is unstable so there is no guarantees on the final order when it
 * comes to ties.
 */
public fun Tensor.sortLastDim(asc: Boolean): Result<Pair<Tensor, Tensor>> {
    if (!this.isContiguous()) {
        return RustResult.Err<Pair<Tensor, Tensor>, Error>(Error.RequiresContiguous(op = "sort_last_dim"))
    }
    val asort = when (val tryResult = this.argSortLastDim(asc)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Tensor, Tensor>, Error>(tryResult.errValue()) }
    val sorted = when (val tryResult = this.gather(asort, D.Minus1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Tensor, Tensor>, Error>(tryResult.errValue()) }
    return RustResult.Ok<Pair<Tensor, Tensor>, Error>(Pair(sorted, asort))
}
