package io.github.kotlinmania.candle.cpubackend

import io.github.kotlinmania.candle.backend.BackendDevice
import io.github.kotlinmania.candle.conv.ParamsConv1D
import io.github.kotlinmania.candle.conv.ParamsConvTranspose1D
import io.github.kotlinmania.candle.conv.ParamsConvTranspose2D
import io.github.kotlinmania.candle.cpubackend.utils.Map1
import io.github.kotlinmania.candle.cpubackend.utils.Map1Any
import io.github.kotlinmania.candle.cpubackend.utils.Map2
import io.github.kotlinmania.candle.cpubackend.utils.Map2InPlace
import io.github.kotlinmania.candle.cpubackend.utils.Map2U8
import io.github.kotlinmania.candle.cpubackend.utils.binaryMap
import io.github.kotlinmania.candle.cpubackend.utils.unaryMap
import io.github.kotlinmania.candle.device.DeviceLocation
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.IntDType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.MatMulUnexpectedStriding
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.nditer.NdIter
import io.github.kotlinmania.candle.op.CmpOp
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.shape.dims3
import io.github.kotlinmania.candle.shape.dims4
import io.github.kotlinmania.candle.utils.getNumThreads
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.gemm.Parallelism
import io.github.kotlinmania.gemm.gemm
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.numtraits.Num
import io.github.kotlinmania.numtraits.float.Float
import io.github.kotlinmania.rand.distr.Uniform
import io.github.kotlinmania.rand.prelude.*
import io.github.kotlinmania.rand.rngs.rng
import io.github.kotlinmania.randdistr.Normal
import io.github.kotlinmania.rayon.prelude.*
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.clamp
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.convert.num.from
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.kmCompareValues
import io.github.kotlinmania.rustlang.core.mem.maybeuninit.MaybeUninit
import io.github.kotlinmania.rustlang.core.mem.mutPtrFromRustCast
import io.github.kotlinmania.rustlang.core.mem.transmuteWithLayouts
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.len
import io.github.kotlinmania.rustlang.core.ptr.mutptr.add
import io.github.kotlinmania.rustlang.core.ptr.mutptr.len
import io.github.kotlinmania.rustlang.core.ptr.mutptr.writeBytes
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asMutPtr
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public typealias Storage = CpuStorage

public class CpuDevice : BackendDevice<CpuDevice, CpuStorage> {
    public fun clone(): CpuDevice = CpuDevice()

    public override fun location(): DeviceLocation = DeviceLocation.Cpu

    public override fun sameDevice(arg0: CpuDevice): Boolean = true

    public override fun <T : WithDType<T>> storageFromSlice(s: List<T>, toCpuStorageTFn: (List<T>) -> CpuStorage): Result<CpuStorage> = RustResult.Ok(toCpuStorageTFn(s))

    public override fun storageFromCpuStorage(s: CpuStorage): Result<CpuStorage> = RustResult.Ok(s.clone())

    public override fun storageFromCpuStorageOwned(s: CpuStorage): Result<CpuStorage> = RustResult.Ok(s)

    public override fun setSeed(seed: ULong): Result<Unit> = RustResult.Err(Error.Msg("cannot seed the CPU rng with set_seed".into()).bt())

    public override fun getCurrentSeed(): Result<ULong> = RustResult.Err<ULong, Error>(Error.Msg("cannot get the CPU rng seed with get_current_seed".into()).bt())

    public override fun randUniform(shape: Shape, dtype: DType, min: Double, max: Double): Result<CpuStorage> {
        val elemCount = shape.elemCount()
        val rng = rng()
        return when (dtype) {
            DType.U8, DType.U32, DType.I16, DType.I32, DType.I64, DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> RustResult.Err<CpuStorage, Error>(Error.UnsupportedDTypeForOp(dtype, "rand_uniform").bt())
            DType.Bf16 -> {
                val data = ArrayList(elemCount)
                val uniform = when (val tryResult = Uniform.new(Bf16.fromF64(min), Bf16.fromF64(max)).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i in 0 until elemCount) {
                    data.add(rng.sample<Bf16>(uniform))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.Bf16(data))
            }
            DType.F16 -> {
                val data1 = ArrayList(elemCount)
                val uniform1 = when (val tryResult = Uniform.new(F16.fromF64(min), F16.fromF64(max)).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i1 in 0 until elemCount) {
                    data1.add(rng.sample<F16>(uniform1))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F16(data1))
            }
            DType.F8e4m3 -> {
                val data2 = ArrayList(elemCount)
                val uniform2 = when (val tryResult = Uniform.new(F8e4m3.fromF64(min), F8e4m3.fromF64(max)).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i2 in 0 until elemCount) {
                    data2.add(rng.sample(uniform2, F8E4M3))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F8e4m3(data2))
            }
            DType.F32 -> {
                val data3 = ArrayList(elemCount)
                val uniform3 = when (val tryResult = Uniform.new(min.toFloat(), max.toFloat()).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i3 in 0 until elemCount) {
                    data3.add(rng.sample<Float>(uniform3))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F32(data3))
            }
            DType.F64 -> {
                val data4 = ArrayList(elemCount)
                val uniform4 = when (val tryResult = Uniform.new(min, max).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i4 in 0 until elemCount) {
                    data4.add(rng.sample<Double>(uniform4))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F64(data4))
            }
        }
    }

    public override fun randNormal(shape: Shape, dtype: DType, mean: Double, std: Double): Result<CpuStorage> {
        val elemCount = shape.elemCount()
        val rng = rng()
        return when (dtype) {
            DType.U8, DType.U32, DType.I16, DType.I32, DType.I64, DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> RustResult.Err<CpuStorage, Error>(Error.UnsupportedDTypeForOp(dtype, "rand_normal").bt())
            DType.Bf16 -> {
                val data = ArrayList(elemCount)
                val normal = when (val tryResult = Normal.new(Bf16.fromF64(mean), Bf16.fromF64(std)).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i in 0 until elemCount) {
                    data.add(normal.sample(rng))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.Bf16(data))
            }
            DType.F16 -> {
                val data1 = ArrayList(elemCount)
                val normal1 = when (val tryResult = Normal.new(F16.fromF64(mean), F16.fromF64(std)).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i1 in 0 until elemCount) {
                    data1.add(normal1.sample(rng))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F16(data1))
            }
            DType.F8e4m3 -> {
                val data2 = ArrayList(elemCount)
                val normal2 = when (val tryResult = Normal.new(F8e4m3.fromF64(mean), F8e4m3.fromF64(std)).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i2 in 0 until elemCount) {
                    data2.add(normal2.sample(rng))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F8e4m3(data2))
            }
            DType.F32 -> {
                val data3 = ArrayList(elemCount)
                val normal3 = when (val tryResult = Normal.new(mean.toFloat(), std.toFloat()).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i3 in 0 until elemCount) {
                    data3.add(normal3.sample(rng))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F32(data3))
            }
            DType.F64 -> {
                val data4 = ArrayList(elemCount)
                val normal4 = when (val tryResult = Normal.new(mean, std).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
                for (i4 in 0 until elemCount) {
                    data4.add(normal4.sample(rng))
                }
                RustResult.Ok<CpuStorage, Error>(CpuStorage.F64(data4))
            }
        }
    }

    public override fun allocUninit(shape: Shape, dtype: DType): Result<CpuStorage> {
        val elemCount = shape.elemCount()
        // The code below is highly unchecked but hopefully not directly unsound as we only consider
        // types that are Copy, not Drop, and for which all bit patterns are proper values.
        // It's still pretty risky, see the following for more details:
        // https://github.com/rust-lang/rust-clippy/issues/4483
        val storage =
            when (dtype) {
                DType.U8 -> {
                    val v = ArrayList(elemCount)
                    v.setLen(elemCount)
                    CpuStorage.U8(v)
                }
                DType.U32 -> {
                    val v1 = ArrayList(elemCount)
                    v1.setLen(elemCount)
                    CpuStorage.U32(v1)
                }
                DType.I16 -> {
                    val v2 = ArrayList(elemCount)
                    v2.setLen(elemCount)
                    CpuStorage.I16(v2)
                }
                DType.I32 -> {
                    val v3 = ArrayList(elemCount)
                    v3.setLen(elemCount)
                    CpuStorage.I32(v3)
                }
                DType.I64 -> {
                    val v4 = ArrayList(elemCount)
                    v4.setLen(elemCount)
                    CpuStorage.I64(v4)
                }
                DType.Bf16 -> {
                    val v5 = ArrayList(elemCount)
                    v5.setLen(elemCount)
                    CpuStorage.Bf16(v5)
                }
                DType.F16 -> {
                    val v6 = ArrayList(elemCount)
                    v6.setLen(elemCount)
                    CpuStorage.F16(v6)
                }
                DType.F32 -> {
                    val v7 = ArrayList(elemCount)
                    v7.setLen(elemCount)
                    CpuStorage.F32(v7)
                }
                DType.F64 -> {
                    val v8 = ArrayList(elemCount)
                    v8.setLen(elemCount)
                    CpuStorage.F64(v8)
                }
                DType.F8e4m3 -> {
                    val v9 = ArrayList(elemCount)
                    v9.setLen(elemCount)
                    CpuStorage.F8e4m3(v9)
                }
                DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    return RustResult.Err<CpuStorage, Error>(Error.UnsupportedDTypeForOp(dtype, "alloc_uninit").bt())
                }
            }
        return RustResult.Ok<CpuStorage, Error>(storage)
    }

    public override fun zerosImpl(shape: Shape, dtype: DType): Result<CpuStorage> {
        val elemCount = shape.elemCount()
        val storage =
            when (dtype) {
                DType.U8 -> CpuStorage.U8(MutableList(elemCount) { 0u.toUByte() })
                DType.U32 -> CpuStorage.U32(MutableList(elemCount) { 0u })
                DType.I16 -> CpuStorage.I16(MutableList(elemCount) { 0 })
                DType.I32 -> CpuStorage.I32(MutableList(elemCount) { 0 })
                DType.I64 -> CpuStorage.I64(MutableList(elemCount) { 0L })
                DType.Bf16 -> CpuStorage.Bf16(run { val repeatElem0 = Bf16.ZERO; MutableList(elemCount) { repeatElem0 } })
                DType.F16 -> CpuStorage.F16(run { val repeatElem1 = F16.ZERO; MutableList(elemCount) { repeatElem1 } })
                DType.F32 -> CpuStorage.F32(MutableList(elemCount) { 0.0f })
                DType.F64 -> CpuStorage.F64(MutableList(elemCount) { 0.0 })
                DType.F8e4m3 -> CpuStorage.F8e4m3(run { val repeatElem2 = F8e4m3.ZERO; MutableList(elemCount) { repeatElem2 } })
                DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
                    return RustResult.Err<CpuStorage, Error>(Error.UnsupportedDTypeForOp(dtype, "zeros").bt())
                }
            }
        return RustResult.Ok<CpuStorage, Error>(storage)
    }

    public override fun synchronize(): Result<Unit> = RustResult.Ok<Unit, Error>(Unit)

    public companion object {
        public fun typeLayout(): TypeLayout<CpuDevice> =
            object : TypeLayout<CpuDevice> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): CpuDevice =
                    CpuDevice()
                override fun writeNative(addr: Long, value: CpuDevice) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): CpuDevice =
                    CpuDevice()
                override fun writeBytes(buf: ByteArray, offset: Int, value: CpuDevice) {
                }
            }

        public fun new(arg0: Int): Result<CpuDevice> = RustResult.Ok(CpuDevice)
    }
}

public class Cmp(
    public var value: CmpOp = CmpOp.entries.first(),
) : Map2U8 {
    public var field0: CmpOp
        get() = value
        set(v) {
            value = v
        }

    public override fun <T : WithDType<T>> f(lhs: List<T>, lhsL: Layout, rhs: List<T>, rhsL: Layout): Result<List<UByte>> {
        val dst =
            when (this.value) {
                CmpOp.Eq -> binaryMap(lhsL, rhsL, lhs, rhs, { x, y -> UByte.from(x == y) })
                CmpOp.Ne -> binaryMap(lhsL, rhsL, lhs, rhs, { x, y -> UByte.from(x != y) })
                CmpOp.Lt -> binaryMap(lhsL, rhsL, lhs, rhs, { x, y -> UByte.from(x < y) })
                CmpOp.Le -> binaryMap(lhsL, rhsL, lhs, rhs, { x, y -> UByte.from(x <= y) })
                CmpOp.Gt -> binaryMap(lhsL, rhsL, lhs, rhs, { x, y -> UByte.from(x > y) })
                CmpOp.Ge -> binaryMap(lhsL, rhsL, lhs, rhs, { x, y -> UByte.from(x >= y) })
            }
        return RustResult.Ok<List<UByte>, Error>(dst)
    }

    public companion object {
        public val OP: String = "cmp"
    }
}

public class WCond<T : IntDType<T>>(
    public var field0: List<T> = emptyList(),
    public var field1: Layout = Layout(),
)

public val OP: String = "where"

public fun <I : IntDType<I>, T : WithDType<T>> WCond<I>.f(t: List<T>, tL: Layout, f: List<T>, fL: Layout): Result<List<T>> {
    val vs =
        run {
            val matchVal = Triple(this.field1.contiguousOffsets(), tL.contiguousOffsets(), fL.contiguousOffsets())
            when {
                matchVal.first != null && matchVal.second != null && matchVal.third != null -> {
                    val o1 = matchVal.first!!.first
                    val o2 = matchVal.first!!.second
                    val oT1 = matchVal.second!!.first
                    val oT2 = matchVal.second!!.second
                    val oF1 = matchVal.third!!.first
                    val oF2 = matchVal.third!!.second
                    val pred = ((this.field0).subList(o1, o2))
                    val t1 = ((t).subList(oT1, oT2))
                    val f1 = ((f).subList(oF1, oF2))
                    (pred.zip((t1.iter().zip(f1.iter())))).map({ (p, tuple0) ->
                        val (t2, f2) = tuple0
                        if (p.isTrue()) {
                            t2
                        } else {
                            f2
                        }
                    }).collect<Vec>()
                }
                else -> {
                    // Same allocation strategy as `binaryMapVec`
                    val elCount = this.field1.shape().elemCount()
                    val ys: List<T> = ArrayList(elCount)
                    val ysToSet =
                        run {
                            val s = ys.spareCapacityMut()
                            transmuteWithLayouts<MutableList<MaybeUninit<T>>, MutableList<T>>(s, UnresolvedTypeLayout<MutableList<MaybeUninit<T>>>(), UnresolvedTypeLayout<MutableList<T>>())
                        }
                    val ndIter = NdIter.new(listOf(this.field1, tL, fL), 3)
                    val (innerPs, innerTs, innerFs) = ndIter.innerStrides
                    val offset = { off, i -> off + i }
                    val boffset = { off -> off }
                    run {
                        val matchVal1 = Triple(innerPs, innerTs, innerFs)
                        when {
                            matchVal1.first == 1 && matchVal1.second == 1 && matchVal1.third == 1 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, offset, offset, offset)
                            }
                            matchVal1.first == 1 && matchVal1.second == 1 && matchVal1.third == 0 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, offset, offset, boffset)
                            }
                            matchVal1.first == 1 && matchVal1.second == 0 && matchVal1.third == 1 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, offset, boffset, offset)
                            }
                            matchVal1.first == 1 && matchVal1.second == 0 && matchVal1.third == 0 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, offset, boffset, boffset)
                            }
                            matchVal1.first == 0 && matchVal1.second == 1 && matchVal1.third == 1 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, boffset, offset, offset)
                            }
                            matchVal1.first == 0 && matchVal1.second == 1 && matchVal1.third == 0 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, boffset, offset, boffset)
                            }
                            matchVal1.first == 0 && matchVal1.second == 0 && matchVal1.third == 1 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, boffset, boffset, offset)
                            }
                            matchVal1.first == 0 && matchVal1.second == 0 && matchVal1.third == 0 -> {
                                whereImpl(ndIter, ysToSet, this.field0, t, f, boffset, boffset, boffset)
                            }
                            else -> {
                                val offset1 = { off, i, inner -> off + i * inner }
                                whereImpl(ndIter, ysToSet, this.field0, t, f, offset1, offset1, offset1)
                            }
                        }
                    }
                    // SAFETY: all elCount elements have been written in the dispatch loop above.
                    ys.setLen(elCount)
                    ys
                }
            }
        }
    return RustResult.Ok<List<T>, Error>(vs)
}

public class ReduceIndex(
    public var reduceDimIndex: Int = 0,
    public var useMin: Boolean = false,
    public var returnIndex: Boolean = false,
) : Map1Any {
    // The value gets replaced if f(s[currentAcc], s[i]) returns true.
    public fun <T, U> foldImpl(src: List<T>, srcL: Layout, f: (T, T) -> Boolean, g: (T, Int) -> U): Result<List<U>> {
        val reduceDimSize = srcL.dims()[this.reduceDimIndex]
        val reduceDimStride = srcL.stride()[this.reduceDimIndex]
        val dstLen = srcL.shape().elemCount() / reduceDimSize
        val dst: List<U> = ArrayList(dstLen)
        val dstToSet = dst.spareCapacityMut()
        val dstToSet1 = transmuteWithLayouts<MutableList<MaybeUninit<U>>, MutableList<U>>(dstToSet, UnresolvedTypeLayout<MutableList<MaybeUninit<U>>>(), UnresolvedTypeLayout<MutableList<U>>())
        when (val matchVal = srcL.contiguousOffsets()) {
            null -> {
                val l = when (val tryResult = srcL.narrow(this.reduceDimIndex, 0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<U>, Error>(tryResult.errValue()) }
                for ((unstrIndex, srcIndex) in l.stridedIndex().mapIndexed { index, item -> Pair(index, item) }) {
                    val src1 = ((src).subList(srcIndex, (src).size))
                    var acc = 0
                    var value = src1[0]
                    for (srcI in 0 until reduceDimSize) {
                        val s = src1[srcI * reduceDimStride]
                        if (f(value, s)) {
                            acc = srcI
                            value = s
                        }
                    }
                    dstToSet1[unstrIndex] = g(value, acc)
                }
            }
            else -> {
                val o1 = matchVal.first
                val o2 = matchVal.second
                val src2 = ((src).subList(o1, o2))
                if (reduceDimStride == 1) {
                    for ((startSrcI, dstV) in dstToSet1.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                        val startSrcI1 = startSrcI * reduceDimSize
                        val src3 = ((src2).subList(startSrcI1, startSrcI1 + reduceDimSize))
                        var acc1 = 0
                        var value1 = src3[0]
                        for ((srcI1, s1) in src3.iter().mapIndexed { index, item -> Pair(index, item) }) {
                            if (f(value1, s1)) {
                                acc1 = srcI1
                                value1 = s1
                            }
                        }
                        dstV = g(value1, acc1)
                    }
                } else {
                    for ((startSrcI2, dstV1) in dstToSet1.iterMut().mapIndexed { index, item -> Pair(index, item) }) {
                        val (p, q) = Pair(startSrcI2 / reduceDimStride, startSrcI2 % reduceDimStride)
                        // startSrcI = p * reduceDimStride + q
                        val startSrcI3 = p * reduceDimStride * reduceDimSize + q
                        val src4 = ((src2).subList(startSrcI3, (src2).size))
                        var acc2 = 0
                        var value2 = src4[0]
                        for (srcI2 in 0 until reduceDimSize) {
                            val s2 = src4[srcI2 * reduceDimStride]
                            if (f(value2, s2)) {
                                acc2 = srcI2
                                value2 = s2
                            }
                        }
                        dstV1 = g(value2, acc2)
                    }
                }
            }
        }
        dst.setLen(dstLen)
        return RustResult.Ok<List<U>, Error>(dst)
    }

    public override fun <T : WithDType<T>> f(src: List<T>, srcL: Layout, wrap: (List<T>) -> CpuStorage): Result<CpuStorage> {
        if (srcL.shape().elemCount() == 0) {
            when (val tryResult = RustResult.Err<CpuStorage, Error>(Error.EmptyTensor(op = "reduce").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) }
        }
        val dst =
            run {
                val matchVal = Pair(this.returnIndex, this.useMin)
                when {
                    matchVal.first == false && matchVal.second == true -> wrap(when (val tryResult = this.foldImpl(src, srcL, { x, y -> x > y }, { v, i -> v })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) })
                    matchVal.first == false && matchVal.second == false -> wrap(when (val tryResult = this.foldImpl(src, srcL, { x, y -> x < y }, { v, i -> v })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) })
                    matchVal.first == true && matchVal.second == true -> {
                        CpuStorage.U32(when (val tryResult = this.foldImpl(src, srcL, { x, y -> x > y }, { v, i -> i.toUInt() })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) })
                    }
                    else -> {
                        CpuStorage.U32(when (val tryResult = this.foldImpl(src, srcL, { x, y -> x < y }, { v, i -> i.toUInt() })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<CpuStorage, Error>(tryResult.errValue()) })
                    }
                }
            }
        return RustResult.Ok<CpuStorage, Error>(dst)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<ReduceIndex> =
            object : TypeLayout<ReduceIndex> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 8L
                override fun readNative(addr: Long): ReduceIndex =
                    ReduceIndex(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveLayouts.BOOL).readNative(addr + 4L),
                        (PrimitiveLayouts.BOOL).readNative(addr + 5L),
                    )
                override fun writeNative(addr: Long, value: ReduceIndex) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.reduceDimIndex)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 4L, value.useMin)
                    (PrimitiveLayouts.BOOL).writeNative(addr + 5L, value.returnIndex)
                }
                override fun readBytes(buf: ByteArray, offset: Int): ReduceIndex =
                    ReduceIndex(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.BOOL).readBytes(buf, offset + 5),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: ReduceIndex) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.reduceDimIndex)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 4, value.useMin)
                    (PrimitiveLayouts.BOOL).writeBytes(buf, offset + 5, value.returnIndex)
                }
            }
    }
}

public class ReduceSum(
    public var dstShape: Shape = Shape(),
    public var reduceDims: List<Int> = emptyList(),
    public var reduceDimsAndStride: List<Pair<Int, Int>> = emptyList(),
) : Map1 {
    public fun <T> foldImpl(src: List<T>, srcL: Layout, startElt: T, vecReduceSumTFn: (ConstPtr, MutPtr, Int) -> Unit): Result<List<T>> where T : WithDType<T> {
        val dst = run { val repeatElem3 = startElt; MutableList(this.dstShape.elemCount()) { repeatElem3 } }
        when (val matchVal = srcL.contiguousOffsets()) {
            null -> {
                for ((unstrIndex, srcIndex) in srcL.stridedIndex().mapIndexed { index, item -> Pair(index, item) }) {
                    var dstIndex = unstrIndex
                    // Set the reduceDims indexes to 0.
                    for ((dim, stride) in ArrayDeque(this.reduceDimsAndStride)) {
                        // The compiler is able to optimize the following in a single divmod op.
                        val (pre, post) = Pair(dstIndex / stride, dstIndex % stride)
                        dstIndex = (pre / dim) * stride + post
                    }
                    dst[dstIndex] += src[srcIndex]
                }
            }
            else -> {
                val o1 = matchVal.first
                val o2 = matchVal.second
                val src1 = ((src).subList(o1, o2))
                // Handle the case where we reduce over the last dimensions separately as it is
                // fairly common and easy to optimize. This rely on the layout being contiguous!
                // reduceDims is sorted, check if it is ranging from a to n-1.
                val reduceOverLastDims = this.reduceDims.iter().rev().mapIndexed { index, item -> Pair(index, item) }.all({ (i, v) -> v == srcL.shape().rank() - 1 - i })
                if (reduceOverLastDims) {
                    val reduceSz = this.reduceDimsAndStride.map({ (u, _) -> u }).product<Int>()
                    for ((dstI, dstV) in ArrayDeque(dst).mapIndexed { index, item -> Pair(index, item) }) {
                        val srcI = dstI * reduceSz
                        vecReduceSumTFn(((src1).subList(srcI, srcI + reduceSz)).asPtr(), dstV, reduceSz)
                    }
                    return RustResult.Ok<List<T>, Error>(dst)
                }
                for ((unstrIndex1, src2) in src1.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    var dstIndex1 = unstrIndex1
                    // Set the reduceDims indexes to 0.
                    for ((dim1, stride1) in ArrayDeque(this.reduceDimsAndStride)) {
                        // The compiler is able to optimize the following in a single divmod op.
                        val (pre1, post1) = Pair(dstIndex1 / stride1, dstIndex1 % stride1)
                        dstIndex1 = (pre1 / dim1) * stride1 + post1
                    }
                    dst[dstIndex1] += src2
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public override fun <T : WithDType<T>> f(src: List<T>, srcL: Layout, zeroTFn: () -> T): Result<List<T>> = this.foldImpl(src, srcL, zeroTFn())
}

public class Affine(
    public var field0: Double = 0.0,
    public var field1: Double = 0.0,
) : Map1 {
    public override fun <T : WithDType<T>> f(vs: List<T>, layout: Layout, fromF64TFn: (Double) -> T): Result<List<T>> {
        val mul = fromF64TFn(this.field0)
        val add = fromF64TFn(this.field1)
        return RustResult.Ok<List<T>, Error>(unaryMap(vs, layout, { v -> v * mul + add }))
    }

    public companion object {
        public fun typeLayout(): TypeLayout<Affine> =
            object : TypeLayout<Affine> {
                override val alignBytes: Long = 8L
                override val sizeBytes: Long = 16L
                override fun readNative(addr: Long): Affine =
                    Affine(
                        (PrimitiveLayouts.F64).readNative(addr),
                        (PrimitiveLayouts.F64).readNative(addr + 8L),
                    )
                override fun writeNative(addr: Long, value: Affine) {
                    (PrimitiveLayouts.F64).writeNative(addr, value.field0)
                    (PrimitiveLayouts.F64).writeNative(addr + 8L, value.field1)
                }
                override fun readBytes(buf: ByteArray, offset: Int): Affine =
                    Affine(
                        (PrimitiveLayouts.F64).readBytes(buf, offset),
                        (PrimitiveLayouts.F64).readBytes(buf, offset + 8),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: Affine) {
                    (PrimitiveLayouts.F64).writeBytes(buf, offset, value.field0)
                    (PrimitiveLayouts.F64).writeBytes(buf, offset + 8, value.field1)
                }
            }
    }
}

public class AvgPool2D(
    public var field0: Pair<Int, Int> = Pair<Int, Int>(0, 0),
    public var field1: Pair<Int, Int> = Pair<Int, Int>(0, 0),
) : Map1 {
    public override fun <T : WithDType<T>> f(src: List<T>, layout: Layout, fromF64TFn: (Double) -> T, zeroTFn: () -> T): Result<List<T>> {
        // https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html
        val (kH, kW) = this.field0
        val (sH, sW) = this.field1
        val (bSz, c, h, w) = when (val tryResult = layout.shape().dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val stride = layout.stride()
        val (strideH, strideW) = Pair(stride[2], stride[3])
        val hOut = (h - kH) / sH + 1
        val wOut = (w - kW) / sW + 1
        val srcIndex = layout.startOffset()
        val dst = run { val repeatElem4 = zeroTFn(); MutableList(bSz * c * hOut * wOut) { repeatElem4 } }
        val scale = 1.0 / (kH * kW).toDouble()
        val scale1 = fromF64TFn(scale)
        for (bIdx in 0 until bSz) {
            val dst1 = dst.subList(bIdx * c * hOut * wOut, dst.size)
            val srcIndex1 = srcIndex + bIdx * stride[0]
            for (cIdx in 0 until c) {
                val dst2 = ((dst1).subList(cIdx * hOut * wOut, (dst1).size))
                val srcIndex2 = srcIndex1 + cIdx * stride[1]
                for (hIdx in 0 until hOut) {
                    for (wIdx in 0 until wOut) {
                        var sum = zeroTFn()
                        for (m in 0 until kH) {
                            for (n in 0 until kW) {
                                val m1 = sH * hIdx + m
                                val n1 = sW * wIdx + n
                                sum += src[srcIndex2 + m1 * strideH + n1 * strideW]
                            }
                        }
                        dst2[hIdx * wOut + wIdx] = sum * scale1
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }
}

public class MaxPool2D(
    public var field0: Pair<Int, Int> = Pair<Int, Int>(0, 0),
    public var field1: Pair<Int, Int> = Pair<Int, Int>(0, 0),
) : Map1 {
    public override fun <T : WithDType<T>> f(src: List<T>, layout: Layout): Result<List<T>> {
        // https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
        val (kH, kW) = this.field0
        val (sH, sW) = this.field1
        val (bSz, c, h, w) = when (val tryResult = layout.shape().dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val stride = layout.stride()
        val (strideH, strideW) = Pair(stride[2], stride[3])
        val hOut = (h - kH) / sH + 1
        val wOut = (w - kW) / sW + 1
        val srcIndex = layout.startOffset()
        val dst = run { val repeatElem5 = zero(); MutableList(bSz * c * hOut * wOut) { repeatElem5 } }
        for (bIdx in 0 until bSz) {
            val dst1 = dst.subList(bIdx * c * hOut * wOut, dst.size)
            val srcIndex1 = srcIndex + bIdx * stride[0]
            for (cIdx in 0 until c) {
                val dst2 = ((dst1).subList(cIdx * hOut * wOut, (dst1).size))
                val srcIndex2 = srcIndex1 + cIdx * stride[1]
                for (hIdx in 0 until hOut) {
                    for (wIdx in 0 until wOut) {
                        var largest = src[srcIndex2 + sH * hIdx * strideH + sW * wIdx * strideW]
                        for (m in 0 until kH) {
                            for (n in 0 until kW) {
                                val m1 = sH * hIdx + m
                                val n1 = sW * wIdx + n
                                if ((kmCompareValues(largest, src[srcIndex2 + m1 * strideH + n1 * strideW]) < 0)) {
                                    largest = src[srcIndex2 + m1 * strideH + n1 * strideW]
                                }
                            }
                        }
                        dst2[hIdx * wOut + wIdx] = largest
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }
}

public class UpsampleNearest1D(
    public var value: Int = 0,
) : Map1 {
    public var field0: Int
        get() = value
        set(v) {
            value = v
        }

    public override fun <T : WithDType<T>> f(src: List<T>, layout: Layout): Result<List<T>> {
        // Note: Specialized implementation for the case 2*sz?
        val dstSz = this.value
        val (bSz, c, srcSz) = when (val tryResult = layout.shape().dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val stride = layout.stride()
        val strideSz = stride[2]
        val srcIndex = layout.startOffset()
        val scaleSz = srcSz.toDouble() / dstSz.toDouble()
        val dst = run { val repeatElem6 = zero(); MutableList(bSz * c * dstSz) { repeatElem6 } }
        val srcIdxs = (0 until dstSz).map({ idx -> minOf(srcSz - 1, (idx.toDouble() * scaleSz).toInt()) }).collect<Vec>()
        for (bIdx in 0 until bSz) {
            val dst1 = dst.subList(bIdx * c * dstSz, dst.size)
            val srcIndex1 = srcIndex + bIdx * stride[0]
            for (cIdx in 0 until c) {
                val dst2 = ((dst1).subList(cIdx * dstSz, (dst1).size))
                val srcIndex2 = srcIndex1 + cIdx * stride[1]
                for ((idx, srcIdx) in srcIdxs.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    dst2[idx] = src[srcIndex2 + srcIdx * strideSz]
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<UpsampleNearest1D> =
            object : TypeLayout<UpsampleNearest1D> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 4L
                override fun readNative(addr: Long): UpsampleNearest1D =
                    UpsampleNearest1D(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: UpsampleNearest1D) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.value)
                }
                override fun readBytes(buf: ByteArray, offset: Int): UpsampleNearest1D =
                    UpsampleNearest1D(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: UpsampleNearest1D) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.value)
                }
            }
    }
}

public class UpsampleNearest2D(
    public var field0: Int = 0,
    public var field1: Int = 0,
) : Map1 {
    public override fun <T : WithDType<T>> f(src: List<T>, layout: Layout): Result<List<T>> {
        // Note: Specialized implementation for the case 2*h, 2*w?
        val (dstH, dstW) = Pair(this.field0, this.field1)
        val (bSz, c, srcH, srcW) = when (val tryResult = layout.shape().dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val stride = layout.stride()
        val (strideH, strideW) = Pair(stride[2], stride[3])
        val srcIndex = layout.startOffset()
        val scaleH = srcH.toDouble() / dstH.toDouble()
        val scaleW = srcW.toDouble() / dstW.toDouble()
        val dst = run { val repeatElem7 = zero(); MutableList(bSz * c * dstH * dstW) { repeatElem7 } }
        val srcHIdxs = (0 until dstH).map({ hIdx -> minOf(srcH - 1, (hIdx.toDouble() * scaleH).toInt()) }).collect<Vec>()
        val srcWIdxs = (0 until dstW).map({ wIdx -> minOf(srcW - 1, (wIdx.toDouble() * scaleW).toInt()) }).collect<Vec>()
        for (bIdx in 0 until bSz) {
            val dst1 = dst.subList(bIdx * c * dstH * dstW, dst.size)
            val srcIndex1 = srcIndex + bIdx * stride[0]
            for (cIdx in 0 until c) {
                val dst2 = ((dst1).subList(cIdx * dstH * dstW, (dst1).size))
                val srcIndex2 = srcIndex1 + cIdx * stride[1]
                for ((hIdx, srcHIdx) in srcHIdxs.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    for ((wIdx, srcWIdx) in srcWIdxs.iter().mapIndexed { index, item -> Pair(index, item) }) {
                        val srcIndex3 = srcIndex2 + srcHIdx * strideH + srcWIdx * strideW
                        dst2[hIdx * dstW + wIdx] = src[srcIndex3]
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<UpsampleNearest2D> =
            object : TypeLayout<UpsampleNearest2D> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 8L
                override fun readNative(addr: Long): UpsampleNearest2D =
                    UpsampleNearest2D(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 4L),
                    )
                override fun writeNative(addr: Long, value: UpsampleNearest2D) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.field0)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 4L, value.field1)
                }
                override fun readBytes(buf: ByteArray, offset: Int): UpsampleNearest2D =
                    UpsampleNearest2D(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 4),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: UpsampleNearest2D) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.field0)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 4, value.field1)
                }
            }
    }
}

public class UpsampleBilinear2D(
    public var targetH: Int = 0,
    public var targetW: Int = 0,
    public var alignCorners: Boolean = false,
    public var scaleHFactor: Double? = null,
    public var scaleWFactor: Double? = null,
) : Map1 {
    public override fun <T : WithDType<T>> f(src: List<T>, layout: Layout, fromF64TFn: (Double) -> T): Result<List<T>> {
        val (batch, channels, heightIn, widthIn) = when (val tryResult = layout.shape().dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val heightOut = this.targetH
        val widthOut = this.targetW
        // Early return for identity case
        if (heightIn == heightOut && widthIn == widthOut) {
            return RustResult.Ok<List<T>, Error>(src.toMutableList())
        }
        val stride = layout.stride()
        val srcOffset = layout.startOffset()
        // Calculate scale factors following PyTorch's areaPixelComputeScale logic
        val scaleH =
            if (this.alignCorners) {
                if (heightOut > 1) {
                    (heightIn - 1).toDouble() / (heightOut - 1).toDouble()
                } else {
                    0.0
                }
            } else {
                // PyTorch's computeScalesValue logic:
                // If scaleFactor was provided, use 1.0 / scaleFactor
                // Otherwise, use inputSize / outputSize
                when (val matchVal = this.scaleHFactor) {
                    null -> {
                        heightIn.toDouble() / heightOut.toDouble()
                    }
                    else -> {
                        val scaleFactor = matchVal
                        1.0 / scaleFactor
                    }
                }
            }
        val scaleW =
            if (this.alignCorners) {
                if (widthOut > 1) {
                    (widthIn - 1).toDouble() / (widthOut - 1).toDouble()
                } else {
                    0.0
                }
            } else when (val matchVal1 = this.scaleWFactor) {
                null -> {
                    widthIn.toDouble() / widthOut.toDouble()
                }
                else -> {
                    val scaleFactor1 = matchVal1
                    1.0 / scaleFactor1
                }
            }
        // Precompute indices and weights for height
        val hIndices = ArrayList<T>(heightOut)
        for (hOut in 0 until heightOut) {
            val srcH =
                if (this.alignCorners) {
                    scaleH * hOut.toDouble()
                } else {
                    scaleH * (hOut.toDouble() + 0.5) - 0.5
                }
            val srcHClamped = srcH.max(0.0)
            val h0 = srcHClamped.floor().toInt()
            val h1 = (h0 + 1).min(heightIn - 1)
            val weightH = (srcHClamped - h0.toDouble()).clamp(0.0, 1.0)
            hIndices.add(Triple(h0, h1, weightH))
        }
        // Precompute indices and weights for width
        val wIndices = ArrayList<T>(widthOut)
        for (wOut in 0 until widthOut) {
            val srcW =
                if (this.alignCorners) {
                    scaleW * wOut.toDouble()
                } else {
                    scaleW * (wOut.toDouble() + 0.5) - 0.5
                }
            val srcWClamped = srcW.max(0.0)
            val w0 = srcWClamped.floor().toInt()
            val w1 = (w0 + 1).min(widthIn - 1)
            val weightW = (srcWClamped - w0.toDouble()).clamp(0.0, 1.0)
            wIndices.add(Triple(w0, w1, weightW))
        }
        // Allocate output
        val dst = run { val repeatElem8 = zero(); MutableList(batch * channels * heightOut * widthOut) { repeatElem8 } }
        // Perform bilinear interpolation
        for (b in 0 until batch) {
            for (c in 0 until channels) {
                val baseIdx = srcOffset + b * stride[0] + c * stride[1]
                val dstBase = (b * channels + c) * heightOut * widthOut
                for ((hOut1, h01, h11, weightH1) in hIndices.mapIndexed { index, item -> Pair(index, item) }) {
                    for ((wOut1, w01, w11, weightW1) in wIndices.mapIndexed { index, item -> Pair(index, item) }) {
                        // Get four neighboring pixels
                        val idx00 = baseIdx + h01 * stride[2] + w01 * stride[3]
                        val idx10 = baseIdx + h01 * stride[2] + w11 * stride[3]
                        val idx01 = baseIdx + h11 * stride[2] + w01 * stride[3]
                        val idx11 = baseIdx + h11 * stride[2] + w11 * stride[3]
                        val v00 = src[idx00].toF64()
                        val v10 = src[idx10].toF64()
                        val v01 = src[idx01].toF64()
                        val v11 = src[idx11].toF64()
                        // Bilinear interpolation
                        val vTop = v00 * (1.0 - weightW1) + v10 * weightW1
                        val vBottom = v01 * (1.0 - weightW1) + v11 * weightW1
                        val value = vTop * (1.0 - weightH1) + vBottom * weightH1
                        dst[dstBase + hOut1 * widthOut + wOut1] = fromF64TFn(value)
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }
}

public class Gather<I : IntDType<I>>(
    public var ids: List<I> = emptyList(),
    public var idsL: Layout = Layout(),
    public var dim: Int = 0,
) : Map1 {
    public override fun <T : WithDType<T>> f(src: List<T>, srcL: Layout, maxValueIFn: () -> I, zeroTFn: () -> T): Result<List<T>> {
        val ids =
            when (val matchVal = this.idsL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<List<T>, Error>(Error.RequiresContiguous(op = "gather").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                else -> {
                    val a = matchVal.first
                    val b = matchVal.second
                    ((this.ids).subList(a, b))
                }
            }
        val src1 =
            when (val matchVal1 = srcL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<List<T>, Error>(Error.RequiresContiguous(op = "gather").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                else -> {
                    val a1 = matchVal1.first
                    val b1 = matchVal1.second
                    ((src).subList(a1, b1))
                }
            }
        val dim = this.dim
        val idsDims = this.idsL.dims()
        val srcDims = srcL.dims()
        val dstLen: Int = idsDims.iter().product()
        val dstLeftLen: Int = ((idsDims).subList(0, dim)).iter().product()
        val dstDimLen = idsDims[dim]
        val dstRightLen: Int = ((idsDims).subList(dim + 1, (idsDims).size)).iter().product()
        val srcDimLen = srcDims[dim]
        val srcRightLen: Int = ((srcDims).subList(dim + 1, (srcDims).size)).iter().product()
        val dst = run { val repeatElem9 = zeroTFn(); MutableList(dstLen) { repeatElem9 } }
        for (leftI in 0 until dstLeftLen) {
            val startSrcIdx = leftI * srcRightLen * srcDimLen
            val startDstIdx = leftI * dstRightLen * dstDimLen
            for (i in 0 until dstDimLen) {
                val startDstIdx1 = startDstIdx + i * dstRightLen
                for (rightI in 0 until dstRightLen) {
                    val dstIdx = startDstIdx1 + rightI
                    val index = ids[dstIdx]
                    if (index == maxValueIFn()) {
                        dst[dstIdx] = zeroTFn()
                    } else {
                        val index1 = index.asUsize()
                        if (index1 >= srcDimLen) {
                            when (val tryResult = RustResult.Err<List<T>, Error>(Error.InvalidIndex(index = index1, size = srcDimLen, op = "gather").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                        }
                        val srcIdx = startSrcIdx + index1 * srcRightLen + rightI
                        dst[dstIdx] = src1[srcIdx]
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }
}

public class IndexSelect<T : IntDType<T>>(
    public var ids: List<T> = emptyList(),
    public var idsL: Layout = Layout(),
    public var dim: Int = 0,
)

public fun <I : IntDType<I>, T : WithDType<T>> IndexSelect<I>.f(src: List<T>, layout: Layout, maxValueIFn: () -> I, zeroTFn: () -> T): Result<List<T>> {
    val src1 =
        when (val matchVal = layout.contiguousOffsets()) {
            null -> when (val tryResult = RustResult.Err<List<T>, Error>(Error.RequiresContiguous(op = "index-select").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
            else -> {
                val a = matchVal.first
                val b = matchVal.second
                ((src).subList(a, b))
            }
        }
    val dim = this.dim
    val nIds1 =
        run {
            val matchVal1 = this.idsL.dims()
            when {
                matchVal1.size == 1 -> {
                    val nIds = matchVal1[0]
                    nIds
                }
                else -> {
                    val d = matchVal1
                    when (val tryResult = RustResult.Err<List<T>, Error>(Error.UnexpectedNumberOfDims(expected = 1, got = d.len(), shape = this.idsL.shape().clone()).bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                }
            }
        }
    val strideIds = this.idsL.stride()[0]
    val dstDims = layout.dims().toVec()
    val srcDim = dstDims[dim]
    dstDims[dim] = nIds1
    val dstLen: Int = dstDims.iter().product()
    val leftLen: Int = ((dstDims).subList(0, dim)).iter().product()
    val rightLen: Int = ((dstDims).subList(dim + 1, (dstDims).size)).iter().product()
    val dst = run { val repeatElem10 = zeroTFn(); MutableList(dstLen) { repeatElem10 } }
    for (leftI in 0 until leftLen) {
        val startSrcIdx = leftI * rightLen * srcDim
        val startDstIdx = leftI * rightLen * nIds1
        for (i in 0 until nIds1) {
            val startDstIdx1 = startDstIdx + i * rightLen
            val index = this.ids[this.idsL.startOffset() + strideIds * i]
            if (index == maxValueIFn()) {
                ((dst).subList(startDstIdx1, startDstIdx1 + rightLen)).fill(zeroTFn())
            } else {
                val index1 = index.asUsize()
                if (index1 >= srcDim) {
                    when (val tryResult = RustResult.Err<List<T>, Error>(Error.InvalidIndex(index = index1, size = srcDim, op = "index-select").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                }
                val startSrcIdx1 = startSrcIdx + index1 * rightLen
                run { val dstTmp11 = dst; val srcTmp11 = ((src1).subList(startSrcIdx1, startSrcIdx1 + rightLen)); for (idxTmp11 in srcTmp11.indices) dstTmp11[(startDstIdx1) + idxTmp11] = srcTmp11[idxTmp11] }
            }
        }
    }
    return RustResult.Ok<List<T>, Error>(dst)
}

public class Set : ElemUpdate {
    public companion object {
        public fun typeLayout(): TypeLayout<Set> =
            object : TypeLayout<Set> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Set =
                    Set()
                override fun writeNative(addr: Long, value: Set) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Set =
                    Set()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Set) {
                }
            }

        public fun <T : WithDType<T>> f(dst: T, src: T) {
            var dst1 = dst
            dst1 = src
        }
    }
}

public class Add : ElemUpdate {
    public companion object {
        public fun typeLayout(): TypeLayout<Add> =
            object : TypeLayout<Add> {
                override val alignBytes: Long = 1L
                override val sizeBytes: Long = 0L
                override fun readNative(addr: Long): Add =
                    Add()
                override fun writeNative(addr: Long, value: Add) {
                }
                override fun readBytes(buf: ByteArray, offset: Int): Add =
                    Add()
                override fun writeBytes(buf: ByteArray, offset: Int, value: Add) {
                }
            }

        public fun <T : WithDType<T>> f(dst: T, src: T) {
            var dst1 = dst
            dst1 += src
        }
    }
}

public class Scatter<I : IntDType<I>, M : ElemUpdate>(
    public var ids: List<I> = emptyList(),
    public var idsL: Layout = Layout(),
    public var dim: Int = 0,
    public var phantom: Unit = Unit,
) : Map2InPlace {
    public override fun <T : WithDType<T>> f(dst: MutableList<T>, dstL: Layout, src: List<T>, srcL: Layout, maxValueIFn: () -> I, fMFn: (T, T) -> Unit): Result<Unit> {
        val dst1 =
            when (val matchVal = dstL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<Unit, Error>(Error.RequiresContiguous(op = "scatter").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                else -> {
                    val o1 = matchVal.first
                    val o2 = matchVal.second
                    dst.subList(o1, o2)
                }
            }
        val src1 =
            when (val matchVal1 = srcL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<Unit, Error>(Error.RequiresContiguous(op = "scatter").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                else -> {
                    val o11 = matchVal1.first
                    val o21 = matchVal1.second
                    ((src).subList(o11, o21))
                }
            }
        val dim = this.dim
        val idsDims = this.idsL.dims()
        val dstDims = dstL.dims()
        val dstDimLen = dstDims[dim]
        val dstRightLen: Int = ((dstDims).subList(dim + 1, (dstDims).size)).iter().product()
        val idsLeftLen: Int = ((idsDims).subList(0, dim)).iter().product()
        val idsDimLen = idsDims[dim]
        val idsRightLen: Int = ((idsDims).subList(dim + 1, (idsDims).size)).iter().product()
        val ids =
            when (val matchVal2 = this.idsL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<Unit, Error>(Error.RequiresContiguous(op = "scatter").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                else -> {
                    val a = matchVal2.first
                    val b = matchVal2.second
                    ((this.ids).subList(a, b))
                }
            }
        for (leftI in 0 until idsLeftLen) {
            val startIdsIdx = leftI * idsRightLen * idsDimLen
            val startDstIdx = leftI * dstRightLen * dstDimLen
            for (i in 0 until idsDimLen) {
                val startIdsIdx1 = startIdsIdx + i * idsRightLen
                for (rightI in 0 until dstRightLen) {
                    val idsIdx = startIdsIdx1 + rightI
                    val index = ids[idsIdx]
                    if (index == maxValueIFn()) {
                        continue
                    }
                    val index1 = index.asUsize()
                    if (index1 >= dstDimLen) {
                        when (val tryResult = RustResult.Err<Unit, Error>(Error.InvalidIndex(index = index1, size = dstDimLen, op = "gather").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                    }
                    val dstIdx = startDstIdx + index1 * dstRightLen + rightI
                    fMFn(dst1[dstIdx], src1[idsIdx])
                }
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public companion object {
        public fun <I : IntDType<I>, M : ElemUpdate> new(ids: List<I>, idsL: Layout, dim: Int): Scatter<I, M> = Scatter(ids = ids, idsL = idsL, dim = dim, phantom = Unit)

        public val OP: String = "scatter"
    }
}

public class IndexAdd<I : IntDType<I>>(
    public var ids: List<I> = emptyList(),
    public var dim: Int = 0,
) : Map2 {
    // https://pytorch.org/docs/stable/generated/torch.Tensor.index_add_.html#torch.Tensor.index_add_
    // v1, l1 -> self
    public override fun <T : WithDType<T>> f(v1: List<T>, l1: Layout, src: List<T>, srcL: Layout, maxValueIFn: () -> I): Result<List<T>> {
        val dstLen = l1.shape().elemCount()
        val dst = run { val repeatElem12 = zero(); MutableList((dstLen).toInt()) { repeatElem12 } }
        copyStridedSrc(v1, dst, 0, l1)
        val src1 =
            when (val matchVal = srcL.contiguousOffsets()) {
                null -> when (val tryResult = RustResult.Err<List<T>, Error>(Error.RequiresContiguous(op = "index-add").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                else -> {
                    val o1 = matchVal.first
                    val o2 = matchVal.second
                    ((src).subList(o1, o2))
                }
            }
        val dim = this.dim
        val maxIdx = l1.dims()[dim]
        val preDim = ((srcL.dims()).subList(0, dim)).iter().product<Int>()
        val srcDimSz = srcL.dims()[dim]
        val postDim = ((srcL.dims()).subList(dim + 1, (srcL.dims()).size)).iter().product<Int>()
        if (dim == 0) {
            for ((srcIdx, dstIdx) in this.ids.mapIndexed { index, item -> Pair(index, item) }) {
                if (dstIdx == maxValueIFn()) {
                    continue
                }
                val dstIdx1 = dstIdx.asUsize()
                if (dstIdx1 >= maxIdx) {
                    when (val tryResult = RustResult.Err<List<T>, Error>(Error.InvalidIndex(index = dstIdx1, op = "index-add", size = maxIdx))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                }
                val srcIdx1 = srcIdx * postDim
                val dstIdx2 = dstIdx1 * postDim
                val src2 = ((src1).subList(srcIdx1, srcIdx1 + postDim))
                val dst1 = dst.subList(dstIdx2, dstIdx2 + postDim)
                for ((d, s) in (dst1.iterMut().zip(src2.iter()))) {
                    d += s
                }
            }
        } else {
            for ((srcIdx2, dstIdx3) in this.ids.mapIndexed { index, item -> Pair(index, item) }) {
                if (dstIdx3 == maxValueIFn()) {
                    continue
                }
                val dstIdx4 = dstIdx3.asUsize()
                if (dstIdx4 >= maxIdx) {
                    when (val tryResult = RustResult.Err<List<T>, Error>(Error.InvalidIndex(index = dstIdx4, op = "index-add", size = maxIdx))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
                }
                for (preI in 0 until preDim) {
                    val preSrcI = (preI * srcDimSz + srcIdx2) * postDim
                    val preDstI = (preI * maxIdx + dstIdx4) * postDim
                    val src3 = ((src1).subList(preSrcI, preSrcI + postDim))
                    val dst2 = dst.subList(preDstI, preDstI + postDim)
                    for ((d1, s1) in (dst2.iterMut().zip(src3.iter()))) {
                        d1 += s1
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public val OP: String = "index-add"
    }
}

public class Conv1D(
    public var value: ParamsConv1D = ParamsConv1D(),
) : Map2 {
    public var field0: ParamsConv1D
        get() = value
        set(v) {
            value = v
        }

    public override fun <T : WithDType<T>> f(inp: List<T>, inpL: Layout, k: List<T>, kL: Layout, zeroTFn: () -> T, vecDotTFn: (ConstPtr, ConstPtr, MutPtr, Int) -> Unit): Result<List<T>> {
        val p = this.value
        val inp1 = ((inp).subList(inpL.startOffset(), (inp).size))
        val k1 = ((k).subList(kL.startOffset(), (k).size))
        val (inpS0, inpS1, inpS2) = when (val tryResult = dims3(inpL.stride())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val (kS0, kS1, kS2) = when (val tryResult = dims3(kL.stride())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val lOut = p.lOut()
        val dstElems = p.cOut * lOut * p.bSize
        // The output shape is [bSize, cOut, lOut]
        val dst = run { val repeatElem13 = zeroTFn(); MutableList(dstElems) { repeatElem13 } }
        // Note: Avoid making this copy if `inp` already has the appropriate layout.
        val inpCont = run { val repeatElem14 = zeroTFn(); MutableList(p.bSize * p.cIn * p.lIn) { repeatElem14 } }
        for (bIdx in 0 until p.bSize) {
            for (srcL in 0 until p.lIn) {
                for (srcCIdx in 0 until p.cIn) {
                    val inpIdx = bIdx * inpS0 + srcCIdx * inpS1 + srcL * inpS2
                    inpCont[bIdx * p.lIn * p.cIn + srcL * p.cIn + srcCIdx] = inp1[inpIdx]
                }
            }
        }
        for (offset in 0 until p.kSize) {
            (0 until p.cOut).intoParIter().forEach({ dstCIdx ->
                val dstIdx = dstCIdx * lOut
                val kCont = (0 until p.cIn).map({ cInIdx -> k1[dstCIdx * kS0 + cInIdx * kS1 + offset * kS2] }).collect<Vec>()
                for (bIdx1 in 0 until p.bSize) {
                    val dstIdx1 = dstIdx + bIdx1 * p.cOut * lOut
                    for (dstL in 0 until lOut) {
                        val dstIdx2 = dstIdx1 + dstL
                        val srcL1 = p.stride * dstL + offset * p.dilation
                        if (srcL1 < p.padding || srcL1 >= p.padding + p.lIn) {
                            continue
                        }
                        val srcL2 = srcL1 - p.padding
                        val inpCont1 = ((inpCont).subList(bIdx1 * p.lIn * p.cIn + srcL2 * p.cIn, (inpCont).size))
                        check(inpCont1.len() >= p.cIn)
                        check(kCont.len() >= p.cIn)
                        val d = zeroTFn()
                        vecDotTFn(inpCont1.asPtr(), kCont.asPtr(), d, p.cIn)
                        val dstP = dst.asPtr()
                        // Safety: dstIdx are uniques per dstCIdx which is used to parallelise
                        // the different tasks so no two threads can try to write at the same
                        // location.
                        run {
                            val ptr = mutPtrFromRustCast(dstP.add(dstIdx2))
                            (ptr).let { targetPtr -> val targetLayout = UnresolvedTypeLayout<T>(); var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += (d); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
                        }
                    }
                }
            })
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public val OP: String = "conv1d"
    }
}

public class Im2Col1D(
    public var lK: Int = 0,
    public var stride: Int = 0,
    public var dilation: Int = 0,
    public var padding: Int = 0,
) : Map1 {
    public fun lOut(l: Int): Int = (l + 2 * this.padding - this.dilation * (this.lK - 1) - 1) / this.stride + 1

    public override fun <T : WithDType<T>> f(vs: List<T>, layout: Layout): Result<List<T>> {
        val lK = this.lK
        val stride = this.stride
        val dilation = this.dilation
        val padding = this.padding
        val (b, c, l) = when (val tryResult = layout.shape().dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val lOut = this.lOut(l)
        val src = ((vs).subList(layout.startOffset(), (vs).size))
        val dst = run { val repeatElem15 = zero(); MutableList(b * lOut * c * lK) { repeatElem15 } }
        val (srcS0, srcS1, srcS2) = run {
            val s = layout.stride()
            Triple(s[0], s[1], s[2])
        }
        // Note: provide specialized kernels for the common use cases.
        // - lK = 1
        // - padding = 0
        // - stride = 1
        // - dilation = 1
        for (bIdx in 0 until b) {
            val srcIdx = bIdx * srcS0
            val dstIdx = bIdx * lOut * c * lK
            for (lIdx in 0 until lOut) {
                val dstIdx1 = dstIdx + lIdx * c * lK
                for (cIdx in 0 until c) {
                    val dstIdx2 = dstIdx1 + cIdx * lK
                    val srcIdx1 = cIdx * srcS1 + srcIdx
                    for (lKIdx in 0 until lK) {
                        val srcL = lIdx * stride + lKIdx * dilation
                        if (padding != 0 && (srcL < padding || srcL >= l + padding)) {
                            continue
                        }
                        val srcL1 = srcL - padding
                        val srcIdx2 = srcIdx1 + srcL1 * srcS2
                        val dstIdx3 = dstIdx2 + lKIdx
                        dst[dstIdx3] = src[srcIdx2]
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<Im2Col1D> =
            object : TypeLayout<Im2Col1D> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 16L
                override fun readNative(addr: Long): Im2Col1D =
                    Im2Col1D(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 4L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 8L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 12L),
                    )
                override fun writeNative(addr: Long, value: Im2Col1D) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.lK)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 4L, value.stride)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 8L, value.dilation)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 12L, value.padding)
                }
                override fun readBytes(buf: ByteArray, offset: Int): Im2Col1D =
                    Im2Col1D(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 12),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: Im2Col1D) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.lK)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 4, value.stride)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 8, value.dilation)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 12, value.padding)
                }
            }
    }
}

public class Im2Col(
    public var hK: Int = 0,
    public var wK: Int = 0,
    public var stride: Int = 0,
    public var dilation: Int = 0,
    public var padding: Int = 0,
) : Map1 {
    public fun hwOut(h: Int, w: Int): Pair<Int, Int> {
        val hOut = (h + 2 * this.padding - this.dilation * (this.hK - 1) - 1) / this.stride + 1
        val wOut = (w + 2 * this.padding - this.dilation * (this.wK - 1) - 1) / this.stride + 1
        return Pair(hOut, wOut)
    }

    public override fun <T : WithDType<T>> f(vs: List<T>, layout: Layout): Result<List<T>> {
        val hK = this.hK
        val wK = this.wK
        val stride = this.stride
        val dilation = this.dilation
        val padding = this.padding
        val (b, c, h, w) = when (val tryResult = layout.shape().dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val (hOut, wOut) = this.hwOut(h, w)
        val src = ((vs).subList(layout.startOffset(), (vs).size))
        val dst = run { val repeatElem16 = zero(); MutableList(b * hOut * wOut * c * hK * wK) { repeatElem16 } }
        val (srcS0, srcS1, srcS2, srcS3) = run {
            val s = layout.stride()
            listOf(s[0], s[1], s[2], s[3])
        }
        // Note: provide specialized kernels for the common use cases.
        // - hK = wK = 1
        // - padding = 0
        // - stride = 1
        // - dilation = 1
        for (bIdx in 0 until b) {
            val srcIdx = bIdx * srcS0
            val dstIdx = bIdx * hOut * wOut * c * hK * wK
            for (hIdx in 0 until hOut) {
                val dstIdx1 = dstIdx + hIdx * wOut * c * hK * wK
                for (wIdx in 0 until wOut) {
                    val dstIdx2 = dstIdx1 + wIdx * c * hK * wK
                    for (cIdx in 0 until c) {
                        val dstIdx3 = dstIdx2 + cIdx * hK * wK
                        val srcIdx1 = cIdx * srcS1 + srcIdx
                        for (hKIdx in 0 until hK) {
                            val srcH = hIdx * stride + hKIdx * dilation
                            if (padding != 0 && (srcH < padding || srcH >= h + padding)) {
                                continue
                            }
                            val srcH1 = srcH - padding
                            val srcIdx2 = srcIdx1 + srcH1 * srcS2
                            val dstIdx4 = dstIdx3 + hKIdx * wK
                            for (wKIdx in 0 until wK) {
                                val srcW = wIdx * stride + wKIdx * dilation
                                if (padding != 0 && (srcW < padding || srcW >= w + padding)) {
                                    continue
                                }
                                val srcW1 = srcW - padding
                                val srcIdx3 = srcIdx2 + srcW1 * srcS3
                                val dstIdx5 = dstIdx4 + wKIdx
                                dst[dstIdx5] = src[srcIdx3]
                            }
                        }
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<Im2Col> =
            object : TypeLayout<Im2Col> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 20L
                override fun readNative(addr: Long): Im2Col =
                    Im2Col(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 4L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 8L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 12L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 16L),
                    )
                override fun writeNative(addr: Long, value: Im2Col) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.hK)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 4L, value.wK)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 8L, value.stride)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 12L, value.dilation)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 16L, value.padding)
                }
                override fun readBytes(buf: ByteArray, offset: Int): Im2Col =
                    Im2Col(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 12),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 16),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: Im2Col) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.hK)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 4, value.wK)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 8, value.stride)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 12, value.dilation)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 16, value.padding)
                }
            }
    }
}

public class Col2Im1D(
    public var stride: Int = 0,
) : Map1 {
    public override fun <T : WithDType<T>> f(col: List<T>, l: Layout): Result<List<T>> {
        val (bSize, lIn, cOut, kSize) = when (val tryResult = l.shape().dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val stride = this.stride
        val lOut = (lIn - 1) * stride + kSize
        val im = run { val repeatElem17 = zero(); MutableList(bSize * cOut * lOut) { repeatElem17 } }
        val (dstS0, dstS1) = Pair(cOut * lOut, lOut)
        val (srcS0, srcS1, srcS2) = Triple(cOut * kSize * lIn, cOut * kSize, kSize)
        for (lInI in 0 until lIn) {
            for (kI in 0 until kSize) {
                val lOutI = lInI * stride + kI
                for (bI in 0 until bSize) {
                    for (cI in 0 until cOut) {
                        val dstIdx = bI * dstS0 + cI * dstS1 + lOutI
                        val srcIdx = bI * srcS0 + lInI * srcS1 + cI * srcS2 + kI
                        im[dstIdx] += col[srcIdx]
                    }
                }
            }
        }
        return RustResult.Ok<List<T>, Error>(im)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<Col2Im1D> =
            object : TypeLayout<Col2Im1D> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 4L
                override fun readNative(addr: Long): Col2Im1D =
                    Col2Im1D(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: Col2Im1D) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.stride)
                }
                override fun readBytes(buf: ByteArray, offset: Int): Col2Im1D =
                    Col2Im1D(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: Col2Im1D) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.stride)
                }
            }
    }
}

public class ConvTranspose1D(
    public var value: ParamsConvTranspose1D = ParamsConvTranspose1D(),
) : Map2 {
    public var field0: ParamsConvTranspose1D
        get() = value
        set(v) {
            value = v
        }

    public override fun <T : WithDType<T>> f(inp: List<T>, inpL: Layout, k: List<T>, kL: Layout, zeroTFn: () -> T, vecDotTFn: (ConstPtr, ConstPtr, MutPtr, Int) -> Unit): Result<List<T>> {
        val p = this.value
        val inp1 = ((inp).subList(inpL.startOffset(), (inp).size))
        val k1 = ((k).subList(kL.startOffset(), (k).size))
        val (inpS0, inpS1, inpS2) = when (val tryResult = dims3(inpL.stride())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val (kS0, kS1, kS2) = when (val tryResult = dims3(kL.stride())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val lOut = p.lOut()
        // Output shape: [bSize, cOut, lOut].
        val dstElems = p.cOut * lOut * p.bSize
        val dst = run { val repeatElem18 = zeroTFn(); MutableList(dstElems) { repeatElem18 } }
        val dstS0 = p.cOut * lOut
        val dstS1 = lOut
        val dstS2 = 1
        // Note: Avoid making this copy if `inp` already has the appropriate layout.
        val inpCont = run { val repeatElem19 = zeroTFn(); MutableList(p.bSize * p.cIn * p.lIn) { repeatElem19 } }
        val contS0 = p.lIn * p.cIn
        val contS1 = p.cIn
        for (bIdx in 0 until p.bSize) {
            for (lIdx in 0 until p.lIn) {
                for (cIdx in 0 until p.cIn) {
                    val srcIdx = bIdx * inpS0 + cIdx * inpS1 + lIdx * inpS2
                    val dstIdx = bIdx * contS0 + lIdx * contS1 + cIdx
                    inpCont[dstIdx] = inp1[srcIdx]
                }
            }
        }
        for (kIdx in 0 until p.kSize) {
            (0 until p.cOut).intoParIter().forEach({ dstCIdx ->
                val kCont = (0 until p.cIn).map({ cInIdx -> k1[cInIdx * kS0 + dstCIdx * kS1 + kIdx * kS2] }).collect<Vec>()
                for (bIdx1 in 0 until p.bSize) {
                    for (lIdx1 in 0 until p.lIn) {
                        val outIdx = lIdx1 * p.stride + kIdx * p.dilation
                        if (outIdx < p.padding) {
                            continue
                        }
                        val outIdx1 = outIdx - p.padding
                        if (outIdx1 < lOut) {
                            val inpCont1 = ((inpCont).subList(bIdx1 * contS0 + lIdx1 * contS1, (inpCont).size))
                            val dstIdx1 = bIdx1 * dstS0 + outIdx1 * dstS2 + dstCIdx * dstS1
                            val d = zeroTFn()
                            vecDotTFn(inpCont1.asPtr(), kCont.asPtr(), d, p.cIn)
                            val dstP = dst.asPtr()
                            // Safety: dstIdx are uniques per dstCIdx which is used to
                            // parallelise the different tasks so no two threads can try to
                            // write at the same location.
                            run {
                                val ptr = mutPtrFromRustCast(dstP.add(dstIdx1))
                                (ptr).let { targetPtr -> val targetLayout = UnresolvedTypeLayout<T>(); var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += (d); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
                            }
                        }
                    }
                }
            })
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public val OP: String = "conv_transpose1d"
    }
}

public class ConvTranspose2D(
    public var value: ParamsConvTranspose2D = ParamsConvTranspose2D(),
) : Map2 {
    public var field0: ParamsConvTranspose2D
        get() = value
        set(v) {
            value = v
        }

    public override fun <T : WithDType<T>> f(inp: List<T>, inpL: Layout, k: List<T>, kL: Layout, zeroTFn: () -> T, vecDotTFn: (ConstPtr, ConstPtr, MutPtr, Int) -> Unit): Result<List<T>> {
        val p = this.value
        val inp1 = ((inp).subList(inpL.startOffset(), (inp).size))
        val (inpS0, inpS1, inpS2, inpS3) = when (val tryResult = dims4(inpL.stride())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val k1 = ((k).subList(kL.startOffset(), (k).size))
        val (kS0, kS1, kS2, kS3) = when (val tryResult = dims4(kL.stride())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val (outH, outW) = Pair(p.outH(), p.outW())
        // Output shape: [bSize, cOut, outH, outW].
        val dst = run { val repeatElem20 = zeroTFn(); MutableList(p.bSize * p.cOut * outH * outW) { repeatElem20 } }
        val dstS0 = p.cOut * outH * outW
        val dstS1 = outH * outW
        val dstS2 = outW
        val dstS3 = 1
        // Note: Avoid making this copy if `inp` already has the appropriate layout.
        val inpCont = run { val repeatElem21 = zeroTFn(); MutableList(p.bSize * p.cIn * p.iH * p.iW) { repeatElem21 } }
        val contS0 = p.iH * p.iW * p.cIn
        val contS1 = p.iW * p.cIn
        val contS2 = p.cIn
        for (bIdx in 0 until p.bSize) {
            for (hIdx in 0 until p.iH) {
                for (wIdx in 0 until p.iW) {
                    for (cIdx in 0 until p.cIn) {
                        val srcIdx = bIdx * inpS0 + cIdx * inpS1 + hIdx * inpS2 + wIdx * inpS3
                        val dstIdx = bIdx * contS0 + hIdx * contS1 + wIdx * contS2 + cIdx
                        inpCont[dstIdx] = inp1[srcIdx]
                    }
                }
            }
        }
        for (kY in 0 until p.kH) {
            for (kX in 0 until p.kW) {
                (0 until p.cOut).intoParIter().forEach({ dstCIdx ->
                    val kCont =
                        (0 until p.cIn).map({ cInIdx ->
                            k1[cInIdx * kS0 + dstCIdx * kS1 + kY * kS2 + kX * kS3]
                        }).collect<Vec>()
                    for (bIdx1 in 0 until p.bSize) {
                        for (inpY in 0 until p.iH) {
                            for (inpX in 0 until p.iW) {
                                val outX = inpX * p.stride + kX * p.dilation
                                val outY = inpY * p.stride + kY * p.dilation
                                if (outX < p.padding || outY < p.padding) {
                                    continue
                                }
                                val outX1 = outX - p.padding
                                val outY1 = outY - p.padding
                                if (outX1 < outW && outY1 < outH) {
                                    val inpCont1 = ((inpCont).subList(bIdx1 * contS0 + inpY * contS1 + inpX * contS2, (inpCont).size))
                                    val dstIdx1 = bIdx1 * dstS0 + outY1 * dstS2 + outX1 * dstS3 + dstCIdx * dstS1
                                    val d = zeroTFn()
                                    vecDotTFn(inpCont1.asPtr(), kCont.asPtr(), d, p.cIn)
                                    val dstP = dst.asPtr()
                                    // Safety: dstIdx are uniques per dstCIdx which is used to
                                    // parallelise the different tasks so no two threads can try to
                                    // write at the same location.
                                    run {
                                        val ptr = mutPtrFromRustCast(dstP.add(dstIdx1))
                                        (ptr).let { targetPtr -> val targetLayout = UnresolvedTypeLayout<T>(); var currentValue = targetLayout.readNative(targetPtr.rawAddress); currentValue += (d); targetLayout.writeNative(targetPtr.rawAddress, currentValue) }
                                    }
                                }
                            }
                        }
                    }
                })
            }
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public val OP: String = "conv_transpose2d"
    }
}

public class MatMul(
    public var value: List<Any?> = emptyList(),
) : Map2 {
    public var field0: List<Any?>
        get() = value
        set(v) {
            value = v
        }

    public fun stridingError(lhsL: Layout, rhsL: Layout, msg: String): Error = Error.MatMulUnexpectedStriding(MatMulUnexpectedStriding(lhsL = lhsL.clone(), rhsL = rhsL.clone(), bmnk = this.value, msg = msg)).bt()

    public fun abSkip(lhsL: Layout, rhsL: Layout): Result<Pair<Int, Int>> {
        val lhsStride = lhsL.stride()
        val rhsStride = rhsL.stride()
        val rank = lhsStride.len()
        val (b, m, n, k) = this.value
        val aSkip: Int =
            run {
                val matchVal = ((lhsStride).subList(0, rank - 2))
                when {
                    matchVal.size == 2 && matchVal[0] == matchVal[1] * lhsL.dims()[1] -> {
                        val s1 = matchVal[0]
                        val stride = matchVal[1]
                        stride
                    }
                    matchVal.size == 2 && lhsL.dims()[0] == 1 -> {
                        val stride1 = matchVal[1]
                        stride1
                    }
                    matchVal.size == 2 && lhsL.dims()[1] == 1 -> {
                        val stride2 = matchVal[0]
                        stride2
                    }
                    matchVal.size == 1 -> {
                        val stride3 = matchVal[0]
                        stride3
                    }
                    matchVal.isEmpty() -> m * k
                    else -> when (val tryResult = RustResult.Err<Pair<Int, Int>, Error>(this.stridingError(lhsL, rhsL, "non-contiguous lhs"))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Int, Int>, Error>(tryResult.errValue()) }
                }
            }
        val bSkip: Int =
            run {
                val matchVal1 = ((rhsStride).subList(0, rank - 2))
                when {
                    matchVal1.size == 2 && matchVal1[0] == matchVal1[1] * rhsL.dims()[1] -> {
                        val s11 = matchVal1[0]
                        val stride4 = matchVal1[1]
                        stride4
                    }
                    matchVal1.size == 2 && rhsL.dims()[0] == 1 -> {
                        val stride5 = matchVal1[1]
                        stride5
                    }
                    matchVal1.size == 2 && rhsL.dims()[1] == 1 -> {
                        val stride6 = matchVal1[0]
                        stride6
                    }
                    matchVal1.size == 1 -> {
                        val stride7 = matchVal1[0]
                        stride7
                    }
                    matchVal1.isEmpty() -> n * k
                    else -> when (val tryResult = RustResult.Err<Pair<Int, Int>, Error>(this.stridingError(lhsL, rhsL, "non-contiguous rhs"))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Int, Int>, Error>(tryResult.errValue()) }
                }
            }
        return RustResult.Ok<Pair<Int, Int>, Error>(Pair(aSkip, bSkip))
    }

    public override fun <T> f(lhs: List<T>, lhsL: Layout, rhs: List<T>, rhsL: Layout, zeroTFn: () -> T, oneTFn: () -> T): Result<List<T>> where T : WithDType<T>, T : Num {
        when (T.DTYPE) {
            DType.F16, DType.F32, DType.F64 -> {}
            else -> when (val tryResult = RustResult.Err<List<T>, Error>(Error.UnsupportedDTypeForOp(T.DTYPE, "matmul").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        }
        val (b, m, n, k) = this.value
        val lhs1 = ((lhs).subList(lhsL.startOffset(), (lhs).size))
        val rhs1 = ((rhs).subList(rhsL.startOffset(), (rhs).size))
        val lhsStride = lhsL.stride()
        val rhsStride = rhsL.stride()
        val rank = lhsStride.len()
        val lhsCs = lhsStride[rank - 1]
        val lhsRs = lhsStride[rank - 2]
        val rhsCs = rhsStride[rank - 1]
        val rhsRs = rhsStride[rank - 2]
        val (aSkip, bSkip) = when (val tryResult = this.abSkip(lhsL, rhsL)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<T>, Error>(tryResult.errValue()) }
        val cSkip: Int = m * n
        val dstShape: Shape = Pair(m, n).into()
        val dstStrides = dstShape.strideContiguous()
        val dstRs = dstStrides[0]
        val dstCs = dstStrides[1]
        val dst = run { val repeatElem22 = zeroTFn(); MutableList((b * m * n).toInt()) { repeatElem22 } }
        val numThreads = getNumThreads()
        val parallelism =
            if (numThreads > 1) {
                Parallelism.Rayon(numThreads)
            } else {
                Parallelism.None
            }
        val (b1, m1, n1, k1) =
            if (bSkip == 0 && aSkip == m * k) {
                // A batch-invariant rhs lets the batches of lhs stack into the rows of a single
                // (b * m, k) matrix, which the destination already matches row for row.
                // aSkip and cSkip should be updated but step is always 0 so
                // it wouldn't matter.
                listOf(1, b * m, n, k)
            } else {
                // There is deliberately no mirrored fold for a batch-invariant lhs. Stacking the
                // batches of rhs into the columns of a (k, b * n) matrix would need those columns
                // to be adjacent, but rhs is batch-major, and the destination rows would still be
                // n apart while each merged row is b * n wide. Both make the merged gemm write
                // over itself, so a stride-zero batch on lhs goes through the loop below.
                listOf(b, m, n, k)
            }
        for (step in 0 until b1) {
            val lhsP = ((lhs1).subList(step * aSkip, (lhs1).size))
            val rhsP = ((rhs1).subList(step * bSkip, (rhs1).size))
            val dstP = dst.subList(step * cSkip, dst.size)
            gemm(m1, n1, k1, dstP.asMutPtr(), dstCs.toInt(), dstRs.toInt(), false, lhsP.asPtr(), lhsCs.toInt(), lhsRs.toInt(), rhsP.asPtr(), rhsCs.toInt(), rhsRs.toInt(), zeroTFn(), oneTFn(), false, false, false, parallelism)
        }
        return RustResult.Ok<List<T>, Error>(dst)
    }

    public companion object {
        public val OP: String = "mat_mul"
    }
}
