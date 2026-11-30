// port-lint: source cuda_backend/utils.rs
package io.github.kotlinmania.candle.cudabackend.utils

import io.github.kotlinmania.candle.cudabackend.CudaStorageSlice
import io.github.kotlinmania.candle.cudabackend.device.CudaDevice
import io.github.kotlinmania.candle.cudabackend.error.CudaError
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.cudarc.driver.CudaSlice
import io.github.kotlinmania.cudarc.driver.DeviceRepr
import io.github.kotlinmania.cudarc.driver.ValidAsZeroBits
import io.github.kotlinmania.rustlang.core.F16
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public typealias S = CudaStorageSlice

public interface Map1 {
    public fun <T> f(src: CudaSlice<T>, dev: CudaDevice, layout: Layout): Result<CudaSlice<T>> where T : DeviceRepr, T : WithDType<T>, T : ValidAsZeroBits

    public fun map(s: S, d: CudaDevice, l: Layout): Result<S> {
        val out =
            when (s) {
                is S.U8 -> {
                    val (s1) = s
                    CudaStorageSlice.u8(when (val tryResult = this.f(s1, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.U32 -> {
                    val (s2) = s
                    CudaStorageSlice.u32(when (val tryResult = this.f(s2, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.I16 -> {
                    val (s3) = s
                    CudaStorageSlice.i16(when (val tryResult = this.f(s3, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.I32 -> {
                    val (s4) = s
                    CudaStorageSlice.i32(when (val tryResult = this.f(s4, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.I64 -> {
                    val (s5) = s
                    CudaStorageSlice.i64(when (val tryResult = this.f(s5, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.Bf16 -> {
                    val (s6) = s
                    CudaStorageSlice.bf16(when (val tryResult = this.f(s6, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.F16 -> {
                    val (s7) = s
                    CudaStorageSlice.f16(when (val tryResult = this.f(s7, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.F32 -> {
                    val (s8) = s
                    CudaStorageSlice.f32(when (val tryResult = this.f(s8, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.F64 -> {
                    val (s9) = s
                    CudaStorageSlice.f64(when (val tryResult = this.f(s9, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.F8e4m3 -> {
                    val (s10) = s
                    CudaStorageSlice.f8e4m3(when (val tryResult = this.f(s10, d, l)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
                }
                is S.F4 -> {
                    return RustResult.Err(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
                is S.F6e2m3 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
                is S.F6e3m2 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
                is S.F8e8m0 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
            }
        return RustResult.Ok<S, Error>(out)
    }
}

public interface Map2 {
    public fun <T> f(src1: CudaSlice<T>, layout1: Layout, src2: CudaSlice<T>, layout2: Layout, dev: CudaDevice): Result<CudaSlice<T>> where T : DeviceRepr, T : WithDType<T>, T : ValidAsZeroBits

    public fun map(s1: S, l1: Layout, s2: S, l2: Layout, d: CudaDevice): Result<S> {
        val out =
            run {
                val matchVal = Pair(s1, s2)
                when {
                    matchVal.first is S.U8 && matchVal.second is S.U8 -> {
                        val (s11) = matchVal.first as S.U8
                        val (s21) = matchVal.second as S.U8
                        CudaStorageSlice.u8(when (val tryResult = this.f(s11, l1, s21, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.U32 && matchVal.second is S.U32 -> {
                        val (s12) = matchVal.first as S.U32
                        val (s22) = matchVal.second as S.U32
                        CudaStorageSlice.u32(when (val tryResult = this.f(s12, l1, s22, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.I16 && matchVal.second is S.I16 -> {
                        val (s13) = matchVal.first as S.I16
                        val (s23) = matchVal.second as S.I16
                        CudaStorageSlice.i16(when (val tryResult = this.f(s13, l1, s23, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.I32 && matchVal.second is S.I32 -> {
                        val (s14) = matchVal.first as S.I32
                        val (s24) = matchVal.second as S.I32
                        CudaStorageSlice.i32(when (val tryResult = this.f(s14, l1, s24, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.I64 && matchVal.second is S.I64 -> {
                        val (s15) = matchVal.first as S.I64
                        val (s25) = matchVal.second as S.I64
                        CudaStorageSlice.i64(when (val tryResult = this.f(s15, l1, s25, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.Bf16 && matchVal.second is S.Bf16 -> {
                        val (s16) = matchVal.first as S.Bf16
                        val (s26) = matchVal.second as S.Bf16
                        CudaStorageSlice.bf16(when (val tryResult = this.f(s16, l1, s26, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F16 && matchVal.second is S.F16 -> {
                        val (s17) = matchVal.first as S.F16
                        val (s27) = matchVal.second as S.F16
                        CudaStorageSlice.f16(when (val tryResult = this.f(s17, l1, s27, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F32 && matchVal.second is S.F32 -> {
                        val (s18) = matchVal.first as S.F32
                        val (s28) = matchVal.second as S.F32
                        CudaStorageSlice.f32(when (val tryResult = this.f(s18, l1, s28, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F64 && matchVal.second is S.F64 -> {
                        val (s19) = matchVal.first as S.F64
                        val (s29) = matchVal.second as S.F64
                        CudaStorageSlice.f64(when (val tryResult = this.f(s19, l1, s29, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F8e4m3 && matchVal.second is S.F8e4m3 -> {
                        val (s110) = matchVal.first as S.F8e4m3
                        val (s210) = matchVal.second as S.F8e4m3
                        CudaStorageSlice.f8e4m3(when (val tryResult = this.f(s110, l1, s210, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    else -> when (val tryResult = RustResult.Err<S, Error>(CudaError.InternalError("dtype mismatch in binary op"))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
            }
        return RustResult.Ok<S, Error>(out)
    }
}

public interface Map3 {
    public fun <T> f(src1: CudaSlice<T>, layout1: Layout, src2: CudaSlice<T>, layout2: Layout, src3: CudaSlice<T>, layout3: Layout, dev: CudaDevice): Result<CudaSlice<T>> where T : DeviceRepr, T : WithDType<T>, T : ValidAsZeroBits

    public fun map(s1: S, l1: Layout, s2: S, l2: Layout, s3: S, l3: Layout, d: CudaDevice): Result<S> {
        val out =
            run {
                val matchVal = Triple(s1, s2, s3)
                when {
                    matchVal.first is S.U8 && matchVal.second is S.U8 && matchVal.third is S.U8 -> {
                        val (s11) = matchVal.first as S.U8
                        val (s21) = matchVal.second as S.U8
                        val (s31) = matchVal.third as S.U8
                        CudaStorageSlice.u8(when (val tryResult = this.f(s11, l1, s21, l2, s31, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.U32 && matchVal.second is S.U32 && matchVal.third is S.U32 -> {
                        val (s12) = matchVal.first as S.U32
                        val (s22) = matchVal.second as S.U32
                        val (s32) = matchVal.third as S.U32
                        CudaStorageSlice.u32(when (val tryResult = this.f(s12, l1, s22, l2, s32, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.I64 && matchVal.second is S.I64 && matchVal.third is S.I64 -> {
                        val (s13) = matchVal.first as S.I64
                        val (s23) = matchVal.second as S.I64
                        val (s33) = matchVal.third as S.I64
                        CudaStorageSlice.i64(when (val tryResult = this.f(s13, l1, s23, l2, s33, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.Bf16 && matchVal.second is S.Bf16 && matchVal.third is S.Bf16 -> {
                        val (s14) = matchVal.first as S.Bf16
                        val (s24) = matchVal.second as S.Bf16
                        val (s34) = matchVal.third as S.Bf16
                        CudaStorageSlice.bf16(when (val tryResult = this.f(s14, l1, s24, l2, s34, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F16 && matchVal.second is S.F16 && matchVal.third is S.F16 -> {
                        val (s15) = matchVal.first as S.F16
                        val (s25) = matchVal.second as S.F16
                        val (s35) = matchVal.third as S.F16
                        CudaStorageSlice.f16(when (val tryResult = this.f(s15, l1, s25, l2, s35, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F32 && matchVal.second is S.F32 && matchVal.third is S.F32 -> {
                        val (s16) = matchVal.first as S.F32
                        val (s26) = matchVal.second as S.F32
                        val (s36) = matchVal.third as S.F32
                        CudaStorageSlice.f32(when (val tryResult = this.f(s16, l1, s26, l2, s36, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F64 && matchVal.second is S.F64 && matchVal.third is S.F64 -> {
                        val (s17) = matchVal.first as S.F64
                        val (s27) = matchVal.second as S.F64
                        val (s37) = matchVal.third as S.F64
                        CudaStorageSlice.f64(when (val tryResult = this.f(s17, l1, s27, l2, s37, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    matchVal.first is S.F8e4m3 && matchVal.second is S.F8e4m3 && matchVal.third is S.F8e4m3 -> {
                        val (s18) = matchVal.first as S.F8e4m3
                        val (s28) = matchVal.second as S.F8e4m3
                        val (s38) = matchVal.third as S.F8e4m3
                        CudaStorageSlice.f8e4m3(when (val tryResult = this.f(s18, l1, s28, l2, s38, l3, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) })
                    }
                    else -> when (val tryResult = RustResult.Err<S, Error>(CudaError.InternalError("dtype mismatch in ternary op"))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
            }
        return RustResult.Ok<S, Error>(out)
    }
}

public interface Map2InPlace {
    public fun <T> f(dst: CudaSlice<T>, dstL: Layout, src: CudaSlice<T>, srcL: Layout, dev: CudaDevice): Result<Unit> where T : DeviceRepr, T : WithDType<T>, T : ValidAsZeroBits

    public fun map(dst: S, dstL: Layout, src: S, srcL: Layout, d: CudaDevice): Result<Unit> {
        return run {
            val matchVal = Pair(dst, src)
            when {
                matchVal.first is S.U8 && matchVal.second is S.U8 -> {
                    val (dst1) = matchVal.first as S.U8
                    val (src1) = matchVal.second as S.U8
                    this.f(dst1, dstL, src1, srcL, d)
                }
                matchVal.first is S.U32 && matchVal.second is S.U32 -> {
                    val (dst2) = matchVal.first as S.U32
                    val (src2) = matchVal.second as S.U32
                    this.f(dst2, dstL, src2, srcL, d)
                }
                matchVal.first is S.I16 && matchVal.second is S.I16 -> {
                    val (dst3) = matchVal.first as S.I16
                    val (src3) = matchVal.second as S.I16
                    this.f(dst3, dstL, src3, srcL, d)
                }
                matchVal.first is S.I32 && matchVal.second is S.I32 -> {
                    val (dst4) = matchVal.first as S.I32
                    val (src4) = matchVal.second as S.I32
                    this.f(dst4, dstL, src4, srcL, d)
                }
                matchVal.first is S.I64 && matchVal.second is S.I64 -> {
                    val (dst5) = matchVal.first as S.I64
                    val (src5) = matchVal.second as S.I64
                    this.f(dst5, dstL, src5, srcL, d)
                }
                matchVal.first is S.Bf16 && matchVal.second is S.Bf16 -> {
                    val (dst6) = matchVal.first as S.Bf16
                    val (src6) = matchVal.second as S.Bf16
                    this.f(dst6, dstL, src6, srcL, d)
                }
                matchVal.first is S.F16 && matchVal.second is S.F16 -> {
                    val (dst7) = matchVal.first as S.F16
                    val (src7) = matchVal.second as S.F16
                    this.f(dst7, dstL, src7, srcL, d)
                }
                matchVal.first is S.F32 && matchVal.second is S.F32 -> {
                    val (dst8) = matchVal.first as S.F32
                    val (src8) = matchVal.second as S.F32
                    this.f(dst8, dstL, src8, srcL, d)
                }
                matchVal.first is S.F64 && matchVal.second is S.F64 -> {
                    val (dst9) = matchVal.first as S.F64
                    val (src9) = matchVal.second as S.F64
                    this.f(dst9, dstL, src9, srcL, d)
                }
                matchVal.first is S.F8e4m3 && matchVal.second is S.F8e4m3 -> {
                    val (dst10) = matchVal.first as S.F8e4m3
                    val (src10) = matchVal.second as S.F8e4m3
                    this.f(dst10, dstL, src10, srcL, d)
                }
                else -> when (val tryResult = RustResult.Err<Unit, Error>(CudaError.InternalError("dtype mismatch in binary op"))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
    }
}

public interface Map1Any {
    public fun <T> f(src: CudaSlice<T>, dev: CudaDevice, layout: Layout, wrap: (CudaSlice<T>) -> S): Result<S> where T : DeviceRepr, T : WithDType<T>, T : ValidAsZeroBits

    public fun map(s: S, d: CudaDevice, l: Layout): Result<S> {
        val out =
            when (s) {
                is S.U8 -> {
                    val (s1) = s
                    when (val tryResult = this.f(s1, d, l, CudaStorageSlice.U8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.U32 -> {
                    val (s2) = s
                    when (val tryResult = this.f(s2, d, l, CudaStorageSlice.U32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.I16 -> {
                    val (s3) = s
                    when (val tryResult = this.f(s3, d, l, CudaStorageSlice.I16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.I32 -> {
                    val (s4) = s
                    when (val tryResult = this.f(s4, d, l, CudaStorageSlice.I32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.I64 -> {
                    val (s5) = s
                    when (val tryResult = this.f(s5, d, l, CudaStorageSlice.I64)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.Bf16 -> {
                    val (s6) = s
                    when (val tryResult = this.f(s6, d, l, CudaStorageSlice.BF16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.F16 -> {
                    val (s7) = s
                    when (val tryResult = this.f(s7, d, l, CudaStorageSlice.F16)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.F32 -> {
                    val (s8) = s
                    when (val tryResult = this.f(s8, d, l, CudaStorageSlice.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.F64 -> {
                    val (s9) = s
                    when (val tryResult = this.f(s9, d, l, CudaStorageSlice.F64)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.F8e4m3 -> {
                    val (s10) = s
                    when (val tryResult = this.f(s10, d, l, CudaStorageSlice.F8E4M3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
                is S.F4 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
                is S.F6e2m3 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
                is S.F6e3m2 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
                is S.F8e8m0 -> {
                    return RustResult.Err<S, Error>(Error.Msg("Map1 does not uspport this dtype.".into()).bt())
                }
            }
        return RustResult.Ok<S, Error>(out)
    }
}

public interface Map2Any {
    public fun <T> f(src1: CudaSlice<T>, layout1: Layout, src2: CudaSlice<T>, layout2: Layout, dev: CudaDevice): Result<S> where T : DeviceRepr, T : WithDType<T>, T : ValidAsZeroBits

    public fun map(s1: S, l1: Layout, s2: S, l2: Layout, d: CudaDevice): Result<S> {
        val out =
            run {
                val matchVal = Pair(s1, s2)
                when {
                    matchVal.first is S.U8 && matchVal.second is S.U8 -> {
                        val (s11) = matchVal.first as S.U8
                        val (s21) = matchVal.second as S.U8
                        when (val tryResult = this.f(s11, l1, s21, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.U32 && matchVal.second is S.U32 -> {
                        val (s12) = matchVal.first as S.U32
                        val (s22) = matchVal.second as S.U32
                        when (val tryResult = this.f(s12, l1, s22, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.I64 && matchVal.second is S.I64 -> {
                        val (s13) = matchVal.first as S.I64
                        val (s23) = matchVal.second as S.I64
                        when (val tryResult = this.f(s13, l1, s23, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.Bf16 && matchVal.second is S.Bf16 -> {
                        val (s14) = matchVal.first as S.Bf16
                        val (s24) = matchVal.second as S.Bf16
                        when (val tryResult = this.f(s14, l1, s24, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.F16 && matchVal.second is S.F16 -> {
                        val (s15) = matchVal.first as S.F16
                        val (s25) = matchVal.second as S.F16
                        when (val tryResult = this.f(s15, l1, s25, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.F32 && matchVal.second is S.F32 -> {
                        val (s16) = matchVal.first as S.F32
                        val (s26) = matchVal.second as S.F32
                        when (val tryResult = this.f(s16, l1, s26, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.F64 && matchVal.second is S.F64 -> {
                        val (s17) = matchVal.first as S.F64
                        val (s27) = matchVal.second as S.F64
                        when (val tryResult = this.f(s17, l1, s27, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    matchVal.first is S.F8e4m3 && matchVal.second is S.F8e4m3 -> {
                        val (s18) = matchVal.first as S.F8e4m3
                        val (s28) = matchVal.second as S.F8e4m3
                        when (val tryResult = this.f(s18, l1, s28, l2, d)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                    }
                    else -> when (val tryResult = RustResult.Err<S, Error>(CudaError.InternalError("dtype mismatch in binary op")).w()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<S, Error>(tryResult.errValue()) }
                }
            }
        return RustResult.Ok<S, Error>(out)
    }
}
