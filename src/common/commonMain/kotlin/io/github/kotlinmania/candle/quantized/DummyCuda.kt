// port-lint: source quantized/dummy_cuda.rs
package io.github.kotlinmania.candle.quantized

import io.github.kotlinmania.candle.cpubackend.CpuStorage
import io.github.kotlinmania.candle.dummycudabackend.CudaDevice
import io.github.kotlinmania.candle.dummycudabackend.CudaStorage
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.quantized.kquants.GgmlType
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public data class QCudaStorage(
    public var dtype: GgmlDType = GgmlDType.entries.first(),
    public var device: CudaDevice = CudaDevice(),
) {
    public fun dequantize(elemCount: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public fun dequantizeF16(elemCount: Int): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public fun quantize(src: CudaStorage): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public fun quantizeImatrix(src: CudaStorage, imatrixWeights: List<Float>, nPerRow: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public fun quantizeImatrixOnto(src: CpuStorage, imatrixWeights: List<Float>, nPerRow: Int): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public fun quantizeOnto(src: CpuStorage): Result<Unit> = RustResult.Err<Unit, Error>(Error.NotCompiledWithCudaSupport)

    public fun devicePtr(): Result<ConstPtr> = RustResult.Err<ConstPtr, Error>(Error.NotCompiledWithCudaSupport)

    public fun storageSizeInBytes(): Int = 0

    public fun embedding(rows: Int, hidden: Int, ids: CudaStorage, idsL: Layout): Result<CudaStorage> = RustResult.Err<CudaStorage, Error>(Error.NotCompiledWithCudaSupport)

    public fun fwd(selfShape: Shape, storage: CudaStorage, layout: Layout): Result<Pair<CudaStorage, Shape>> = RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.NotCompiledWithCudaSupport)

    public fun data(): Result<List<UByte>> = RustResult.Err<List<UByte>, Error>(Error.NotCompiledWithCudaSupport)

    public fun indexedMoeForward(arg0: Shape, arg1: CudaStorage, arg2: Layout, arg3: CudaStorage, arg4: Layout): Result<Pair<CudaStorage, Shape>> = RustResult.Err<Pair<CudaStorage, Shape>, Error>(Error.NotCompiledWithCudaSupport)

    public companion object {
        public fun zeros(arg0: CudaDevice, arg1: Int, arg2: GgmlDType): Result<QCudaStorage> = RustResult.Err(Error.NotCompiledWithCudaSupport)
    }
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> loadQuantized(device: CudaDevice, data: List<T>): Result<QStorage> = RustResult.Err<QStorage, Error>(Error.NotCompiledWithCudaSupport)
