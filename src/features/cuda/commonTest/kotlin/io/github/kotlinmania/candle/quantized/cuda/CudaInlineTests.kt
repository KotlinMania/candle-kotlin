// port-lint: tests quantized/cuda.rs
package io.github.kotlinmania.candle.quantized.cuda

import io.github.kotlinmania.candle.cudabackend.CudaStorage
import io.github.kotlinmania.candle.dummycudabackend.CudaDevice
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public class CudaInlineTests {
    @kotlin.test.Test
    public fun cudaQuantizeQ81(): Result<Unit> {
        val dev = when (val tryResult = CudaDevice.new(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val el = 256
        val elPadded = pad(el, MATRIX_ROW_PADDING)
        val ySizeInBytes = elPadded * GgmlDType.Q81.typeSize() / GgmlDType.Q81.blockSize()
        val yQ81 = when (val tryResult = dev.alloc<UByte>(ySizeInBytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs: List<Float> = (0 until el).map({ v -> v.toFloat() }).toMutableList()
        val y = when (val tryResult = dev.cloneHtod(vs)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = quantizeQ81(y.asView(), yQ81, el, 1, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun cudaMmvQ81(): Result<Unit> {
        val dev = when (val tryResult = CudaDevice.new(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val ncols = 256
        val vs: List<Float> = (0 until ncols).map({ v -> v.toFloat() }).toMutableList()
        val y = when (val tryResult = dev.cloneHtod(vs)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val xs = when (val tryResult = QCudaStorage.zeros(dev, ncols, GgmlDType.Q40)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = xs.quantize(CudaStorage.wrapCudaSlice(y.clone(), dev.clone()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val cudaStorage = when (val tryResult = mulMatVecViaQ81(xs.data, y.asView(), GgmlDType.Q40, ncols, 1, 1, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs1 = when (val tryResult = cudaStorage.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs2 = when (val tryResult = dev.cloneDtoh(vs1.asView())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(vs2.len() == 1)
        // for n = 255, n.(n+1).(2n+1) / 6 = 5559680
        // Q8 means 1/256 precision.
        check(vs2[0] == 5561664.5)
        val cudaStorage1 = when (val tryResult = dequantizeMulMatVec(xs.data, y.asView(), GgmlDType.Q40, ncols, 1, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs3 = when (val tryResult = cudaStorage1.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs4 = when (val tryResult = dev.cloneDtoh(vs3.asView())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(vs4.len() == 1)
        check(vs4[0] == 5561851.0)
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun cudaMmQ81(): Result<Unit> {
        val dev = when (val tryResult = CudaDevice.new(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val ncols = 256
        val vs: List<Float> = (0 until ncols * 4).map({ v -> v.toFloat() / 4.0f }).toMutableList()
        val y = when (val tryResult = dev.cloneHtod(vs)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val xs = when (val tryResult = QCudaStorage.zeros(dev, ncols * 4, GgmlDType.Q40)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = xs.quantize(CudaStorage.wrapCudaSlice(y.clone(), dev.clone()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val cudaStorage = when (val tryResult = mulMatViaQ81(xs.data, y.asView(), GgmlDType.Q40, 4, ncols, ncols, 4, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs1 = when (val tryResult = cudaStorage.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs2 = when (val tryResult = dev.cloneDtoh(vs1.asView())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        //
        // x = torch.tensor([float(v) for v in range(1024)]).reshape(4, 256)
        // x @ x.t() / 16
        // tensor([[  347480.0000,   869720.0000,  1391960.0000,  1914200.0000],
        // [  869720.0000,  2440536.0000,  4011352.0000,  5582166.5000],
        // [ 1391960.0000,  4011352.0000,  6630742.0000,  9250132.0000],
        // [ 1914200.0000,  5582166.5000,  9250132.0000, 12918099.0000]])
        //
        check(vs2.len() == 16)
        check(vs2[0] == 347604.0)
        check(vs2[1] == 888153.06)
        check(vs2[4] == 869780.7)
        check(vs2[5] == 2483145.0)
        check(vs2[11] == 9407368.0)
        check(vs2[14] == 9470856.0)
        check(vs2[15] == 13138824.0)
        return RustResult.Ok(Unit)
    }

    // The following test used to fail under compute-sanitizer until #2526.
    @kotlin.test.Test
    public fun cudaMmQ81Pad(): Result<Unit> {
        val dev = when (val tryResult = CudaDevice.new(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val (xRows, ncols, yCols) = Triple(4, 16, 2048)
        val vs: List<Float> = (0 until ncols * yCols).map({ v -> v.toFloat() / 256.0f }).toMutableList()
        val y = when (val tryResult = dev.cloneHtod(vs)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val xs = when (val tryResult = QCudaStorage.zeros(dev, ncols * xRows, GgmlDType.Q40)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = xs.quantize(CudaStorage.wrapCudaSlice(y.clone(), dev.clone()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val cudaStorage = when (val tryResult = mulMatViaQ81(xs.data, y.asView(), GgmlDType.Q40, xRows, ncols, ncols, yCols, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val vs1 = when (val tryResult = cudaStorage.asCudaSlice<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = dev.cloneDtoh(vs1.asView())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(Unit)
    }
}
