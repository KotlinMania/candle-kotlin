// port-lint: source conv.rs
package io.github.kotlinmania.candle.conv

import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.op.BackpropOp
import io.github.kotlinmania.candle.op.Op
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.candle.tensor.fromStorage
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// 1D and 2D Convolutions

public data class ParamsConv1D(
    public var bSize: Int = 0,
    // Maybe we should have a version without lIn as this bit depends on the input and not only on
    // the weights.
    public var lIn: Int = 0,
    public var cOut: Int = 0,
    public var cIn: Int = 0,
    public var kSize: Int = 0,
    public var padding: Int = 0,
    public var stride: Int = 0,
    public var dilation: Int = 0,
    public var cudnnFwdAlgo: CudnnFwdAlgo? = null,
) {
    public fun lOut(): Int = (this.lIn + 2 * this.padding - this.dilation * (this.kSize - 1) - 1) / this.stride + 1

    public fun outDims(): List<Int> {
        val lOut = this.lOut()
        return mutableListOf(this.bSize, this.cOut, lOut)
    }
}

public data class ParamsConvTranspose1D(
    public var bSize: Int = 0,
    public var lIn: Int = 0,
    public var cOut: Int = 0,
    public var cIn: Int = 0,
    public var kSize: Int = 0,
    public var padding: Int = 0,
    public var outputPadding: Int = 0,
    public var stride: Int = 0,
    public var dilation: Int = 0,
) {
    public fun lOut(): Int = (this.lIn - 1) * this.stride - 2 * this.padding + this.dilation * (this.kSize - 1) + this.outputPadding + 1

    public fun outDims(): List<Int> {
        val lOut = this.lOut()
        return mutableListOf(this.bSize, this.cOut, lOut)
    }

    public companion object {
        public fun typeLayout(): TypeLayout<ParamsConvTranspose1D> =
            object : TypeLayout<ParamsConvTranspose1D> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 36L
                override fun readNative(addr: Long): ParamsConvTranspose1D =
                    ParamsConvTranspose1D(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 4L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 8L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 12L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 16L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 20L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 24L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 28L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 32L),
                    )
                override fun writeNative(addr: Long, value: ParamsConvTranspose1D) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.bSize)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 4L, value.lIn)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 8L, value.cOut)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 12L, value.cIn)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 16L, value.kSize)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 20L, value.padding)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 24L, value.outputPadding)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 28L, value.stride)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 32L, value.dilation)
                }
                override fun readBytes(buf: ByteArray, offset: Int): ParamsConvTranspose1D =
                    ParamsConvTranspose1D(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 12),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 16),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 20),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 24),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 28),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 32),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: ParamsConvTranspose1D) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.bSize)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 4, value.lIn)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 8, value.cOut)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 12, value.cIn)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 16, value.kSize)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 20, value.padding)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 24, value.outputPadding)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 28, value.stride)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 32, value.dilation)
                }
            }
    }
}

public enum class CudnnFwdAlgo(
    public val value: UInt,
) {
    ImplicitGemm(0u),
    ImplicitPrecompGemm(1u),
    Gemm(2u),
    Direct(3u),
    Fft(4u),
    FftTiling(5u),
    Winograd(6u),
    WinogradNonFused(7u),
    Count(8u),
}

public data class ParamsConv2D(
    public var bSize: Int = 0,
    public var iH: Int = 0,
    public var iW: Int = 0,
    public var kH: Int = 0,
    public var kW: Int = 0,
    public var cOut: Int = 0,
    public var cIn: Int = 0,
    public var padding: Int = 0,
    public var stride: Int = 0,
    public var dilation: Int = 0,
    public var cudnnFwdAlgo: CudnnFwdAlgo? = null,
) {
    public fun outH(): Int = (this.iH + 2 * this.padding - this.dilation * (this.kH - 1) - 1) / this.stride + 1

    public fun outW(): Int = (this.iW + 2 * this.padding - this.dilation * (this.kW - 1) - 1) / this.stride + 1

    public fun outDims(): List<Int> = mutableListOf(this.bSize, this.cOut, this.outH(), this.outW())
}

public data class ParamsConvTranspose2D(
    public var bSize: Int = 0,
    public var iH: Int = 0,
    public var iW: Int = 0,
    public var kH: Int = 0,
    public var kW: Int = 0,
    public var cOut: Int = 0,
    public var cIn: Int = 0,
    public var padding: Int = 0,
    public var outputPadding: Int = 0,
    public var stride: Int = 0,
    public var dilation: Int = 0,
) {
    public fun outH(): Int = (this.iH - 1) * this.stride + this.dilation * (this.kH - 1) + this.outputPadding + 1 - 2 * this.padding

    public fun outW(): Int = (this.iW - 1) * this.stride + this.dilation * (this.kW - 1) + this.outputPadding + 1 - 2 * this.padding

    public fun outDims(): List<Int> = mutableListOf(this.bSize, this.cOut, this.outH(), this.outW())

    public companion object {
        public fun typeLayout(): TypeLayout<ParamsConvTranspose2D> =
            object : TypeLayout<ParamsConvTranspose2D> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 44L
                override fun readNative(addr: Long): ParamsConvTranspose2D =
                    ParamsConvTranspose2D(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 4L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 8L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 12L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 16L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 20L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 24L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 28L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 32L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 36L),
                        (PrimitiveLayouts.USIZE32).readNative(addr + 40L),
                    )
                override fun writeNative(addr: Long, value: ParamsConvTranspose2D) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.bSize)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 4L, value.iH)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 8L, value.iW)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 12L, value.kH)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 16L, value.kW)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 20L, value.cOut)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 24L, value.cIn)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 28L, value.padding)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 32L, value.outputPadding)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 36L, value.stride)
                    (PrimitiveLayouts.USIZE32).writeNative(addr + 40L, value.dilation)
                }
                override fun readBytes(buf: ByteArray, offset: Int): ParamsConvTranspose2D =
                    ParamsConvTranspose2D(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 12),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 16),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 20),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 24),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 28),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 32),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 36),
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset + 40),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: ParamsConvTranspose2D) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.bSize)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 4, value.iH)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 8, value.iW)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 12, value.kH)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 16, value.kW)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 20, value.cOut)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 24, value.cIn)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 28, value.padding)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 32, value.outputPadding)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 36, value.stride)
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset + 40, value.dilation)
                }
            }
    }
}

public fun Tensor.conv1dSingleGroup(kernel: Tensor, params: ParamsConv1D): Result<Tensor> {
    val storage = when (val tryResult = this.storage().conv1d(this.layout(), kernel.storage(), kernel.layout(), params)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val op = BackpropOp.new2(this, kernel, { arg, kernel1 -> Op.Conv1D(arg = arg, kernel = kernel1, padding = params.padding, stride = params.stride, dilation = params.dilation) })
    val outDims = params.outDims()
    return RustResult.Ok(fromStorage(storage, outDims, op, false))
}

/**
 * Applies a 1D convolution over the input tensor.
 */
public fun Tensor.conv1d(kernel: Tensor, padding: Int, stride: Int, dilation: Int, groups: Int): Result<Tensor> = this.conv1dWithAlgo(kernel, padding, stride, dilation, groups, null)

/**
 * Applies a 1D convolution over the input tensor.
 */
public fun Tensor.conv1dWithAlgo(kernel: Tensor, padding: Int, stride: Int, dilation: Int, groups: Int, cudnnFwdAlgo: CudnnFwdAlgo?): Result<Tensor> {
    val (cOut, cInK, kSize) = when (val tryResult = kernel.dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val (bSize, cIn, lIn) = when (val tryResult = this.dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    if (cIn != cInK * groups) {
        when (val tryResult = RustResult.Err(Error.Conv1dInvalidArgs(inpShape = this.shape().clone(), kShape = kernel.shape().clone(), padding = padding, stride = stride, msg = "the number of in-channels on the input doesn't match the kernel size").bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    }
    val params = ParamsConv1D(bSize = bSize, lIn = lIn, cOut = cOut / groups, cIn = cIn / groups, kSize = kSize, padding = padding, stride = stride, dilation = dilation, cudnnFwdAlgo = cudnnFwdAlgo)
    return if (groups == 1) {
        this.conv1dSingleGroup(kernel, params)
    } else {
        val blocks = when (val tryResult = this.chunk(groups, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val kernel1 = when (val tryResult = kernel.chunk(groups, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val blocks1 = when (val tryResult = (blocks.iter().zip(kernel1)).map({ (block, kernel2) -> block.conv1dSingleGroup(kernel2, params) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        Tensor.cat(blocks1, 1)
    }
}

public fun Tensor.convTranspose1dSingleGroup(kernel: Tensor, params: ParamsConvTranspose1D): Result<Tensor> {
    val storage = when (val tryResult = this.storage().convTranspose1d(this.layout(), kernel.storage(), kernel.layout(), params)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val op = BackpropOp.new2(this, kernel, { arg, kernel1 -> Op.ConvTranspose1D(arg = arg, kernel = kernel1, padding = params.padding, outputPadding = params.outputPadding, stride = params.stride, dilation = params.dilation) })
    val outDims = params.outDims()
    return RustResult.Ok(fromStorage(storage, outDims, op, false))
}

/**
 * Applies a 1D transposed convolution over the input tensor.
 */
public fun Tensor.convTranspose1d(kernel: Tensor, padding: Int, outputPadding: Int, stride: Int, dilation: Int, groups: Int): Result<Tensor> {
    val (cInK, cOut, kSize) = when (val tryResult = kernel.dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val (bSize, cIn, lIn) = when (val tryResult = this.dims3()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    if (cIn != cInK) {
        return RustResult.Err(Error.Msg("in_channel mismatch between input ($cIn) and kernel ($cInK)".into()).bt())
    }
    if (cIn % groups != 0) {
        return RustResult.Err<Tensor, Error>(Error.Msg("in_channel $cIn is not divisible by the number of groups".into()).bt())
    }
    val params = ParamsConvTranspose1D(bSize = bSize, lIn = lIn, kSize = kSize, cOut = cOut, cIn = cIn / groups, padding = padding, outputPadding = outputPadding, stride = stride, dilation = dilation)
    return if (groups == 1) {
        this.convTranspose1dSingleGroup(kernel, params)
    } else {
        val blocks = when (val tryResult = this.chunk(groups, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        val kernel1 = when (val tryResult = kernel.chunk(groups, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        val blocks1 = when (val tryResult = (blocks.iter().zip(kernel1)).map({ (block, kernel2) -> block.convTranspose1dSingleGroup(kernel2, params) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        Tensor.cat(blocks1, 1)
    }
}

public fun Tensor.conv2dSingleGroup(kernel: Tensor, params: ParamsConv2D): Result<Tensor> {
    val storage = when (val tryResult = this.storage().conv2d(this.layout(), kernel.storage(), kernel.layout(), params)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    val op = BackpropOp.new2(this, kernel, { arg, kernel1 -> Op.Conv2D(arg = arg, kernel = kernel1, padding = params.padding, stride = params.stride, dilation = params.dilation) })
    val outDims = params.outDims()
    return RustResult.Ok<Tensor, Error>(fromStorage(storage, outDims, op, false))
}

/**
 * Applies a 2D convolution over the input tensor.
 */
public fun Tensor.conv2d(kernel: Tensor, padding: Int, stride: Int, dilation: Int, groups: Int): Result<Tensor> = this.conv2dWithAlgo(kernel, padding, stride, dilation, groups, null)

public fun Tensor.conv2dWithAlgo(kernel: Tensor, padding: Int, stride: Int, dilation: Int, groups: Int, cudnnFwdAlgo: CudnnFwdAlgo?): Result<Tensor> {
    val (bSize, cIn, iH, iW) = when (val tryResult = this.dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    val (cOut, cInK, kH, kW) = when (val tryResult = kernel.dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    if (cIn != cInK * groups) {
        return RustResult.Err<Tensor, Error>(Error.Msg("in_channel mismatch between input ($cIn, groups $groups) and kernel ($cInK)".into()).bt())
    }
    val params = ParamsConv2D(bSize = bSize, iH = iH, iW = iW, kH = kH, kW = kW, cOut = cOut / groups, cIn = cIn / groups, padding = padding, stride = stride, dilation = dilation, cudnnFwdAlgo = cudnnFwdAlgo)
    return if (groups == 1) {
        this.conv2dSingleGroup(kernel, params)
    } else {
        val blocks = when (val tryResult = this.chunk(groups, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        val kernel1 = when (val tryResult = kernel.chunk(groups, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        val blocks1 = when (val tryResult = (blocks.iter().zip(kernel1)).map({ (block, kernel2) -> block.conv2dSingleGroup(kernel2, params) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
        Tensor.cat(blocks1, 1)
    }
}

/**
 * Applies a 2D transposed convolution over the input tensor.
 */
public fun Tensor.convTranspose2d(kernel: Tensor, padding: Int, outputPadding: Int, stride: Int, dilation: Int): Result<Tensor> {
    val (bSize, cIn, iH, iW) = when (val tryResult = this.dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    val (cInK, cOut, kH, kW) = when (val tryResult = kernel.dims4()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    if (cIn != cInK) {
        return RustResult.Err<Tensor, Error>(Error.Msg("in_channel mismatch between input ($cIn) and kernel ($cInK)".into()).bt())
    }
    val params = ParamsConvTranspose2D(bSize = bSize, iH = iH, iW = iW, kH = kH, kW = kW, cOut = cOut, cIn = cIn, padding = padding, outputPadding = outputPadding, stride = stride, dilation = dilation)
    val storage = when (val tryResult = this.storage().convTranspose2d(this.layout(), kernel.storage(), kernel.layout(), params)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    val op = BackpropOp.new2(this, kernel, { arg, kernel1 -> Op.ConvTranspose2D(arg = arg, kernel = kernel1, padding = params.padding, outputPadding = params.outputPadding, stride = params.stride, dilation = params.dilation) })
    val outDims = params.outDims()
    return RustResult.Ok<Tensor, Error>(fromStorage(storage, outDims, op, false))
}
