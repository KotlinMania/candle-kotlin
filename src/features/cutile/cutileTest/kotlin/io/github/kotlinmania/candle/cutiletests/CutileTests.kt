// port-lint: tests tests/cutile_tests.rs
package io.github.kotlinmania.candle.cutiletests

import io.github.kotlinmania.candle.CpuStorage
import io.github.kotlinmania.candle.CudaStorage
import io.github.kotlinmania.candle.CustomOp2
import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.Layout
import io.github.kotlinmania.candle.Result
import io.github.kotlinmania.candle.Shape
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.candle.bail
import io.github.kotlinmania.candle.utils.cudaIsAvailable
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.convert.num.tryFrom
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.ptr.MutPtr
import io.github.kotlinmania.rustlang.core.ptr.mutptr.write
import io.github.kotlinmania.rustlang.std.sync.nonpoison.mutex.Mutex
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public val BLOCK_SIZE: Int = 32

public val OUTPUT_SEED: Float = -7.0f

public val WARMUP_SIZE: Int = BLOCK_SIZE * 2

public var GPU_TEST_LOCK: Mutex<Unit> = Mutex.new(Unit)

public fun tensor(ptr: MutPtr, len: Int): Tensor<Float> {
    val shape: Shape = Shape(dims = intArrayOf(len))
    val strides: Array = Array(dims = listOf(1))
    val pointer: PointerTile<MutPtr> = pointerToTile(ptr)
    return makeTensorView(pointer, shape, strides, newTokenUnordered())
}

public fun add(out: MutPtr, lhs: MutPtr, rhs: MutPtr, len: Int) {
    val out1 = tensor(out, len)
    val lhs1 = tensor(lhs, len)
    val rhs1 = tensor(rhs, len)
    val block = constShape(32)
    val blockId = getTileBlockId().first
    val value = lhs1.partition(block).load(listOf(blockId)) + rhs1.partition(block).load(listOf(blockId))
    out1.partitionMut(block).store(value, listOf(blockId))
}

public enum class Mode(
    public val value: UInt,
) {
    Compile(0u),
    Launch(1u),
}

public class Add(
    public var value: Mode = Mode(),
) : CustomOp2 {
    public var field0: Mode
        get() = value
        set(v) {
            value = v
        }

    public fun name(): String = "cutile-test-add"

    public fun cpuFwd(lhs: CpuStorage, lhsLayout: Layout, rhs: CpuStorage, rhsLayout: Layout): Result<Pair<CpuStorage, Shape>> = bail("cutile-test-add requires CUDA")

    public fun cudaFwd(lhs: CudaStorage, lhsLayout: Layout, rhs: CudaStorage, rhsLayout: Layout): Result<Pair<CudaStorage, Shape>> {
        if (!lhsLayout.isContiguous() || !rhsLayout.isContiguous()) {
            bail("cutile-test-add requires contiguous tensors")
        }
        if (lhsLayout.dims() != rhsLayout.dims()) {
            bail("cutile-test-add requires equal shapes")
        }
        val len = lhsLayout.shape().elemCount()
        if (!len.isMultipleOf(BLOCK_SIZE)) {
            bail("cutile-test-add requires a multiple of {BLOCK_SIZE} elements")
        }
        val lenI32 = when (val tryResult = Int.tryFrom(len)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val device = lhs.device
        val context = when (val tryResult = cutile.CutileContext.new(device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val lhs1 = when (val tryResult = context.readStorage<Float>(lhs, lhsLayout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val rhs1 = when (val tryResult = context.readStorage<Float>(rhs, rhsLayout)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val seed = run { val repeatElem0 = OUTPUT_SEED; MutableList((len).toInt()) { repeatElem0 } }
        val output = when (val tryResult = device.cloneHtod(seed)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val out = when (val tryResult = context.write(output, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val launcher = add(out.devicePointer(), lhs1.devicePointer(), rhs1.devicePointer(), lenI32).grid(Triple((len / BLOCK_SIZE).toUInt(), 1, 1))
        when (this.value) {
            Mode.Compile -> {
                when (val tryResult = cutile.kernel("test add warmup", { launcher.compileOn(context.stream()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            }
            Mode.Launch -> {
                when (val tryResult = cutile.kernel("test add launch", { launcher.asyncOn(context.stream()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            }
        }
        (Triple(out, lhs1, rhs1)).let { }
        return RustResult.Ok(Pair(CudaStorage.wrapCudaSlice(output, device.clone()), lhsLayout.shape().clone()))
    }
}

public fun cudaDevice(): Result<Device?> {
    return if (cudaIsAvailable()) {
        RustResult.Ok(when (val tryResult = Device.newCuda(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    } else {
        RustResult.Ok(null)
    }
}

public class CutileTestsTests {
    @kotlin.test.Test
    public fun compileOnlyWarmupDoesNotLaunch(): Result<Unit> {
        GPU_TEST_LOCK.lock().unwrapOrElse({ poisoned -> poisoned.intoInner() })
        val device = when (val tryResult = cudaDevice()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } ?: return RustResult.Ok(Unit)
        val lhs = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, (WARMUP_SIZE + 1).toFloat(), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.narrow(0, 1, WARMUP_SIZE)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val rhs = when (val tryResult = when (val tryResult = Tensor.ones(WARMUP_SIZE + 1, DType.F32, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.narrow(0, 1, WARMUP_SIZE)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val compileCount = cutile.jitCompileCount()
        val output = when (val tryResult = lhs.applyOp2NoBwd(rhs, Add(Mode.Compile))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = output.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == run { val repeatElem1 = OUTPUT_SEED; MutableList(WARMUP_SIZE) { repeatElem1 } })
        val warmedCount = cutile.jitCompileCount()
        check(warmedCount == compileCount + 1)
        val output1 = when (val tryResult = lhs.applyOp2NoBwd(rhs, Add(Mode.Launch))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(cutile.jitCompileCount() == warmedCount)
        val expected = (0 until WARMUP_SIZE).map({ index -> index.toFloat() + 2.0f }).collect<Vec>()
        check(when (val tryResult = output1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == expected)
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun customOpPreservesCandleStreamOrdering(): Result<Unit> {
        GPU_TEST_LOCK.lock().unwrapOrElse({ poisoned -> poisoned.intoInner() })
        val device = when (val tryResult = cudaDevice()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } ?: return RustResult.Ok(Unit)
        val input = when (val tryResult = Tensor.arange(0.0f, BLOCK_SIZE.toFloat(), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val lhs = when (val tryResult = (input + 1.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val rhs = when (val tryResult = (input * 2.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val output = when (val tryResult = lhs.applyOp2NoBwd(rhs, Add(Mode.Launch))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        (Triple(input, lhs, rhs)).let { }
        val output1 = when (val tryResult = (output + 3.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val expected = (0 until BLOCK_SIZE).map({ index -> 3.0f * index.toFloat() + 4.0f }).collect<Vec>()
        check(when (val tryResult = output1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == expected)
        return RustResult.Ok(Unit)
    }
}
