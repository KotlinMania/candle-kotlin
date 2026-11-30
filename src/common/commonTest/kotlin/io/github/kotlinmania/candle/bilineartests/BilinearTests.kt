// port-lint: tests tests/bilinear_tests.rs
package io.github.kotlinmania.candle.bilineartests

import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.Result
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.cmp.min
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// ============================================================================
// PyTorch Exact Comparison Tests
// ============================================================================
// These tests compare against exact PyTorch outputs to ensure correctness
// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
// output = F.interpolate(input, size=(8, 8), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorch2xUpscale(dev: Device): Result<Unit> {
    val input = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(8, 8, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // PyTorch expected output (verified from PyTorch 2.10.0)
    val expected = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(0.0000f, 0.2500f, 0.7500f, 1.2500f, 1.7500f, 2.2500f, 2.7500f, 3.0000f, 1.0000f, 1.2500f, 1.7500f, 2.2500f, 2.7500f, 3.2500f, 3.7500f, 4.0000f, 3.0000f, 3.2500f, 3.7500f, 4.2500f, 4.7500f, 5.2500f, 5.7500f, 6.0000f, 5.0000f, 5.2500f, 5.7500f, 6.2500f, 6.7500f, 7.2500f, 7.7500f, 8.0000f, 7.0000f, 7.2500f, 7.7500f, 8.2500f, 8.7500f, 9.2500f, 9.7500f, 10.0000f, 9.0000f, 9.2500f, 9.7500f, 10.2500f, 10.7500f, 11.2500f, 11.7500f, 12.0000f, 11.0000f, 11.2500f, 11.7500f, 12.2500f, 12.7500f, 13.2500f, 13.7500f, 14.0000f, 12.0000f, 12.2500f, 12.7500f, 13.2500f, 13.7500f, 14.2500f, 14.7500f, 15.0000f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 8, 8))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (output - expected)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-4) { "Max difference $maxDiff exceeds threshold 1e-4" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
// output = F.interpolate(input, size=(4, 4), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchDownscale(dev: Device): Result<Unit> {
    val input = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 64.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 8, 8))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(4, 4, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // PyTorch expected output
    val expected = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(4.5f, 6.5f, 8.5f, 10.5f, 20.5f, 22.5f, 24.5f, 26.5f, 36.5f, 38.5f, 40.5f, 42.5f, 52.5f, 54.5f, 56.5f, 58.5f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (output - expected)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-4) { "Max difference $maxDiff exceeds threshold 1e-4" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// torch.manualSeed(42)
// input = torch.randn(1, 2, 4, 4, dtype=torch.float32)
// output = F.interpolate(input, size=(8, 8), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchMultiChannel(dev: Device): Result<Unit> {
    // Using fixed seed data from PyTorch (seed=42)
    val input = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(1.9269f, 1.4873f, 0.9007f, -2.1055f, 0.6784f, -1.2345f, -0.0431f, -1.6047f, -0.7521f, 1.6487f, -0.3925f, -1.4036f, -0.7279f, -0.5594f, -0.7688f, 0.7624f, 1.6423f, -0.1596f, -0.4974f, 0.4396f, -0.7581f, 1.0783f, 0.8008f, 1.6806f, 1.2791f, 1.2964f, 0.6105f, 1.3347f, -0.2316f, 0.0418f, -0.2516f, 0.8599f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 2, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(8, 8, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(output.dims() == listOf(1, 2, 8, 8))
    // Verify output is finite and in reasonable range
    val outputVec = when (val tryResult = when (val tryResult = output.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    for (value in outputVec) {
        check(value.isFinite()) { "Output contains non-finite value" }
    }
    // Check first row of channel 0 from PyTorch output
    val outputCh0Row0 = when (val tryResult = when (val tryResult = output.i(listOf(0, 0, 0, 0 until 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val expectedCh0Row0 = floatArrayOf(1.9269f, 1.8170f, 1.5972f, 1.3406f, 1.0474f, 0.1492f, -1.3540f, -2.1055f)
    for ((i, out, exp) in (outputCh0Row0.iter().zip(expectedCh0Row0)).mapIndexed { index, item -> Pair(index, item) }) {
        val diff = (out - exp).abs()
        check(diff < 1e-3) { "Channel 0, row 0, index $i differs: got $out, expected $exp, diff $diff" }
    }
    // Check first row of channel 1 from PyTorch output
    val outputCh1Row0 = when (val tryResult = when (val tryResult = output.i(listOf(0, 1, 0, 0 until 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val expectedCh1Row0 = floatArrayOf(1.6423f, 1.1918f, 0.2909f, -0.2440f, -0.4129f, -0.2632f, 0.2053f, 0.4396f)
    for ((i1, out1, exp1) in (outputCh1Row0.iter().zip(expectedCh1Row0)).mapIndexed { index, item -> Pair(index, item) }) {
        val diff1 = (out1 - exp1).abs()
        check(diff1 < 1e-3) { "Channel 1, row 0, index $i1 differs: got $out1, expected $exp1, diff $diff1" }
    }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)
// output = F.interpolate(input, size=(4, 4), mode='bilinear', alignCorners=True)
//
public fun bilinearPytorchAlignCornersTrue(dev: Device): Result<Unit> {
    val input = when (val tryResult = Tensor.fromVec(mutableListOf(1.0f, 2.0, 3.0, 4.0), listOf(1, 1, 2, 2), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(4, 4, true)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // PyTorch expected output with alignCorners=True
    val expected = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(1.0f, 1.3333f, 1.6667f, 2.0f, 1.6667f, 2.0f, 2.3333f, 2.6667f, 2.3333f, 2.6667f, 3.0f, 3.3333f, 3.0f, 3.3333f, 3.6667f, 4.0f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (output - expected)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-3) { "Max difference $maxDiff exceeds threshold 1e-3" }
    // Verify corners are exactly preserved with alignCorners=True
    val outputVec = when (val tryResult = when (val tryResult = output.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check((outputVec[0] - 1.0).abs() < 1e-5) { "Top-left corner not preserved" }
    check((outputVec[3] - 2.0).abs() < 1e-5) { "Top-right corner not preserved" }
    check((outputVec[12] - 3.0).abs() < 1e-5) { "Bottom-left corner not preserved" }
    check((outputVec[15] - 4.0).abs() < 1e-5) { "Bottom-right corner not preserved" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
// output = F.interpolate(input, scaleFactor=2.0, mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchScaleFactor(dev: Device): Result<Unit> {
    val input = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val outputScale = when (val tryResult = input.upsampleBilinear2dWithScale(2.0, 2.0, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val outputSize = when (val tryResult = input.upsampleBilinear2d(8, 8, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // scaleFactor=2.0 should produce identical results to size=(8, 8)
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (outputScale - outputSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-6) { "scale_factor and size methods differ by $maxDiff" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6)
// output = F.interpolate(input, size=(8, 12), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchNonSquareExact(dev: Device): Result<Unit> {
    val input = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 24.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 6))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(8, 12, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // PyTorch expected output (verified from PyTorch 2.10.0)
    val expected = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(0.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3.25f, 3.75f, 4.25f, 4.75f, 5.0f, 1.5f, 1.75f, 2.25f, 2.75f, 3.25f, 3.75f, 4.25f, 4.75f, 5.25f, 5.75f, 6.25f, 6.5f, 4.5f, 4.75f, 5.25f, 5.75f, 6.25f, 6.75f, 7.25f, 7.75f, 8.25f, 8.75f, 9.25f, 9.5f, 7.5f, 7.75f, 8.25f, 8.75f, 9.25f, 9.75f, 10.25f, 10.75f, 11.25f, 11.75f, 12.25f, 12.5f, 10.5f, 10.75f, 11.25f, 11.75f, 12.25f, 12.75f, 13.25f, 13.75f, 14.25f, 14.75f, 15.25f, 15.5f, 13.5f, 13.75f, 14.25f, 14.75f, 15.25f, 15.75f, 16.25f, 16.75f, 17.25f, 17.75f, 18.25f, 18.5f, 16.5f, 16.75f, 17.25f, 17.75f, 18.25f, 18.75f, 19.25f, 19.75f, 20.25f, 20.75f, 21.25f, 21.5f, 18.0f, 18.25f, 18.75f, 19.25f, 19.75f, 20.25f, 20.75f, 21.25f, 21.75f, 22.25f, 22.75f, 23.0f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 8, 12))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (output - expected)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-4) { "Max difference $maxDiff exceeds threshold 1e-4" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.tensor([[[[5.0]]]], dtype=torch.float32)
// output = F.interpolate(input, size=(3, 3), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchTiny1x1To3x3(dev: Device): Result<Unit> {
    val input = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(5.0f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 1, 1))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(3, 3, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // PyTorch expected output: all values should be 5.0
    val expected = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 3, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (output - expected)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-6) { "Max difference $maxDiff exceeds threshold 1e-6" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// input = torch.tensor([[[[2.0, 8.0]]]], dtype=torch.float32)
// output = F.interpolate(input, size=(3, 6), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchTiny1x2To3x6(dev: Device): Result<Unit> {
    val input = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(2.0f, 8.0f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 1, 2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(3, 6, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // PyTorch expected output
    val expected = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(2.0f, 2.0f, 4.0f, 6.0f, 8.0f, 8.0f, 2.0f, 2.0f, 4.0f, 6.0f, 8.0f, 8.0f, 2.0f, 2.0f, 4.0f, 6.0f, 8.0f, 8.0f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 3, 6))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (output - expected)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val maxDiff = when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(maxDiff < 1e-6) { "Max difference $maxDiff exceeds threshold 1e-6" }
    return RustResult.Ok(Unit)
}

// Test corresponds to PyTorch:
// import torch
// import torch.nn.functional as F
// torch.manualSeed(123)
// input = torch.randn(1, 1, 64, 64, dtype=torch.float32)
// output = F.interpolate(input, size=(128, 128), mode='bilinear', alignCorners=False)
//
public fun bilinearPytorchLarge64x64To128x128(dev: Device): Result<Unit> {
    val input = when (val tryResult = Tensor.randn(0.0f, 1.0f, listOf(1, 1, 64, 64), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = input.upsampleBilinear2d(128, 128, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(output.dims() == listOf(1, 1, 128, 128))
    check(output.dtype() == DType.F32)
    // Verify all values are finite
    val outputVec = when (val tryResult = when (val tryResult = output.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    for (value in outputVec) {
        check(value.isFinite()) { "Large tensor output contains non-finite value" }
    }
    // Verify output is in reasonable range (should be similar to input range)
    val minVal = outputVec.iter().copied().fold(Float.POSITIVE_INFINITY, Float::min)
    val maxVal = outputVec.iter().copied().fold(Float.NEGATIVE_INFINITY, Float::max)
    check(minVal > -10.0 && maxVal < 10.0) { "Large tensor output values out of expected range: min=$minVal, max=$maxVal" }
    return RustResult.Ok(Unit)
}

// ============================================================================
// Dimension and Shape Tests (Consolidated)
// ============================================================================
// These tests verify correct output dimensions for various input configurations
public fun bilinearOutputDimensions(dev: Device): Result<Unit> {
    // Test 1: Non-square dimensions
    val t1 = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 32.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 8))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val out1 = when (val tryResult = t1.upsampleBilinear2d(6, 12, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(out1.dims() == listOf(1, 1, 6, 12))
    // Test 2: Batch processing
    val t2 = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 192.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(4, 3, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val out2 = when (val tryResult = t2.upsampleBilinear2d(8, 8, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(out2.dims() == listOf(4, 3, 8, 8))
    // Test 3: Asymmetric scale factors
    val t3 = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val out3 = when (val tryResult = t3.upsampleBilinear2dWithScale(2.0, 3.0, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(out3.dims() == listOf(1, 1, 8, 12))
    // Test 4: Fractional scale factors
    val t4 = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val out4 = when (val tryResult = t4.upsampleBilinear2dWithScale(1.5, 1.5, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(out4.dims() == listOf(1, 1, 6, 6))
    // Test 5: Single pixel output
    val t5 = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val out5 = when (val tryResult = t5.upsampleBilinear2d(1, 1, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(out5.dims() == listOf(1, 1, 1, 1))
    val value = when (val tryResult = when (val tryResult = out5.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }[0]
    check(value.isFinite()) { "Single pixel value is not finite" }
    // Test 6: Large scale factor
    val t6 = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 4.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 2, 2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val out6 = when (val tryResult = t6.upsampleBilinear2dWithScale(5.0, 5.0, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(out6.dims() == listOf(1, 1, 10, 10))
    return RustResult.Ok(Unit)
}

// ============================================================================
// Special Behavior Tests
// ============================================================================
public fun bilinearIdentity(dev: Device): Result<Unit> {
    // Test that upsampling to the same size returns an identical tensor
    val t = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = t.upsampleBilinear2d(4, 4, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (t - output)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } < 1e-6)
    return RustResult.Ok(Unit)
}

public fun bilinearAlignCornersDifference(dev: Device): Result<Unit> {
    // Test that alignCorners parameter produces different results
    val t = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 16.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val outputFalse = when (val tryResult = t.upsampleBilinear2d(8, 8, false)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val outputTrue = when (val tryResult = t.upsampleBilinear2d(8, 8, true)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // Results should be different between alignCorners modes
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = (outputFalse - outputTrue)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = diff.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } > 0.1)
    return RustResult.Ok(Unit)
}
