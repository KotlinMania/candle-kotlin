// port-lint: tests tests/pool_tests.rs
package io.github.kotlinmania.candle.pooltests

import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.Result
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// https://github.com/huggingface/candle/issues/364
public fun avgPool2d(dev: Device): Result<Unit> {
    val data: List<Float> = mutableListOf(1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)
    val t = when (val tryResult = Tensor.fromVec(data, listOf(1, 1, 4, 4), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val pool = when (val tryResult = when (val tryResult = when (val tryResult = t.avgPool2d(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = pool.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(floatArrayOf(0.5f, 1.0f), listOf(1.0, 1.0)))
    val data1: List<Float> = mutableListOf(1.0f, 2.0f, 1.0f, 3.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 5.0f, 1.0f, 1.0f, 1.0f)
    val t1 = when (val tryResult = Tensor.fromVec(data1, listOf(1, 1, 2, 8), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val pool1 = when (val tryResult = when (val tryResult = when (val tryResult = t1.avgPool2d(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = pool1.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(5.0 / 4.0, 6.0 / 4.0, 6.0 / 4.0, 1.0)))
    return RustResult.Ok(Unit)
}

public fun maxPool2d(dev: Device): Result<Unit> {
    val data: List<Float> = mutableListOf(1.0f, 2.0f, 1.0f, 3.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 5.0f, 1.0f, 1.0f, 1.0f)
    val t = when (val tryResult = Tensor.fromVec(data, listOf(1, 1, 4, 4), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val pool = when (val tryResult = when (val tryResult = when (val tryResult = t.maxPool2d(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = pool.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(2.0f, 3.0), listOf(5.0, 1.0)))
    val t1 = when (val tryResult = t.reshape(listOf(1, 1, 2, 8))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val pool1 = when (val tryResult = when (val tryResult = when (val tryResult = t1.maxPool2d(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = pool1.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(2.0, 3.0, 5.0, 1.0)))
    return RustResult.Ok(Unit)
}

// This test corresponds to the following PyTorch script.
// import torch
// torch.manualSeed(4242)
//
// t = torch.randn((1, 2, 4, 4))
// print(t.flatten())
// res = torch.nn.functional.avgPool2d(t, 2)
// print(res)
//
public fun avgPool2dPytorch(dev: Device): Result<Unit> {
    if (dev.isMetal()) {
        return RustResult.Ok(Unit)
    }
    val t = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f, -2.8012f, -1.5059f, 0.3972f, 1.0852f, 0.4997f, 3.0616f, 1.6541f, 0.0964f, -0.8338f, -1.6523f, -0.8323f, -0.1699f, 0.0823f, 0.3526f, 0.6843f, 0.2395f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.6047f, 0.3770f, -0.6266f, 0.3529f, 2.2013f, -0.6836f, 0.2477f, 1.3127f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 2, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val pool = when (val tryResult = when (val tryResult = t.avgPool2d(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec3Round(pool, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(-1.1926, -0.0395), listOf(0.2688, 0.1871)), listOf(listOf(0.1835, -0.1606), listOf(0.6249, 0.3217))))
    val pool1 = when (val tryResult = when (val tryResult = t.avgPool2d(3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec3Round(pool1, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(0.085)), listOf(listOf(0.0078))))
    val t1 = when (val tryResult = t.reshape(listOf(1, 1, 4, 8))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val pool2 = when (val tryResult = when (val tryResult = when (val tryResult = t1.avgPool2d(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec2Round(pool2, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(0.7745, 0.0276, -1.6983, 0.12), listOf(0.3542, 0.1625, 0.4542, -0.0014)))
    return RustResult.Ok(Unit)
}

public fun upsampleNearest2d(dev: Device): Result<Unit> {
    val t = when (val tryResult = when (val tryResult = Tensor.arange(0.0f, 6.0f, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(listOf(1, 1, 2, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val upsampled = when (val tryResult = when (val tryResult = when (val tryResult = t.upsampleNearest2d(4, 6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = when (val tryResult = when (val tryResult = t.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(0.0, 1.0, 2.0), listOf(3.0, 4.0, 5.0)))
    check(when (val tryResult = upsampled.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(0.0, 0.0, 1.0, 1.0, 2.0, 2.0), listOf(0.0, 0.0, 1.0, 1.0, 2.0, 2.0), listOf(3.0, 3.0, 4.0, 4.0, 5.0, 5.0), listOf(3.0, 3.0, 4.0, 4.0, 5.0, 5.0)))
    return RustResult.Ok(Unit)
}
