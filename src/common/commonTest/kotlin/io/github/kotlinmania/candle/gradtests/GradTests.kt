// port-lint: tests tests/grad_tests.rs
@file:OptIn(ExperimentalUnsignedTypes::class)

package io.github.kotlinmania.candle.gradtests

import io.github.kotlinmania.anyhow.Result
import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.Shape
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.candle.Var
import io.github.kotlinmania.candle.backprop.GradStore
import io.github.kotlinmania.candle.testutils.assertTensorEq
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public fun simpleGrad(device: Device): Result<Unit> {
    val x = when (val tryResult = Var.new(listOf(3.0f, 1.0, 4.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val x1 = x.asTensor()
    val y = when (val tryResult = (when (val tryResult = (when (val tryResult = (x1 * x1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } + x1 * 5.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } + 4.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = y.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX = when (val tryResult = grads.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = x1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(3.0, 1.0, 4.0))
    // y = x^2 + 5.x + 4
    check(when (val tryResult = y.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(28.0, 10.0, 40.0))
    // dy/dx = 2.x + 5
    check(when (val tryResult = gradX.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(11.0, 7.0, 13.0))
    return RustResult.Ok(Unit)
}

public fun sumGrad(device: Device): Result<Unit> {
    val x = when (val tryResult = Var.new(listOf(3.0f, 1.0, 4.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val x1 = x.asTensor()
    val y = when (val tryResult = (when (val tryResult = when (val tryResult = x1.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumKeepdim(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * 2.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = y.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX = when (val tryResult = grads.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(52.0))
    // y = 2.x^2 so dy/dx = 4.x
    check(when (val tryResult = gradX.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(12.0, 4.0, 16.0))
    // Same test as before but squeezing on the last dimension.
    val y1 = when (val tryResult = when (val tryResult = (when (val tryResult = when (val tryResult = x1.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumKeepdim(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * 2.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads1 = when (val tryResult = y1.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX1 = when (val tryResult = grads1.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y1.toScalar<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 52.0)
    // y = 2.x^2 so dy/dx = 4.x
    check(when (val tryResult = gradX1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(12.0, 4.0, 16.0))
    return RustResult.Ok(Unit)
}

public fun expandGrad(device: Device): Result<Unit> {
    // Computing the gradient sums over a middle dim of a 5D tensor, which
    // takes the strided-index fallback path in the Metal reduce kernels,
    // see issue #3847.
    val data: List<Float> = (0 until 24).map({ v -> v.toFloat() }).toMutableList()
    val x = when (val tryResult = Var.fromVec(data, listOf(1, 1, 4, 6), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val e = when (val tryResult = when (val tryResult = x.asTensor().unsqueeze(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.expand(listOf(1, 1, 3, 4, 6))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss = when (val tryResult = (when (val tryResult = when (val tryResult = e.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * 0.5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = loss.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX = when (val tryResult = grads.get(x).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // loss = 0.5 * sum over the 3 broadcast copies of x^2, so dloss/dx = 3.x
    check(when (val tryResult = when (val tryResult = gradX.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == (0 until 24).map({ v -> 3.0f * v.toFloat() }).toMutableList())
    return RustResult.Ok(Unit)
}

public fun matmulGrad(device: Device): Result<Unit> {
    val data: Vec = (0 until 12).map({ i -> i.toFloat() }).collect()
    val x = when (val tryResult = Var.fromSlice(data, Triple(2, 2, 3), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val data1: Vec = (0 until 12).map({ i -> i.toFloat() }).collect()
    val y = when (val tryResult = Var.fromSlice(data1, Triple(2, 3, 2), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val c = when (val tryResult = x.matmul(y)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = c.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX = when (val tryResult = grads.get(x).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradY = when (val tryResult = grads.get(y).context("no grad for y")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(gradX.shape() == Shape.from(Triple(2, 2, 3)))
    check(gradY.shape() == Shape.from(Triple(2, 3, 2)))
    check(when (val tryResult = gradX.toVec3<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(1.0, 5.0, 9.0), listOf(1.0, 5.0, 9.0)), listOf(listOf(13.0, 17.0, 21.0), listOf(13.0, 17.0, 21.0))))
    check(when (val tryResult = gradY.toVec3<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(3.0, 3.0), listOf(5.0, 5.0), listOf(7.0, 7.0)), listOf(listOf(15.0, 15.0), listOf(17.0, 17.0), listOf(19.0, 19.0))))
    return RustResult.Ok(Unit)
}

public fun assertZeroGrad(grads: GradStore, variable: Var, shape: List<Int>): Result<Unit> {
    val grad = when (val tryResult = grads.get(variable).context("no gradient for variable")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(grad.dims() == shape)
    check(when (val tryResult = when (val tryResult = grad.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == MutableList((grad.elemCount()).toInt()) { 0.0 })
    return RustResult.Ok(Unit)
}

public fun assertZeroMatmulGrads(device: Device, lhsShape: List<Int>, rhsShape: List<Int>, outputShape: List<Int>): Result<Unit> {
    val lhs = when (val tryResult = Var.zeros(lhsShape, DType.F32, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val rhs = when (val tryResult = Var.zeros(rhsShape, DType.F32, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val output = when (val tryResult = lhs.matmul(rhs)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(output.dims() == outputShape)
    check(when (val tryResult = when (val tryResult = output.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == MutableList((output.elemCount()).toInt()) { 0.0 })
    val grads = when (val tryResult = when (val tryResult = output.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    when (val tryResult = assertZeroGrad(grads, lhs, lhsShape)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    return assertZeroGrad(grads, rhs, rhsShape)
}

public fun zeroMatmulGrad(device: Device): Result<Unit> {
    val cases: List<Triple<List<Int>, List<Int>, List<Int>>> = listOf(Triple(listOf(2, 0), listOf(0, 3), listOf(2, 3)), Triple(listOf(0, 2), listOf(2, 3), listOf(0, 3)), Triple(listOf(2, 3), listOf(3, 0), listOf(2, 0)), Triple(listOf(0, 2, 3), listOf(0, 3, 4), listOf(0, 2, 4)), Triple(listOf(2, 3, 0), listOf(2, 0, 4), listOf(2, 3, 4)))
    for ((lhsShape, rhsShape, outputShape) in cases) {
        when (val tryResult = assertZeroMatmulGrads(device, lhsShape, rhsShape, outputShape)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    }
    return RustResult.Ok(Unit)
}

// The simplest gradient descent, using scalar variable.
public fun gradDescent(device: Device): Result<Unit> {
    val x = when (val tryResult = Var.new(0.0f, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val learningRate = 0.1
    for (step in 0 until 100) {
        val xt = x.asTensor()
        val c = when (val tryResult = (when (val tryResult = (xt - 4.2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * when (val tryResult = (xt - 4.2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val grads = when (val tryResult = c.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val xGrad = when (val tryResult = grads.get(x).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = x.set(when (val tryResult = (xt - xGrad * learningRate)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    }
    check(when (val tryResult = x.toScalar<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 4.199999)
    return RustResult.Ok(Unit)
}

public fun unaryGrad(device: Device): Result<Unit> {
    val x = when (val tryResult = Var.new(listOf(3.0f, 1.0, 4.0, 0.15), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val x1 = x.asTensor()
    val y = when (val tryResult = (when (val tryResult = x1.log()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } + 1.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = y.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX = when (val tryResult = grads.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.0986, 1.0, 2.3863, -0.8971))
    check(when (val tryResult = testutils.toVec1Round(gradX, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.3333, 1.0, 0.25, 6.6667))
    val y1 = when (val tryResult = x1.exp()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads1 = when (val tryResult = y1.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX1 = when (val tryResult = grads1.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y1, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(20.0855, 2.7183, 54.5982, 1.1618))
    check(when (val tryResult = testutils.toVec1Round(gradX1, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(20.0855, 2.7183, 54.5982, 1.1618))
    val y2 = when (val tryResult = when (val tryResult = x1.exp()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads2 = when (val tryResult = y2.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX2 = when (val tryResult = grads2.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y2, 3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(403.429, 7.389, 2980.958, 1.35))
    // exp(x)^2 = exp(2*x)
    check(when (val tryResult = testutils.toVec1Round(gradX2, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(806.86, 14.78, 5961.92, 2.7))
    val y3 = when (val tryResult = x1.sin()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads3 = when (val tryResult = y3.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX3 = when (val tryResult = grads3.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y3, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.1411, 0.8415, -0.7568, 0.1494))
    check(when (val tryResult = testutils.toVec1Round(gradX3, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.99, 0.5403, -0.6536, 0.9888))
    val y4 = when (val tryResult = x1.cos()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads4 = when (val tryResult = y4.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX4 = when (val tryResult = grads4.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y4, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.99, 0.5403, -0.6536, 0.9888))
    check(when (val tryResult = testutils.toVec1Round(gradX4, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.1411, -0.8415, 0.7568, -0.1494))
    val y5 = when (val tryResult = x1.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads5 = when (val tryResult = y5.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX5 = when (val tryResult = grads5.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y5.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(9.0, 1.0, 16.0, 0.0225))
    check(when (val tryResult = gradX5.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(6.0, 2.0, 8.0, 0.3))
    val y6 = when (val tryResult = when (val tryResult = x1.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sqrt()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads6 = when (val tryResult = y6.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX6 = when (val tryResult = grads6.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y6.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(3.0, 1.0, 4.0, 0.15))
    check(when (val tryResult = testutils.toVec1Round(gradX6, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0, 1.0, 1.0, 1.0))
    val y7 = when (val tryResult = x1.neg()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads7 = when (val tryResult = y7.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX7 = when (val tryResult = grads7.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y7.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-3.0, -1.0, -4.0, -0.15))
    check(when (val tryResult = gradX7.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-1.0, -1.0, -1.0, -1.0))
    val y8 = when (val tryResult = x1.affine(0.2, 1.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads8 = when (val tryResult = y8.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX8 = when (val tryResult = grads8.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y8.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.6, 1.2, 1.8, 1.03))
    check(when (val tryResult = gradX8.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.2, 0.2, 0.2, 0.2))
    val y9 = when (val tryResult = when (val tryResult = Tensor.new(1.0f, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.broadcastDiv(x1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads9 = when (val tryResult = y9.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX9 = when (val tryResult = grads9.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y9, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.3333, 1.0, 0.25, 6.6667))
    check(when (val tryResult = gradX9.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.11111111, -1.0, -0.0625, -44.444443))
    val y10 = when (val tryResult = x1.broadcastDiv(when (val tryResult = Tensor.new(0.5f, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads10 = when (val tryResult = y10.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX10 = when (val tryResult = grads10.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y10.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(6.0, 2.0, 8.0, 0.3))
    check(when (val tryResult = gradX10.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.0, 2.0, 2.0, 2.0))
    val x2 = when (val tryResult = Var.new(listOf(3.0f, 1.0, 4.0, 0.15), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y11 = when (val tryResult = x2.powf(2.5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads11 = when (val tryResult = y11.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX11 = when (val tryResult = grads11.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y11, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(15.59, 1.0, 32.0, 0.01))
    check(when (val tryResult = testutils.toVec1Round(gradX11, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(12.99, 2.5, 20.0, 0.15))
    val y12 = when (val tryResult = x2.tanh()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads12 = when (val tryResult = y12.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX12 = when (val tryResult = grads12.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y12, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0, 0.76, 1.0, 0.15))
    check(when (val tryResult = testutils.toVec1Round(gradX12, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.01, 0.42, 0.0, 0.98))
    // testing compared to pytorch nn.GELU(approximate = `tanh`)
    val y13 = when (val tryResult = x2.gelu()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads13 = when (val tryResult = y13.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX13 = when (val tryResult = grads13.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y13, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.9964, 0.8412, 3.9999, 0.0839))
    check(when (val tryResult = testutils.toVec1Round(gradX13, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0116, 1.0830, 1.0003, 0.6188))
    // Testing compared to pytorch torch.erf
    //
    // import torch
    // x = torch.tensor([3.0, 1.0, 4.0, 0.15], requiresGrad=True)
    // y = x.erf()
    // print(y)
    // loss = y.sum()
    // loss.backward()
    // print(x.grad)
    val y14 = when (val tryResult = x2.erf()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads14 = when (val tryResult = y14.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX14 = when (val tryResult = grads14.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y14, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0, 0.8427, 1.0, 0.168))
    check(when (val tryResult = testutils.toVec1Round(gradX14, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.0001, 0.4151, 0.0, 1.1033))
    // Testing compared to pytorch nn.GELU(approximate = `none`)
    //
    // import torch
    // import torch.nn.functional as F
    // x = torch.tensor([3.0, 1.0, 4.0, 0.15], requiresGrad=True)
    // y = F.gelu(x, approximate='none')
    // print(y)
    // loss = y.sum()
    // loss.backward()
    // print(x.grad)
    val y15 = when (val tryResult = x2.geluErf()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads15 = when (val tryResult = y15.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX15 = when (val tryResult = grads15.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y15, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.9960, 0.8413, 3.9999, 0.0839))
    check(when (val tryResult = testutils.toVec1Round(gradX15, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0119, 1.0833, 1.0005, 0.6188))
    // Testing compared to pytorch elu
    //
    // import torch
    // import torch.nn.functional as F
    // x = torch.tensor([-1.0, 0.0, -2.0, 3.0], requiresGrad=True)
    // y = F.elu(x, alpha=2.0)
    // print(y)
    // loss = y.min
    // loss = y.sum()
    // loss.backward()
    // print(x.grad)
    val eluX = when (val tryResult = Var.new(floatArrayOf(-1.0f, 0.0f, -2.0f, 3.0f), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y16 = when (val tryResult = eluX.elu(2.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads16 = when (val tryResult = y16.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX16 = when (val tryResult = grads16.get(eluX).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y16, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-1.2642, 0.0000, -1.7293, 3.0000))
    check(when (val tryResult = testutils.toVec1Round(gradX16, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.7358, 2.0000, 0.2707, 1.0000))
    // testing compared to pytorch nn.Silu()
    val y17 = when (val tryResult = x2.silu()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads17 = when (val tryResult = y17.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX17 = when (val tryResult = grads17.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec1Round(y17, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.8577, 0.7311, 3.9281, 0.0806))
    check(when (val tryResult = testutils.toVec1Round(gradX17, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0881, 0.9277, 1.0527, 0.5747))
    if (device.isCpu()) {
        val x3 = when (val tryResult = Var.new(listOf(listOf(listOf(1.0f, 2.0, 3.0), listOf(4.0, 5.0, 6.0), listOf(7.0, 8.0, 9.0))), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val y18 = when (val tryResult = when (val tryResult = x3.interpolate1d(12)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(36)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val z = when (val tryResult = Tensor.new(listOf(1.0f, 02.0, 03.0, 04.0, 05.0, 06.0, 07.0, 08.0, 09.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val loss = when (val tryResult = when (val tryResult = when (val tryResult = y18.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.matmul(when (val tryResult = z.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val grads18 = when (val tryResult = loss.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val gradX18 = when (val tryResult = grads18.get(x3).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = testutils.toVec3Round(gradX18, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(10.0f, 26.0, 42.0), listOf(58.0, 74.0, 90.0), listOf(106.0, 122.0, 138.0))))
    }
    // manually checked: see comments
    val x4 = when (val tryResult = Var.new(listOf(listOf(listOf(listOf(1.0f, 2.0, 3.0), listOf(4.0, 5.0, 6.0), listOf(7.0, 8.0, 9.0)))), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y19 = when (val tryResult = when (val tryResult = x4.interpolate2d(6, 6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(36)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val z1 = when (val tryResult = Tensor.new(listOf(1.0f, 02.0, 03.0, 04.0, 05.0, 06.0, 07.0, 08.0, 09.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // gradient should be
    // row 1
    // 1+2+7+8 = 18
    // 3+4+9+10 = 26
    // 5+6+11+12 = 34
    // row 2
    // 13+14+19+20 = 66
    // 15+16+21+22 = 74
    // 17+18+23+24 = 82
    // row 3
    // 25+26+31+32 = 114
    // 27+28+33+34 = 122
    // 29+30+35+36 = 130
    val loss1 = when (val tryResult = when (val tryResult = when (val tryResult = y19.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.matmul(when (val tryResult = z1.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads19 = when (val tryResult = loss1.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX19 = when (val tryResult = grads19.get(x4).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec2Round(when (val tryResult = gradX19.flatten(0, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(18.0f, 26.0, 34.0), listOf(66.0, 74.0, 82.0), listOf(114.0, 122.0, 130.0)))
    // manually checked: see comments
    val x5 = when (val tryResult = Var.new(listOf(listOf(listOf(listOf(1.0f, 2.0), listOf(4.0, 5.0)))), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y20 = when (val tryResult = when (val tryResult = x5.interpolate2d(6, 6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(36)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val z2 = when (val tryResult = Tensor.new(listOf(1.0f, 02.0, 03.0, 04.0, 05.0, 06.0, 07.0, 08.0, 09.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // gradient should be
    // row 1
    // 1+2+3+7+8+9+13+14+15 = 72
    // 4+5+6+10+11+12+16+17+18 = 99
    // row 2
    // 19+20+21+25+26+27+31+32+33 = 234
    // 22+23+24+28+29+30+34+35+36 = 243
    val loss2 = when (val tryResult = when (val tryResult = when (val tryResult = y20.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.matmul(when (val tryResult = z2.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads20 = when (val tryResult = loss2.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX20 = when (val tryResult = grads20.get(x5).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec2Round(when (val tryResult = gradX20.flatten(0, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(72.0f, 99.0), listOf(234.0, 261.0)))
    // manually checked: see comments
    val x6 = when (val tryResult = Var.new(listOf(listOf(listOf(listOf(1.0f, 2.0), listOf(4.0, 5.0)), listOf(listOf(6.0f, 7.0), listOf(8.0, 9.0)))), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y21 = when (val tryResult = when (val tryResult = x6.interpolate2d(4, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val z3 = when (val tryResult = Tensor.new(listOf(1.0f, 02.0, 03.0, 04.0, 05.0, 06.0, 07.0, 08.0, 09.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // gradient should be
    // m1r1
    // 1+2+5+6=14
    // 3+4+7+8=22
    // m1r2
    // 9+10+13+14=46
    // 11+12+15+16=54
    // m2r1
    // 17+18+21+22=78
    // 19+20+23+24=86
    // m2r2
    // 25+26+29+30=110
    // 27+28+31+32=118
    val loss3 = when (val tryResult = when (val tryResult = when (val tryResult = y21.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.matmul(when (val tryResult = z3.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads21 = when (val tryResult = loss3.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX21 = when (val tryResult = grads21.get(x6).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradX21.flatten(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(14.0f, 22.0), listOf(46.0, 54.0)), listOf(listOf(78.0, 86.0), listOf(110.0, 118.0))))
    // manually checked: see comments
    val x7 = when (val tryResult = Var.new(listOf(listOf(listOf(listOf(1.0f, 2.0), listOf(4.0, 5.0))), listOf(listOf(listOf(6.0f, 7.0), listOf(8.0, 9.0)))), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y22 = when (val tryResult = when (val tryResult = x7.interpolate2d(4, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val z4 = when (val tryResult = Tensor.new(listOf(1.0f, 02.0, 03.0, 04.0, 05.0, 06.0, 07.0, 08.0, 09.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // gradient should be
    // m1r1
    // 1+2+5+6=14
    // 3+4+7+8=22
    // m1r2
    // 9+10+13+14=46
    // 11+12+15+16=54
    // m2r1
    // 17+18+21+22=78
    // 19+20+23+24=86
    // m2r2
    // 25+26+29+30=110
    // 27+28+31+32=118
    val loss4 = when (val tryResult = when (val tryResult = when (val tryResult = y22.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.matmul(when (val tryResult = z4.unsqueeze(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads22 = when (val tryResult = loss4.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX22 = when (val tryResult = grads22.get(x7).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradX22.flatten(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(14.0f, 22.0), listOf(46.0, 54.0)), listOf(listOf(78.0, 86.0), listOf(110.0, 118.0))))
    return RustResult.Ok(Unit)
}

public fun binaryGrad(device: Device): Result<Unit> {
    val x = when (val tryResult = Var.new(listOf(3.0f, 1.0, -4.0, -1.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val x1 = x.asTensor()
    // leaky relu
    val y = when (val tryResult = x1.maximum(when (val tryResult = (x1 * 0.1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = y.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX = when (val tryResult = grads.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = x1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(3.0, 1.0, -4.0, -1.0))
    check(when (val tryResult = y.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(3.0, 1.0, -0.4, -0.1))
    check(when (val tryResult = gradX.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0, 1.0, 0.1, 0.1))
    val y1 = when (val tryResult = x1.minimum(when (val tryResult = (x1 * 0.1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads1 = when (val tryResult = y1.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX1 = when (val tryResult = grads1.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.3, 0.1, -4.0, -1.0))
    check(when (val tryResult = gradX1.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.1, 0.1, 1.0, 1.0))
    // This one is easy to mess up, we want the gradient to be one as it is the identity function.
    val y2 = when (val tryResult = x1.minimum(x1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads2 = when (val tryResult = y2.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX2 = when (val tryResult = grads2.get(x1).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = y2.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(3.0, 1.0, -4.0, -1.0))
    check(when (val tryResult = gradX2.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1.0, 1.0, 1.0, 1.0))
    val xVar = when (val tryResult = Var.new(listOf(3.0f, 1.0, -4.0, -1.0, 5.0, 9.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val x2 = xVar.asTensor()
    val yVar = when (val tryResult = Var.new(listOf(2.0f, 7.0, 1.0), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val y3 = yVar.asTensor()
    val ss = when (val tryResult = when (val tryResult = when (val tryResult = x2.reshape(Pair(2, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sliceScatter0(when (val tryResult = y3.reshape(Pair(1, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads3 = when (val tryResult = ss.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradX3 = when (val tryResult = grads3.get(x2).context("no grad for x")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradY = when (val tryResult = grads3.get(y3).context("no grad for y")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = ss.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(9.0, 1.0, 16.0), listOf(4.0, 49.0, 1.0)))
    check(when (val tryResult = gradX3.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(6.0, 2.0, -8.0, 0.0, 0.0, 0.0))
    check(when (val tryResult = gradY.toVec1<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(4.0, 14.0, 2.0))
    return RustResult.Ok(Unit)
}

public fun indexSelectStridedIdsGrad(device: Device): Result<Unit> {
    val w = when (val tryResult = Var.new(listOf(listOf(1.0f, 2.0, 3.0), listOf(4.0, 5.0, 6.0), listOf(7.0, 8.0, 9.0)), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val allIds = when (val tryResult = Tensor.new(listOf(uintArrayOf(0u, 1u), listOf(2, 1)), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val ids = when (val tryResult = allIds.i(Pair(0 until 0, 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(!ids.isContiguous())
    val y = when (val tryResult = w.indexSelect(ids, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = when (val tryResult = y.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradW = when (val tryResult = grads.get(w).context("no grad for w")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = gradW.toVec2<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(1.0, 1.0, 1.0), listOf(0.0, 0.0, 0.0), listOf(1.0, 1.0, 1.0)))
    return RustResult.Ok(Unit)
}

public class GradTestsTests {
    @kotlin.test.Test
    public fun testFlipBackprop(): Result<Unit> {
        val device = Device.Cpu
        // Create a tensor (leaf node) that requires gradients
        val x = when (val tryResult = Var.ones(Pair(2, 2), DType.F64, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val weights = when (val tryResult = when (val tryResult = Tensor.arange(1.0, 5.0, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(Pair(2, 2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val y = when (val tryResult = x.matmul(weights)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val expectedY = when (val tryResult = Tensor.fromVec(mutableListOf(4.0, 6.0, 4.0, 6.0), Pair(2, 2), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = assertTensorEq(y, expectedY)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val z = when (val tryResult = y.flip(listOf(1))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val expectedZ = when (val tryResult = Tensor.fromVec(mutableListOf(6.0, 4.0, 6.0, 4.0), Pair(2, 2), device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = assertTensorEq(z, expectedZ)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val loss = when (val tryResult = z.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val gradStore = when (val tryResult = loss.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val gradX = gradStore.getId(x.id()).unwrap()
        val flippedWeights = when (val tryResult = weights.flip(listOf(1))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val dlossDy = when (val tryResult = Tensor.ones(Pair(2, 2), DType.F64, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        // dloss/dx = dloss/dy @ dy/dx = ones @ weight.flip.T
        val expectedGrad = when (val tryResult = dlossDy.matmul(when (val tryResult = flippedWeights.t()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = assertTensorEq(gradX, expectedGrad)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(Unit)
    }
}
