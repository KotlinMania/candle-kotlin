// port-lint: tests tests/display_tests.rs
@file:OptIn(ExperimentalUnsignedTypes::class)

package io.github.kotlinmania.candle.displaytests

import io.github.kotlinmania.anyhow.Result
import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.candle.device.Cpu
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public class DisplayTestsTests {
    @kotlin.test.Test
    public fun displayScalar(): Result<Unit> {
        val t = when (val tryResult = Tensor.new(1234u, Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s = "$t"
        check(s == "[1234]\nTensor[[], u32]")
        val t1 = when (val tryResult = when (val tryResult = t.toDtype(DType.F32)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.neg()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s1 = "${when (val tryResult = (t1 / 10.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }}"
        check(s1 == "[-123.4000]\nTensor[[], f32]")
        val s2 = "${when (val tryResult = (t1 / 1e8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }}"
        check(s2 == "[-1.2340e-5]\nTensor[[], f32]")
        val s3 = "${when (val tryResult = (t1 * 1e8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }}"
        check(s3 == "[-1.2340e11]\nTensor[[], f32]")
        val s4 = "${when (val tryResult = (t1 * 0.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }}"
        check(s4 == "[0.]\nTensor[[], f32]")
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun displayVector(): Result<Unit> {
        val t = when (val tryResult = Tensor.new<UIntArray>(listOf(), Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s = "$t"
        check(s == "[]\nTensor[[0], u32]")
        when (val tryResult = Tensor.new(doubleArrayOf(0.1234567, 1.0, -1.2, 4.1, Double.NaN), Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s1 = "$t"
        check(s1 == "[ 0.1235,  1.0000, -1.2000,  4.1000,     NaN]\nTensor[[5], f64]")
        when (val tryResult = (when (val tryResult = Tensor.ones(50, DType.F32, Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * 42.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s2 = "\n$t"
        val expected = "\n[42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42.,\n 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42.,\n 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42., 42.,\n 42., 42.]\nTensor[[50], f32]"
        check(s2 == expected)
        when (val tryResult = (when (val tryResult = Tensor.ones(11000, DType.F32, Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * 42.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s3 = "$t"
        check(s3 == "[42., 42., 42., ..., 42., 42., 42.]\nTensor[[11000], f32]")
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun displayMultiDim(): Result<Unit> {
        val t = when (val tryResult = (when (val tryResult = Tensor.ones(Pair(200, 100), DType.F32, Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } * 42.0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val s = "\n$t"
        val expected = "\n[[42., 42., 42., ..., 42., 42., 42.],\n [42., 42., 42., ..., 42., 42., 42.],\n [42., 42., 42., ..., 42., 42., 42.],\n ...\n [42., 42., 42., ..., 42., 42., 42.],\n [42., 42., 42., ..., 42., 42., 42.],\n [42., 42., 42., ..., 42., 42., 42.]]\nTensor[[200, 100], f32]"
        check(s == expected)
        when (val tryResult = t.reshape(listOf(2, 1, 1, 100, 100))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val t2 = "\n$t"
        val expected1 = "\n[[[[[42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.],\n    ...\n    [42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.]]]],\n [[[[42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.],\n    ...\n    [42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.],\n    [42., 42., 42., ..., 42., 42., 42.]]]]]\nTensor[[2, 1, 1, 100, 100], f32]"
        check(t2 == expected1)
        return RustResult.Ok(Unit)
    }
}
