// port-lint: tests tests/conv_tests.rs
package io.github.kotlinmania.candle.convtests

import io.github.kotlinmania.anyhow.Result
import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.candle.Var
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.cmp.max
import io.github.kotlinmania.rustlang.core.intrinsics.kmFabsf32
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// This test is based on the following script.
// import torch
// torch.manualSeed(4242)
//
// t = torch.randn((1, 4, 5))
// w = torch.randn((2, 4, 3))
// print(t.flatten())
// print(w.flatten())
// res = torch.nn.functional.conv1d(t, w)
// print(res.flatten())
// res = torch.nn.functional.conv1d(t, w, padding=1)
// print(res.flatten())
//
// wT = w.transpose(0, 1)
// res = torch.nn.functional.convTranspose1d(t, wT)
// print(res.shape)
// print(res)
// res = torch.nn.functional.convTranspose1d(t, wT, groups=2)
// print(res.shape)
// print(res)
//
public fun conv1d(dev: Device): Result<Unit> {
    val t = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.1866f, 0.4145f, 1.8025f, -0.1536f, 2.2013f, -0.6836f, 0.2477f, 1.3127f, -0.6957f, 0.3278f, -1.0124f, 0.5599f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(Triple(1, 4, 5))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(-0.8404f, -0.3490f, 0.0130f, 1.3123f, 0.1763f, -1.9249f, 1.4270f, 0.9421f, 0.8670f, -0.7181f, -1.1111f, 0.8869f, -1.2429f, 1.8357f, 1.6052f, -1.3844f, 0.3951f, -1.2036f, 0.6686f, 1.6261f, -0.6451f, -0.0840f, -1.4247f, 0.5512f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(Triple(2, 4, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t.conv1d(w, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 2, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.6357, -1.3336, 4.1393, -1.1784, 3.5675, 0.5069))
    val res1 = when (val tryResult = t.conv1d(w, 1, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res1.dims() == listOf(1, 2, 5))
    // Same as pytorch default padding: use zeros.
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res1.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.4509, 2.6357, -1.3336, 4.1393, 0.5657, 1.8091, -1.1784, 3.5675, 0.5069, 3.3352))
    val res2 = run {
        val t1 = when (val tryResult = Tensor.cat(listOf(when (val tryResult = t.zerosLike()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, t, when (val tryResult = t.zerosLike()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }), 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = t1.conv1d(w, 1, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    }
    check(res2.dims() == listOf(3, 2, 5))
    // Same as pytorch default padding: use zeros.
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = when (val tryResult = res2.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = when (val tryResult = res2.i(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.4509, 2.6357, -1.3336, 4.1393, 0.5657, 1.8091, -1.1784, 3.5675, 0.5069, 3.3352))
    val w1 = when (val tryResult = w.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // The CPU kernels applied in the contiguous and non contiguous cases are different.
    for (w2 in listOf(w1.clone(), when (val tryResult = w1.contiguous()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })) {
        val res3 = when (val tryResult = t.convTranspose1d(w2, 0, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(res3.dims() == listOf(1, 2, 7))
        check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res3.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.0699, -1.2899, 8.3018, 5.5873, 2.4572, -2.6143, -0.0706, 1.8765, 4.8318, 1.1538, 4.7076, -5.9745, -0.8276, 1.621))
        val res4 = when (val tryResult = t.convTranspose1d(w2, 0, 0, 1, 1, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(res4.dims() == listOf(1, 4, 7))
        check(when (val tryResult = testutils.toVec2Round(when (val tryResult = res4.squeeze(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(-1.5596, -1.8099, 2.0407, 4.8764, -0.1743, -0.735, -0.7819), listOf(0.7816, 3.8152, -0.5926, 2.2515, -5.1844, -0.3157, 1.4721), listOf(1.6295, 0.52, 6.2611, 0.7109, 2.6315, -1.8793, 0.7113), listOf(1.0949, 1.0166, 1.7464, 2.4561, -0.79, -0.5119, 0.1488)))
    }
    return RustResult.Ok(Unit)
}

public fun conv1dSmall(dev: Device): Result<Unit> {
    val t = when (val tryResult = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(Triple(1, 1, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = when (val tryResult = Tensor.new(listOf(1.0f, 0.0, 0.0), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.reshape(Triple(1, 1, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t.conv1d(w, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 1, 2))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.4056, -0.8689))
    val res1 = when (val tryResult = t.conv1d(w, 1, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res1.dims() == listOf(1, 1, 4))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res1.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.0, 0.4056, -0.8689, -0.0773))
    return RustResult.Ok(Unit)
}

// This test is based on the following script.
// import torch
// torch.manualSeed(4242)
//
// t = torch.randn((1, 4, 5, 5))
// w = torch.randn((2, 4, 3, 3))
// print(t.flatten())
// print(w.flatten())
// res = torch.nn.functional.conv2d(t, w)
// print(res.flatten())
//
// wT = w.transpose(0, 1)
// res = torch.nn.functional.convTranspose2d(t, wT)
// print(res.shape)
// print(res)
//
// res = torch.nn.functional.conv2d(t, w, dilation=2)
// print(res.shape)
// print(res[0])
//
// res = torch.nn.functional.convTranspose2d(t, wT, dilation=2)
// print(res.shape)
// print(res)
//
public fun conv2d(dev: Device): Result<Unit> {
    val t = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f, -2.8012f, -1.5059f, 0.3972f, 1.0852f, 0.4997f, 3.0616f, 1.6541f, 0.0964f, -0.8338f, -1.6523f, -0.8323f, -0.1699f, 0.0823f, 0.3526f, 0.6843f, 0.2395f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.6047f, 0.3770f, -0.6266f, 0.3529f, 2.2013f, -0.6836f, 0.2477f, 1.3127f, -0.2260f, 0.2622f, -1.2974f, -0.8140f, -0.8404f, -0.3490f, 0.0130f, 1.3123f, 1.7569f, -0.3956f, -1.8255f, 0.1727f, -0.3538f, 2.6941f, 1.0529f, 0.4219f, -0.2071f, 1.1586f, 0.4717f, 0.3865f, -0.5690f, -0.5010f, -0.1310f, 0.7796f, 0.6630f, -0.2021f, 2.6090f, 0.2049f, 0.6466f, -0.5042f, -0.0603f, -1.6538f, -1.2429f, 1.8357f, 1.6052f, -1.3844f, 0.3323f, -1.3712f, 0.9634f, -0.4799f, -0.6451f, -0.0840f, -1.4247f, 0.5512f, -0.1747f, -0.5509f, -0.3742f, 0.3790f, -0.4431f, -0.4720f, -0.7890f, 0.2620f, 0.7875f, 0.5377f, -0.6779f, -0.8088f, 1.9098f, 1.2006f, -0.8f, -0.4983f, 1.5480f, 0.8265f, -0.1025f, 0.5138f, 0.5748f, 0.3821f, -0.4607f, 0.0085f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = Tensor.new(floatArrayOf(-0.9325f, 0.6451f, -0.8537f, 0.2378f, 0.8764f, -0.1832f, 0.2987f, -0.6488f, -0.2273f, -2.4184f, -0.1192f, -0.4821f, -0.5079f, -0.5766f, -2.4729f, 1.6734f, 0.4558f, 0.2851f, 1.1514f, -0.9013f, 1.0662f, -0.1817f, -0.0259f, 0.1709f, 0.5367f, 0.7513f, 0.8086f, -2.2586f, -0.5027f, 0.9141f, -1.3086f, -1.3343f, -1.5669f, -0.1657f, 0.7958f, 0.1432f, 0.3896f, -0.4501f, 0.1667f, 0.0714f, -0.0952f, 1.2970f, -0.1674f, -0.3178f, 1.0677f, 0.3060f, 0.7080f, 0.1914f, 1.1679f, -0.3602f, 1.9265f, -1.8626f, -0.5112f, -0.0982f, 0.2621f, 0.6565f, 0.5908f, 1.0089f, -0.1646f, 1.8032f, -0.6286f, 0.2016f, -0.3370f, 1.2555f, 0.8009f, -0.6488f, -0.4652f, -1.5685f, 1.5860f, 0.5583f, 0.4623f, 0.6026f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val t1 = when (val tryResult = t.reshape(listOf(1, 4, 5, 5))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w1 = when (val tryResult = w.reshape(listOf(2, 4, 3, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t1.conv2d(w1, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 2, 3, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-4.2812, 2.0923, 5.2187, 7.5184, 0.752, -14.9426, 10.0087, 4.391, 0.2918, 1.6715, 10.389, 3.6023, -4.2808, 0.2672, 5.3646, -5.2023, -2.1955, -9.4075))
    val res1 = run {
        val t2 = when (val tryResult = Tensor.cat(listOf(when (val tryResult = t1.zerosLike()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, t1, when (val tryResult = t1.zerosLike()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }), 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = t2.conv2d(w1, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    }
    check(res1.dims() == listOf(3, 2, 3, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = when (val tryResult = res1.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = when (val tryResult = res1.i(1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-4.2812, 2.0923, 5.2187, 7.5184, 0.752, -14.9426, 10.0087, 4.391, 0.2918, 1.6715, 10.389, 3.6023, -4.2808, 0.2672, 5.3646, -5.2023, -2.1955, -9.4075))
    val res2 = when (val tryResult = t1.convTranspose2d(when (val tryResult = w1.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 0, 0, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res2.dims() == listOf(1, 2, 7, 7))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = res2.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(-1.9918, 2.6797, -0.4599, -1.6037, 1.4131, -2.4012, 2.9277), listOf(1.8016, -3.5361, 1.0757, 3.5395, -8.2168, -3.2023, 0.5375), listOf(0.8243, 1.8675, 7.8929, -4.0746, -6.4415, 5.1139, 1.6889), listOf(0.2722, 8.9679, 3.3477, 1.8514, -4.2896, -3.8228, -7.5632), listOf(-8.5412, -5.8142, -7.1587, -1.6095, 0.4651, 0.2748, -2.0985), listOf(2.0833, -0.6482, -12.1692, -4.1284, -2.9765, -0.0656, -4.5114), listOf(5.307, 2.6957, 2.3087, 1.0478, 0.7808, -1.1519, -0.9579)), listOf(listOf(1.089, 0.1872, -0.6408, -0.9897, 0.8503, 1.1019, -0.9211), listOf(-0.1741, -0.2915, 4.2472, 1.9417, 1.65, 0.6303, -4.7131), listOf(1.6555, 2.4026, -2.9293, 2.9953, 0.5328, 3.5873, -0.9621), listOf(-1.4289, -3.2787, 4.1747, -6.0341, -4.6341, -5.7945, 4.142), listOf(7.5973, 6.4431, 5.9872, 2.1639, -8.6566, 3.3143, -3.4059), listOf(-0.8775, -3.048, 11.6543, 0.6442, 2.3218, -0.4765, 1.1516), listOf(-5.5423, -2.5188, 1.0754, -0.0563, -2.9386, -1.1504, 1.0171))))
    // Dilations.
    val res3 = when (val tryResult = t1.conv2d(w1, 0, 1, 2, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res3.dims() == listOf(1, 2, 1, 1))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res3.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(2.45, -2.3504))
    // Transpose and dilations.
    val res4 = when (val tryResult = t1.convTranspose2d(when (val tryResult = w1.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 0, 0, 1, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res4.dims() == listOf(1, 2, 9, 9))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = res4.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(-1.9918, 3.1652, -0.6778, -4.3442, 4.4351, 0.6652, -3.0124, -0.6031, 2.9277), listOf(2.7036, -1.7156, -0.3969, 1.0516, 1.6381, -2.8886, -0.205, 2.4682, -1.0499), listOf(-0.9459, 3.1631, 3.707, -4.8369, -8.5166, -1.4496, -2.7559, -3.2698, 1.4376), listOf(-0.2157, 3.7786, -2.0252, -4.2633, 3.6731, -1.5142, 5.9391, -0.2622, -0.141), listOf(-6.8121, -3.1744, 1.5945, 3.0637, -9.6088, 1.4446, 2.9489, -3.0082, -7.3822), listOf(0.2371, 3.3303, 0.3861, 2.2646, -4.6784, 4.1235, -0.0109, 0.3176, -0.03), listOf(-2.5339, -2.9564, -3.4518, -4.4594, -9.1873, -1.9709, -0.4676, 0.51, -3.5024), listOf(4.007, 0.3067, -2.2954, 1.1105, -0.1992, 1.6372, -2.9268, 0.2807, -1.2787), listOf(5.307, 1.1317, 1.3518, 0.9049, 3.8116, -0.4075, -0.8874, -0.2241, -0.9579)), listOf(listOf(1.089, -0.6483, 0.0726, -0.4752, -1.3283, 1.7103, 1.0703, 0.1076, -0.9211), listOf(-0.8629, 0.1376, 0.3202, 2.0955, 0.9696, 2.8988, -1.0012, 1.5049, -0.1278), listOf(1.9286, -1.5255, -2.9563, 2.4589, 3.3611, -0.6951, 0.3525, -1.7724, -5.9861), listOf(1.1226, 2.1561, 3.6417, 4.7546, -0.692, 4.4126, -5.1902, 6.0805, 2.3185), listOf(1.0111, 0.3604, 0.6432, -3.6605, 7.9517, -9.2955, -5.2988, -3.7803, -2.0642), listOf(3.3172, -1.7967, -3.6576, -2.0942, 1.3158, 0.112, -1.7405, 2.9167, 0.7957), listOf(5.1001, 1.8995, -1.8639, 1.1262, 9.9629, 2.683, -3.6319, -1.1607, 0.5856), listOf(-4.8445, -0.5642, 4.2317, 0.0856, 1.2267, -0.5712, 1.736, 1.0997, 0.6908), listOf(-5.5423, -1.1831, -1.2176, 0.0843, 0.0446, -0.7545, -2.4798, -0.0827, 1.0171))))
    return RustResult.Ok(Unit)
}

// This test is based on the following script.
// import torch
// torch.manualSeed(4242)
//
// t = torch.randn((1, 2, 3, 3))
// w = torch.randn((1, 2, 1, 1))
// print(t.flatten())
// print(w.flatten())
// res = torch.nn.functional.conv2d(t, w)
// print(res.flatten())
//
// wT = w.transpose(0, 1)
// res = torch.nn.functional.convTranspose2d(t, wT)
// print(res.shape)
// print(res.flatten())
//
// tT = w.transpose(0, 1)
// res = torch.nn.functional.convTranspose2d(tT, w)
// print(res.shape)
// print(res.flatten())
//
public fun conv2dSmall(dev: Device): Result<Unit> {
    val t = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, 0.6843f, 0.2395f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.1866f, 0.4145f, -0.6266f, 0.3529f, 2.2013f, -0.6836f, 0.2477f, 1.3127f, -0.6957f, 0.3278f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = Tensor.new(floatArrayOf(-0.9259f, 1.3017f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val t1 = when (val tryResult = t.reshape(listOf(1, 2, 3, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w1 = when (val tryResult = w.reshape(listOf(1, 2, 1, 1))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t1.conv2d(w1, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 1, 3, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.164, -0.0111, -0.1742, 2.6437, -2.0268, 1.1823, 3.2855, -1.0324, 0.2539))
    val res1 = when (val tryResult = t1.conv2d(w1, 2, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res1.dims() == listOf(1, 1, 7, 7))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res1.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1640, -0.0111, -0.1742, 0.0, 0.0, 0.0, 0.0, 2.6437, -2.0268, 1.1823, 0.0, 0.0, 0.0, 0.0, 3.2855, -1.0324, 0.2539, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    val res2 = when (val tryResult = t1.convTranspose2d(when (val tryResult = w1.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 0, 0, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res2.dims() == listOf(1, 1, 3, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res2.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.164, -0.0111, -0.1742, 2.6437, -2.0268, 1.1823, 3.2855, -1.0324, 0.2539))
    val res3 = when (val tryResult = when (val tryResult = t1.transpose(0, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.convTranspose2d(w1, 0, 0, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res3.dims() == listOf(2, 2, 3, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res3.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.3755, 0.8045, -0.6336, -0.2218, -1.1369, 0.8599, 1.5768, -0.1268, -0.1728, 0.528, -1.131, 0.8908, 0.3118, 1.5984, -1.2089, -2.2168, 0.1783, 0.2429, -0.3838, 0.5802, -0.3268, -2.0382, 0.6329, -0.2293, -1.2154, 0.6441, -0.3035, 0.5396, -0.8156, 0.4594, 2.8654, -0.8898, 0.3224, 1.7087, -0.9056, 0.4267))
    return RustResult.Ok(Unit)
}

public fun conv2dSmaller(dev: Device): Result<Unit> {
    val t = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, 0.6843f, 0.2395f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.1866f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = Tensor.new(listOf(1.0f, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val t1 = when (val tryResult = t.reshape(listOf(1, 1, 3, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w1 = when (val tryResult = w.reshape(listOf(1, 1, 3, 3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t1.conv2d(w1, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 1, 1, 1))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-0.6197))
    return RustResult.Ok(Unit)
}

// This test is based on the following script.
// import torch
// torch.manualSeed(4242)
//
// t = torch.randn((1, 2, 4, 2))
// w = torch.randn((1, 2, 1, 1))
// print(t.flatten())
// print(w.flatten())
// res = torch.nn.functional.conv2d(t, w)
// print(res.flatten())
//
public fun conv2dNonSquare(dev: Device): Result<Unit> {
    val t = when (val tryResult = Tensor.new(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f, -2.8012f, -1.5059f, 0.3972f, 1.0852f, 0.4997f, 3.0616f, 1.6541f, 0.0964f, -0.8338f, -1.6523f, -0.8323f, -0.1699f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = Tensor.new(floatArrayOf(-1.1351f, 1.3841f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val t1 = when (val tryResult = t.reshape(listOf(1, 2, 4, 2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w1 = when (val tryResult = w.reshape(listOf(1, 2, 1, 1))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t1.conv2d(w1, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 1, 4, 2))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = res.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0.2312, 5.2238, 2.3772, 1.9076, 2.0256, -0.5776, -1.6028, -1.467))
    return RustResult.Ok(Unit)
}

//
// import torch
// torch.manualSeed(4242)
//
// t = torch.randn((1, 4, 5, 5), requiresGrad=True)
// w = torch.randn((2, 4, 3, 3), requiresGrad=True)
// print(t.flatten())
// print(w.flatten())
// res = torch.nn.functional.conv2d(t, w)
// print(res.flatten())
// loss = (res ** 2).sum()
// print(loss)
// loss.backward()
// print(t.grad.shape)
// print(t.grad.flatten())
// print(w.grad.shape)
// print(w.grad.flatten())
//
// t.grad.zero_()
// w.grad.zero_()
// res = torch.nn.functional.conv2d(t, w, stride=2)
// print(res.flatten())
// loss = (res ** 2).sum()
// print(loss)
// loss.backward()
// print(t.grad.shape)
// print(t.grad[0])
// print(w.grad.shape)
// print(w.grad[0])
//
public fun conv2dGrad(dev: Device): Result<Unit> {
    val t = when (val tryResult = Var.fromSlice(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f, -2.8012f, -1.5059f, 0.3972f, 1.0852f, 0.4997f, 3.0616f, 1.6541f, 0.0964f, -0.8338f, -1.6523f, -0.8323f, -0.1699f, 0.0823f, 0.3526f, 0.6843f, 0.2395f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.6047f, 0.3770f, -0.6266f, 0.3529f, 2.2013f, -0.6836f, 0.2477f, 1.3127f, -0.2260f, 0.2622f, -1.2974f, -0.8140f, -0.8404f, -0.3490f, 0.0130f, 1.3123f, 1.7569f, -0.3956f, -1.8255f, 0.1727f, -0.3538f, 2.6941f, 1.0529f, 0.4219f, -0.2071f, 1.1586f, 0.4717f, 0.3865f, -0.5690f, -0.5010f, -0.1310f, 0.7796f, 0.6630f, -0.2021f, 2.6090f, 0.2049f, 0.6466f, -0.5042f, -0.0603f, -1.6538f, -1.2429f, 1.8357f, 1.6052f, -1.3844f, 0.3323f, -1.3712f, 0.9634f, -0.4799f, -0.6451f, -0.0840f, -1.4247f, 0.5512f, -0.1747f, -0.5509f, -0.3742f, 0.3790f, -0.4431f, -0.4720f, -0.7890f, 0.2620f, 0.7875f, 0.5377f, -0.6779f, -0.8088f, 1.9098f, 1.2006f, -0.8f, -0.4983f, 1.5480f, 0.8265f, -0.1025f, 0.5138f, 0.5748f, 0.3821f, -0.4607f, 0.0085f), listOf(1, 4, 5, 5), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w = when (val tryResult = Var.fromSlice(floatArrayOf(-0.9325f, 0.6451f, -0.8537f, 0.2378f, 0.8764f, -0.1832f, 0.2987f, -0.6488f, -0.2273f, -2.4184f, -0.1192f, -0.4821f, -0.5079f, -0.5766f, -2.4729f, 1.6734f, 0.4558f, 0.2851f, 1.1514f, -0.9013f, 1.0662f, -0.1817f, -0.0259f, 0.1709f, 0.5367f, 0.7513f, 0.8086f, -2.2586f, -0.5027f, 0.9141f, -1.3086f, -1.3343f, -1.5669f, -0.1657f, 0.7958f, 0.1432f, 0.3896f, -0.4501f, 0.1667f, 0.0714f, -0.0952f, 1.2970f, -0.1674f, -0.3178f, 1.0677f, 0.3060f, 0.7080f, 0.1914f, 1.1679f, -0.3602f, 1.9265f, -1.8626f, -0.5112f, -0.0982f, 0.2621f, 0.6565f, 0.5908f, 1.0089f, -0.1646f, 1.8032f, -0.6286f, 0.2016f, -0.3370f, 1.2555f, 0.8009f, -0.6488f, -0.4652f, -1.5685f, 1.5860f, 0.5583f, 0.4623f, 0.6026f), listOf(2, 4, 3, 3), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t.conv2d(w, 0, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss = when (val tryResult = when (val tryResult = res.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec0Round(loss, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 741.12f)
    val grads = when (val tryResult = loss.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradT = grads.get(t)!!
    val gradW = grads.get(w)!!
    check(gradT.dims() == listOf(1, 4, 5, 5))
    check(gradW.dims() == listOf(2, 4, 3, 3))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = gradT.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(9.29, -2.84, -5.71, 3.38, -7.71, -19.15, 7.02, 29.1, 9.34, 34.73, -22.87, 24.35, -39.88, -14.01, 21.08, 9.94, 13.63, -34.68, 11.21, -6.26, 7.72, -6.32, -16.64, -1.08, -20.22, 21.73, -0.37, -4.06, 5.82, -3.65, -30.73, 14.55, 87.7, 31.6, 4.53, -89.78, -75.37, -57.43, -7.56, 92.96, 18.79, -4.63, -159.75, -42.47, -47.26, 52.88, 37.32, 49.0, 12.82, 2.01, -8.98, 20.18, 16.62, 12.06, 15.38, 20.0, 2.57, -15.22, 72.62, -10.75, 2.25, -31.2, 3.75, -0.2, 9.76, -0.68, 5.21, -40.44, -22.59, -61.61, 17.28, 20.41, 37.55, 5.23, 6.81, 23.54, 23.62, -9.99, -9.13, 4.87, -35.06, -26.1, 63.48, 25.81, -39.21, -70.68, -46.96, 2.33, 41.81, 82.42, -28.63, -11.78, -35.33, -10.28, -28.57, -9.13, 7.21, -9.05, -9.62, -11.25))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = gradW.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-28.92, -22.88, -141.23, 73.35, 61.07, 47.81, -20.0, -73.71, -41.82, -13.59, 21.5, 28.72, 28.57, -46.85, -90.19, 143.61, 16.68, 7.43, 18.88, -90.81, -20.29, 54.79, 82.63, 22.94, 77.81, -16.39, -13.2, 9.34, -40.39, -26.62, 5.33, -60.91, 9.09, -59.37, 7.08, 58.64, 5.55, 20.52, 2.5, -17.25, -6.8, 22.21, 30.15, -7.52, -37.46, 5.67, 22.58, 9.03, 47.05, 17.61, 37.31, -98.13, -14.61, -4.8, -6.36, 44.69, 23.34, 8.37, -13.52, 80.05, -34.24, -16.36, -12.31, 1.92, -33.62, -14.1, -49.23, -7.39, 11.5, -9.98, 9.66, 29.6))
    // Same as before but with stride.
    val res1 = when (val tryResult = t.conv2d(w, 0, 2, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss1 = when (val tryResult = when (val tryResult = res1.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec0Round(loss1, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 277.16f)
    val grads1 = when (val tryResult = loss1.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradT1 = grads1.get(t)!!
    val gradW1 = grads1.get(w)!!
    check(gradT1.dims() == listOf(1, 4, 5, 5))
    check(gradW1.dims() == listOf(2, 4, 3, 3))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradT1.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(9.29, -7.03, 0.94, 3.49, -7.71), listOf(-1.8, -7.82, 8.9, 8.46, 7.43), listOf(-25.84, 22.09, -19.27, -0.22, 1.69), listOf(4.02, 18.53, -18.37, 2.3, -24.51), listOf(7.72, -9.68, -12.34, 5.6, -20.22)), listOf(listOf(21.73, 3.39, -18.27, 3.86, -3.65), listOf(8.25, 3.73, 30.73, -8.61, -11.93), listOf(-72.15, -15.36, -17.53, -12.32, -1.61), listOf(-22.32, -7.79, -91.82, 6.44, -37.69), listOf(52.88, 14.44, 42.75, 9.88, 2.01)), listOf(listOf(-8.98, 9.91, 6.75, -4.68, 15.38), listOf(4.93, -0.33, 9.94, -1.46, 14.78), listOf(13.62, -30.63, 3.96, -3.58, -4.48), listOf(-14.13, 1.19, -34.43, 3.08, -33.83), listOf(17.28, 12.94, 31.83, -3.35, 6.81)), listOf(listOf(23.54, 6.98, -24.52, 0.52, 4.87), listOf(9.65, 6.18, 1.71, -25.23, -4.93), listOf(-54.99, -23.66, 3.19, -3.73, 18.58), listOf(-21.35, -10.39, -39.88, 28.73, -30.76), listOf(-9.13, 11.12, -14.0, -8.23, -11.25))))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradW1.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(28.34, -7.91, -45.75), listOf(21.03, 3.86, 29.86), listOf(0.72, -36.58, -35.28)), listOf(listOf(-16.04, 11.53, -16.38), listOf(29.62, -16.32, -48.35), listOf(57.5, 28.29, 25.81)), listOf(listOf(2.93, -19.6, 1.57), listOf(27.15, 53.88, -24.64), listOf(12.74, -22.6, -26.2)), listOf(listOf(-0.18, -14.86, -6.82), listOf(-19.55, -2.72, 45.9), listOf(-2.54, 36.97, 27.11))))
    // Replicate the issue from https://github.com/huggingface/candle/issues/1212
    val res2 = when (val tryResult = when (val tryResult = t.i(listOf(0 until 0, 0 until 0, 0 until 4, 0 until 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.conv2d(w, 0, 2, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss2 = when (val tryResult = when (val tryResult = res2.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec0Round(loss2, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 21.12f)
    val grads2 = when (val tryResult = loss2.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradT2 = grads2.get(t)!!
    val gradW2 = grads2.get(w)!!
    check(gradT2.dims() == listOf(1, 4, 5, 5))
    check(gradW2.dims() == listOf(2, 4, 3, 3))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradT2.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(9.29, -7.03, 7.87, 0.0, 0.0), listOf(-1.8, -7.82, 5.9, 0.0, 0.0), listOf(-3.12, 4.49, 5.52, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0)), listOf(listOf(21.73, 3.39, 4.77, 0.0, 0.0), listOf(8.25, 3.73, 27.61, 0.0, 0.0), listOf(-20.55, -5.61, -2.77, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0)), listOf(listOf(-8.98, 9.91, -7.15, 0.0, 0.0), listOf(4.93, -0.33, 4.56, 0.0, 0.0), listOf(-6.7, -5.76, -8.05, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0)), listOf(listOf(23.54, 6.98, -10.0, 0.0, 0.0), listOf(9.65, 6.18, 18.72, 0.0, 0.0), listOf(3.29, -5.27, 0.79, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0), listOf(0.0, 0.0, 0.0, 0.0, 0.0))))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradW2.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(-3.47, 7.44, 0.66), listOf(12.89, -3.4, -9.29), listOf(-14.16, -0.83, 7.14)), listOf(listOf(-3.23, 5.37, -3.02), listOf(-2.12, -11.24, 1.94), listOf(6.97, 7.2, 2.99)), listOf(listOf(-4.04, -3.31, 4.87), listOf(-6.68, -5.68, 1.73), listOf(-5.54, 4.32, 0.52)), listOf(listOf(-4.72, 1.5, 4.72), listOf(3.79, 4.04, 6.76), listOf(-4.6, 5.8, 6.93))))
    // Conv Transpose 2d Test
    // tested against following python
    // import torch
    // torch.manualSeed(4242)
    // padding = 4
    // outpadding = 2
    // dilation = 3
    // stride = 3
    // input = torch.randn((1, 4, 7, 5), requiresGrad=True)
    // kernel = torch.randn((4, 2, 3, 5), requiresGrad=True)
    // print("input", input.flatten())
    // print("kernel", kernel.flatten())
    // res = torch.nn.functional.convTranspose2d(
    // input,
    // kernel,
    // stride=stride,
    // padding=padding,
    // dilation=dilation,
    // outputPadding=outpadding,
    // )
    // res.retainGrad()
    // print(res.shape)
    // loss = (res**2).sum()
    // print(loss)
    // loss.backward()
    // print(input.grad.shape)
    // print("input grad", torch.round(input.grad, decimals=1))
    // print(kernel.grad.shape)
    // print("kernel grad", torch.round(kernel.grad.flatten(), decimals=1))
    val padding = 4
    val outpadding = 2
    val dilation = 3
    val stride = 3
    val t1 = when (val tryResult = Var.fromSlice(floatArrayOf(0.4056f, -0.8689f, -0.0773f, -1.5630f, -2.8012f, -1.5059f, 0.3972f, 1.0852f, 0.4997f, 3.0616f, 1.6541f, 0.0964f, -0.8338f, -1.6523f, -0.8323f, -0.1699f, 0.0823f, 0.3526f, 0.6843f, 0.2395f, 1.2279f, -0.9287f, -1.7030f, 0.1370f, 0.6047f, 0.3770f, -0.6266f, 0.3529f, 2.2013f, -0.6836f, 0.2477f, 1.3127f, -0.2260f, 0.2622f, -1.2974f, -0.8140f, -0.8404f, -0.3490f, 0.0130f, 1.3123f, 1.7569f, -0.3956f, -1.8255f, 0.1727f, -0.3538f, 2.6941f, 1.0529f, 0.4219f, -0.2071f, 1.1586f, 0.4717f, 0.3865f, -0.5690f, -0.5010f, -0.1310f, 0.7796f, 0.6630f, -0.2021f, 2.6090f, 0.2049f, 0.6466f, -0.5042f, -0.0603f, -1.6538f, -1.2429f, 1.8357f, 1.6052f, -1.3844f, 0.3323f, -1.3712f, 0.9634f, -0.4799f, -0.6451f, -0.0840f, -1.4247f, 0.5512f, -0.1747f, -0.5509f, -0.3742f, 0.3790f, -0.4431f, -0.4720f, -0.7890f, 0.2620f, 0.5411f, -1.1715f, -2.4997f, 2.3249f, -0.8912f, -0.4733f, -0.5701f, -2.8888f, -1.4112f, -0.5471f, -0.9234f, -1.1660f, 0.4189f, -0.7465f, -0.6473f, 0.1402f, 0.7875f, 0.5377f, -0.6779f, -0.8088f, -0.4864f, -0.2312f, 0.9279f, 0.1264f, 1.5480f, 0.8265f, -0.1025f, 0.5138f, -0.2512f, 0.1576f, 1.2705f, 0.3641f, -0.9325f, 0.6451f, -0.8537f, 0.2378f, 0.1794f, 0.2752f, -0.3687f, -1.1149f, -0.1410f, -0.5829f, -0.0892f, 1.4258f, -2.2789f, 0.5270f, 0.1825f, 1.7007f, -0.5263f, -0.2954f, 0.4440f, 0.5537f, 0.3492f, 0.6186f, 1.6475f, 0.2219f), listOf(1, 4, 7, 5), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val w1 = when (val tryResult = Var.fromSlice(floatArrayOf(-1.1744f, 0.3266f, 2.5893f, 1.0142f, 0.1763f, 0.7752f, 0.6604f, 0.2029f, -0.2145f, 0.7234f, -0.3441f, -1.5400f, -0.6333f, 0.6613f, 0.2083f, 0.6230f, -1.7002f, 0.3393f, 0.4049f, 1.0762f, 0.2723f, 1.4181f, 0.0029f, -0.2122f, 1.7668f, 1.4168f, 0.3320f, -0.2719f, 0.7932f, -0.7204f, 0.4447f, 0.1211f, 0.5908f, 1.0089f, -0.1646f, 1.8033f, -0.6286f, 0.2016f, -0.3370f, 1.2555f, 0.8009f, -0.6488f, -0.4652f, -1.5685f, 1.5860f, 0.5583f, 0.4623f, 0.6026f, 0.8828f, 2.4990f, 0.6811f, -0.3369f, 1.3320f, 1.7669f, -1.1067f, 1.2958f, -0.9415f, -0.9655f, -0.4462f, 0.7181f, 0.5181f, -1.1658f, -1.8467f, -0.7763f, 1.2769f, 0.8651f, 0.9890f, 1.5092f, 0.7207f, -0.8481f, 0.7417f, 0.3375f, -1.2685f, 1.4572f, 1.0915f, 0.1093f, -0.8550f, -0.5831f, -0.6309f, -0.2509f, 0.5220f, -0.0914f, 0.7900f, 0.1096f, 0.3258f, 0.2723f, -1.0942f, -0.3393f, -0.1653f, 0.5732f, -0.8014f, 1.8194f, -1.9023f, 0.2127f, 1.8636f, -0.8979f, 0.1927f, -0.2778f, 0.3105f, 0.0071f, -1.1823f, 0.2476f, -0.7178f, -1.3821f, 1.0769f, -0.4376f, -0.9967f, -0.1227f, 1.6197f, -1.0604f, 0.1372f, 0.8141f, -0.6163f, 0.7304f, -0.8285f, 2.0636f, -0.7176f, 0.2495f, -0.2581f, -0.4478f), listOf(4, 2, 3, 5), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res3 = when (val tryResult = t1.convTranspose2d(w1, padding, outpadding, stride, dilation)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss3 = when (val tryResult = when (val tryResult = res3.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec0Round(loss3, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 2904.0)
    val grads3 = when (val tryResult = loss3.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradT3 = grads3.get(t1)!!
    val gradW3 = grads3.get(w1)!!
    check(gradT3.dims() == listOf(1, 4, 7, 5))
    check(gradW3.dims() == listOf(4, 2, 3, 5))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = gradW3.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-89.0, -135.3, 136.7, 102.0, -53.4, 117.9, 118.6, -43.9, -218.0, -58.5, -114.3, -150.0, -15.6, 172.1, 66.3, -64.3, -27.9, -19.8, 31.7, 62.1, 5.5, 92.6, 28.2, -29.6, 55.9, 52.7, -72.7, -119.8, 53.8, -25.5, 128.8, 19.3, 68.0, 190.9, -64.1, -86.2, -111.2, 106.6, -67.7, 37.8, 115.9, 50.4, -77.7, -54.9, 22.3, -4.6, 89.8, 61.7, 122.4, 192.6, -27.8, -104.6, 57.0, 166.4, 27.1, 6.1, 18.7, -93.2, 31.5, 168.2, -3.7, -99.5, -55.5, -10.8, 17.5, 20.8, 16.9, 43.8, 42.0, -89.2, 18.8, -9.6, -84.1, 212.6, 19.7, -50.0, -52.0, -40.0, -166.6, -73.2, -10.8, -73.3, 31.5, -23.4, -79.3, -27.0, -84.4, -42.9, -20.3, 51.8, -16.7, 76.3, -120.5, -65.8, 96.5, -10.7, -45.9, -88.1, 65.4, -7.0, -1.5, 92.8, -25.1, -114.2, -5.8, -14.8, -51.2, -20.7, 54.2, -79.8, 47.7, -29.2, -8.8, 53.5, -28.4, 85.0, -18.3, 107.0, 28.3, -71.8))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradT3.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(32.3, -41.6, -24.0, 14.1, 17.6), listOf(-11.8, 72.5, 87.6, 46.4, 61.5), listOf(115.0, 108.5, -48.6, -63.4, -50.0), listOf(51.3, 5.4, 31.3, 91.1, -30.9), listOf(52.7, 92.8, -68.0, -47.0, 83.0), listOf(-10.2, -107.0, -5.4, 213.1, -31.4), listOf(-2.4, 65.1, 9.2, -146.2, -24.2)), listOf(listOf(-72.6, -63.9, -61.9, 45.3, 33.0), listOf(79.3, -0.5, -26.2, 78.2, 42.7), listOf(90.9, 141.6, 40.1, -62.7, 37.0), listOf(32.8, 198.2, -0.8, -31.1, 27.3), listOf(34.5, 34.9, -47.9, 127.6, -12.3), listOf(-61.4, -3.2, -2.9, -10.9, -16.6), listOf(74.6, 60.1, -68.9, 34.5, -50.4)), listOf(listOf(37.5, -56.9, -43.6, -13.5, -9.9), listOf(40.0, 97.3, 28.6, 14.2, -30.1), listOf(-22.3, -126.3, -68.8, -8.2, 26.1), listOf(-32.9, 37.3, 108.5, -54.8, 29.6), listOf(34.9, -176.9, -125.0, -28.3, -13.9), listOf(-54.9, 142.6, 62.1, -80.4, -65.6), listOf(7.4, -91.1, -67.6, 35.0, 39.7)), listOf(listOf(-57.2, -40.9, -10.1, 32.6, 29.4), listOf(18.7, -18.0, 29.5, -1.2, 59.2), listOf(-14.0, -74.4, 19.8, -117.0, 58.2), listOf(-21.8, 163.5, -71.1, -99.0, 80.9), listOf(-58.9, -10.9, 93.8, -139.6, 98.0), listOf(-54.4, 135.3, 6.0, -79.1, 134.6), listOf(27.5, -76.0, 43.4, -2.8, -7.8))))
    // Test the same, but then with the following properties, t & w are unmodified.
    val padding1 = 1
    val outpadding1 = 1
    val dilation1 = 1
    val stride1 = 2
    val res4 = when (val tryResult = t1.convTranspose2d(w1, padding1, outpadding1, stride1, dilation1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss4 = when (val tryResult = when (val tryResult = res4.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(when (val tryResult = testutils.toVec0Round(loss4, 0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == 3627.0)
    // torch gives 3626.8560
    val grads4 = when (val tryResult = loss4.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradT4 = grads4.get(t1)!!
    val gradW4 = grads4.get(w1)!!
    check(gradT4.dims() == listOf(1, 4, 7, 5))
    check(gradW4.dims() == listOf(4, 2, 3, 5))
    check(when (val tryResult = testutils.toVec3Round(when (val tryResult = gradT4.i(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(listOf(listOf(13.2, -40.7, -9.7, -47.3, -82.7), listOf(-98.2, 9.7, 57.7, -6.2, 180.7), listOf(100.2, 24.1, 3.7, -100.5, -48.1), listOf(-0.3, 13.5, -2.9, 80.0, -49.8), listOf(47.2, -25.6, -74.4, 61.2, -18.4), listOf(4.6, -69.5, 27.9, 66.5, -88.1), listOf(-12.0, 79.2, -40.0, 4.1, -97.1)), listOf(listOf(-42.2, -36.5, -51.1, 7.5, 32.3), listOf(74.1, -44.6, -68.8, 19.5, 7.7), listOf(137.1, 54.2, 153.8, -58.0, 45.5), listOf(24.4, -56.8, 9.7, -41.0, -14.5), listOf(-3.7, 72.6, 8.3, 134.8, 40.5), listOf(43.2, -56.9, -47.5, -89.4, -95.4), listOf(68.2, 108.1, -80.0, 57.0, -121.1)), listOf(listOf(31.1, -11.4, -34.8, 33.1, -44.2), listOf(29.4, -31.6, -40.2, 13.7, 13.1), listOf(-0.8, -83.8, -7.8, -17.3, 78.2), listOf(12.0, -118.7, 137.5, -76.7, 50.8), listOf(-28.7, -114.2, -3.7, -96.3, -13.8), listOf(-31.8, 28.5, -14.3, 4.6, 13.4), listOf(28.0, -0.2, -38.9, -29.7, -59.0)), listOf(listOf(-16.8, 38.5, 15.5, 26.6, 48.9), listOf(14.5, 49.6, -24.8, 65.6, 61.7), listOf(22.1, -64.7, -4.3, -51.0, 36.3), listOf(31.0, -88.9, 47.1, -123.5, -3.8), listOf(-14.8, -39.8, 128.2, -110.3, 42.6), listOf(-7.1, 95.3, -21.3, -58.7, -13.9), listOf(26.9, 21.3, 16.1, 70.3, 32.1))))
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = gradW4.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(-2.460e01, -3.100e00, 2.219e02, 7.400e00, 5.620e01, 7.420e01, 7.830e01, 8.900e00, 1.050e01, 2.810e01, 5.100e00, -1.046e02, -1.572e02, 8.710e01, -9.840e01, -4.230e01, -1.898e02, 1.860e01, -3.570e01, 9.810e01, 4.680e01, 1.182e02, 4.020e01, -1.900e00, 1.508e02, 1.094e02, 1.018e02, -4.620e01, 1.591e02, -2.320e01, -8.450e01, -4.600e00, 6.330e01, 1.123e02, -7.000e00, 1.101e02, -6.620e01, 2.090e01, -5.120e01, 8.990e01, 9.050e01, -6.990e01, 6.800e01, -9.250e01, 1.380e02, 4.720e01, 4.710e01, 6.210e01, 8.870e01, 2.098e02, 3.870e01, -1.390e01, 6.270e01, 1.484e02, -9.920e01, -4.200e01, -1.505e02, -1.480e01, -2.620e01, 8.220e01, -3.350e01, -2.260e01, -1.198e02, -5.080e01, 1.259e02, 5.600e01, 9.270e01, 1.209e02, 6.590e01, -8.330e01, 7.000e00, -2.600e01, -1.133e02, 3.870e01, 4.020e01, -6.300e00, -8.710e01, -5.150e01, -8.510e01, 2.000e-01, 3.640e01, -6.100e00, 6.590e01, -2.700e00, 6.550e01, 5.300e00, -6.760e01, -4.270e01, -3.900e00, 2.880e01, 5.260e01, 6.170e01, -1.203e02, -1.610e01, 7.740e01, -1.008e02, -1.070e01, -9.900e00, 3.300e00, -2.620e01, -4.440e01, 2.580e01, -6.920e01, -4.220e01, 1.108e02, 1.240e01, -3.440e01, -2.800e00, 7.880e01, -6.690e01, 1.480e01, 2.310e01, -4.260e01, -1.500e00, -4.760e01, 5.350e01, -2.260e01, 8.000e-01, -3.840e01, -2.500e00))
    return RustResult.Ok(Unit)
}

// Regression test for https://github.com/huggingface/candle/issues/3404
//
// When CIn == H == W, NCHW and NHWC strides are numerically identical:
// NCHW [B, C, H, W] strides: [C*H*W, H*W, W, 1]
// NHWC [B, H, W, C] strides: [H*W*C, W*C, C, 1]
// When C == H == W: both = [C^3, C^2, C, 1]
//
// conv2dTiled used stride comparison to skip NCHW→NHWC conversion, causing it
// to read NCHW data as NHWC when C == H == W, producing completely wrong results.
//
// Reference values from PyTorch:
// import torch
// torch.manualSeed(42)
// t = torch.randn(1, 4, 4, 4)
// w = torch.randn(8, 4, 3, 3)
// b = torch.randn(8)
// res = torch.nn.functional.conv2d(t, w, b, padding=1)
//
public fun conv2dCEqHEqW(dev: Device): Result<Unit> {
    val t = when (val tryResult = Tensor.new(floatArrayOf(1.9269f, 1.4873f, 0.9007f, -2.1055f, 0.6784f, -1.2345f, -0.0431f, -1.6047f, -0.7521f, 1.6487f, -0.3925f, -1.4036f, -0.7279f, -0.5594f, -0.7688f, 0.7624f, 1.6423f, -0.1596f, -0.4974f, 0.4396f, -0.7581f, 1.0783f, 0.8008f, 1.6806f, 1.2791f, 1.2964f, 0.6105f, 1.3347f, -0.2316f, 0.0418f, -0.2516f, 0.8599f, -1.3847f, -0.8712f, -0.2234f, 1.7174f, 0.3189f, -0.4245f, 0.3057f, -0.7746f, -1.5576f, 0.9956f, -0.8798f, -0.6011f, -1.2742f, 2.1228f, -1.2347f, -0.4879f, -0.9138f, -0.6581f, 0.0780f, 0.5258f, -0.4880f, 1.1914f, -0.8140f, -0.7360f, -1.4032f, 0.0360f, -0.0635f, 0.6756f, -0.0978f, 1.8446f, -1.1845f, 1.3835f), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val t1 = when (val tryResult = t.reshape(listOf(1, 4, 4, 4))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    // Use a simple weight: all ones kernel for easy verification
    val w = when (val tryResult = Tensor.ones(listOf(2, 4, 3, 3), DType.F32, dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val res = when (val tryResult = t1.conv2d(w, 1, 1, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(res.dims() == listOf(1, 2, 4, 4))
    // With all-ones kernel, each output is sum of 4*3*3=36 input values in the receptive field.
    // The result for both output channels should be identical (same kernel).
    // Verify channel 0 == channel 1
    val c0 = when (val tryResult = res.i(listOf(0 until 0, 0 until 1, 0 until 0, 0 until 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val c1 = when (val tryResult = res.i(listOf(0 until 0, 1 until 2, 0 until 0, 0 until 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = c0.sub(c1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.max(0)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toScalar<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    check(diff < 1e-6) { "conv2d with C==H==W: output channels should be identical for all-ones kernel, got diff=$diff" }
    // Verify a specific output value.
    // With padding=1, the top-left output sums the 2x2 visible region across all 4 channels.
    // t[0,:,0:2,0:2] with all-ones kernel:
    // ch0: 1.9269+1.4873+0.6784+(-1.2345) = 2.8581
    // ch1: 1.6423+(-0.1596)+(-0.7581)+1.0783 = 1.8029
    // ch2: (-1.3847)+(-0.8712)+0.3189+(-0.4245) = -2.3615
    // ch3: (-0.9138)+(-0.6581)+(-0.4880)+1.1914 = -0.8685
    // total = 1.4310
    val actualCorner: Float = when (val tryResult = when (val tryResult = res.i(listOf(0, 0, 0, 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toScalar()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val cornerDiff = kmFabsf32((actualCorner - 1.4310f))
    check(cornerDiff < 1e-3f) { "conv2d with C==H==W: top-left corner mismatch: got $actualCorner, expected 1.4310, diff=$cornerDiff" }
    return RustResult.Ok(Unit)
}

// Regression test for https://github.com/huggingface/candle/issues/3735: a non-contiguous
// kernel and its contiguous copy must produce identical forward results and gradients.
public fun conv2dGradNoncontiguousKernel(dev: Device): Result<Unit> {
    val inputData: List<Float> = (1..32).map({ v -> v.toFloat() * 0.1f }).toMutableList()
    val weightData: List<Float> = (1..12).map({ v -> v.toFloat() * 0.1f }).toMutableList()
    // Non-contiguous kernel: a channel slice of a larger weight, so it has a non-zero offset.
    val input = when (val tryResult = Var.fromSlice(inputData, listOf(1, 2, 4, 4), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val weight = when (val tryResult = Var.fromSlice(weightData, listOf(3, 4, 1, 1), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val kernel = when (val tryResult = weight.i(listOf(0 until 0, 1 until 3, 0 until 0, 0 until 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val loss = when (val tryResult = when (val tryResult = when (val tryResult = input.conv2d(kernel, 0, 2, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val grads = when (val tryResult = loss.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradInput = grads.get(input)!!
    val gradWeight = grads.get(weight)!!
    // Reference: the same logical kernel forced contiguous.
    val inputRef = when (val tryResult = Var.fromSlice(inputData, listOf(1, 2, 4, 4), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val weightRef = when (val tryResult = Var.fromSlice(weightData, listOf(3, 4, 1, 1), dev)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val kernelRef = when (val tryResult = when (val tryResult = weightRef.i(listOf(0 until 0, 1 until 3, 0 until 0, 0 until 0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.contiguous()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val lossRef = when (val tryResult = when (val tryResult = when (val tryResult = inputRef.conv2d(kernelRef, 0, 2, 1, 1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sqr()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradsRef = when (val tryResult = lossRef.backward()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    val gradInputRef = gradsRef.get(inputRef)!!
    val gradWeightRef = gradsRef.get(weightRef)!!
    check(when (val tryResult = testutils.toVec0Round(loss, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == when (val tryResult = testutils.toVec0Round(lossRef, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = gradInput.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == when (val tryResult = testutils.toVec1Round(when (val tryResult = gradInputRef.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    check(when (val tryResult = testutils.toVec1Round(when (val tryResult = gradWeight.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == when (val tryResult = testutils.toVec1Round(when (val tryResult = gradWeightRef.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, 4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    return RustResult.Ok(Unit)
}
