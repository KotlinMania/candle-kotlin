// port-lint: tests tests/serialization_tests.rs
package io.github.kotlinmania.candle.serializationtests

import io.github.kotlinmania.candle.DType
import io.github.kotlinmania.candle.Device
import io.github.kotlinmania.candle.Result
import io.github.kotlinmania.candle.Tensor
import io.github.kotlinmania.candle.safetensors.SliceSafetensors
import io.github.kotlinmania.candle.safetensors.load
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.std.thread.current.currentId
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public class TmpFile(
    public var value: PathBuf = PathBuf(),
) : AsRef<Path> {
    public var field0: PathBuf
        get() = value
        set(v) {
            value = v
        }

    public fun asRef(): Path = this.value.asPath()

    public fun drop() {
        removeFile(this.value).unwrap()
    }

    public companion object {
        public fun create(base: String): TmpFile {
            val filename = tempDir().join("candle-$base-${id()}-${currentId()}")
            return TmpFile(filename)
        }
    }
}

public class SerializationTestsTests {
    @kotlin.test.Test
    public fun npy(): Result<Unit> {
        val npy = when (val tryResult = Tensor.readNpy("tests/test.npy")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(when (val tryResult = when (val tryResult = npy.toDtype(DType.U8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<UByte>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun npz(): Result<Unit> {
        val npz = when (val tryResult = Tensor.readNpz("tests/test.npz")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(npz.len() == 2)
        check(npz[0].first == "x")
        check(npz[1].first == "x_plus_one")
        check(when (val tryResult = when (val tryResult = npz[1].second.toDtype(DType.U8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1<UByte>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) } == listOf(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
        return RustResult.Ok(Unit)
    }

    @kotlin.test.Test
    public fun safetensors(): Result<Unit> {
        val tmpFile = TmpFile.create("st")
        val t = when (val tryResult = Tensor.arange(0.0f, 24.0f, Device.Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        when (val tryResult = t.saveSafetensors("t", tmpFile)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        // Load from file.
        val st = when (val tryResult = load(tmpFile, Device.Cpu)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val t2 = st.get("t")!!
        val diff = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (t - t2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(diff == 0.0f)
        // Load from bytes.
        val bytes = when (val tryResult = read(tmpFile)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val st1 = when (val tryResult = SliceSafetensors.new(bytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        val t21 = st1.get("t")!!.load(Device.Cpu)
        val diff1 = when (val tryResult = when (val tryResult = when (val tryResult = when (val tryResult = (t - t21)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.abs()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.sumAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec0<Float>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        check(diff1 == 0.0f)
        return RustResult.Ok(Unit)
    }
}
