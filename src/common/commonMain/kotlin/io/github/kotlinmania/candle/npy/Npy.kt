// port-lint: source npy.rs
@file:OptIn(ExperimentalUnsignedTypes::class)

package io.github.kotlinmania.candle.npy

import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.half.bf16.ZERO
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Numpy support for tensors.
//
// The spec for the npy format can be found in
// [npy-format](https://docs.scipy.org/doc/numpy-1.14.2/neps/npy-format.html).
// The functions from this module can be used to read tensors from npy/npz files
// or write tensors to these files. A npy file contains a single tensor (unnamed)
// whereas a npz file can contain multiple named tensors. npz files are also compressed.
//
// These two formats are easy to use in Python using the numpy library.
//
// ```kotlin
// import numpy as np x = np.arange(10) np.save("test.npy", x) x = np.load("test.npy") values = { "x": x, "xPlusOne": x + 1 } np.savez("test.npz", * * values) values = np.loadz("test.npz")
// ```

public val NPY_MAGIC_STRING: List<UByte> = "NUMPY".encodeToByteArray().map { it.toUByte() }

public val NPY_SUFFIX: String = ".npy"

public fun <R : Read<R>> readHeader(reader: R): Result<String> {
    val magicString = MutableList(NPY_MAGIC_STRING.size) { 0u.toUByte() }
    when (val tryResult = reader.readExact(magicString)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    if (magicString != NPY_MAGIC_STRING) {
        return RustResult.Err(Error.Npy("magic string mismatch".toString()))
    }
    val version = UByteArray(2) { 0u.toUByte() }
    when (val tryResult = reader.readExact(version)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
    val headerLenLen =
        when (val matchVal = version[0]) {
            1u.toUByte() -> 2
            2u.toUByte() -> 4
            else -> {
                val otherwise = matchVal
                return RustResult.Err<String, Error>(Error.Npy("unsupported version $otherwise"))
            }
        }
    val headerLen = MutableList((headerLenLen).toInt()) { 0u.toUByte() }
    when (val tryResult = reader.readExact(headerLen)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
    val headerLen1 = ArrayDeque(headerLen).rev().fold(0, { acc, v -> 256 * acc + v.toInt() })
    val header = MutableList((headerLen1).toInt()) { 0u.toUByte() }
    when (val tryResult = reader.readExact(header)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
    return RustResult.Ok<String, Error>(String.fromUtf8Lossy(header).toString())
}

public data class Header(
    public var descr: DType = DType.entries.first(),
    public var fortranOrder: Boolean = false,
    public var shape: List<Int> = emptyList(),
) {
    public override fun toString(): Result<String> {
        val fortranOrder =
            if (this.fortranOrder) {
                "True"
            } else {
                "False"
            }
        val shape = this.shape.map({ x -> x.toString() }).collect<Vec>().join(",")
        val descr =
            when (this.descr) {
                DType.Bf16 -> when (val tryResult = RustResult.Err<String, Error>(Error.Npy("bf16 is not supported".into()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
                DType.F16 -> "f2"
                DType.F32 -> "f4"
                DType.F64 -> "f8"
                DType.I16 -> "i2"
                DType.I32 -> "i4"
                DType.I64 -> "i8"
                DType.U32 -> "u4"
                DType.U8 -> "u1"
                DType.F8e4m3 -> when (val tryResult = RustResult.Err<String, Error>(Error.Npy("f8e4m3 is not supported".into()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
                DType.F6e2m3 -> when (val tryResult = RustResult.Err<String, Error>(Error.Npy("f6e2m3 is not supported".into()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
                DType.F6e3m2 -> when (val tryResult = RustResult.Err<String, Error>(Error.Npy("f6e3m2 is not supported".into()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
                DType.F4 -> when (val tryResult = RustResult.Err<String, Error>(Error.Npy("f4 is not supported".into()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
                DType.F8e8m0 -> when (val tryResult = RustResult.Err<String, Error>(Error.Npy("f8e8m0 is not supported".into()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
            }
        if (!shape.isEmpty()) {
            shape.push(',')
        }
        return RustResult.Ok<String, Error>("{'descr': '<$descr', 'fortran_order': $fortranOrder, 'shape': ($shape), }")
    }

    public companion object {
        // Hacky parser for the npy header, a typical example would be:
        // ('descr': '<f8', `fortranOrder`: False, `shape`: (128,), )
        public fun parse(header: String): Result<Header> {
            val header1 = header.trimMatches({ c: Char -> c == '{' || c == '}' || c == ',' || c.isWhitespace() })
            val parts: List<String> = mutableListOf()
            var startIndex = 0
            var cntParenthesis = 0L
            for ((index, c) in header1.charIndices()) {
                when {
                    c == '(' -> cntParenthesis += 1L
                    c == ')' -> cntParenthesis -= 1L
                    c == ',' && cntParenthesis == 0L -> {
                        parts.add(((header1).subList(startIndex, index)).toOwned())
                        startIndex = index + 1
                    }
                    else -> {}
                }
            }
            parts.add(((header1).subList(startIndex, (header1).size)).toOwned())
            val partMap: MutableMap<String, String> = mutableMapOf()
            for (part in ArrayDeque(parts)) {
                val part1 = part.trim()
                if (!part1.isEmpty()) {
                    run {
                        val matchVal = part1.split(':').collect<Vec>().asSlice()
                        when {
                            matchVal.size == 2 -> {
                                val key = matchVal[0]
                                val value = matchVal[1]
                                val key1 = key.trimMatches({ c1: Char -> c1 == '\'' || c1.isWhitespace() })
                                val value1 = value.trimMatches({ c1: Char -> c1 == '\'' || c1.isWhitespace() })
                                partMap.put(key1.toOwned(), value1.toOwned())
                            }
                            else -> { return RustResult.Err<Header, Error>(Error.Npy("unable to parse header $header")) }
                        }
                    }
                }
            }
            val fortranOrder1 =
                when (val matchVal1 = partMap.get("fortran_order")) {
                    null -> false
                    else -> {
                        val fortranOrder = matchVal1
                        when (fortranOrder) {
                            "False" -> false
                            "True" -> true
                            else -> { return RustResult.Err<Header, Error>(Error.Npy("unknown fortran_order $fortranOrder")) }
                        }
                    }
                }
            val descr2 =
                when (val matchVal2 = partMap.get("descr")) {
                    null -> { return RustResult.Err<Header, Error>(Error.Npy("no descr in header".toString())) }
                    else -> {
                        val descr = matchVal2
                        if (descr.isEmpty()) {
                            return RustResult.Err<Header, Error>(Error.Npy("empty descr".toString()))
                        }
                        if (descr.startsWith('>')) {
                            return RustResult.Err<Header, Error>(Error.Npy("little-endian descr $descr"))
                        }
                        // the only supported types in tensor are:
                        // float64, float32, float16,
                        // complex64, complex128,
                        // int64, int32, int16, int8,
                        // uint8, and bool.
                        when (val matchVal3 = descr.trimMatches({ c1: Char -> c1 == '=' || c1 == '<' || c1 == '|' })) {
                            "e", "f2" -> DType.F16
                            "f", "f4" -> DType.F32
                            "d", "f8" -> DType.F64
                            "i", "i4" -> DType.I32
                            "q", "i8" -> DType.I64
                            "h", "i2" -> DType.I16
                            // "b" | "i1" => DType.S8,
                            "B", "u1" -> DType.U8
                            "I", "u4" -> DType.U32
                            "?", "b1" -> DType.U8
                            // "F" | "F4" => DType.C64,
                            // "D" | "F8" => DType.C128,
                            else -> {
                                val descr1 = matchVal3
                                return RustResult.Err<Header, Error>(Error.Npy("unrecognized descr $descr"))
                            }
                        }
                    }
                }
            val shape2 =
                when (val matchVal4 = partMap.get("shape")) {
                    null -> { return RustResult.Err<Header, Error>(Error.Npy("no shape in header".toString())) }
                    else -> {
                        val shape = matchVal4
                        val shape1 = shape.trimMatches({ c1: Char -> c1 == '(' || c1 == ')' || c1 == ',' })
                        if (shape1.isEmpty()) {
                            mutableListOf()
                        } else {
                            when (val tryResult = shape1.split(',').map({ v -> (v.trim().toIntOrNull()?.let { RustResult.Ok<Int, String>(it) } ?: RustResult.Err<Int, String>("failed to parse Int")) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Header, Error>(tryResult.errValue()) }
                        }
                    }
                }
            return RustResult.Ok<Header, Error>(Header(descr = descr2, fortranOrder = fortranOrder1, shape = shape2))
        }
    }
}

// Note: Add the possibility to read directly to a device?
public fun <R : Read<R>> Tensor.Companion.fromReader(shape: Shape, dtype: DType, reader: R): Result<Tensor> {
    val elemCount = shape.elemCount()
    return when (dtype) {
        DType.Bf16 -> {
            val dataT = run { val repeatElem0 = ZERO; MutableList(elemCount) { repeatElem0 } }
            when (val tryResult = reader.readU16Into<LittleEndian>(dataT.reinterpretCastMut())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT, shape, Device.Cpu)
        }
        DType.F16 -> {
            val dataT1 = run { val repeatElem1 = F16.ZERO; MutableList(elemCount) { repeatElem1 } }
            when (val tryResult = reader.readU16Into<LittleEndian>(dataT1.reinterpretCastMut())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT1, shape, Device.Cpu)
        }
        DType.F32 -> {
            val dataT2 = MutableList(elemCount) { 0.0f }
            when (val tryResult = reader.readF32Into<LittleEndian>(dataT2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT2, shape, Device.Cpu)
        }
        DType.F64 -> {
            val dataT3 = MutableList(elemCount) { 0.0 }
            when (val tryResult = reader.readF64Into<LittleEndian>(dataT3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT3, shape, Device.Cpu)
        }
        DType.U8 -> {
            val dataT4 = MutableList(elemCount) { 0u.toUByte() }
            when (val tryResult = reader.readExact(dataT4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT4, shape, Device.Cpu)
        }
        DType.U32 -> {
            val dataT5 = MutableList(elemCount) { 0u }
            when (val tryResult = reader.readU32Into<LittleEndian>(dataT5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT5, shape, Device.Cpu)
        }
        DType.I16 -> {
            val dataT6 = MutableList(elemCount) { 0 }
            when (val tryResult = reader.readI16Into<LittleEndian>(dataT6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT6, shape, Device.Cpu)
        }
        DType.I32 -> {
            val dataT7 = MutableList(elemCount) { 0 }
            when (val tryResult = reader.readI32Into<LittleEndian>(dataT7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT7, shape, Device.Cpu)
        }
        DType.I64 -> {
            val dataT8 = MutableList(elemCount) { 0L }
            when (val tryResult = reader.readI64Into<LittleEndian>(dataT8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            Tensor.fromVec(dataT8, shape, Device.Cpu)
        }
        DType.F8e4m3 -> {
            val dataT9 = MutableList(elemCount) { 0u.toUByte() }
            when (val tryResult = reader.readExact(dataT9)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
            val dataF8: List<F8e4m3> = ArrayDeque((ArrayDeque(dataT9)).map(F8e4m3::fromBits)).toMutableList()
            Tensor.fromVec(dataF8, shape, Device.Cpu)
        }
        DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
            RustResult.Err<Tensor, Error>(Error.UnsupportedDTypeForOp(dtype, "from_reader").bt())
        }
    }
}

/**
 * Reads a npy file and return the stored multi-dimensional array as a tensor.
 */
public fun Tensor.Companion.readNpy(path: Path): Result<Tensor> {
    val reader = when (val tryResult = File.open(path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    val header = when (val tryResult = readHeader(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    val header1 = when (val tryResult = Header.parse(header)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor, Error>(tryResult.errValue()) }
    if (header1.fortranOrder) {
        return RustResult.Err<Tensor, Error>(Error.Npy("fortran order not supported".toString()))
    }
    return Tensor.fromReader(header1.shape(), header1.descr, reader)
}

/**
 * Reads a npz file and returns the stored multi-dimensional arrays together with their names.
 */
public fun Tensor.Companion.readNpz(path: Path): Result<List<Pair<String, Tensor>>> {
    val zipReader = BufReader.new(when (val tryResult = File.open(path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) })
    val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }
    val result = mutableListOf<Pair<String, Tensor>>()
    for (i in 0 until zip.len()) {
        val reader = when (val tryResult = zip.byIndex(i)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }
        val name1 = run {
            val name = reader.name()
            (name.takeIf { it.endsWith(NPY_SUFFIX) }?.removeSuffix(NPY_SUFFIX) ?: name).toOwned()
        }
        val header = when (val tryResult = readHeader(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }
        val header1 = when (val tryResult = Header.parse(header)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }
        if (header1.fortranOrder) {
            return RustResult.Err<List<Pair<String, Tensor>>, Error>(Error.Npy("fortran order not supported".toString()))
        }
        val s = when (val tryResult = Tensor.fromReader(header1.shape(), header1.descr, reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }
        result.add(Pair(name1, s))
    }
    return RustResult.Ok<List<Pair<String, Tensor>>, Error>(result)
}

/**
 * Reads a npz file and returns the stored multi-dimensional arrays for some specified names.
 */
public fun Tensor.Companion.readNpzByName(path: Path, names: List<String>): Result<List<Tensor>> {
    val zipReader = BufReader.new(when (val tryResult = File.open(path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>, Error>(tryResult.errValue()) })
    val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>, Error>(tryResult.errValue()) }
    val result = mutableListOf<Tensor>()
    for (name in names.iter()) {
        var reader1 =
            run {
                val matchVal = zip.byName("$name$npySuffix")
                when (matchVal) { is RustResult.Ok<*, *> -> {
                    val reader = matchVal.okValue()
                    reader
                }; is RustResult.Err<*, *> -> {
                    when (val tryResult = RustResult.Err<List<Tensor>, Error>(Error.Npy("no array for $name in $path"))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>, Error>(tryResult.errValue()) }
                } }
            }
        val header = when (val tryResult = readHeader(reader1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>, Error>(tryResult.errValue()) }
        val header1 = when (val tryResult = Header.parse(header)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>, Error>(tryResult.errValue()) }
        if (header1.fortranOrder) {
            return RustResult.Err<List<Tensor>, Error>(Error.Npy("fortran order not supported".toString()))
        }
        val s = when (val tryResult = Tensor.fromReader(header1.shape(), header1.descr, reader1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Tensor>, Error>(tryResult.errValue()) }
        result.add(s)
    }
    return RustResult.Ok<List<Tensor>, Error>(result)
}

public fun <T : Write<T>> Tensor.write(f: T): Result<Unit> {
    when (val tryResult = f.writeAll(NPY_MAGIC_STRING)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    when (val tryResult = f.writeAll(ubyteArrayOf(1u.toUByte(), 0u.toUByte()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    val header = Header(descr = this.dtype(), fortranOrder = false, shape = this.dims().toVec())
    var header1 = when (val tryResult = header.toString()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    val pad = 16 - (NPY_MAGIC_STRING.size + 5 + header1.length) % 16
    for (unused in 0 until pad % 16) {
        header1 += ' '
    }
    header1 += '\n'
    when (val tryResult = f.writeAll(ubyteArrayOf((header1.length % 256).toUByte(), (header1.length / 256).toUByte()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    when (val tryResult = f.writeAll(header1.encodeToByteArray().asUByteArray())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    return this.writeBytes(f)
}

/**
 * Writes a multi-dimensional array in the npy format.
 */
public fun Tensor.writeNpy(path: Path): Result<Unit> {
    val f = when (val tryResult = File.create(path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    return this.write(f)
}

/**
 * Writes multiple multi-dimensional arrays using the npz format.
 */
public fun Tensor.Companion.writeNpz(ts: List<Pair<String, Tensor>>, path: Path): Result<Unit> {
    val zip = ZipWriter.new(when (val tryResult = File.create(path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) })
    val options: FileOptions<Unit> = FileOptions.default().compressionMethod(CompressionMethod.Stored)
    for ((name, tensor) in ts.iter()) {
        when (val tryResult = zip.startFile("${name.asRef()}.npy", options)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = tensor.asRef().write(zip)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    }
    return RustResult.Ok<Unit, Error>(Unit)
}

/**
 * Lazy tensor loader.
 */
public data class NpzTensors(
    public var indexPerName: MutableMap<String, Int> = MutableMap<String, Int>(),
    public var path: PathBuf = PathBuf(),
) {
    public fun names(): List<String> = this.indexPerName.keys().toMutableList()

    /**
     * This only returns the shape and dtype for a named tensor. Compared to `get`, this avoids
     * reading the whole tensor data.
     */
    public fun getShapeAndDtype(name: String): Result<Pair<Shape, DType>> {
        val index1 =
            when (val matchVal = this.indexPerName.get(name)) {
                null -> { return RustResult.Err<Pair<Shape, DType>, Error>(Error.Msg("cannot find tensor $name".into()).bt()) }
                else -> {
                    val index = matchVal
                    index
                }
            }
        val zipReader = BufReader.new(when (val tryResult = File.open(this.path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Shape, DType>, Error>(tryResult.errValue()) })
        val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Shape, DType>, Error>(tryResult.errValue()) }
        val reader = when (val tryResult = zip.byIndex(index1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Shape, DType>, Error>(tryResult.errValue()) }
        val header = when (val tryResult = readHeader(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Shape, DType>, Error>(tryResult.errValue()) }
        val header1 = when (val tryResult = Header.parse(header)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Shape, DType>, Error>(tryResult.errValue()) }
        return RustResult.Ok<Pair<Shape, DType>, Error>(Pair(header1.shape(), header1.descr))
    }

    public fun get(name: String): Result<Tensor?> {
        val index1 =
            when (val matchVal = this.indexPerName.get(name)) {
                null -> { return RustResult.Ok<Tensor?, Error>(null) }
                else -> {
                    val index = matchVal
                    index
                }
            }
        // We hope that the file has not changed since first reading it.
        val zipReader = BufReader.new(when (val tryResult = File.open(this.path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) })
        val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        val reader = when (val tryResult = zip.byIndex(index1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        val header = when (val tryResult = readHeader(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        val header1 = when (val tryResult = Header.parse(header)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        if (header1.fortranOrder) {
            return RustResult.Err<Tensor?, Error>(Error.Npy("fortran order not supported".toString()))
        }
        val tensor = when (val tryResult = Tensor.fromReader(header1.shape(), header1.descr, reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        return RustResult.Ok<Tensor?, Error>(tensor)
    }

    public companion object {
        public fun new(path: Path): Result<NpzTensors> {
            val path1 = path.toOwned()
            val zipReader = BufReader.new(when (val tryResult = File.open(path1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<NpzTensors, Error>(tryResult.errValue()) })
            val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<NpzTensors, Error>(tryResult.errValue()) }
            var indexPerName = mutableMapOf()
            for (i in 0 until zip.len()) {
                val file = when (val tryResult = zip.byIndex(i)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<NpzTensors, Error>(tryResult.errValue()) }
                val name1 = run {
                    val name = file.name()
                    (name.takeIf { it.endsWith(NPY_SUFFIX) }?.removeSuffix(NPY_SUFFIX) ?: name).toOwned()
                }
                indexPerName.put(name1, i)
            }
            return RustResult.Ok<NpzTensors, Error>(NpzTensors(indexPerName = indexPerName, path = path1))
        }
    }
}
