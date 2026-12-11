// port-lint: source quantized/gguf_file.rs
package io.github.kotlinmania.candle.quantized.gguffile

import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.candle.quantized.QTensor
import io.github.kotlinmania.candle.quantized.ggmlfile.qtensorFromGgml
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.rustlang.core.convert.num.from
import io.github.kotlinmania.rustlang.core.num.divCeil
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.num.saturatingAdd
import io.github.kotlinmania.rustlang.core.num.saturatingMul
import io.github.kotlinmania.rustlang.core.num.saturatingSub
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Support for the [GGUF file format](https://github.com/philpax/ggml/blob/gguf-spec/docs/gguf.md).
//
// Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

public val DEFAULT_ALIGNMENT: ULong = 32uL

// Caps mirror ggml-org/llama.cpp#19856 (GGUF_MAX_STRING_LENGTH,
// GGUF_MAX_ARRAY_ELEMENTS) and GGML_MAX_DIMS from ggml.h. The depth cap
// bounds recursion through nested `Value.Array` so a crafted file cannot
// overflow the stack with a chain of arrays-of-arrays.
public val GGUF_MAX_STRING_LENGTH: ULong = 1uL shl 30

public val GGUF_MAX_ARRAY_ELEMENTS: ULong = 1uL shl 30

public val GGUF_MAX_TENSOR_DIMS: UInt = 4u

public val GGUF_MAX_VALUE_DEPTH: Int = 64

// `fileSize` is the byte length captured once up front, so this avoids
// seeking to the end and back on every length-prefixed read.
public fun <R : Seek> remainingBytes(reader: R, fileSize: ULong): Result<ULong> {
    val cur = when (val tryResult = reader.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    return RustResult.Ok(fileSize.saturatingSub(cur.toULong()))
}

public fun <R : Read<R>> readLength(reader: R, magic: VersionedMagic): Result<ULong> {
    return when (magic) {
        VersionedMagic.GgufV1 -> RustResult.Ok((when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }).toULong())
        VersionedMagic.GgufV2, VersionedMagic.GgufV3 -> RustResult.Ok(when (val tryResult = reader.readU64<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
    }
}

public enum class Magic(
    public val value: UInt,
) {
    Gguf(0u);

    public companion object {
        public fun tryFrom(value: UInt): Result<Magic> {
            val magic =
                when (value) {
                    0x46554747u, 0x47475546u -> Magic.Gguf
                    else -> { return RustResult.Err(Error.Msg("unknown magic 0x$value".into()).bt()) }
                }
            return RustResult.Ok<Magic, Error>(magic)
        }
    }
}

public enum class VersionedMagic(
    public val value: UInt,
) {
    GgufV1(0u),
    GgufV2(1u),
    GgufV3(2u);

    public fun lengthPrefixSize(): ULong =
        when (this) {
            VersionedMagic.GgufV1 -> 4uL
            VersionedMagic.GgufV2, VersionedMagic.GgufV3 -> 8uL
        }

    public companion object {
        public fun <R : Read<R>> read(reader: R): Result<VersionedMagic> {
            val magic = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<VersionedMagic, Error>(tryResult.errValue()) }
            val magic1 = when (val tryResult = Magic.tryFrom(magic)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<VersionedMagic, Error>(tryResult.errValue()) }
            val version = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<VersionedMagic, Error>(tryResult.errValue()) }
            val versionedMagic =
                run {
                    val matchVal = Pair(magic1, version)
                    when {
                        matchVal.first == Magic.Gguf && matchVal.second == 1 -> VersionedMagic.GgufV1
                        matchVal.first == Magic.Gguf && matchVal.second == 2 -> VersionedMagic.GgufV2
                        matchVal.first == Magic.Gguf && matchVal.second == 3 -> VersionedMagic.GgufV3
                        else -> { return RustResult.Err<VersionedMagic, Error>(Error.Msg("gguf: unsupported magic/version $magic/$version".into()).bt()) }
                    }
                }
            return RustResult.Ok<VersionedMagic, Error>(versionedMagic)
        }
    }
}

public data class TensorInfo(
    public var ggmlDtype: GgmlDType = GgmlDType.entries.first(),
    public var shape: Shape = Shape(),
    public var offset: ULong = 0uL,
) {
    public fun <R> read(reader: R, tensorDataOffset: ULong, device: Device): Result<QTensor> where R : Seek, R : Read<R> {
        val tensorElems = this.shape.elemCount()
        val blockSize = this.ggmlDtype.blockSize()
        if (!tensorElems.isMultipleOf(blockSize)) {
            return RustResult.Err<QTensor, Error>(Error.Msg("the number of elements $tensorElems is not divisible by the block size $blockSize".into()).bt())
        }
        val sizeInBytes = tensorElems / blockSize * this.ggmlDtype.typeSize()
        val tensorStart = tensorDataOffset.saturatingAdd(this.offset)
        val fileSize = when (val tryResult = reader.seek(SeekFrom.End(0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
        val remaining = fileSize.saturatingSub(tensorStart)
        if (sizeInBytes.toULong() > remaining) {
            return RustResult.Err<QTensor, Error>(Error.Msg("tensor needs $sizeInBytes bytes at offset $tensorStart, only $remaining remaining in file".into()).bt())
        }
        val rawData = MutableList(sizeInBytes) { 0u.toUByte() }
        when (val tryResult = reader.seek(SeekFrom.Start(tensorStart))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
        when (val tryResult = reader.readExact(rawData)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
        return qtensorFromGgml(this.ggmlDtype, rawData, this.shape.dims().toVec(), device)
    }
}

public data class Content(
    public var magic: VersionedMagic = VersionedMagic.entries.first(),
    public var metadata: MutableMap<String, Value> = MutableMap<String, Value>(),
    public var tensorInfos: MutableMap<String, TensorInfo> = MutableMap<String, TensorInfo>(),
    public var tensorDataOffset: ULong = 0uL,
) {
    public fun <R> tensor(reader: R, name: String, device: Device): Result<QTensor> where R : Seek, R : Read<R> {
        val tensorInfo1 =
            when (val matchVal = this.tensorInfos.get(name)) {
                null -> { return RustResult.Err<QTensor, Error>(Error.Msg("cannot find tensor info for $name".into()).bt()) }
                else -> {
                    val tensorInfo = matchVal
                    tensorInfo
                }
            }
        return tensorInfo1.read(reader, this.tensorDataOffset, device)
    }

    public companion object {
        public fun <R> read(reader: R): Result<Content> where R : Seek, R : Read<R> {
            // Capture the file size once so the bounds checks below don't have to
            // seek to the end and back on every length-prefixed read.
            val start = when (val tryResult = reader.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val fileSize = when (val tryResult = reader.seek(SeekFrom.End(0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            when (val tryResult = reader.seek(SeekFrom.Start(start))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val magic = when (val tryResult = VersionedMagic.read(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val tensorCount = when (val tryResult = readLength(reader, magic)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val metadataKvCount = when (val tryResult = readLength(reader, magic)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            if (tensorCount > GGUF_MAX_ARRAY_ELEMENTS) {
                return RustResult.Err<Content, Error>(Error.Msg("gguf: tensor_count $tensorCount exceeds max $ggufMaxArrayElements".into()).bt())
            }
            if (metadataKvCount > GGUF_MAX_ARRAY_ELEMENTS) {
                return RustResult.Err<Content, Error>(Error.Msg("gguf: metadata_kv_count $metadataKvCount exceeds max $ggufMaxArrayElements".into()).bt())
            }
            // Reject header-declared counts that can't fit in the file at minimum size.
            // Per-entry minima: a metadata kv is at least `keyLenPrefix + u32 valueType
            // + 1 byte value`; a tensor info is at least`nameLenPrefix + u32 nDims
            // + u32 dtype + u64 offset`.
            val prefix = magic.lengthPrefixSize()
            val minPerKv = prefix + 4uL + 1uL
            val minPerTensor = prefix + 4uL + 4uL + 8uL
            val needed = metadataKvCount.saturatingMul(minPerKv).saturatingAdd(tensorCount.saturatingMul(minPerTensor))
            val remaining = when (val tryResult = remainingBytes(reader, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            if (needed > remaining) {
                return RustResult.Err<Content, Error>(Error.Msg("gguf: header declares $tensorCount tensors and $metadataKvCount metadata entries, needs at least $needed bytes, only $remaining remaining".into()).bt())
            }
            var metadata = mutableMapOf()
            for (idx in 0 until metadataKvCount) {
                val key = when (val tryResult = readString(reader, magic, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                val valueType = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                val valueType1 = when (val tryResult = ValueType.fromU32(valueType)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                val value = when (val tryResult = Value.read(reader, valueType1, magic, 0, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                metadata.put(key, value)
            }
            var tensorInfos = mutableMapOf()
            for (idx1 in 0 until tensorCount) {
                val tensorName = when (val tryResult = readString(reader, magic, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                val nDimensions = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                if (nDimensions > GGUF_MAX_TENSOR_DIMS) {
                    return RustResult.Err<Content, Error>(Error.Msg("gguf: tensor '$tensorName' has $nDimensions dimensions, max is $ggufMaxTensorDims".into()).bt())
                }
                var dimensions2: List<Int> =
                    when (magic) {
                        VersionedMagic.GgufV1 -> {
                            val dimensions = MutableList(nDimensions.toInt()) { 0 }
                            when (val tryResult = reader.readU32Into<LittleEndian>(dimensions)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                            ArrayDeque((ArrayDeque(dimensions)).map({ c -> c.toInt() })).toMutableList()
                        }
                        VersionedMagic.GgufV2, VersionedMagic.GgufV3 -> {
                            val dimensions1 = MutableList(nDimensions.toInt()) { 0 }
                            when (val tryResult = reader.readU64Into<LittleEndian>(dimensions1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                            ArrayDeque((ArrayDeque(dimensions1)).map({ c -> c.toInt() })).toMutableList()
                        }
                    }
                dimensions2.reverse()
                val ggmlDtype = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                val ggmlDtype1 = when (val tryResult = GgmlDType.fromU32(ggmlDtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                val offset = when (val tryResult = reader.readU64<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                tensorInfos.put(tensorName, TensorInfo(shape = Shape.from(dimensions2), offset = offset, ggmlDtype = ggmlDtype1))
            }
            val position = when (val tryResult = reader.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val alignment =
                run {
                    val matchVal = metadata.get("general.alignment")
                    when {
                        matchVal != null && matchVal is Value.U8 -> {
                            val (v) = matchVal as Value.U8
                            v.toULong()
                        }
                        matchVal != null && matchVal is Value.U16 -> {
                            val (v1) = matchVal as Value.U16
                            v1.toULong()
                        }
                        matchVal != null && matchVal is Value.U32 -> {
                            val (v2) = matchVal as Value.U32
                            v2.toULong()
                        }
                        matchVal != null && matchVal is Value.I8 && matchVal.value >= 0 -> {
                            val (v3) = matchVal as Value.I8
                            v3.toULong()
                        }
                        matchVal != null && matchVal is Value.I16 && matchVal.value >= 0 -> {
                            val (v4) = matchVal as Value.I16
                            v4.toULong()
                        }
                        matchVal != null && matchVal is Value.I32 && matchVal.value >= 0 -> {
                            val (v5) = matchVal as Value.I32
                            v5.toULong()
                        }
                        else -> DEFAULT_ALIGNMENT
                    }
                }
            val tensorDataOffset = position.divCeil(alignment) * alignment
            return RustResult.Ok<Content, Error>(Content(magic = magic, metadata = metadata, tensorInfos = tensorInfos, tensorDataOffset = tensorDataOffset))
        }
    }
}

public fun <R> readString(reader: R, magic: VersionedMagic, fileSize: ULong): Result<String> where R : Read<R>, R : Seek {
    val len = when (val tryResult = readLength(reader, magic)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
    if (len > GGUF_MAX_STRING_LENGTH) {
        return RustResult.Err<String, Error>(Error.Msg("gguf: string length $len exceeds max $ggufMaxStringLength".into()).bt())
    }
    val remaining = when (val tryResult = remainingBytes(reader, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
    if (len > remaining) {
        return RustResult.Err<String, Error>(Error.Msg("gguf: string length $len exceeds remaining file bytes $remaining".into()).bt())
    }
    val v = MutableList(len.toInt()) { 0u.toUByte() }
    when (val tryResult = reader.readExact(v)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<String, Error>(tryResult.errValue()) }
    // GGUF strings are supposed to be non-null terminated but in practice this happens.
    while (true) {
        val matchVal = v.last()
        if (!(matchVal == 0)) break
        v.removeLastOrNull()
    }
    // GGUF strings are utf8 encoded but there are cases that don't seem to be valid.
    return RustResult.Ok<String, Error>(String.fromUtf8Lossy(v).intoOwned())
}

public enum class ValueType(
    public val value: UInt,
) {
    // The value is a 8-bit unsigned integer.
    U8(0u),
    // The value is a 8-bit signed integer.
    I8(1u),
    // The value is a 16-bit unsigned little-endian integer.
    U16(2u),
    // The value is a 16-bit signed little-endian integer.
    I16(3u),
    // The value is a 32-bit unsigned little-endian integer.
    U32(4u),
    // The value is a 32-bit signed little-endian integer.
    I32(5u),
    // The value is a 64-bit unsigned little-endian integer.
    U64(6u),
    // The value is a 64-bit signed little-endian integer.
    I64(7u),
    // The value is a 32-bit IEEE754 floating point number.
    F32(8u),
    // The value is a 64-bit IEEE754 floating point number.
    F64(9u),
    // The value is a boolean.
    // 1-byte value where 0 is false and 1 is true.
    // Anything else is invalid, and should be treated as either the model being invalid or the reader being buggy.
    Bool(10u),
    // The value is a UTF-8 non-null-terminated string, with length prepended.
    String(11u),
    // The value is an array of other values, with the length and type prepended.
    // Arrays can be nested, and the length of the array is the number of elements in the array, not the number of bytes.
    Array(12u);

    public fun toU32(): UInt =
        when (this) {
            ValueType.U8 -> 0u
            ValueType.I8 -> 1u
            ValueType.U16 -> 2u
            ValueType.I16 -> 3u
            ValueType.U32 -> 4u
            ValueType.I32 -> 5u
            ValueType.F32 -> 6u
            ValueType.Bool -> 7u
            ValueType.String -> 8u
            ValueType.Array -> 9u
            ValueType.U64 -> 10u
            ValueType.I64 -> 11u
            ValueType.F64 -> 12u
        }

    /**
     * Minimum on-disk size of one value of this type, used to reject array
     * lengths that exceed the remaining file size before allocating.
     */
    public fun minDiskSize(magic: VersionedMagic): ULong =
        when (this) {
            ValueType.U8, ValueType.I8, ValueType.Bool -> 1uL
            ValueType.U16, ValueType.I16 -> 2uL
            ValueType.U32, ValueType.I32, ValueType.F32 -> 4uL
            ValueType.U64, ValueType.I64, ValueType.F64 -> 8uL
            ValueType.String -> magic.lengthPrefixSize()
            ValueType.Array -> 4uL + magic.lengthPrefixSize()
        }

    public companion object {
        public fun fromU32(v: UInt): Result<ValueType> {
            val v2 =
                when (v) {
                    0u -> ValueType.U8
                    1u -> ValueType.I8
                    2u -> ValueType.U16
                    3u -> ValueType.I16
                    4u -> ValueType.U32
                    5u -> ValueType.I32
                    6u -> ValueType.F32
                    7u -> ValueType.Bool
                    8u -> ValueType.String
                    9u -> ValueType.Array
                    10u -> ValueType.U64
                    11u -> ValueType.I64
                    12u -> ValueType.F64
                    else -> {
                        val v1 = v
                        return RustResult.Err<ValueType, Error>(Error.Msg("unrecognized value-type $v".into()).bt())
                    }
                }
            return RustResult.Ok<ValueType, Error>(v2)
        }
    }
}

public sealed class Value {
    public data class U8(public var value: UByte) : Value()
    public data class I8(public var value: Byte) : Value()
    public data class U16(public var value: UShort) : Value()
    public data class I16(public var value: Short) : Value()
    public data class U32(public var value: UInt) : Value()
    public data class I32(public var value: Int) : Value()
    public data class U64(public var value: ULong) : Value()
    public data class I64(public var value: Long) : Value()
    public data class F32(public var value: Float) : Value()
    public data class F64(public var value: Double) : Value()
    public data class Bool(public var value: Boolean) : Value()
    public data class String(public var value: String) : Value()
    public data class Array(public var value: List<Value>) : Value()

    public fun valueType(): ValueType =
        when (this) {
            is U8 -> ValueType.U8
            is I8 -> ValueType.I8
            is U16 -> ValueType.U16
            is I16 -> ValueType.I16
            is U32 -> ValueType.U32
            is I32 -> ValueType.I32
            is U64 -> ValueType.U64
            is I64 -> ValueType.I64
            is F32 -> ValueType.F32
            is F64 -> ValueType.F64
            is Bool -> ValueType.Bool
            is String -> ValueType.String
            is Array -> ValueType.Array
        }

    public fun toU8(): Result<UByte> {
        return when (this) {
            is U8 -> {
                val (v) = this as U8
                RustResult.Ok<UByte, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<UByte, Error>(Error.Msg("not a u8 $v".into()).bt())
            }
        }
    }

    public fun toI8(): Result<Byte> {
        return when (this) {
            is I8 -> {
                val (v) = this as I8
                RustResult.Ok<Byte, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Byte, Error>(Error.Msg("not a i8 $v".into()).bt())
            }
        }
    }

    public fun toU16(): Result<UShort> {
        return when (this) {
            is U16 -> {
                val (v) = this as U16
                RustResult.Ok<UShort, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<UShort, Error>(Error.Msg("not a u16 $v".into()).bt())
            }
        }
    }

    public fun toI16(): Result<Short> {
        return when (this) {
            is I16 -> {
                val (v) = this as I16
                RustResult.Ok<Short, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Short, Error>(Error.Msg("not a i16 $v".into()).bt())
            }
        }
    }

    public fun toU32(): Result<UInt> {
        return when (this) {
            is U32 -> {
                val (v) = this as U32
                RustResult.Ok<UInt, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<UInt, Error>(Error.Msg("not a u32 $v".into()).bt())
            }
        }
    }

    public fun toI32(): Result<Int> {
        return when (this) {
            is I32 -> {
                val (v) = this as I32
                RustResult.Ok<Int, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Int, Error>(Error.Msg("not a i32 $v".into()).bt())
            }
        }
    }

    /**
     * This will also automatically upcast any integral types which will not truncate.
     */
    public fun toU64(): Result<ULong> {
        return when (this) {
            is U64 -> {
                val (v) = this as U64
                RustResult.Ok<ULong, Error>(v)
            }
            // Autoupcast cases here
            is U8 -> {
                val (v1) = this as U8
                RustResult.Ok<ULong, Error>(v1.toULong())
            }
            is U16 -> {
                val (v2) = this as U16
                RustResult.Ok<ULong, Error>(v2.toULong())
            }
            is U32 -> {
                val (v3) = this as U32
                RustResult.Ok<ULong, Error>(v3.toULong())
            }
            is Bool -> {
                val (v4) = this as Bool
                RustResult.Ok<ULong, Error>((if (v4) 1uL else 0uL))
            }
            else -> {
                val v5 = this
                return RustResult.Err<ULong, Error>(Error.Msg("not a u64 or upcastable to u64 $v".into()).bt())
            }
        }
    }

    public fun toI64(): Result<Long> {
        return when (this) {
            is I64 -> {
                val (v) = this as I64
                RustResult.Ok<Long, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Long, Error>(Error.Msg("not a i64 $v".into()).bt())
            }
        }
    }

    public fun toF32(): Result<Float> {
        return when (this) {
            is F32 -> {
                val (v) = this as F32
                RustResult.Ok<Float, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Float, Error>(Error.Msg("not a f32 $v".into()).bt())
            }
        }
    }

    public fun toF64(): Result<Double> {
        return when (this) {
            is F64 -> {
                val (v) = this as F64
                RustResult.Ok<Double, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Double, Error>(Error.Msg("not a f64 $v".into()).bt())
            }
        }
    }

    public fun toBool(): Result<Boolean> {
        return when (this) {
            is Bool -> {
                val (v) = this as Bool
                RustResult.Ok<Boolean, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<Boolean, Error>(Error.Msg("not a bool $v".into()).bt())
            }
        }
    }

    public fun toVec(): Result<List<Value>> {
        return when (this) {
            is Array -> {
                val (v) = this as Array
                RustResult.Ok<List<Value>, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<List<Value>, Error>(Error.Msg("not a vec $v".into()).bt())
            }
        }
    }

    public override fun toString(): Result<String> {
        return when (this) {
            is String -> {
                val (v) = this as String
                RustResult.Ok<String, Error>(v)
            }
            else -> {
                val v1 = this
                return RustResult.Err<String, Error>(Error.Msg("not a string $v".into()).bt())
            }
        }
    }

    public fun <W : Write<W>> write(w: W): Result<Unit> {
        when (this) {
            is U8 -> {
                val (v) = this as U8
                when (val tryResult = w.writeU8(v)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is I8 -> {
                val (v1) = this as I8
                when (val tryResult = w.writeI8(v1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is U16 -> {
                val (v2) = this as U16
                when (val tryResult = w.writeU16<LittleEndian>(v2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is I16 -> {
                val (v3) = this as I16
                when (val tryResult = w.writeI16<LittleEndian>(v3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is U32 -> {
                val (v4) = this as U32
                when (val tryResult = w.writeU32<LittleEndian>(v4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is I32 -> {
                val (v5) = this as I32
                when (val tryResult = w.writeI32<LittleEndian>(v5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is U64 -> {
                val (v6) = this as U64
                when (val tryResult = w.writeU64<LittleEndian>(v6)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is I64 -> {
                val (v7) = this as I64
                when (val tryResult = w.writeI64<LittleEndian>(v7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is F32 -> {
                val (v8) = this as F32
                when (val tryResult = w.writeF32<LittleEndian>(v8)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is F64 -> {
                val (v9) = this as F64
                when (val tryResult = w.writeF64<LittleEndian>(v9)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is Bool -> {
                val (v10) = this as Bool
                when (val tryResult = w.writeU8(UByte.from(v10))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is String -> {
                val (v11) = this as String
                when (val tryResult = writeString(w, v11)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
            is Array -> {
                val (v12) = this as Array
                // The `Value` type does not enforce that all the values in an Array have the same
                // type.
                val valueType1 =
                    if (v12.isEmpty()) {
                        // Doesn't matter, the array is empty.
                        ValueType.U32
                    } else {
                        val valueType: HashSet = v12.map({ elem -> elem.valueType() }).collect()
                        if (valueType.len() != 1) {
                            return RustResult.Err<Unit, Error>(Error.Msg("multiple value-types in the same array $valueType".into()).bt())
                        }
                        when (val tryResult = valueType.intoIter().next().context("empty value_type")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                    }
                when (val tryResult = w.writeU32<LittleEndian>(valueType1.toU32())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                when (val tryResult = w.writeU64<LittleEndian>(v12.size.toULong())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                for (elem in v12.iter()) {
                    when (val tryResult = elem.write(w)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
                }
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public companion object {
        public fun <R> read(reader: R, valueType: ValueType, magic: VersionedMagic, depth: Int, fileSize: ULong): Result<Value> where R : Read<R>, R : Seek {
            if (depth > GGUF_MAX_VALUE_DEPTH) {
                return RustResult.Err<Value, Error>(Error.Msg("gguf: value nesting depth exceeds max $ggufMaxValueDepth".into()).bt())
            }
            val v =
                when (valueType) {
                    ValueType.U8 -> Value.U8(when (val tryResult = reader.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.I8 -> Value.I8(when (val tryResult = reader.readI8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.U16 -> Value.U16(when (val tryResult = reader.readU16<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.I16 -> Value.I16(when (val tryResult = reader.readI16<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.U32 -> Value.U32(when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.I32 -> Value.I32(when (val tryResult = reader.readI32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.U64 -> Value.U64(when (val tryResult = reader.readU64<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.I64 -> Value.I64(when (val tryResult = reader.readI64<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.F32 -> Value.F32(when (val tryResult = reader.readF32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.F64 -> Value.F64(when (val tryResult = reader.readF64<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.Bool -> when (val matchVal = when (val tryResult = reader.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) }) {
                        0 -> Value.Bool(false)
                        1 -> Value.Bool(true)
                        else -> {
                            val b = matchVal
                            return RustResult.Err<Value, Error>(Error.Msg("unexpected bool value $b".into()).bt())
                        }
                    }
                    ValueType.String -> Value.String(when (val tryResult = readString(reader, magic, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                    ValueType.Array -> {
                        val valueType1 = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) }
                        val valueType2 = when (val tryResult = ValueType.fromU32(valueType1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) }
                        val len = when (val tryResult = readLength(reader, magic)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) }
                        if (len > GGUF_MAX_ARRAY_ELEMENTS) {
                            return RustResult.Err<Value, Error>(Error.Msg("gguf: array length $len exceeds max $ggufMaxArrayElements".into()).bt())
                        }
                        val needed = len.saturatingMul(valueType2.minDiskSize(magic))
                        val remaining = when (val tryResult = remainingBytes(reader, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) }
                        if (needed > remaining) {
                            return RustResult.Err<Value, Error>(Error.Msg("gguf: array of $len elements needs at least $needed bytes, only $remaining remaining".into()).bt())
                        }
                        val vs = mutableListOf<Value>()
                        for (unused in 0 until len) {
                            vs.add(when (val tryResult = Value.read(reader, valueType2, magic, depth + 1, fileSize)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Value, Error>(tryResult.errValue()) })
                        }
                        Value.Array(vs)
                    }
                }
            return RustResult.Ok<Value, Error>(v)
        }
    }
}

public fun <W : Write<W>> writeString(w: W, str: String): Result<Unit> {
    val bytes = str.encodeToByteArray().asUByteArray()
    when (val tryResult = w.writeU64<LittleEndian>(bytes.size.toULong())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    when (val tryResult = w.writeAll(bytes)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    return RustResult.Ok<Unit, Error>(Unit)
}

public fun <W> write(w: W, metadata: List<Pair<String, Value>>, tensors: List<Pair<String, QTensor>>): Result<Unit> where W : Seek, W : Write<W> {
    when (val tryResult = w.writeU32<LittleEndian>(0x46554747)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    when (val tryResult = w.writeU32<LittleEndian>(2)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    // version 2.
    when (val tryResult = w.writeU64<LittleEndian>(tensors.size.toULong())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    when (val tryResult = w.writeU64<LittleEndian>(metadata.size.toULong())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    for ((name, value) in metadata.iter()) {
        when (val tryResult = writeString(w, name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = w.writeU32<LittleEndian>(value.valueType().toU32())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = value.write(w)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    }
    var offset = 0
    val offsets = ArrayList<Int>(tensors.size)
    for ((name1, tensor) in tensors.iter()) {
        when (val tryResult = writeString(w, name1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val dims = tensor.shape().dims()
        when (val tryResult = w.writeU32<LittleEndian>(dims.len().toUInt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        for (dim in dims.iter().rev()) {
            when (val tryResult = w.writeU64<LittleEndian>(dim.toULong())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        }
        when (val tryResult = w.writeU32<LittleEndian>(tensor.dtype().toU32())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        when (val tryResult = w.writeU64<LittleEndian>(offset.toULong())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        offsets.add(offset)
        val sizeInBytes = tensor.storageSizeInBytes()
        val padding = 31 - (31 + sizeInBytes) % 32
        offset += sizeInBytes + padding
    }
    val pos = (when (val tryResult = w.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }).toInt()
    val padding1 = 31 - (31 + pos) % 32
    when (val tryResult = w.writeAll(MutableList(padding1) { 0u.toUByte() })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    val tensorStartPos = (when (val tryResult = w.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }).toInt()
    for ((offset1, name, tensor1) in (offsets.zip(tensors))) {
        val pos1 = (when (val tryResult = w.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }).toInt()
        if (tensorStartPos + offset1 != pos1) {
            return RustResult.Err<Unit, Error>(Error.Msg("internal error, unexpected current position $tensorStartPos $offset $pos".into()).bt())
        }
        val data = when (val tryResult = tensor1.data()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val sizeInBytes1 = data.len()
        when (val tryResult = w.writeAll(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val padding2 = 31 - (31 + sizeInBytes1) % 32
        when (val tryResult = w.writeAll(MutableList(padding2) { 0u.toUByte() })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
    }
    return RustResult.Ok<Unit, Error>(Unit)
}
