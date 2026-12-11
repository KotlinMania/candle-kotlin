// port-lint: source quantized/ggml_file.rs
package io.github.kotlinmania.candle.quantized.ggmlfile

import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.device.Device
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.GgmlDType
import io.github.kotlinmania.candle.quantized.QStorage
import io.github.kotlinmania.candle.quantized.QTensor
import io.github.kotlinmania.candle.quantized.kquants.BlockQ2K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ3K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ40
import io.github.kotlinmania.candle.quantized.kquants.BlockQ41
import io.github.kotlinmania.candle.quantized.kquants.BlockQ4K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ50
import io.github.kotlinmania.candle.quantized.kquants.BlockQ51
import io.github.kotlinmania.candle.quantized.kquants.BlockQ5K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ6K
import io.github.kotlinmania.candle.quantized.kquants.BlockQ80
import io.github.kotlinmania.candle.quantized.kquants.GgmlType
import io.github.kotlinmania.candle.quantized.loadQuantized
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.mem.UnresolvedTypeLayout
import io.github.kotlinmania.rustlang.core.mem.linearSliceView
import io.github.kotlinmania.rustlang.core.mem.sizeOf
import io.github.kotlinmania.rustlang.core.ptr.ConstPtr
import io.github.kotlinmania.rustlang.core.ptr.constptr.add
import io.github.kotlinmania.rustlang.core.ptr.constptr.read
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.asPtr
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Support for the GGML file format.

// https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/llama.h#L37
public enum class Magic(
    public val value: UInt,
) {
    Ggjt(0u),
    Ggla(1u),
    Ggmf(2u),
    Ggml(3u),
    Ggsn(4u);

    public companion object {
        public fun tryFrom(value: UInt): Result<Magic> {
            val magic =
                when (value) {
                    0x67676a74u -> Magic.Ggjt
                    0x67676c61u -> Magic.Ggla
                    0x67676d66u -> Magic.Ggmf
                    0x67676d6cu -> Magic.Ggml
                    0x6767736eu -> Magic.Ggsn
                    else -> { return RustResult.Err(Error.Msg("unknown magic $value".into()).bt()) }
                }
            return RustResult.Ok<Magic, Error>(magic)
        }
    }
}

public enum class VersionedMagic(
    public val value: UInt,
) {
    GgmlUnversioned(0u),
    GgmfV1(1u),
    GgjtV1(2u),
    GgjtV2(3u),
    GgjtV3(4u);

    public fun align32(): Boolean =
        when (this) {
            VersionedMagic.GgmlUnversioned, VersionedMagic.GgmfV1 -> false
            VersionedMagic.GgjtV1, VersionedMagic.GgjtV2, VersionedMagic.GgjtV3 -> true
        }

    public companion object {
        public fun <R : Read<R>> read(reader: R): Result<VersionedMagic> {
            val magic = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<VersionedMagic, Error>(tryResult.errValue()) }
            val magic1 = when (val tryResult = Magic.tryFrom(magic)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<VersionedMagic, Error>(tryResult.errValue()) }
            if (magic1 == Magic.Ggml) {
                return RustResult.Ok<VersionedMagic, Error>(VersionedMagic.GgmlUnversioned)
            }
            val version = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<VersionedMagic, Error>(tryResult.errValue()) }
            val versionedMagic =
                run {
                    val matchVal = Pair(magic1, version)
                    when {
                        matchVal.first == Magic.Ggmf && matchVal.second == 1 -> VersionedMagic.GgmfV1
                        matchVal.first == Magic.Ggjt && matchVal.second == 1 -> VersionedMagic.GgjtV1
                        matchVal.first == Magic.Ggjt && matchVal.second == 2 -> VersionedMagic.GgjtV2
                        matchVal.first == Magic.Ggjt && matchVal.second == 3 -> VersionedMagic.GgjtV3
                        else -> { return RustResult.Err<VersionedMagic, Error>(Error.Msg("ggml: unsupported magic/version $magic/$version".into()).bt()) }
                    }
                }
            return RustResult.Ok<VersionedMagic, Error>(versionedMagic)
        }
    }
}

public data class HParams(
    public var nVocab: UInt = 0u,
    public var nEmbd: UInt = 0u,
    public var nMult: UInt = 0u,
    public var nHead: UInt = 0u,
    public var nLayer: UInt = 0u,
    public var nRot: UInt = 0u,
    public var ftype: UInt = 0u,
) {
    public companion object {
        public fun typeLayout(): TypeLayout<HParams> =
            object : TypeLayout<HParams> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 28L
                override fun readNative(addr: Long): HParams =
                    HParams(
                        (PrimitiveLayouts.U32).readNative(addr),
                        (PrimitiveLayouts.U32).readNative(addr + 4L),
                        (PrimitiveLayouts.U32).readNative(addr + 8L),
                        (PrimitiveLayouts.U32).readNative(addr + 12L),
                        (PrimitiveLayouts.U32).readNative(addr + 16L),
                        (PrimitiveLayouts.U32).readNative(addr + 20L),
                        (PrimitiveLayouts.U32).readNative(addr + 24L),
                    )
                override fun writeNative(addr: Long, value: HParams) {
                    (PrimitiveLayouts.U32).writeNative(addr, value.nVocab)
                    (PrimitiveLayouts.U32).writeNative(addr + 4L, value.nEmbd)
                    (PrimitiveLayouts.U32).writeNative(addr + 8L, value.nMult)
                    (PrimitiveLayouts.U32).writeNative(addr + 12L, value.nHead)
                    (PrimitiveLayouts.U32).writeNative(addr + 16L, value.nLayer)
                    (PrimitiveLayouts.U32).writeNative(addr + 20L, value.nRot)
                    (PrimitiveLayouts.U32).writeNative(addr + 24L, value.ftype)
                }
                override fun readBytes(buf: ByteArray, offset: Int): HParams =
                    HParams(
                        (PrimitiveLayouts.U32).readBytes(buf, offset),
                        (PrimitiveLayouts.U32).readBytes(buf, offset + 4),
                        (PrimitiveLayouts.U32).readBytes(buf, offset + 8),
                        (PrimitiveLayouts.U32).readBytes(buf, offset + 12),
                        (PrimitiveLayouts.U32).readBytes(buf, offset + 16),
                        (PrimitiveLayouts.U32).readBytes(buf, offset + 20),
                        (PrimitiveLayouts.U32).readBytes(buf, offset + 24),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: HParams) {
                    (PrimitiveLayouts.U32).writeBytes(buf, offset, value.nVocab)
                    (PrimitiveLayouts.U32).writeBytes(buf, offset + 4, value.nEmbd)
                    (PrimitiveLayouts.U32).writeBytes(buf, offset + 8, value.nMult)
                    (PrimitiveLayouts.U32).writeBytes(buf, offset + 12, value.nHead)
                    (PrimitiveLayouts.U32).writeBytes(buf, offset + 16, value.nLayer)
                    (PrimitiveLayouts.U32).writeBytes(buf, offset + 20, value.nRot)
                    (PrimitiveLayouts.U32).writeBytes(buf, offset + 24, value.ftype)
                }
            }

        public fun <R : Read<R>> read(reader: R): Result<HParams> {
            val nVocab = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            val nEmbd = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            val nMult = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            val nHead = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            val nLayer = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            val nRot = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            val ftype = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<HParams, Error>(tryResult.errValue()) }
            return RustResult.Ok<HParams, Error>(HParams(nVocab = nVocab, nEmbd = nEmbd, nMult = nMult, nHead = nHead, nLayer = nLayer, nRot = nRot, ftype = ftype))
        }
    }
}

public data class Vocab(
    public var tokenScorePairs: List<Pair<List<UByte>, Float>> = emptyList(),
) {
    public companion object {
        public fun <R : Read<R>> read(reader: R, nVocab: Int): Result<Vocab> {
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/llama.cpp#L556
            var tokenScorePairs = ArrayList<Pair<List<UByte>, Float>>(nVocab)
            for (index in 0 until nVocab) {
                val len = (when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Vocab, Error>(tryResult.errValue()) }).toInt()
                val word = MutableList(len) { 0u.toUByte() }
                when (val tryResult = reader.readExact(word)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Vocab, Error>(tryResult.errValue()) }
                val score = when (val tryResult = reader.readF32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Vocab, Error>(tryResult.errValue()) }
                tokenScorePairs.add(Pair(word, score))
            }
            return RustResult.Ok<Vocab, Error>(Vocab(tokenScorePairs = tokenScorePairs))
        }
    }
}

public fun <VecDotType, T : GgmlType<T, VecDotType>> fromRawData(rawData: List<UByte>, sizeInBytes: Int, dims: List<Int>, device: Device, typeLayoutT: TypeLayout<T> = UnresolvedTypeLayout()): Result<QTensor> {
    val rawDataPtr = rawData.asPtr()
    val nBlocks = sizeInBytes / sizeOf<T>(typeLayoutT = typeLayoutT)
    val data = linearSliceView(ConstPtr(rawDataPtr.rawAddress, rawDataPtr.rawMeta), nBlocks.toInt(), typeLayoutT)
    val data1: QStorage =
        when (device) {
            Device.Cpu -> QStorage.Cpu(data.toMutableList())
            is Device.Metal -> {
                val (metal) = device
                when (val tryResult = loadQuantized(metal, data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            }
            is Device.Cuda -> {
                val (cuda) = device
                when (val tryResult = loadQuantized(cuda, data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<QTensor, Error>(tryResult.errValue()) }
            }
        }
    return QTensor.new(data1, dims)
}

/**
 * Creates a [Tensor] from a raw GGML tensor.
 */
public fun qtensorFromGgml(ggmlDtype: GgmlDType, rawData: List<UByte>, dims: List<Int>, device: Device): Result<QTensor> {
    val tensorElems = dims.iter().product<Int>()
    val blockSize = ggmlDtype.blockSize()
    if (tensorElems % blockSize != 0) {
        return RustResult.Err<QTensor, Error>(Error.Msg("the number of elements $tensorElems is not divisible by the block size $blockSize".into()).bt())
    }
    val sizeInBytes = tensorElems / blockSize * ggmlDtype.typeSize()
    return when (ggmlDtype) {
        GgmlDType.F32 -> fromRawData<Float>(rawData, sizeInBytes, dims, device, typeLayoutT = PrimitiveLayouts.F32)
        GgmlDType.F16 -> fromRawData<F16>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<F16>())
        GgmlDType.Bf16 -> fromRawData<Bf16>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<Bf16>())
        GgmlDType.Q40 -> {
            fromRawData<BlockQ40>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ40>())
        }
        GgmlDType.Q41 -> {
            fromRawData<BlockQ41>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ41>())
        }
        GgmlDType.Q50 -> {
            fromRawData<BlockQ50>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ50>())
        }
        GgmlDType.Q51 -> {
            fromRawData<BlockQ51>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ51>())
        }
        GgmlDType.Q80 -> {
            fromRawData<BlockQ80>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ80>())
        }
        GgmlDType.Q2k -> {
            fromRawData<BlockQ2K>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ2K>())
        }
        GgmlDType.Q3k -> {
            fromRawData<BlockQ3K>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ3K>())
        }
        GgmlDType.Q4k -> {
            fromRawData<BlockQ4K>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ4K>())
        }
        GgmlDType.Q5k -> {
            fromRawData<BlockQ5K>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ5K>())
        }
        GgmlDType.Q6k -> {
            fromRawData<BlockQ6K>(rawData, sizeInBytes, dims, device, typeLayoutT = UnresolvedTypeLayout<BlockQ6K>())
        }
        else -> { return RustResult.Err<QTensor, Error>(Error.Msg("quantized type $ggmlDtype is not supported yet".into()).bt()) }
    }
}

public fun <R> readOneTensor(reader: R, magic: VersionedMagic, device: Device): Result<Pair<String, QTensor>> where R : Seek, R : Read<R> {
    val nDims = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    val nameLen = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    val ggmlDtype = when (val tryResult = reader.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    val ggmlDtype1 = when (val tryResult = GgmlDType.fromU32(ggmlDtype)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    val dims = MutableList(nDims.toInt()) { 0u }
    when (val tryResult = reader.readU32Into<LittleEndian>(dims)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    // The dimensions are stored in reverse order, see for example:
    // https://github.com/ggerganov/llama.cpp/blob/b5ffb2849d23afe73647f68eec7b68187af09be6/convert.py#L969
    dims.reverse()
    val name = MutableList(nameLen.toInt()) { 0u.toUByte() }
    when (val tryResult = reader.readExact(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    val name1 = String.fromUtf8Lossy(name).intoOwned()
    if (magic.align32()) {
        val pos = when (val tryResult = reader.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
        when (val tryResult = reader.seek(SeekFrom.Current(((32 - pos % 32) % 32).toLong()))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    }
    val dims1 = ArrayDeque((ArrayDeque(dims)).map({ u -> u.toInt() })).collect<Vec>()
    val tensorElems = dims1.iter().product<Int>()
    val sizeInBytes = tensorElems * ggmlDtype1.typeSize() / ggmlDtype1.blockSize()
    // Note: Mmap version to avoid copying the data around?
    val rawData = MutableList((sizeInBytes).toInt()) { 0u.toUByte() }
    when (val tryResult = reader.readExact(rawData)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<String, QTensor>, Error>(tryResult.errValue()) }
    return run {
        val matchVal = qtensorFromGgml(ggmlDtype1, rawData, dims1, device)
        when (matchVal) { is RustResult.Ok<*, *> -> {
            val tensor = matchVal.okValue()
            RustResult.Ok<Pair<String, QTensor>, Error>(Pair(name1, tensor))
        }; is RustResult.Err<*, *> -> {
            val e = matchVal.errValue()
            return RustResult.Err<Pair<String, QTensor>, Error>(Error.Msg("Error creating tensor $name: $e".into()).bt())
        } }
    }
}

public data class Content(
    public var magic: VersionedMagic = VersionedMagic.entries.first(),
    public var hparams: HParams = HParams(),
    public var vocab: Vocab = Vocab(),
    public var tensors: MutableMap<String, QTensor> = MutableMap<String, QTensor>(),
    public var device: Device = Device(),
) {
    public fun remove(name: String): Result<QTensor> {
        return when (val matchVal = this.tensors.remove(name)) {
            null -> { return RustResult.Err<QTensor, Error>(Error.Msg("cannot find tensor with name '$name'".into()).bt()) }
            else -> {
                val tensor = matchVal
                RustResult.Ok<QTensor, Error>(tensor)
            }
        }
    }

    public companion object {
        public fun <R> read(reader: R, device: Device): Result<Content> where R : Seek, R : Read<R> {
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/llama.cpp#L505
            val lastPosition = when (val tryResult = reader.seek(SeekFrom.End(0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            when (val tryResult = reader.seek(SeekFrom.Start(0))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val magic = when (val tryResult = VersionedMagic.read(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val hparams = when (val tryResult = HParams.read(reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            val vocab = when (val tryResult = Vocab.read(reader, hparams.nVocab.toInt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
            var tensors = mutableMapOf()
            while (when (val tryResult = reader.streamPosition()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) } != lastPosition) {
                val (name, tensor) = when (val tryResult = readOneTensor(reader, magic, device)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Content, Error>(tryResult.errValue()) }
                tensors.put(name, tensor)
            }
            val device1 = device.clone()
            return RustResult.Ok<Content, Error>(Content(magic = magic, hparams = hparams, vocab = vocab, tensors = tensors, device = device1))
        }
    }
}
