// port-lint: source quantized/tokenizer.rs
package io.github.kotlinmania.candle.quantized.tokenizer

import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.quantized.ggmlfile.Vocab
import io.github.kotlinmania.candle.quantized.gguffile.Content
import io.github.kotlinmania.candle.quantized.gguffile.Value.*
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public interface TokenizerFromGguf<T> {
    public fun fromGguf(ct: Content): Result<T>

    public companion object {
        public fun fromGguf(ct: Content): Result<Tokenizer> = tokenizerFromGgufFromGgufTokenizer(ct)
    }
}

public fun metadataValue(ct: Content, key: String): Result<io.github.kotlinmania.candle.quantized.gguffile.Value> = ct.metadata.get(key).withContext({ "missing GGUF metadata key `$key`" })

public fun ggufValueToU32(v: io.github.kotlinmania.candle.quantized.gguffile.Value): Result<UInt> {
    return when (v) {
        is U8 -> {
            val (v1) = v
            RustResult.Ok(v1.toUInt())
        }
        is I8 -> {
            val (v2) = v
            RustResult.Ok(v2.toUInt())
        }
        is U16 -> {
            val (v3) = v
            RustResult.Ok(v3.toUInt())
        }
        is I16 -> {
            val (v4) = v
            RustResult.Ok(v4.toUInt())
        }
        is U32 -> {
            val (v5) = v
            RustResult.Ok(v5)
        }
        is I32 -> {
            val (v6) = v
            RustResult.Ok(v6.toUInt())
        }
        is U64 -> {
            val (v7) = v
            RustResult.Ok(v7.toUInt())
        }
        is I64 -> {
            val (v8) = v
            RustResult.Ok(v8.toUInt())
        }
        else -> { return RustResult.Err(Error.Msg("expected numeric value for token type/id, got $v".into()).bt()) }
    }
}

public fun valueToStringArray(v: io.github.kotlinmania.candle.quantized.gguffile.Value, name: String): Result<List<String>> {
    val arr = when (val tryResult = v.toVec().withContext({ "`$name` is not an array" })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<String>, Error>(tryResult.errValue()) }
    return arr.iter().map({ v1 ->
        v1.toString().map({ s -> s.toString() }).withContext({ "`$name` element is not a string: $v" })
    }).collect()
}

public fun mergesFromValue(v: io.github.kotlinmania.candle.quantized.gguffile.Value): Result<List<Pair<String, String>>> {
    return when (val tryResult = valueToStringArray(v, "tokenizer.ggml.merges")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, String>>, Error>(tryResult.errValue()) }.map({ m ->
        ((m.let { s -> val idx = s.indexOf(' '); if (idx < 0) null else Pair(s.substring(0, idx), s.substring(idx + 1)) })?.let({ (a, b) -> Pair(a.toString(), b.toString()) })?.let { RustResult.Ok<Any, Error>(it) } ?: RustResult.Err<Any, Error>(Error.msg("invalid merge entry `$m`")))
    }).collect()
}

public data class Pipeline(
    public var normalizer: NormalizerWrapper? = null,
    public var pretokenizer: PreTokenizerWrapper? = null,
    public var decoder: DecoderWrapper? = null,
    public var postProcessor: PostProcessorWrapper? = null,
) {
    public fun apply(tokenizer: Tokenizer): Result<Unit> {
        when (val matchVal = this.normalizer) {
            null -> {}
            else -> {
                val norm = matchVal
                when (val tryResult = tokenizer.withNormalizer(norm).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
            }
        }
        when (val matchVal1 = this.pretokenizer) {
            null -> {}
            else -> {
                val pt = matchVal1
                tokenizer.withPreTokenizer(pt)
            }
        }
        when (val matchVal2 = this.decoder) {
            null -> {}
            else -> {
                val dec = matchVal2
                tokenizer.withDecoder(dec)
            }
        }
        when (val matchVal3 = this.postProcessor) {
            null -> {}
            else -> {
                val pp = matchVal3
                tokenizer.withPostProcessor(pp)
            }
        }
        return RustResult.Ok<Unit, Error>(Unit)
    }
}

public fun preTokenizerSequence(regex: String, byteLevel: ByteLevelPre): Result<PreTokenizerWrapper> {
    val split = when (val tryResult = Split.new(SplitPattern.Regex(regex.toString()), SplitDelimiterBehavior.Isolated, false).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<PreTokenizerWrapper, Error>(tryResult.errValue()) }
    return RustResult.Ok<PreTokenizerWrapper, Error>(Sequence.new(mutableListOf(split.into(), byteLevel.into())).into())
}

public fun pipelineFromPre(pre: String): Result<Pipeline> {
    val REGEX_QWEN2: String = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
    val REGEX_LLAMA3: String = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
    return RustResult.Ok<Pipeline, Error>(when (pre) {
        // Matches Qwen2 tokenizer.json settings
        "qwen2" -> Pipeline(normalizer = NFC.into(), pretokenizer = when (val tryResult = preTokenizerSequence(REGEX_QWEN2, ByteLevelPre.new(false, false, false))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pipeline, Error>(tryResult.errValue()) }, decoder = ByteLevelDecoder.new(false, false, false).into(), postProcessor = ByteLevelProcessor.new(false, false, false).into())
        // Matches Smaug/Llama3 style byte-level BPE
        "smaug-bpe", "lfm2", "llama3" -> Pipeline(normalizer = null, pretokenizer = when (val tryResult = preTokenizerSequence(REGEX_LLAMA3, ByteLevelPre.new(false, true, false))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pipeline, Error>(tryResult.errValue()) }, decoder = ByteLevelDecoder.new(true, true, true).into(), postProcessor = ByteLevelProcessor.new(true, false, true).into())
        // Default GPT-2 style BPE
        else -> Pipeline(normalizer = null, pretokenizer = ByteLevelPre.default().into(), decoder = ByteLevelDecoder.default().into(), postProcessor = ByteLevelProcessor.default().into())
    })
}

public fun templateProcessor(tokens: List<String>, bosId: UInt?, eosId: UInt?, addBos: Boolean, addEos: Boolean): PostProcessorWrapper? {
    if ((!addBos && !addEos) || tokens.isEmpty()) {
        return null
    }
    val bos = bosId?.let({ id -> tokens.getOrNull(id.toInt()) })
    val eos = eosId?.let({ id -> tokens.getOrNull(id.toInt()) })
    val specials = mutableListOf<Pair<Any?, UInt?>>()
    if (addBos) {
        val bosId1 = (bosId ?: return null)
        val bosTok = (bos ?: return null)
        specials.add(Pair(bosTok.clone(), bosId1))
    }
    if (addEos) {
        val eosId1 = (eosId ?: return null)
        val eosTok = (eos ?: return null)
        specials.add(Pair(eosTok.clone(), eosId1))
    }
    val single = mutableListOf()
    if (addBos) {
        single.add((bos ?: return null))
    }
    single.add("\$0".toString())
    if (addEos) {
        single.add((eos ?: return null))
    }
    val pair = mutableListOf()
    if (addBos) {
        pair.add("${(bos ?: return null)}:0")
    }
    pair.add("\$A:0".toString())
    if (addEos) {
        pair.add("${(eos ?: return null)}:0")
    }
    if (addBos) {
        pair.add("${(bos ?: return null)}:1")
    }
    pair.add("\$B:1".toString())
    if (addEos) {
        pair.add("${(eos ?: return null)}:1")
    }
    val proc = (((TemplateProcessing.builder().trySingle(single).ok() ?: return null).tryPair(pair).ok() ?: return null).specialTokens(specials).build().ok() ?: return null)
    return PostProcessorWrapper.Template(proc)
}

public fun tokenizerFromGgufFromGgufTokenizer(ct: Content): Result<Tokenizer> {
    val modelKind = (when (val tryResult = when (val tryResult = metadataValue(ct, "tokenizer.ggml.model")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }.toString()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }).lowercase()
    if (modelKind != "gpt2") {
        return RustResult.Err<Tokenizer, Error>(Error.Msg("unsupported tokenizer model `$modelKind`".into()).bt())
    }
    val tokens = when (val tryResult = valueToStringArray(when (val tryResult = metadataValue(ct, "tokenizer.ggml.tokens")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }, "tokenizer.ggml.tokens")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
    val vocab: Vocab = tokens.mapIndexed { index, item -> Pair(index, item) }.map({ (i, t) -> Pair(t.clone(), i.toUInt()) }).collect()
    val merges = when (val tryResult = mergesFromValue(when (val tryResult = metadataValue(ct, "tokenizer.ggml.merges")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
    var builder = Bpe.builder().vocabAndMerges(vocab, merges)
    when (val matchVal = metadataValue(ct, "tokenizer.ggml.unk_token_id")) {
        is RustResult.Ok<*, *> -> {
            val value = matchVal.okValue()
            val tokenId = when (val tryResult = ggufValueToU32(value)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
            when (val matchVal1 = tokens.getOrNull(tokenId.toInt())) {
                null -> {}
                else -> {
                    val token = matchVal1
                    builder = builder.unkToken(token.clone())
                }
            }
        }
        else -> {}
    }
    when (val matchVal2 = metadataValue(ct, "tokenizer.ggml.byte_fallback")) {
        is RustResult.Ok<*, *> -> {
            val value1 = matchVal2.okValue()
            builder = builder.byteFallback(when (val tryResult = value1.toBool()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) })
        }
        else -> {}
    }
    when (val matchVal3 = metadataValue(ct, "tokenizer.ggml.ignore_merges")) {
        is RustResult.Ok<*, *> -> {
            val value2 = matchVal3.okValue()
            builder = builder.ignoreMerges(when (val tryResult = value2.toBool()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) })
        }
        else -> {}
    }
    val bpe = when (val tryResult = builder.build().mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
    val tokenizer = Tokenizer.new(bpe)
    val pre = metadataValue(ct, "tokenizer.ggml.pre").andThen({ v -> v.toString() }).map({ s -> s.toString() }).unwrapOrElse({ "gpt2".toString() })
    val pipeline = when (val tryResult = pipelineFromPre(pre)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
    val postProcessorBase = pipeline.postProcessor
    val addBos = metadataValue(ct, "tokenizer.ggml.add_bos_token").andThen({ v -> v.toBool() }).unwrapOr(false)
    val addEos = metadataValue(ct, "tokenizer.ggml.add_eos_token").andThen({ v -> v.toBool() }).unwrapOr(false)
    val bosId = metadataValue(ct, "tokenizer.ggml.bos_token_id").andThen(::ggufValueToU32).ok()
    val eosId = metadataValue(ct, "tokenizer.ggml.eos_token_id").andThen(::ggufValueToU32).ok()
    when (val tryResult = pipeline.apply(tokenizer)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
    // Compose existing post-processor with a template-based one if needed
    val templatePp = templateProcessor(tokens, bosId, eosId, addBos, addEos)
    if (templatePp != null || postProcessorBase != null) {
        val steps = mutableListOf<PostProcessorWrapper>()
        if (postProcessorBase != null) {
            val pp = postProcessorBase
            steps.add(pp)
        }
        if (templatePp != null) {
            val tp = templatePp
            steps.add(tp)
        }
        val pp1 =
            if (steps.size == 1) {
                steps.removeLastOrNull()!!
            } else {
                ProcessorSequence.new(steps).into()
            }
        tokenizer.withPostProcessor(pp1)
    }
    // Mark special tokens so decode(skipSpecialTokens = true) behaves as expected
    run {
        val matchVal4 = metadataValue(ct, "tokenizer.ggml.token_type")
        if (matchVal4 is RustResult.Ok<*, *> && matchVal4.okValue() is io.github.kotlinmania.candle.quantized.gguffile.Value.Array) {
            val okValueVal = matchVal4.okValue()
            val (arr) = okValueVal as io.github.kotlinmania.candle.quantized.gguffile.Value.Array
            val specials = mutableListOf()
            for ((idx, v) in arr.iter().mapIndexed { index, item -> Pair(index, item) }) {
                val ty = when (val tryResult = ggufValueToU32(v)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
                // Aligns with llamaTokenType: treat non-normal/non-byte tokens as special.
                val isSpecial =
                    when (ty) {
                        in 2u..5u -> true
                        else -> false
                    }
                if (isSpecial) {
                    when (val matchVal5 = tokens.getOrNull(idx)) {
                        null -> {}
                        else -> {
                            val tok = matchVal5
                            specials.add(AddedToken.from(tok.clone(), true))
                        }
                    }
                }
            }
            if (!specials.isEmpty()) {
                when (val tryResult = tokenizer.addSpecialTokens(specials).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
            }
        }
    }
    val explicitSpecials = mutableSetOf()
    for (key in listOf("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.pad_token_id", "tokenizer.ggml.sep_token_id", "tokenizer.ggml.unk_token_id")) {
        when (val matchVal6 = metadataValue(ct, key)) {
            is RustResult.Ok<*, *> -> {
                val value3 = matchVal6.okValue()
                explicitSpecials.add(when (val tryResult = ggufValueToU32(value3)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) })
            }
            else -> {}
        }
    }
    if (!explicitSpecials.isEmpty()) {
        val specials1: Vec = ArrayDeque((ArrayDeque((explicitSpecials).toList()).mapNotNull({ id -> tokens.getOrNull(id.toInt()) })).map({ tok1 -> AddedToken.from(tok1.clone(), true) })).collect()
        if (!specials1.isEmpty()) {
            when (val tryResult = tokenizer.addSpecialTokens(specials1).mapErr(Error::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tokenizer, Error>(tryResult.errValue()) }
        }
    }
    return RustResult.Ok<Tokenizer, Error>(tokenizer)
}
