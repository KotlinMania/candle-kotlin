// port-lint: source display.rs
package io.github.kotlinmania.candle.display

import io.github.kotlinmania.candle.device.DeviceLocation
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.dtype.WithDType
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.float8.F8e4m3
import io.github.kotlinmania.half.Bf16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.mem.PrimitiveLayouts
import io.github.kotlinmania.rustlang.core.mem.TypeLayout
import io.github.kotlinmania.rustlang.core.ptr.writeBytes
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Pretty printing of tensors
//
// This implementation should be in line with the [PyTorch version](https://github.com/pytorch/pytorch/blob/7b419e8513a024e172eae767e24ec1b849976b13/torch/_tensor_str.py).

public fun <T : WithDType<T>> Tensor.fmtDt(f: StringBuilder) {
    val deviceStr =
        when (val matchVal = this.device().location()) {
            DeviceLocation.Cpu -> "".toOwned()
            is DeviceLocation.Cuda -> {
                val gpuId = matchVal.gpuId
                ", cuda:$gpuId"
            }
            is DeviceLocation.Metal -> {
                val gpuId1 = matchVal.gpuId
                ", metal:$gpuId"
            }
        }
    f.append("Tensor[")
    run {
        val matchVal1 = this.dims()
        when {
            matchVal1.isEmpty() -> {
                when (val matchVal2 = this.toScalar<T>()) {
                    is RustResult.Ok<*, *> -> {
                        val v = matchVal2.okValue()
                        f.append("$v")
                    }
                    else -> {}
                }
            }
            matchVal1.size == 1 && matchVal1[0] < 10 -> {
                val s = matchVal1[0]
                when (val matchVal3 = this.toVec1<T>()) {
                    is RustResult.Ok<*, *> -> {
                        val vs = matchVal3.okValue()
                        for ((i, v1) in vs.iter().mapIndexed { index, item -> Pair(index, item) }) {
                            if (i > 0) {
                                f.append(", ")
                            }
                            f.append("$v")
                        }
                    }
                    else -> {}
                }
            }
            else -> {
                val dims = matchVal1
                f.append("dims ")
                for ((i1, d) in dims.iter().mapIndexed { index, item -> Pair(index, item) }) {
                    if (i1 > 0) {
                        f.append(", ")
                    }
                    f.append("$d")
                }
            }
        }
    }
    f.append("; ${this.dtype().asStr()}$deviceStr]")
}

public fun Tensor.fmt(f: StringBuilder) {
    when (this.dtype()) {
        DType.U8 -> this.fmtDt<UByte>(f)
        DType.U32 -> this.fmtDt<UInt>(f)
        DType.I16 -> this.fmtDt<Short>(f)
        DType.I32 -> this.fmtDt<Int>(f)
        DType.I64 -> this.fmtDt<Long>(f)
        DType.Bf16 -> this.fmtDt<Bf16>(f)
        DType.F16 -> this.fmtDt<F16>(f)
        DType.F32 -> this.fmtDt<Float>(f)
        DType.F64 -> this.fmtDt<Double>(f)
        DType.F8e4m3 -> this.fmtDt<F8e4m3>(f)
        DType.F6e2m3, DType.F6e3m2, DType.F4, DType.F8e8m0 -> {
            f.append("Tensor[${this.shape()}; dtype=${this.dtype().asStr()}, unsupported dummy type]")
        }
    }
}

/**
 * Options for Tensor pretty printing
 */
public data class PrinterOptions(
    public var precision: Int = 0,
    public var threshold: Int = 0,
    public var edgeItems: Int = 0,
    public var lineWidth: Int = 0,
    public var sciMode: Boolean? = null,
) {
    public companion object {
        // We cannot use the default trait as it's not const.
        public fun constDefault(): PrinterOptions = PrinterOptions(precision = 4, threshold = 1000, edgeItems = 3, lineWidth = 80, sciMode = null)
    }
}

public var PRINT_OPTS: Mutex<PrinterOptions> = Mutex.new(PrinterOptions.constDefault())

public fun printOptions(): Mutex<PrinterOptions> = PRINT_OPTS

public fun setPrintOptions(options: PrinterOptions) {
    PRINT_OPTS.lock().unwrap() = options
}

public fun setPrintOptionsDefault() {
    PRINT_OPTS.lock().unwrap() = PrinterOptions.constDefault()
}

public fun setPrintOptionsShort() {
    PRINT_OPTS.lock().unwrap() = PrinterOptions(precision = 2, threshold = 1000, edgeItems = 2, lineWidth = 80, sciMode = null)
}

public fun setPrintOptionsFull() {
    PRINT_OPTS.lock().unwrap() = PrinterOptions(precision = 4, threshold = Int.MAX_VALUE, edgeItems = 3, lineWidth = 80, sciMode = null)
}

public fun setLineWidth(lineWidth: Int) {
    PRINT_OPTS.lock().unwrap().lineWidth = lineWidth
}

public fun setPrecision(precision: Int) {
    PRINT_OPTS.lock().unwrap().precision = precision
}

public fun setEdgeItems(edgeItems: Int) {
    PRINT_OPTS.lock().unwrap().edgeItems = edgeItems
}

public fun setThreshold(threshold: Int) {
    PRINT_OPTS.lock().unwrap().threshold = threshold
}

public fun setSciMode(sciMode: Boolean?) {
    PRINT_OPTS.lock().unwrap().sciMode = sciMode
}

public class FmtSize(
    public var currentSize: Int = 0,
) : Appendable {
    public fun finalSize(): Int = this.currentSize

    public fun writeStr(s: String) {
        this.currentSize += s.length
    }

    public companion object {
        public fun typeLayout(): TypeLayout<FmtSize> =
            object : TypeLayout<FmtSize> {
                override val alignBytes: Long = 4L
                override val sizeBytes: Long = 4L
                override fun readNative(addr: Long): FmtSize =
                    FmtSize(
                        (PrimitiveLayouts.USIZE32).readNative(addr),
                    )
                override fun writeNative(addr: Long, value: FmtSize) {
                    (PrimitiveLayouts.USIZE32).writeNative(addr, value.currentSize)
                }
                override fun readBytes(buf: ByteArray, offset: Int): FmtSize =
                    FmtSize(
                        (PrimitiveLayouts.USIZE32).readBytes(buf, offset),
                    )
                override fun writeBytes(buf: ByteArray, offset: Int, value: FmtSize) {
                    (PrimitiveLayouts.USIZE32).writeBytes(buf, offset, value.currentSize)
                }
            }

        public fun new(): FmtSize = FmtSize(currentSize = 0)
    }
}

public interface TensorFormatter<Elem> {
    public fun <T : Appendable> fmt(v: Elem, maxW: Int, f: T)

    public fun maxWidth(toDisplay: Tensor): Int {
        var maxWidth = 1
        when (val matchVal = toDisplay.flattenAll().andThen({ t -> t.toVec1() })) {
            is RustResult.Ok<*, *> -> {
                val vs = matchVal.okValue()
                for (v in vs.iter()) {
                    val fmtSize = FmtSize.new()
                    this.fmt(v, 1, fmtSize)
                    maxWidth = maxOf(maxWidth, fmtSize.finalSize())
                }
            }
            else -> {}
        }
        return maxWidth
    }

    public fun writeNewlineIndent(i: Int, f: StringBuilder) {
        f.appendLine()
        for (unused in 0 until i) {
            f.append(" ")
        }
    }

    public fun fmtTensor(t: Tensor, indent: Int, maxW: Int, summarize: Boolean, po: PrinterOptions, f: StringBuilder) {
        val dims = t.dims()
        val edgeItems = po.edgeItems
        f.append("[")
        when {
            dims.isEmpty() -> {
                when (val matchVal = t.toScalar<Elem>()) {
                    is RustResult.Ok<*, *> -> {
                        val v = matchVal.okValue()
                        this.fmt(v, maxW, f)
                    }
                    else -> {}
                }
            }
            dims.size == 1 && summarize && dims[0] > 2 * edgeItems -> {
                val v1 = dims[0]
                when (val matchVal1 = t.narrow(0, 0, edgeItems).andThen({ t1 -> t1.toVec1<Elem>() })) {
                    is RustResult.Ok<*, *> -> {
                        val vs = matchVal1.okValue()
                        for (v2 in vs.intoIter()) {
                            this.fmt(v2, maxW, f)
                            f.append(", ")
                        }
                    }
                    else -> {}
                }
                f.append("...")
                when (val matchVal2 = t.narrow(0, v1 - edgeItems, edgeItems).andThen({ t1 -> t1.toVec1<Elem>() })) {
                    is RustResult.Ok<*, *> -> {
                        val vs1 = matchVal2.okValue()
                        for (v3 in vs1.intoIter()) {
                            f.append(", ")
                            this.fmt(v3, maxW, f)
                        }
                    }
                    else -> {}
                }
            }
            dims.size == 1 -> {
                val elementsPerLine = maxOf(1, po.lineWidth / (maxW + 2))
                when (val matchVal3 = t.toVec1<Elem>()) {
                    is RustResult.Ok<*, *> -> {
                        val vs2 = matchVal3.okValue()
                        for ((i, v4) in vs2.intoIter().mapIndexed { index, item -> Pair(index, item) }) {
                            if (i > 0) {
                                if (i % elementsPerLine == 0) {
                                    f.append(",")
                                    this.writeNewlineIndent(indent, f)
                                } else {
                                    f.append(", ")
                                }
                            }
                            this.fmt(v4, maxW, f)
                        }
                    }
                    else -> {}
                }
            }
            else -> {
                if (summarize && dims[0] > 2 * edgeItems) {
                    for (i1 in 0 until edgeItems) {
                        run {
                            val matchVal4 = t.get(i1)
                            when (matchVal4) { is RustResult.Ok<*, *> -> {
                                val t1 = matchVal4.okValue()
                                this.fmtTensor(t1, indent + 1, maxW, summarize, po, f)
                            }; is RustResult.Err<*, *> -> {
                                val e = matchVal4.errValue()
                                f.append("$e")
                            } }
                        }
                        f.append(",")
                        this.writeNewlineIndent(indent, f)
                    }
                    f.append("...")
                    this.writeNewlineIndent(indent, f)
                    for (i2 in dims[0] - edgeItems until dims[0]) {
                        run {
                            val matchVal5 = t.get(i2)
                            when (matchVal5) { is RustResult.Ok<*, *> -> {
                                val t2 = matchVal5.okValue()
                                this.fmtTensor(t2, indent + 1, maxW, summarize, po, f)
                            }; is RustResult.Err<*, *> -> {
                                val e1 = matchVal5.errValue()
                                f.append("$e")
                            } }
                        }
                        if (i2 + 1 != dims[0]) {
                            f.append(",")
                            this.writeNewlineIndent(indent, f)
                        }
                    }
                } else {
                    for (i3 in 0 until dims[0]) {
                        run {
                            val matchVal6 = t.get(i3)
                            when (matchVal6) { is RustResult.Ok<*, *> -> {
                                val t3 = matchVal6.okValue()
                                this.fmtTensor(t3, indent + 1, maxW, summarize, po, f)
                            }; is RustResult.Err<*, *> -> {
                                val e2 = matchVal6.errValue()
                                f.append("$e")
                            } }
                        }
                        if (i3 + 1 != dims[0]) {
                            f.append(",")
                            this.writeNewlineIndent(indent, f)
                        }
                    }
                }
            }
        }
        f.append("]")
    }
}

public class FloatFormatter<S : WithDType<S>>(
    public var intMode: Boolean = false,
    public var sciMode: Boolean = false,
    public var precision: Int = 0,
    public var phantom: Unit = Unit,
) {
    public companion object {
        public fun <S> new(t: Tensor, po: PrinterOptions, fromSFn: (Any?) -> S, maxValueSFn: () -> S, minValueSFn: () -> S): Result<FloatFormatter<S>> where S : WithDType<S>, S : io.github.kotlinmania.numtraits.float.Float {
            var intMode = true
            var sciMode = false
            // Rather than containing all values, this should only include
            // values that end up being displayed according to [threshold].
            val values = when (val tryResult = when (val tryResult = t.flattenAll()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.toVec1()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }.intoIter().filter({ v: S -> v.isFinite() && !v.isZero() }).collect<Vec>()
            if (!values.isEmpty()) {
                var nonzeroFiniteMin = maxValueSFn()
                var nonzeroFiniteMax = minValueSFn()
                for (v in values.iter()) {
                    val v1 = v.abs()
                    if (v1 < nonzeroFiniteMin) {
                        nonzeroFiniteMin = v1
                    }
                    if (v1 > nonzeroFiniteMax) {
                        nonzeroFiniteMax = v1
                    }
                }
                for (value in values.iter()) {
                    if (value.ceil() != value) {
                        intMode = false
                        break
                    }
                }
                when (val matchVal = fromSFn(1000.0)) {
                    null -> {}
                    else -> {
                        val v1 = matchVal
                        when (val matchVal1 = fromSFn(1e8)) {
                            null -> {}
                            else -> {
                                val v2 = matchVal1
                                when (val matchVal2 = fromSFn(1e-4)) {
                                    null -> {}
                                    else -> {
                                        val v3 = matchVal2
                                        sciMode = nonzeroFiniteMax / nonzeroFiniteMin > v1 || nonzeroFiniteMax > v2 || nonzeroFiniteMin < v3
                                    }
                                }
                            }
                        }
                    }
                }
            }
            when (val matchVal3 = po.sciMode) {
                null -> {}
                else -> {
                    val v2 = matchVal3
                    sciMode = v2
                }
            }
            return RustResult.Ok(FloatFormatter(intMode = intMode, sciMode = sciMode, precision = po.precision, phantom = Unit))
        }
    }
}

public fun <S, T : Appendable> FloatFormatter<S>.fmt(v: S, maxW: Int, f: T) where S : WithDType<S>, S : io.github.kotlinmania.numtraits.float.Float {
    if (this.sciMode) {
        f.append("$v")
    } else if (this.intMode) {
        if (v.isFinite()) {
            f.append("$v.")
        } else {
            f.append("$v")
        }
    } else {
        f.append("$v")
    }
}

public class IntFormatter<S : WithDType<S>>(
    public var phantom: Unit = Unit,
) : TensorFormatter<S> {
    public override fun <T : Appendable> fmt(v: S, maxW: Int, f: T) {
        f.append("$v")
    }

    public companion object {
        public fun <S : WithDType<S>> new(): IntFormatter<S> = IntFormatter(phantom = Unit)
    }
}

public fun getSummarizedData(t: Tensor, edgeItems: Int): Result<Tensor> {
    val dims = t.dims()
    return if (dims.isEmpty()) {
        RustResult.Ok(t.clone())
    } else if (dims.len() == 1) {
        if (dims[0] > 2 * edgeItems) {
            Tensor.cat(listOf(when (val tryResult = t.narrow(0, 0, edgeItems)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, when (val tryResult = t.narrow(0, dims[0] - edgeItems, edgeItems)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }), 0)
        } else {
            RustResult.Ok(t.clone())
        }
    } else if (dims[0] > 2 * edgeItems) {
        val vs: Vec = when (val tryResult = (0 until edgeItems).map(closure@{ i -> getSummarizedData(when (val tryResult = t.get(i)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return@closure RustResult.Err(tryResult.errValue()) }, edgeItems) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        for (i in (dims[0] - edgeItems) until dims[0]) {
            vs.push(when (val tryResult = getSummarizedData(when (val tryResult = t.get(i)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }, edgeItems)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) })
        }
        Tensor.cat(vs, 0)
    } else {
        val vs1: Vec = when (val tryResult = (0 until dims[0]).map(closure1@{ i1 -> getSummarizedData(when (val tryResult = t.get(i1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return@closure1 RustResult.Err(tryResult.errValue()) }, edgeItems) }).collect<Result<Vec>>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        Tensor.cat(vs1, 0)
    }
}
