// port-lint: source pickle.rs
package io.github.kotlinmania.candle.pickle

import io.github.kotlinmania.byteorder.BigEndian
import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.dtype.DType
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.layout.Layout
import io.github.kotlinmania.candle.shape.Shape
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.rustlang.core.F16
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.slice.len
import io.github.kotlinmania.rustlang.core.str.len
import io.github.kotlinmania.candle.error.Error as E
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// Just enough pickle support to be able to read PyTorch checkpoints.

public val VERBOSE: Boolean = false

// https://docs.juliahub.com/Pickle/LAUNc/0.1.0/opcode/
public enum class OpCode(
    public val value: UByte,
) {
    // https://github.com/python/cpython/blob/ed25f097160b5cbb0c9a1f9a746d2f1bbc96515a/Lib/pickletools.py#L2123
    Proto(0x80u.toUByte()),
    Global(99u.toUByte()),
    BinPut(113u.toUByte()),
    LongBinPut(114u.toUByte()),
    EmptyTuple(41u.toUByte()),
    Reduce(82u.toUByte()),
    Mark(40u.toUByte()),
    BinUnicode(88u.toUByte()),
    BinInt(74u.toUByte()),
    Tuple(116u.toUByte()),
    BinPersId(81u.toUByte()),
    BinInt1(75u.toUByte()),
    BinInt2(77u.toUByte()),
    Tuple1(0x85u.toUByte()),
    Tuple2(0x86u.toUByte()),
    Tuple3(0x87u.toUByte()),
    NewTrue(0x88u.toUByte()),
    NewFalse(0x89u.toUByte()),
    None(78u.toUByte()),
    BinGet(104u.toUByte()),
    LongBinGet(106u.toUByte()),
    SetItem(115u.toUByte()),
    SetItems(117u.toUByte()),
    EmptyDict(125u.toUByte()),
    Dict(100u.toUByte()),
    Build(98u.toUByte()),
    Stop(46u.toUByte()),
    NewObj(0x81u.toUByte()),
    EmptyList(93u.toUByte()),
    BinFloat(71u.toUByte()),
    Append(97u.toUByte()),
    Appends(101u.toUByte()),
    Long1(0x8au.toUByte());

    public companion object {
        // Avoid using FromPrimitive so as not to drag another dependency.
        public fun tryFrom(value: UByte): RustResult<OpCode, UByte> =
            when (value) {
                0x80u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Proto)
                99u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Global)
                113u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinPut)
                114u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.LongBinPut)
                41u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.EmptyTuple)
                82u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Reduce)
                40u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Mark)
                88u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinUnicode)
                74u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinInt)
                116u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Tuple)
                81u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinPersId)
                75u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinInt1)
                77u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinInt2)
                78u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.None)
                0x85u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Tuple1)
                0x86u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Tuple2)
                0x87u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Tuple3)
                0x88u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.NewTrue)
                0x89u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.NewFalse)
                104u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinGet)
                106u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.LongBinGet)
                115u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.SetItem)
                117u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.SetItems)
                125u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.EmptyDict)
                100u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.EmptyDict)
                98u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Build)
                46u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Stop)
                0x81u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.NewObj)
                93u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.EmptyList)
                71u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.BinFloat)
                97u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Append)
                101u.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Appends)
                0x8au.toUByte() -> RustResult.Ok<OpCode, UByte>(OpCode.Long1)
                else -> {
                    val value1 = value
                    RustResult.Err<OpCode, UByte>(value1)
                }
            }
    }
}

public fun <R : BufRead> readToNewline(r: R): Result<List<UByte>> {
    val data: List<UByte> = ArrayList(32)
    when (val tryResult = r.readUntil(10u.toUByte(), data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
    data.removeLastOrNull()
    if (data.last() == 13u.toUByte()) {
        data.removeLastOrNull()
    }
    return RustResult.Ok(data)
}

public sealed class Object {
    public data class Class(public var moduleName: String, public var clsName: String) : Object()
    public data class Int(public var value: kotlin.Int) : Object()
    public data class Long(public var value: kotlin.Long) : Object()
    public data class Float(public var value: Double) : Object()
    public data class Unicode(public var value: String) : Object()
    public data class Bool(public var value: Boolean) : Object()
    public data object None : Object()
    public data class Tuple(public var value: List<Object>) : Object()
    public data class List(public var value: List<Object>) : Object()
    public data object Mark : Object()
    public data class Dict(public var value: List<Pair<Object, Object>>) : Object()
    public data class Reduce(public var callable: Object, public var args: Object) : Object()
    public data class Build(public var callable: Object, public var args: Object) : Object()
    public data class PersistentLoad(public var value: Object) : Object()

    public fun rustEquals(other: Object): Boolean = this == other

    public fun unicode(): OResult<String> =
        when (this) {
            is Unicode -> {
                val (t) = this as Unicode
                RustResult.Ok(t)
            }
            else -> RustResult.Err(this)
        }

    public fun reduce(): OResult<Pair<Object, Object>> =
        when (this) {
            is Reduce -> {
                val callable = (this as Reduce).callable
                val args = (this as Reduce).args
                RustResult.Ok(Pair(callable, args))
            }
            else -> RustResult.Err(this)
        }

    public fun none(): OResult<Unit> =
        when (this) {
            Object.None -> RustResult.Ok(Unit)
            else -> RustResult.Err(this)
        }

    public fun persistentLoad(): OResult<Object> =
        when (this) {
            is PersistentLoad -> {
                val (t) = this as PersistentLoad
                RustResult.Ok(t)
            }
            else -> RustResult.Err(this)
        }

    public fun bool(): OResult<Boolean> =
        when (this) {
            is Bool -> {
                val (t) = this as Bool
                RustResult.Ok(t)
            }
            else -> RustResult.Err(this)
        }

    public fun int(): OResult<kotlin.Int> =
        when (this) {
            is Int -> {
                val (t) = this as Int
                RustResult.Ok(t)
            }
            else -> RustResult.Err(this)
        }

    public fun intOrLong(): OResult<kotlin.Long> =
        when (this) {
            is Int -> {
                val (t) = this as Int
                RustResult.Ok(((t as Any?) as kotlin.Long))
            }
            is Long -> {
                val (t1) = this as Long
                RustResult.Ok(t1)
            }
            else -> RustResult.Err(this)
        }

    public fun tuple(): OResult<List<Object>> =
        when (this) {
            is Tuple -> {
                val (t) = this as Tuple
                RustResult.Ok(t)
            }
            else -> RustResult.Err(this)
        }

    public fun dict(): OResult<List<Pair<Object, Object>>> =
        when (this) {
            is Dict -> {
                val (t) = this as Dict
                RustResult.Ok(t)
            }
            else -> RustResult.Err(this)
        }

    public fun cls(): OResult<Pair<String, String>> =
        when (this) {
            is Class -> {
                val moduleName = (this as Class).moduleName
                val className = (this as Class).clsName
                RustResult.Ok(Pair(moduleName, className))
            }
            else -> RustResult.Err(this)
        }

    public fun intoTensorInfo(name: Object, dirName: Path): Result<TensorInfo?> {
        val name2 =
            run {
                val matchVal = name.unicode()
                when (matchVal) { is RustResult.Ok<*, *> -> {
                    val name1 = matchVal.okValue()
                    name1
                }; is RustResult.Err<*, *> -> {
                    return RustResult.Ok(null)
                } }
            }
        val (callable, args) =
            run {
                val matchVal1 = this.reduce()
                when (matchVal1) { is RustResult.Ok<*, *> -> {
                    val callableArgs = matchVal1.okValue()
                    callableArgs
                }; is RustResult.Err<*, *> -> {
                    return RustResult.Ok(null)
                } }
            }
        val (callable2, args4) =
            when {
                callable is Object.Class && callable.moduleName == "torch._tensor" && callable.clsName == "_rebuild_from_type_v2" -> {
                    val moduleName = callable.moduleName
                    val className = callable.clsName
                    var args1 = when (val tryResult = args.tuple()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                    val callable1 = args1.remove(0)
                    val args2 = args1.remove(1)
                    Pair(callable1, args2)
                }
                callable is Object.Class && callable.moduleName == "torch._utils" && callable.clsName == "_rebuild_parameter" -> {
                    val moduleName1 = callable.moduleName
                    val className1 = callable.clsName
                    var args3 = when (val tryResult = args.tuple()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                    when (val tryResult = args3.remove(0).reduce()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
                }
                else -> Pair(callable, args)
            }
        when {
            callable2 is Object.Class && callable2.moduleName == "torch._utils" && callable2.clsName == "_rebuild_tensor_v2" -> {
                val moduleName2 = callable2.moduleName
                val className2 = callable2.clsName
            }
            else -> { return RustResult.Ok(null) }
        }
        val (layout, dtype, filePath, storageSize) = when (val tryResult = rebuildArgs(args4)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(TensorInfo(name = name2, dtype = dtype, layout = layout, path = "${dirName.toStringLossy()}/$filePath", storageSize = storageSize))
    }
}

public typealias OResult<T> = RustResult<T, Object>

public fun String.Companion.tryFrom(value: Object): RustResult<String, Object> =
    when (value) {
        is Object.Unicode -> {
            val (s) = value
            RustResult.Ok<String, Object>(s)
        }
        else -> {
            val other = value
            RustResult.Err<String, Object>(other)
        }
    }

public fun Int.Companion.tryFrom(value: Object): RustResult<Int, Object> =
    when {
        value is Object.Int && value.value >= 0 -> {
            val (s) = value
            RustResult.Ok<Int, Object>(s)
        }
        else -> {
            val other = value
            RustResult.Err<Int, Object>(other)
        }
    }

public fun <T> tryFromVecT(value: Object, tryFromTFn: (Any?) -> Any?): RustResult<List<T>, Object> =
    when (value) {
        is Object.Tuple -> {
            val (values) = value
            // This does not return the appropriate value in the error case but instead return
            // the object related to the first error.
            values.map({ v -> tryFromTFn(v) }).collect<RustResult<List<T>, Object>>()
        }
        else -> {
            val other = value
            RustResult.Err<List<T>, Object>(other)
        }
    }

public data class Stack(
    public var stack: MutableList<Object> = mutableListOf(),
    public var memo: MutableMap<UInt, Object> = MutableMap<UInt, Object>(),
) {
    public fun <R : BufRead> readLoop(r: R): Result<Unit> {
        while (true) {
            if (when (val tryResult = this.read(r)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }) {
                break
            }
        }
        return RustResult.Ok(Unit)
    }

    public fun finalize(): Result<Object> = this.pop()

    public fun push(obj: Object) {
        this.stack.add(obj)
    }

    public fun pop(): Result<Object> {
        return when (val matchVal = this.stack.removeLastOrNull()) {
            null -> { return RustResult.Err(Error.Msg("unexpected empty stack".into()).bt()) }
            else -> {
                val obj = matchVal
                RustResult.Ok<Object, Error>(obj)
            }
        }
    }

    // https://docs.juliahub.com/Pickle/LAUNc/0.1.0/opcode/#Pickle.OpCodes.BUILD
    public fun build(): Result<Unit> {
        val args = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val obj = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val obj3 =
            run {
                val matchVal = Pair(obj, args)
                when {
                    matchVal.first is Object.Dict && matchVal.second is Object.Dict -> {
                        val (obj1) = matchVal.first as Object.Dict
                        val (args1) = matchVal.second as Object.Dict
                        obj1.append(args1)
                        Object.Dict(obj1)
                    }
                    else -> {
                        val obj2 = matchVal.first
                        val args2 = matchVal.second
                        Object.Build(callable = obj2, args = args2)
                    }
                }
            }
        this.push(obj3)
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun reduce(): Result<Unit> {
        val args = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val callable = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }
        val reduced =
            when (callable) {
                is Object.Class -> {
                    val moduleName = callable.moduleName
                    val className = callable.clsName
                    if (moduleName == "collections" && (className == "OrderedDict" || className == "defaultdict")) {
                        // Note: have a separate ordered dict and a separate default dict.
                        Object.Dict(mutableListOf())
                    } else {
                        null
                    }
                }
                else -> null
            }
        val reduced1 = reduced.unwrapOrElse({ Object.Reduce(callable = callable, args = args) })
        this.push(reduced1)
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun last(): Result<Object> {
        return when (val matchVal = this.stack.lastOrNull()) {
            null -> { return RustResult.Err<Object, Error>(Error.Msg("unexpected empty stack".into()).bt()) }
            else -> {
                val obj = matchVal
                RustResult.Ok<Object, Error>(obj)
            }
        }
    }

    public fun memoGet(id: UInt): Result<Object> {
        return when (val matchVal = this.memo.get(id)) {
            null -> { return RustResult.Err<Object, Error>(Error.Msg("missing object in memo $id".into()).bt()) }
            else -> {
                val obj = matchVal
                // Maybe we should use refcounting rather than doing potential large clones here.
                RustResult.Ok<Object, Error>(obj.clone())
            }
        }
    }

    public fun memoPut(id: UInt): Result<Unit> {
        val obj = when (val tryResult = this.last()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Unit, Error>(tryResult.errValue()) }.clone()
        this.memo.put(id, obj)
        return RustResult.Ok<Unit, Error>(Unit)
    }

    public fun persistentLoad(id: Object): Result<Object> = RustResult.Ok<Object, Error>(Object.PersistentLoad(id))

    public fun newObj(cls: Object, args: Object): Result<Object> = RustResult.Ok<Object, Error>(Object.Reduce(callable = cls, args = args))

    public fun popToMarker(): Result<List<Object>> {
        var markIdx = null
        for ((idx, obj) in this.stack.mapIndexed { index, item -> Pair(index, item) }.rev()) {
            if (obj == Object.Mark) {
                markIdx = idx
                break
            }
        }
        return when (markIdx) {
            null -> {
                return RustResult.Err<List<Object>, Error>(Error.Msg("marker object not found".into()).bt())
            }
            else -> {
                val markIdx1 = markIdx
                val objs = this.stack.splitOff(markIdx1 + 1)
                this.stack.removeLastOrNull()
                RustResult.Ok<List<Object>, Error>(objs)
            }
        }
    }

    public fun <R : BufRead> read(r: R): Result<Boolean> {
        val opCode2 =
            run {
                val matchVal = OpCode.tryFrom(when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) })
                when (matchVal) { is RustResult.Ok<*, *> -> {
                    val opCode = matchVal.okValue()
                    opCode
                }; is RustResult.Err<*, *> -> {
                    val opCode1 = matchVal.errValue()
                    return RustResult.Err<Boolean, Error>(Error.Msg("unknown op-code $opCode".into()).bt())
                } }
            }
        // println("op: (opCode:?)");
        // println("(:?)", self.stack);
        when (opCode2) {
            OpCode.Proto -> {
                val version = when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                if (VERBOSE) {
                    println("proto $version")
                }
            }
            OpCode.Global -> {
                val moduleName = when (val tryResult = readToNewline(r)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val className = when (val tryResult = readToNewline(r)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val moduleName1 = String.fromUtf8Lossy(moduleName).toString()
                val className1 = String.fromUtf8Lossy(className).toString()
                this.push(Object.Class(moduleName = moduleName1, clsName = className1))
            }
            OpCode.BinInt1 -> {
                val arg = when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Int(arg.toInt()))
            }
            OpCode.BinInt2 -> {
                val arg1 = when (val tryResult = r.readU16<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Int(arg1.toInt()))
            }
            OpCode.BinInt -> {
                val arg2 = when (val tryResult = r.readI32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Int(arg2))
            }
            OpCode.BinFloat -> {
                // Somehow floats are encoded using BigEndian whereas int types use LittleEndian.
                // https://github.com/python/cpython/blob/0c80da4c14d904a367968955544dd6ae58c8101c/Lib/pickletools.py#L855
                // https://github.com/pytorch/pytorch/blob/372d078f361e726bb4ac0884ac334b04c58179ef/torch/_weights_only_unpickler.py#L243
                val arg3 = when (val tryResult = r.readF64<BigEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Float(arg3))
            }
            OpCode.BinUnicode -> {
                val len = when (val tryResult = r.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val data = MutableList(len.toInt()) { 0u.toUByte() }
                when (val tryResult = r.readExact(data)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val data1 = when (val tryResult = String.fromUtf8(data).mapErr(E::wrap)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Unicode(data1))
            }
            OpCode.BinPersId -> {
                val id = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj = when (val tryResult = this.persistentLoad(id)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(obj)
            }
            OpCode.Tuple -> {
                val objs = when (val tryResult = this.popToMarker()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Tuple(objs))
            }
            OpCode.Tuple1 -> {
                val obj1 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Tuple(mutableListOf(obj1)))
            }
            OpCode.Tuple2 -> {
                val obj2 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj1 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Tuple(mutableListOf(obj1, obj2)))
            }
            OpCode.Tuple3 -> {
                val obj3 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj21 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj11 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(Object.Tuple(mutableListOf(obj11, obj21, obj3)))
            }
            OpCode.NewTrue -> this.push(Object.Bool(true))
            OpCode.NewFalse -> this.push(Object.Bool(false))
            OpCode.Append -> {
                val value = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val pylist = when (val tryResult = this.last()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                if (pylist is Object.List) {
                    val (d) = pylist
                    d.push(value)
                } else {
                    return RustResult.Err<Boolean, Error>(Error.Msg("expected a list, got $pylist".into()).bt())
                }
            }
            OpCode.Appends -> {
                val objs1 = when (val tryResult = this.popToMarker()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val pylist1 = when (val tryResult = this.last()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                if (pylist1 is Object.List) {
                    val (d1) = pylist1
                    d1.extend(objs1)
                } else {
                    return RustResult.Err<Boolean, Error>(Error.Msg("expected a list, got $pylist".into()).bt())
                }
            }
            OpCode.SetItem -> {
                val value1 = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val key = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val pydict = when (val tryResult = this.last()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                if (pydict is Object.Dict) {
                    val (d2) = pydict
                    d2.push(Pair(key, value1))
                } else {
                    return RustResult.Err<Boolean, Error>(Error.Msg("expected a dict, got $pydict".into()).bt())
                }
            }
            OpCode.SetItems -> {
                val objs2 = when (val tryResult = this.popToMarker()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val pydict1 = when (val tryResult = this.last()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                if (pydict1 is Object.Dict) {
                    val (d3) = pydict1
                    if (objs2.size % 2 != 0) {
                        return RustResult.Err<Boolean, Error>(Error.Msg("setitems: not an even number of objects".into()).bt())
                    }
                    while (true) {
                        val matchVal1 = objs2.pop()
                        if (matchVal1 == null) break
                        val value2 = matchVal1
                        val key1 = when (val tryResult = objs2.pop().context("empty objs")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                        d3.push(Pair(key1, value2))
                    }
                } else {
                    return RustResult.Err<Boolean, Error>(Error.Msg("expected a dict, got $pydict".into()).bt())
                }
            }
            OpCode.None -> this.push(Object.None)
            OpCode.Stop -> {
                return RustResult.Ok<Boolean, Error>(true)
            }
            OpCode.Build -> when (val tryResult = this.build()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
            OpCode.EmptyDict -> this.push(Object.Dict(mutableListOf()))
            OpCode.Dict -> {
                val objs3 = when (val tryResult = this.popToMarker()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val pydict2 = mutableListOf()
                if (objs3.size % 2 != 0) {
                    return RustResult.Err<Boolean, Error>(Error.Msg("setitems: not an even number of objects".into()).bt())
                }
                while (true) {
                    val matchVal2 = objs3.pop()
                    if (matchVal2 == null) break
                    val value3 = matchVal2
                    val key2 = when (val tryResult = objs3.pop().context("empty objs")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                    pydict2.add(Pair(key2, value3))
                }
                this.push(Object.Dict(pydict2))
            }
            OpCode.Mark -> this.push(Object.Mark)
            OpCode.Reduce -> when (val tryResult = this.reduce()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
            OpCode.EmptyTuple -> this.push(Object.Tuple(mutableListOf()))
            OpCode.EmptyList -> this.push(Object.List(mutableListOf()))
            OpCode.BinGet -> {
                val arg4 = when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj2 = when (val tryResult = this.memoGet(arg4.toUInt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(obj2)
            }
            OpCode.LongBinGet -> {
                val arg5 = when (val tryResult = r.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj3 = when (val tryResult = this.memoGet(arg5)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(obj3)
            }
            OpCode.BinPut -> {
                val arg6 = when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                when (val tryResult = this.memoPut(arg6.toUInt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
            }
            OpCode.LongBinPut -> {
                val arg7 = when (val tryResult = r.readU32<LittleEndian>()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                when (val tryResult = this.memoPut(arg7)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
            }
            OpCode.NewObj -> {
                val args = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val cls = when (val tryResult = this.pop()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                val obj4 = when (val tryResult = this.newObj(cls, args)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                this.push(obj4)
            }
            OpCode.Long1 -> {
                val nBytes = when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }
                var v = 0L
                // Decode the next n bytes in little endian
                for (i in 0 until nBytes) {
                    v = v or (((when (val tryResult = r.readU8()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Boolean, Error>(tryResult.errValue()) }).toLong()) shl (i * 8).toInt())
                }
                this.push(Object.Long(v))
            }
        }
        return RustResult.Ok<Boolean, Error>(false)
    }

    public companion object {
        public fun empty(): Stack = Stack(stack = ArrayList(512), memo = mutableMapOf())
    }
}

public fun fromE(value: Object): E = E.Msg("conversion error on $value")

// https://github.com/pytorch/pytorch/blob/4eac43d046ded0f0a5a5fa8db03eb40f45bf656e/torch/_utils.py#L198
// Arguments: storage, storageOffset, size, stride, requiresGrad, backwardHooks
public fun rebuildArgs(args: Object): Result<List<Any?>> {
    val args1 = when (val tryResult = args.tuple()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>((tryResult.errValue() as Error)); else -> error("Unexpected RustResult variant: $tryResult") }
    val stride = when (val tryResult = Vec.tryFrom(args1.remove(3))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }
    val size = when (val tryResult = Vec.tryFrom(args1.remove(2))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }
    val offset = (when (val tryResult = args1.remove(1).intOrLong()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }).toInt()
    val storage = when (val tryResult = args1.remove(0).persistentLoad()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }
    val storage1 = when (val tryResult = storage.tuple()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }
    val storageSize = (when (val tryResult = storage1.remove(4).intOrLong()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }).toInt()
    val path = when (val tryResult = storage1.remove(2).unicode()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }
    val (moduleName, className) = when (val tryResult = storage1.remove(1).cls()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Any?>, Error>(tryResult.errValue()) }
    val dtype =
        when (className) {
            "FloatStorage" -> DType.F32
            "DoubleStorage" -> DType.F64
            "HalfStorage" -> DType.F16
            "BFloat16Storage" -> DType.Bf16
            "ByteStorage" -> DType.U8
            "LongStorage" -> DType.I64
            else -> {
                val other = className
                return RustResult.Err<List<Any?>, Error>(Error.Msg("unsupported storage type $other".into()).bt())
            }
        }
    val layout = Layout.new(Shape.from(size), stride, offset * dtype.sizeInBytes())
    return RustResult.Ok<List<Any?>, Error>(listOf(layout, dtype, path, storageSize))
}

public data class TensorInfo(
    public var name: String = "",
    public var dtype: DType = DType.entries.first(),
    public var layout: Layout = Layout(),
    public var path: String = "",
    public var storageSize: Int = 0,
)

/**
 * Read the tensor info from a .pth file.
 *
 * # Arguments
 * * `file` - The path to the .pth file.
 * * `verbose` - Whether to print debug information.
 * * `key` - Optional key to retrieve `stateDict` from the pth file.
 */
public fun readPthTensorInfo(file: Path, verbose: Boolean, key: String?): Result<List<TensorInfo>> {
    val file1 = when (val tryResult = File.open(file)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) }
    val zipReader = BufReader.new(file1)
    val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) }
    val zipFileNames = zip.fileNames().map({ f -> f.toString() }).toMutableList()
    val tensorInfos = mutableListOf<TensorInfo>()
    for (fileName in ArrayDeque(zipFileNames)) {
        if (!fileName.endsWith("data.pkl")) {
            continue
        }
        val dirName = PathBuf.from(when (val tryResult = fileName.takeIf { it.endsWith(".pkl") }?.removeSuffix(".pkl").context("no .pkl")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) })
        val reader = when (val tryResult = zip.byName(fileName)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) }
        val reader1 = BufReader.new(reader)
        val stack = Stack.empty()
        when (val tryResult = stack.readLoop(reader1)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) }
        val obj = when (val tryResult = stack.finalize()) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) }
        if (VERBOSE || verbose) {
            println("$obj")
        }
        val obj2 =
            when (obj) {
                is Object.Build -> {
                    val callable = obj.callable
                    val args = obj.args
                    when (callable) {
                        is Object.Reduce -> {
                            val callable1 = callable.callable
                            when {
                                callable1 is Object.Class && callable1.moduleName == "__torch__" && callable1.clsName == "Module" -> {
                                    val moduleName = callable1.moduleName
                                    val className = callable1.clsName
                                    args
                                }
                                else -> { continue }
                            }
                        }
                        else -> { continue }
                    }
                }
                else -> {
                    val obj1 = obj
                    obj1
                }
            }
        // If key is provided, then we need to extract the stateDict from the object.
        val obj3 =
            if (key != null) {
                val key1 = key
                if (obj2 is Object.Dict) {
                    val (keyValues) = obj2
                    when (val tryResult = ((keyValues.indexOf({ (k, _) -> k == Object.Unicode(key1.toOwned()) }).takeIf { it >= 0 })?.let({ (_, v) -> v })?.let { RustResult.Ok(it) } ?: RustResult.Err(E.Msg("key $key not found")))) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<TensorInfo>, Error>(tryResult.errValue()) }
                } else {
                    obj2
                }
            } else {
                obj2
            }
        // If the object is a dict, then we can extract the tensor info from it.
        // NOTE: We are assuming that the `obj` is stateDict by this stage.
        if (obj3 is Object.Dict) {
            val (keyValues1) = obj3
            for ((name, value) in ArrayDeque((keyValues1).toList())) {
                run {
                    val matchVal = value.intoTensorInfo(name, dirName)
                    when {
                        matchVal is RustResult.Ok<*, *> && matchVal.okValue() != null -> {
                            val okValueVal = matchVal.okValue()
                            val tensorInfo = okValueVal
                            tensorInfos.add(tensorInfo)
                        }
                        matchVal is RustResult.Ok<*, *> && matchVal.okValue() == null -> {
                            val None = matchVal.okValue()
                        }
                        else -> {
                            val err = matchVal.errValue()
                            println("skipping: $err")
                        }
                    }
                }
            }
        }
    }
    return RustResult.Ok<List<TensorInfo>, Error>(tensorInfos)
}

/**
 * Lazy tensor loader.
 */
public data class PthTensors(
    public var tensorInfos: MutableMap<String, TensorInfo> = MutableMap<String, TensorInfo>(),
    public var path: PathBuf = PathBuf(),
) {
    public fun get(name: String): Result<Tensor?> {
        val tensorInfo1 =
            when (val matchVal = this.tensorInfos.get(name)) {
                null -> { return RustResult.Ok<Tensor?, Error>(null) }
                else -> {
                    val tensorInfo = matchVal
                    tensorInfo
                }
            }
        // We hope that the file has not changed since first reading it.
        val zipReader = BufReader.new(when (val tryResult = File.open(this.path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) })
        val zip = when (val tryResult = ZipArchive.new(zipReader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        val reader = when (val tryResult = zip.byName(tensorInfo1.path)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        val isFortranContiguous = tensorInfo1.layout.isFortranContiguous()
        val rank = tensorInfo1.layout.shape().rank()
        // Reading the data is a bit tricky as it can be strided, for now only support the basic
        // case and when the tensor is fortran contiguous.
        if (!tensorInfo1.layout.isContiguous() && !isFortranContiguous) {
            return RustResult.Err<Tensor?, Error>(Error.Msg("cannot retrieve non-contiguous tensors ${tensorInfo1.layout}".into()).bt())
        }
        val startOffset = tensorInfo1.layout.startOffset()
        if (startOffset > 0) {
            when (val tryResult = copy(reader.byRef().take(startOffset.toULong()), sink())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        }
        val tensor = when (val tryResult = Tensor.fromReader(tensorInfo1.layout.shape().clone(), tensorInfo1.dtype, reader)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
        return if (rank > 1 && isFortranContiguous) {
            // Reverse the shape, e.g. Shape(2, 3, 4) -> Shape(4, 3, 2)
            val shapeReversed: Vec = tensorInfo1.layout.dims().iter().rev().cloned().collect()
            val tensor1 = when (val tryResult = tensor.reshape(shapeReversed)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
            // Permute (transpose) the dimensions, e.g. Shape(4, 3, 2) -> Shape(2, 3, 4)
            val dimIndicesReversed: Vec = (0 until rank).rev().collect()
            val tensor2 = when (val tryResult = tensor1.permute(dimIndicesReversed)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Tensor?, Error>(tryResult.errValue()) }
            RustResult.Ok<Tensor?, Error>(tensor2)
        } else {
            RustResult.Ok<Tensor?, Error>(tensor)
        }
    }

    public companion object {
        public fun new(path: Path, key: String?): Result<PthTensors> {
            val tensorInfos = when (val tryResult = readPthTensorInfo(path, false, key)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<PthTensors, Error>(tryResult.errValue()) }
            val tensorInfos1 = tensorInfos.intoIter().map({ ti -> Pair(ti.name.toString(), ti) }).collect()
            val path1 = path.toOwned()
            return RustResult.Ok<PthTensors, Error>(PthTensors(tensorInfos = tensorInfos1, path = path1))
        }
    }
}

/**
 * Read all the tensors from a PyTorch pth file with a given key.
 *
 * # Arguments
 * * `path` - Path to the pth file.
 * * `key` - Optional key to retrieve `stateDict` from the pth file. Sometimes the pth file
 *   contains multiple objects and the stateDict is the one we are interested in.
 */
public fun readAllWithKey(path: Path, key: String?): Result<List<Pair<String, Tensor>>> {
    val pth = when (val tryResult = PthTensors.new(path, key)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }
    val tensorNames = pth.tensorInfos.keys()
    val tensors = ArrayList<Pair<String, Tensor>>(tensorNames.len())
    for (name in tensorNames) {
        when (val matchVal = when (val tryResult = pth.get(name)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Pair<String, Tensor>>, Error>(tryResult.errValue()) }) {
            null -> {}
            else -> {
                val tensor = matchVal
                tensors.add(Pair(name.toString(), tensor))
            }
        }
    }
    return RustResult.Ok<List<Pair<String, Tensor>>, Error>(tensors)
}

/**
 * Read all the tensors from a PyTorch pth file.
 *
 * # Arguments
 * * `path` - Path to the pth file.
 */
public fun readAll(path: Path): Result<List<Pair<String, Tensor>>> = readAllWithKey(path, null)
