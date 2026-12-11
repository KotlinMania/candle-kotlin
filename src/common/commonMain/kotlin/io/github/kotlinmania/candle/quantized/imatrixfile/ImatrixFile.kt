// port-lint: source quantized/imatrix_file.rs
package io.github.kotlinmania.candle.quantized.imatrixfile

import io.github.kotlinmania.byteorder.LittleEndian
import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

public fun loadImatrix(fname: Path): Result<MutableMap<String, List<Float>>> {
    val allData = mutableMapOf()
    var file =
        when (val tryResult = File.open(fname).mapErr({ e ->
            Error.msg("Failed to open ${fname.display()}: $e")
        })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }
    val buffer = mutableListOf()
    when (val tryResult = file.readToEnd(buffer).mapErr({ e ->
        Error.msg("Failed to read file ${fname.display()}: $e")
    })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }
    val cursor = Cursor.new(buffer)
    val nEntries = (when (val tryResult = cursor.readI32<LittleEndian>().mapErr({ e -> Error.msg("Failed to read number of entries: $e") })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }).toInt()
    if (nEntries < 1) {
        return RustResult.Err<MutableMap<String, List<Float>>, Error>(Error.Msg("No data in file ${fname.display()}".into()).bt())
    }
    for (i in 0 until nEntries) {
        // Read length of the name
        val len =
            (when (val tryResult = cursor.readI32<LittleEndian>().mapErr({ e ->
                Error.msg("Failed to read name length for entry ${i + 1}: $e")
            })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }).toInt()
        // Read the name
        val nameBuf = MutableList(len) { 0u.toUByte() }
        when (val tryResult = cursor.readExact(nameBuf).mapErr({ e ->
            Error.msg("Failed to read name for entry ${i + 1}: $e")
        })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }
        val name =
            when (val tryResult = String.fromUtf8(nameBuf).mapErr({ e ->
                Error.msg("Invalid UTF-8 name for entry ${i + 1}: $e")
            })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }
        // Read ncall and nval
        val ncall =
            (when (val tryResult = cursor.readI32<LittleEndian>().mapErr({ e ->
                Error.msg("Failed to read ncall for entry ${i + 1}: $e")
            })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }).toInt()
        val nval =
            (when (val tryResult = cursor.readI32<LittleEndian>().mapErr({ e ->
                Error.msg("Failed to read nval for entry ${i + 1}: $e")
            })) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<MutableMap<String, List<Float>>, Error>(tryResult.errValue()) }).toInt()
        if (nval < 1) {
            return RustResult.Err<MutableMap<String, List<Float>>, Error>(Error.Msg("Invalid nval for entry ${i + 1}: $nval".into()).bt())
        }
        val data = ArrayList(nval)
        for (unused in 0 until nval) {
            val v = cursor.readF32<LittleEndian>().unwrap()
            if (ncall == 0) {
                data.add(v)
            } else {
                data.add(v / ncall.toFloat())
            }
        }
        allData.put(name, data)
    }
    return RustResult.Ok<MutableMap<String, List<Float>>, Error>(allData)
}
