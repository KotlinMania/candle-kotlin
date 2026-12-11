// port-lint: source shape.rs
package io.github.kotlinmania.candle.shape

import io.github.kotlinmania.candle.error.Error
import io.github.kotlinmania.candle.error.Result
import io.github.kotlinmania.candle.tensor.Tensor
import io.github.kotlinmania.rustlang.core.clone.clone
import io.github.kotlinmania.rustlang.core.num.isMultipleOf
import io.github.kotlinmania.rustlang.core.result.Result as RustResult

// The shape of a tensor is a tuple with the size of each of its dimensions.

public data class Shape(
    public var value: List<Int> = emptyList(),
) {
    public var field0: List<Int>
        get() = value
        set(v) {
            value = v
        }

    public fun fmt(f: StringBuilder) {
        f.append("${this.dims()}")
    }

    /**
     * The rank is the number of dimensions, 0 for a scalar value, 1 for a vector, etc.
     */
    public fun rank(): Int = this.value.size

    public fun intoDims(): List<Int> = this.value

    /**
     * The dimensions as a slice of `Int`.
     */
    public fun dims(): List<Int> = this.value

    /**
     * The dimension size for a specified dimension index.
     */
    public fun <D : Dim> dim(dim: D): Result<Int> {
        val dim1 = when (val tryResult = dim.toIndex(this, "dim")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
        return RustResult.Ok(this.dims()[dim1])
    }

    /**
     * The total number of elements, this is the product of all dimension sizes.
     */
    public fun elemCount(): Int = this.value.iter().product()

    /**
     * The strides given in number of elements for a contiguous n-dimensional
     * arrays using this shape.
     */
    public fun strideContiguous(): List<Int> {
        var stride: Vec =
            this.value.iter().rev().scan(1, { prod, u ->
                val prodPreMult = prod
                prod *= u
                prodPreMult
            }).collect()
        stride.reverse()
        return stride
    }

    /**
     * Returns true if the strides are C contiguous (aka row major).
     */
    public fun isContiguous(stride: List<Int>): Boolean {
        if (this.value.size != stride.size) {
            return false
        }
        var acc = 1
        for ((stride1, dim) in (stride.zip(this.value)).rev()) {
            if (dim > 1 && stride1 != acc) {
                return false
            }
            acc *= dim
        }
        return true
    }

    /**
     * Returns true if the strides are Fortran contiguous (aka column major).
     */
    public fun isFortranContiguous(stride: List<Int>): Boolean {
        if (this.value.size != stride.size) {
            return false
        }
        var acc = 1
        for ((stride1, dim) in (stride.zip(this.value))) {
            if (dim > 1 && stride1 != acc) {
                return false
            }
            acc *= dim
        }
        return true
    }

    /**
     * Modifies the shape by adding a list of additional dimensions at the end of the existing
     * dimensions.
     */
    public fun extend(additionalDims: List<Int>): Shape {
        this.value.extend(additionalDims)
        return this
    }

    /**
     * Check whether the two shapes are compatible for broadcast, and if it is the case return the
     * broadcasted shape. This is to be used for binary pointwise ops.
     */
    public fun broadcastShapeBinaryOp(rhs: Shape, op: String): Result<Shape> {
        val lhs = this
        val lhsDims = lhs.dims()
        val rhsDims = rhs.dims()
        val lhsNdims = lhsDims.size
        val rhsNdims = rhsDims.size
        val bcastNdims = maxOf(lhsNdims, rhsNdims)
        val bcastDims = MutableList((bcastNdims).toInt()) { 0 }
        for ((idx, bcastValue) in ArrayDeque(bcastDims).mapIndexed { index, item -> Pair(index, item) }) {
            val revIdx = bcastNdims - idx
            val lValue =
                if (lhsNdims < revIdx) {
                    1
                } else {
                    lhsDims[lhsNdims - revIdx]
                }
            val rValue =
                if (rhsNdims < revIdx) {
                    1
                } else {
                    rhsDims[rhsNdims - revIdx]
                }
            bcastValue = if (lValue == rValue) {
                lValue
            } else if (lValue == 1) {
                rValue
            } else if (rValue == 1) {
                lValue
            } else {
                when (val tryResult = RustResult.Err(Error.ShapeMismatchBinaryOp(lhs = lhs.clone(), rhs = rhs.clone(), op = op).bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err(tryResult.errValue()) }
            }
        }
        return RustResult.Ok(Shape.from(bcastDims))
    }

    public fun broadcastShapeMatmul(rhs: Shape): Result<Pair<Shape, Shape>> {
        val lhs = this
        val lhsDims = lhs.dims()
        val rhsDims = rhs.dims()
        if (lhsDims.size < 2 || rhsDims.size < 2) {
            return RustResult.Err(Error.Msg("only 2d matrixes are supported $lhs $rhs".into()).bt())
        }
        val (m, lhsK) = Pair(lhsDims[lhsDims.size - 2], lhsDims[lhsDims.size - 1])
        val (rhsK, n) = Pair(rhsDims[rhsDims.size - 2], rhsDims[rhsDims.size - 1])
        if (lhsK != rhsK) {
            return RustResult.Err<Pair<Shape, Shape>, Error>(Error.Msg("different inner dimensions in broadcast matmul $lhs $rhs".into()).bt())
        }
        val lhsB = Shape.from(((lhsDims).subList(0, lhsDims.size - 2)))
        val rhsB = Shape.from(((rhsDims).subList(0, rhsDims.size - 2)))
        val bcast = when (val tryResult = lhsB.broadcastShapeBinaryOp(rhsB, "broadcast_matmul")) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Pair<Shape, Shape>, Error>(tryResult.errValue()) }
        val bcastDims = bcast.dims()
        val bcastLhs = listOf(bcastDims, intArrayOf(m, lhsK)).concat()
        val bcastRhs = listOf(bcastDims, intArrayOf(rhsK, n)).concat()
        return RustResult.Ok<Pair<Shape, Shape>, Error>(Pair(Shape.from(bcastLhs), Shape.from(bcastRhs)))
    }

    public fun dims0(): Result<Unit> = dims0(this.value.asSlice())

    public fun tryInto(): RustResult<Unit, Error> = this.dims0()

    public fun dims1(): Result<Int> = dims1(this.value.asSlice())

    public fun tryIntoInt(): RustResult<Int, Error> = this.dims1()

    public fun dims2(): Result<Pair<Int, Int>> = dims2(this.value.asSlice())

    public fun tryIntoIntInt(): RustResult<Pair<Int, Int>, Error> = this.dims2()

    public fun dims3(): Result<Triple<Int, Int, Int>> = dims3(this.value.asSlice())

    public fun tryIntoIntIntInt(): RustResult<Triple<Int, Int, Int>, Error> = this.dims3()

    public fun dims4(): Result<List<Any?>> = dims4(this.value.asSlice())

    public fun tryIntoIntIntIntInt(): RustResult<List<Any?>, Error> = this.dims4()

    public fun dims5(): Result<List<Any?>> = dims5(this.value.asSlice())

    public fun tryIntoIntIntIntIntInt(): RustResult<List<Any?>, Error> = this.dims5()

    public companion object {
        public fun from(dims: IntArray, c: Int = dims.size): Shape = Shape(dims.toVec())

        public fun from(dims: List<Int>): Shape = Shape(dims.toMutableList())

        public fun from(shape: Shape): Shape = Shape(shape.value.toMutableList())

        public fun from(arg0: Unit): Shape = Shape(mutableListOf())

        public fun from(d1: Int): Shape = Shape(mutableListOf(d1))

        public fun fromInt(d: Int): Shape = Shape(mutableListOf(d.value))

        public fun from(d: Pair<Int, Int>): Shape = Shape(mutableListOf(d.first, d.second))

        public fun from(d: Triple<Int, Int, Int>): Shape = Shape(mutableListOf(d.first, d.second, d.third))

        public fun fromIntIntIntInt(d: List<Any?>): Shape = Shape(mutableListOf((d[0] as Int), (d[1] as Int), (d[2] as Int), (d[3] as Int)))

        public fun fromIntIntIntIntInt(d: List<Any?>): Shape = Shape(mutableListOf((d[0] as Int), (d[1] as Int), (d[2] as Int), (d[3] as Int), (d[4] as Int)))

        public fun fromIntIntIntIntIntInt(d: List<Any?>): Shape = Shape(mutableListOf((d[0] as Int), (d[1] as Int), (d[2] as Int), (d[3] as Int), (d[4] as Int), (d[5] as Int)))

        public fun fromVecInt(dims: List<Int>): Shape = Shape(dims)

        public fun fromDims(dims: List<Int>): Shape = Shape(dims.toMutableList())
    }
}

public val SCALAR: Shape = Shape(mutableListOf())

public interface Dim {
    public fun toIndex(shape: Shape, op: String): Result<Int>

    public fun toIndexPlusOne(shape: Shape, op: String): Result<Int>
}

public fun Int.toIndex(shape: Shape, op: String): Result<Int> {
    val dim = this
    return if (dim >= shape.dims().size) {
        when (val tryResult = RustResult.Err<Int, Error>(Error.DimOutOfRange(shape = shape.clone(), dim = dim, op = op).bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Int, Error>(tryResult.errValue()) }
    } else {
        RustResult.Ok<Int, Error>(dim)
    }
}

public fun Int.toIndexPlusOne(shape: Shape, op: String): Result<Int> {
    val dim = this
    return if (dim > shape.dims().size) {
        when (val tryResult = RustResult.Err<Int, Error>(Error.DimOutOfRange(shape = shape.clone(), dim = dim, op = op).bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Int, Error>(tryResult.errValue()) }
    } else {
        RustResult.Ok<Int, Error>(dim)
    }
}

public sealed class D : Dim {
    public data object Minus1 : D()
    public data object Minus2 : D()
    public data class Minus(public var value: Int) : D()

    public fun rustEquals(other: D): Boolean = this == other

    public fun outOfRange(shape: Shape, op: String): Error {
        val dim =
            when (this) {
                D.Minus1 -> -1
                D.Minus2 -> -2
                is Minus -> {
                    val (u) = this as Minus
                    -(u)
                }
            }
        return Error.DimOutOfRange(shape = shape.clone(), dim = dim, op = op).bt()
    }

    public override fun toIndex(shape: Shape, op: String): Result<Int> {
        val rank = shape.rank()
        return when {
            this == D.Minus1 && rank >= 1 -> RustResult.Ok<Int, Error>(rank - 1)
            this == D.Minus2 && rank >= 2 -> RustResult.Ok<Int, Error>(rank - 2)
            this is Minus && (this as Minus).value > 0 && rank >= (this as Minus).value -> {
                val (u) = this as Minus
                RustResult.Ok<Int, Error>(rank - u)
            }
            else -> RustResult.Err<Int, Error>(this.outOfRange(shape, op))
        }
    }

    public override fun toIndexPlusOne(shape: Shape, op: String): Result<Int> {
        val rank = shape.rank()
        return when {
            this == D.Minus1 -> RustResult.Ok<Int, Error>(rank)
            this == D.Minus2 && rank >= 1 -> RustResult.Ok<Int, Error>(rank - 1)
            this is Minus && (this as Minus).value > 0 && rank + 1 >= (this as Minus).value -> {
                val (u) = this as Minus
                RustResult.Ok<Int, Error>(rank + 1 - u)
            }
            else -> RustResult.Err<Int, Error>(this.outOfRange(shape, op))
        }
    }
}

public interface Dims {
    public fun toIndexesInternal(shape: Shape, op: String): Result<List<Int>>

    public fun toIndexes(shape: Shape, op: String): Result<List<Int>> {
        val dims = when (val tryResult = this.toIndexesInternal(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
        for ((i, dim) in dims.iter().mapIndexed { index, item -> Pair(index, item) }) {
            if (((dims).subList(0, i)).contains(dim)) {
                when (val tryResult = RustResult.Err<List<Int>, Error>(Error.DuplicateDimIndex(shape = shape.clone(), dims = dims.clone(), op = op).bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
            }
            if (dim >= shape.rank()) {
                when (val tryResult = RustResult.Err<List<Int>, Error>(Error.DimOutOfRange(shape = shape.clone(), dim = dim.toInt(), op = op).bt())) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
            }
        }
        return RustResult.Ok<List<Int>, Error>(dims)
    }
}

public fun List<Int>.toIndexesInternal(arg0: Shape, arg1: String): Result<List<Int>> = RustResult.Ok<List<Int>, Error>(this)

public fun IntArray.toIndexesInternalFromIntArrayn(arg0: Shape, arg1: String, n: Int = 0): Result<List<Int>> = RustResult.Ok<List<Int>, Error>(this.toVec())

public fun Unit.toIndexesInternal(arg0: Shape, arg1: String): Result<List<Int>> = RustResult.Ok<List<Int>, Error>(mutableListOf())

public fun <D : Dim> D.toIndexesInternal(shape: Shape, op: String): Result<List<Int>> {
    val dim = when (val tryResult = this.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(dim))
}

public fun <D : Dim> D.toIndexesInternalFromD(shape: Shape, op: String): Result<List<Int>> {
    val dim = when (val tryResult = this.value.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(dim))
}

public fun <D1 : Dim, D2 : Dim> Pair<D1, D2>.toIndexesInternal(shape: Shape, op: String): Result<List<Int>> {
    val d0 = when (val tryResult = this.first.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d1 = when (val tryResult = this.second.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(d0, d1))
}

public fun <D1 : Dim, D2 : Dim, D3 : Dim> Triple<D1, D2, D3>.toIndexesInternal(shape: Shape, op: String): Result<List<Int>> {
    val d0 = when (val tryResult = this.first.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d1 = when (val tryResult = this.second.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d2 = when (val tryResult = this.third.toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(d0, d1, d2))
}

public fun <D1 : Dim, D2 : Dim, D3 : Dim, D4 : Dim> List<Any?>.toIndexesInternalFromD1D2D3D4(shape: Shape, op: String): Result<List<Int>> {
    val d0 = when (val tryResult = (this[0] as D1).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d1 = when (val tryResult = (this[1] as D2).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d2 = when (val tryResult = (this[2] as D3).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d3 = when (val tryResult = (this[3] as D4).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(d0, d1, d2, d3))
}

public fun <D1 : Dim, D2 : Dim, D3 : Dim, D4 : Dim, D5 : Dim> List<Any?>.toIndexesInternalFromD1D2D3D4D5(shape: Shape, op: String): Result<List<Int>> {
    val d0 = when (val tryResult = (this[0] as D1).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d1 = when (val tryResult = (this[1] as D2).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d2 = when (val tryResult = (this[2] as D3).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d3 = when (val tryResult = (this[3] as D4).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d4 = when (val tryResult = (this[4] as D5).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(d0, d1, d2, d3, d4))
}

public fun <D1 : Dim, D2 : Dim, D3 : Dim, D4 : Dim, D5 : Dim, D6 : Dim> List<Any?>.toIndexesInternalFromD1D2D3D4D5D6(shape: Shape, op: String): Result<List<Int>> {
    val d0 = when (val tryResult = (this[0] as D1).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d1 = when (val tryResult = (this[1] as D2).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d2 = when (val tryResult = (this[2] as D3).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d3 = when (val tryResult = (this[3] as D4).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d4 = when (val tryResult = (this[4] as D5).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    val d5 = when (val tryResult = (this[5] as D6).toIndex(shape, op)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<List<Int>, Error>(tryResult.errValue()) }
    return RustResult.Ok<List<Int>, Error>(mutableListOf(d0, d1, d2, d3, d4, d5))
}

public fun dims0(dims: List<Int>): Result<Unit> =
    if (dims.size != 0) {
        RustResult.Err<Unit, Error>(Error.UnexpectedNumberOfDims(expected = 0, got = dims.size, shape = Shape.from(dims)).bt())
    } else {
        RustResult.Ok<Unit, Error>({ Unit(dims) })
    }

public fun Tensor.dims0(): Result<Unit> = this.shape().dims0()

public fun dims1(dims: List<Int>): Result<Int> =
    if (dims.size != 1) {
        RustResult.Err<Int, Error>(Error.UnexpectedNumberOfDims(expected = 1, got = dims.size, shape = Shape.from(dims)).bt())
    } else {
        RustResult.Ok<Int, Error>({ d: List<Int> -> d[0](dims) })
    }

public fun Tensor.dims1(): Result<Int> = this.shape().dims1()

public fun dims2(dims: List<Int>): Result<Pair<Int, Int>> =
    if (dims.size != 2) {
        RustResult.Err<Pair<Int, Int>, Error>(Error.UnexpectedNumberOfDims(expected = 2, got = dims.size, shape = Shape.from(dims)).bt())
    } else {
        RustResult.Ok<Pair<Int, Int>, Error>({ d: List<Int> -> Pair(d[0], d[1])(dims) })
    }

public fun Tensor.dims2(): Result<Pair<Int, Int>> = this.shape().dims2()

public fun dims3(dims: List<Int>): Result<Triple<Int, Int, Int>> =
    if (dims.size != 3) {
        RustResult.Err<Triple<Int, Int, Int>, Error>(Error.UnexpectedNumberOfDims(expected = 3, got = dims.size, shape = Shape.from(dims)).bt())
    } else {
        RustResult.Ok<Triple<Int, Int, Int>, Error>({ d: List<Int> -> Triple(d[0], d[1], d[2])(dims) })
    }

public fun Tensor.dims3(): Result<Triple<Int, Int, Int>> = this.shape().dims3()

public fun dims4(dims: List<Int>): Result<List<Any?>> =
    if (dims.size != 4) {
        RustResult.Err<List<Any?>, Error>(Error.UnexpectedNumberOfDims(expected = 4, got = dims.size, shape = Shape.from(dims)).bt())
    } else {
        RustResult.Ok<List<Any?>, Error>({ d: List<Int> -> listOf(d[0], d[1], d[2], d[3])(dims) })
    }

public fun Tensor.dims4(): Result<List<Any?>> = this.shape().dims4()

public fun dims5(dims: List<Int>): Result<List<Any?>> =
    if (dims.size != 5) {
        RustResult.Err<List<Any?>, Error>(Error.UnexpectedNumberOfDims(expected = 5, got = dims.size, shape = Shape.from(dims)).bt())
    } else {
        RustResult.Ok<List<Any?>, Error>({ d: List<Int> -> listOf(d[0], d[1], d[2], d[3], d[4])(dims) })
    }

public fun Tensor.dims5(): Result<List<Any?>> = this.shape().dims5()

public interface ShapeWithOneHole {
    public fun intoShape(elCount: Int): Result<Shape>
}

public fun S.intoShape(elCount: Int): Result<Shape> {
    val shape = this.into()
    if (shape.elemCount() != elCount) {
        return RustResult.Err<Shape, Error>(Error.ShapeMismatch(bufferSize = elCount, shape = shape).bt())
    }
    return RustResult.Ok<Shape, Error>(shape)
}

public fun Unit.intoShape(elCount: Int): Result<Shape> = RustResult.Ok<Shape, Error>(elCount.into())

public fun holeSize(elCount: Int, prodD: Int, s: Any): Result<Int> {
    if (prodD == 0) {
        return RustResult.Err<Int, Error>(Error.Msg("cannot reshape tensor of $elCount elements to $s".into()).bt())
    }
    if (!elCount.isMultipleOf(prodD)) {
        return RustResult.Err<Int, Error>(Error.Msg("cannot reshape tensor with $elCount elements to $s".into()).bt())
    }
    return RustResult.Ok<Int, Error>(elCount / prodD)
}

public fun Pair<Unit, Int>.intoShape(elCount: Int): Result<Shape> {
    val (_, d1) = this
    return RustResult.Ok<Shape, Error>(Pair(when (val tryResult = holeSize(elCount, d1, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }, d1).into())
}

public fun Pair<Int, Unit>.intoShapeFromInt(elCount: Int): Result<Shape> {
    val (d1, _) = this
    return RustResult.Ok<Shape, Error>(Pair(d1, when (val tryResult = holeSize(elCount, d1, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }).into())
}

public fun Triple<Unit, Int, Int>.intoShape(elCount: Int): Result<Shape> {
    val (_, d1, d2) = this
    return RustResult.Ok<Shape, Error>(Triple(when (val tryResult = holeSize(elCount, d1 * d2, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }, d1, d2).into())
}

public fun Triple<Int, Unit, Int>.intoShapeFromIntInt(elCount: Int): Result<Shape> {
    val (d1, _, d2) = this
    return RustResult.Ok<Shape, Error>(Triple(d1, when (val tryResult = holeSize(elCount, d1 * d2, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }, d2).into())
}

public fun List<Any?>.intoShape(elCount: Int): Result<Shape> {
    val (_, d1, d2, d3) = this
    val d = when (val tryResult = holeSize(elCount, d1 * d2 * d3, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }
    return RustResult.Ok<Shape, Error>(listOf(d, d1, d2, d3).into())
}

public fun List<Any?>.intoShapeFromIntIntInt(elCount: Int): Result<Shape> {
    val (d1, _, d2, d3) = this
    val d = when (val tryResult = holeSize(elCount, d1 * d2 * d3, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }
    return RustResult.Ok<Shape, Error>(listOf(d1, d, d2, d3).into())
}

public fun List<Any?>.intoShapeFromIntIntIntInt(elCount: Int): Result<Shape> {
    val (_, d1, d2, d3, d4) = this
    val d = when (val tryResult = holeSize(elCount, d1 * d2 * d3 * d4, this)) { is RustResult.Ok<*, *> -> tryResult.okValue(); is RustResult.Err<*, *> -> return RustResult.Err<Shape, Error>(tryResult.errValue()) }
    return RustResult.Ok<Shape, Error>(listOf(d, d1, d2, d3, d4).into())
}
