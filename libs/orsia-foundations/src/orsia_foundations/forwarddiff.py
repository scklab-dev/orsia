"""Differentiate real array calculations with explicit, direction-last dual values.

Use the named operations for precisely typed ordinary/dual calculations. Values
and tangents share native float32 or float64 storage. Each operation requires
matching dtypes for all typed operands. Python scalars follow the common dtype
or default to float64. Directions carry caller-defined order and units. This module performs
first-order dense differentiation only, with no execution context or tape.
"""

import builtins
from collections.abc import Callable, Sequence
from types import EllipsisType, NotImplementedType
from typing import Never, Protocol, cast, final, overload

import numpy as np
from numpy.typing import NDArray
from scipy import special

from orsia_foundations.precision import Float, FloatDType
from orsia_foundations.precision import FloatArray as _FloatArray

from .native import forwarddiff_native as _native


@final
class Dual[P: Float]:
    """A real value and its first-order variations along ordered directions.

    Args:
        value: Scalar or array. Python scalars take the derivatives dtype; typed
            values must already have that dtype.
        derivatives: Finite native float32/float64 array, shape ``value.shape + (k,)``.

    Attributes:
        value: Read-only primal array; scalars have shape ``()``.
        derivatives: Read-only variations, with the direction axis last.
        shape: Primal shape, excluding directions.
        ndim: Number of primal axes.
        n_directions: Width of the ordered direction block, including zero.

    Construction copies both buffers. Public views reject ordinary writes;
    callers must not alter private storage or change array write flags. Indexing
    and operations with unchanged tangents can share protected storage. There is
    no item assignment, truth value, numerical comparison, hashing or implicit
    array/scalar conversion.
    """

    __slots__ = ("_value", "_tangent")
    __array_priority__ = 1000
    __hash__ = None

    def __init__(
        self, value: int | float | P | _FloatArray[P], derivatives: _FloatArray[P]
    ) -> None:
        """Snapshot finite, same-precision values and direction-last tangents.

        Args:
            value: Ordinary real scalar or array to snapshot.
            derivatives: Direction-last array defining the common precision.

        Raises:
            ValueError: Dtype, finite support or shape is invalid.
        """
        _validate_array(derivatives)
        raw = _ordinary(value, derivatives.dtype)
        if raw.dtype != derivatives.dtype:
            raise ValueError("value and derivatives must have the same dtype")
        if derivatives.shape[:-1] != raw.shape or derivatives.ndim != raw.ndim + 1:
            raise ValueError("derivatives shape must be value.shape + (n_directions,)")
        self._value: _FloatArray[P] = np.array(raw, dtype=derivatives.dtype, order="C", copy=True)
        self._tangent: _FloatArray[P] = np.array(derivatives, order="C", copy=True)
        self._value.flags.writeable = False
        self._tangent.flags.writeable = False

    @property
    def value(self) -> _FloatArray[P]:
        """Return a read-only view of the primal array."""
        return self._value.view()

    @property
    def derivatives(self) -> _FloatArray[P]:
        """Return a read-only view with directions on its last axis."""
        return self._tangent.view()

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the primal shape."""
        return self._value.shape

    @property
    def ndim(self) -> int:
        """Return the primal rank."""
        return self._value.ndim

    @property
    def n_directions(self) -> int:
        """Return the number of ordered perturbation directions."""
        return self._tangent.shape[-1]

    def astype[Q: Float](self, dtype: FloatDType[Q]) -> Dual[Q]:
        """Convert both buffers to a new, explicitly selected precision.

        Args:
            dtype: Native float32 or float64 dtype for values and tangents.

        Returns:
            Independent read-only snapshot with the same shape and directions.

        Raises:
            ValueError: The dtype is unsupported or either converted buffer is nonfinite.
        """
        target = np.dtype(dtype)
        _validate_dtype(target)
        with np.errstate(all="ignore"):
            value = self._value.astype(target, order="C")
            tangent = self._tangent.astype(target, order="C")
        _validate_array(value)
        _validate_array(tangent)
        return _adopt(value, tangent)

    def __getitem__(
        self,
        index: int
        | slice
        | EllipsisType
        | None
        | NDArray[np.signedinteger]
        | tuple[int | slice | EllipsisType | None | NDArray[np.signedinteger], ...],
    ) -> Dual[P]:
        normalized = _index(index, self.ndim)
        # Both views refer only to this object's protected storage.
        return _adopt(
            np.asarray(self._value[normalized]),
            self._tangent[normalized + (slice(None),)],
        )

    def __neg__(self) -> Dual[P]:
        return negative(self)

    def __pos__(self) -> Dual[P]:
        return self

    def __bool__(self) -> Never:
        raise TypeError("Dual has no truth value; inspect .value explicitly")

    def __float__(self) -> Never:
        raise TypeError("extract .value explicitly")

    def __int__(self) -> Never:
        raise TypeError("extract .value explicitly")

    def __eq__(self, other: object) -> Never:
        raise TypeError("Dual comparisons are unsupported; inspect .value explicitly")

    def __ne__(self, other: object) -> Never:
        raise TypeError("Dual comparisons are unsupported; inspect .value explicitly")

    def __lt__(self, other: object) -> Never:
        raise TypeError("Dual comparisons are unsupported; inspect .value explicitly")

    def __le__(self, other: object) -> Never:
        raise TypeError("Dual comparisons are unsupported; inspect .value explicitly")

    def __gt__(self, other: object) -> Never:
        raise TypeError("Dual comparisons are unsupported; inspect .value explicitly")

    def __ge__(self, other: object) -> Never:
        raise TypeError("Dual comparisons are unsupported; inspect .value explicitly")

    def __array__(self, dtype: object = None, copy: object = None) -> Never:
        raise TypeError("implicit Dual conversion would discard derivatives; use .value")

    def __array_function__(
        self, func: object, types: object, args: object, kwargs: object
    ) -> NotImplementedType:
        return NotImplemented

    def __array_ufunc__(
        self, ufunc: object, method: str, *inputs: object, **kwargs: object
    ) -> object:
        if method != "__call__" or kwargs:
            return NotImplemented
        arity = len(inputs)
        if arity == 1:
            unary = _UNARY_FUNCTIONS.get(ufunc)
            if unary is not None:
                if not _supported_operand(inputs[0]):
                    return NotImplemented
                return unary(
                    cast(int | float | Float | _FloatArray[Float] | Dual[Float], inputs[0])
                )
        if arity == 2:
            binary = _BINARY_FUNCTIONS.get(ufunc)
            if binary is not None:
                if not _supported_operand(inputs[0]) or not _supported_operand(inputs[1]):
                    return NotImplemented
                return binary(
                    cast(int | float | Float | _FloatArray[Float] | Dual[Float], inputs[0]),
                    cast(int | float | Float | _FloatArray[Float] | Dual[Float], inputs[1]),
                )
            if ufunc is np.power:
                exponent = inputs[1]
                if _supported_operand(inputs[0]) and isinstance(
                    exponent, (int, float, np.float32, np.float64)
                ):
                    return power(
                        cast(int | float | Float | _FloatArray[Float] | Dual[Float], inputs[0]),
                        exponent,
                    )
        return NotImplemented

    def __add__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return add(self, other)

    def __radd__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return add(other, self)

    def __sub__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return subtract(self, other)

    def __rsub__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return subtract(other, self)

    def __mul__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return multiply(self, other)

    def __rmul__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return multiply(other, self)

    def __truediv__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return divide(self, other)

    def __rtruediv__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return divide(other, self)

    def __matmul__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return matmul(self, other)

    def __rmatmul__(self, other: int | float | P | _FloatArray[P] | Dual[P]) -> Dual[P]:
        return matmul(other, self)

    def __pow__(self, other: int | float | P) -> Dual[P]:
        return power(self, other)


class _UnaryOperation(Protocol):
    """Signature of a precision- and representation-preserving unary operation."""

    @overload
    def __call__[
        T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
    ](self, x: T, /) -> T: ...

    @overload
    def __call__[P: Float](self, x: P | _FloatArray[P], /) -> _FloatArray[P]: ...

    @overload
    def __call__[P: Float](self, x: Dual[P], /) -> Dual[P]: ...

    @overload
    def __call__(self, x: int | float, /) -> _FloatArray[np.float64]: ...

    @overload
    def __call__[P: Float](
        self, x: int | float | P | _FloatArray[P] | Dual[P], /
    ) -> _FloatArray[P] | Dual[P]: ...


class _BinaryOperation(Protocol):
    """Signature of an operation with a common dtype and at most two active operands."""

    @overload
    def __call__[
        T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
    ](self, a: T, b: T | int | float, /) -> T: ...

    @overload
    def __call__[
        T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
    ](self, a: int | float, b: T, /) -> T: ...

    @overload
    def __call__(self, a: int | float, b: int | float, /) -> _FloatArray[np.float64]: ...

    @overload
    def __call__[P: Float](
        self, a: Dual[P], b: int | float | P | _FloatArray[P] | Dual[P], /
    ) -> Dual[P]: ...

    @overload
    def __call__[P: Float](
        self, a: int | float | P | _FloatArray[P] | Dual[P], b: Dual[P], /
    ) -> Dual[P]: ...

    @overload
    def __call__[P: Float](
        self, a: int | float | P | _FloatArray[P], b: int | float | P | _FloatArray[P], /
    ) -> _FloatArray[P]: ...

    @overload
    def __call__[P: Float](
        self,
        a: int | float | P | _FloatArray[P] | Dual[P],
        b: int | float | P | _FloatArray[P] | Dual[P],
        /,
    ) -> _FloatArray[P] | Dual[P]: ...


def _unary_signature(
    function: Callable[
        [int | float | Float | _FloatArray[Float] | Dual[Float]], _FloatArray[Float] | Dual[Float]
    ],
) -> _UnaryOperation:
    # The implementation keeps the input dtype and returns a Dual only for a Dual input.
    # The cast publishes that relation without wrapping the numerical implementation.
    return cast(_UnaryOperation, function)


def _binary_signature(
    function: Callable[
        [
            int | float | Float | _FloatArray[Float] | Dual[Float],
            int | float | Float | _FloatArray[Float] | Dual[Float],
        ],
        _FloatArray[Float] | Dual[Float],
    ],
) -> _BinaryOperation:
    # The implementation checks the common dtype and returns a Dual if any input is Dual.
    return cast(_BinaryOperation, function)


def constant[P: Float](value: int | float | P | _FloatArray[P], *, like: Dual[P]) -> Dual[P]:
    """Construct an explicitly constant dual in an existing direction space.

    Args:
        value: Real value; typed inputs must match ``like`` in precision.
        like: Dual supplying precision and direction count.

    Returns:
        Owned dual snapshot with zero tangents.

    Raises:
        ValueError: Value dtype or finite support is invalid.
    """
    dtype = like._value.dtype
    raw = _ordinary(value, dtype)
    if raw.dtype != dtype:
        raise ValueError("value and tangent must have the same dtype")
    return _adopt(
        np.array(raw, dtype=dtype, order="C", copy=True),
        np.zeros(raw.shape + (like.n_directions,), dtype=dtype),
    )


@overload
def derivative[Q: Float](
    function: Callable[[Dual[np.float32]], Dual[Q]], t: np.float32
) -> tuple[_FloatArray[Q], _FloatArray[Q]]: ...


@overload
def derivative[Q: Float](
    function: Callable[[Dual[np.float64]], Dual[Q]], t: int | float | np.float64
) -> tuple[_FloatArray[Q], _FloatArray[Q]]: ...


def derivative[Q: Float](
    function: Callable[[Dual[np.float32]], Dual[Q]] | Callable[[Dual[np.float64]], Dual[Q]],
    t: int | float | Float,
) -> tuple[_FloatArray[Q], _FloatArray[Q]]:
    """Evaluate a model and its first derivative with respect to one scalar.

    Use a closure or ``functools.partial`` to keep other model inputs fixed or
    express several model inputs as functions of the same scalar.

    Args:
        function: Model taking a scalar-shaped Dual and returning a Dual with
            one direction. Use ``constant(..., like=t)`` for a constant output.
        t: Finite scalar evaluation point. Python scalars use float64; NumPy
            float32 and float64 scalars retain their precision.

    Returns:
        Value and derivative in model output precision, each with the model
        output shape and fresh writable C-contiguous storage. The derivative
        has output units per unit of ``t``.

    Raises:
        ValueError: The evaluation point has invalid shape or finite support,
            or the model changes the direction count. Model errors propagate.
    """
    if isinstance(t, np.float32):
        result = cast(Callable[[Dual[np.float32]], Dual[Q]], function)(
            Dual(t, np.ones(1, dtype=np.float32))
        )
    else:
        result = cast(Callable[[Dual[np.float64]], Dual[Q]], function)(
            Dual(t, np.ones(1, dtype=np.float64))
        )
    if result.n_directions != 1:
        raise ValueError("model changed the direction count")
    return np.array(result._value, order="C", copy=True), np.array(
        result._tangent[..., 0], order="C", copy=True
    )


def jacobian[P: Float, Q: Float](
    function: Callable[[Dual[P]], Dual[Q]],
    p: _FloatArray[P],
    *,
    block_size: int | None = None,
) -> tuple[_FloatArray[Q], _FloatArray[Q]]:
    """Evaluate a study function and its Jacobian with respect to its parameters.

    Use a closure to map the parameter vector to model inputs and to select or
    reduce model outputs. If a parameter varies several model inputs, its column
    gives their combined effect on the study output.

    Args:
        function: Callable taking a vector-shaped Dual and returning a Dual
            with the supplied direction count. Keep the primal result identical
            across blocks. Use ``constant(..., like=p)`` for a constant output.
        p: Finite native float32 or float64 parameter vector of shape ``(n,)``.
        block_size: Positive maximum number of parameter directions per call.
            None evaluates all columns together. An empty vector evaluates the
            function once with zero directions.

    Returns:
        Fresh writable C-contiguous value and Jacobian arrays in output precision.
        The Jacobian has shape ``value.shape + (n,)`` in parameter order, with
        output units per unit of each parameter.

    Raises:
        ValueError: The parameter vector or block size is invalid, the function
            changes the direction count, or the primal result changes between
            blocks. Errors raised by the study function propagate unchanged.
    """
    if p.ndim != 1:
        raise ValueError("parameters must be a vector")
    state = np.array(p, order="C", copy=True)
    _validate_array(state)
    if block_size is not None and (
        isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer or None")

    n = state.size
    width = max(n, 1) if block_size is None else block_size
    value: _FloatArray[Q] | None = None
    derivatives: _FloatArray[Q] | None = None
    for start in range(0, max(n, 1), width):
        stop = min(start + width, n)
        seeds = np.zeros((n, stop - start), dtype=state.dtype)
        seeds[np.arange(start, stop), np.arange(stop - start)] = 1
        # Each block owns its seeds; the finite state snapshot is shared read-only.
        result = _evaluate_model(function, _adopt(state, seeds))
        if value is None:
            value = np.array(result._value, order="C", copy=True)
            derivatives = np.empty(value.shape + (n,), dtype=value.dtype)
        elif result._value.dtype != value.dtype or not np.array_equal(result._value, value):
            raise ValueError("model value changed between seed blocks")
        assert derivatives is not None
        derivatives[..., start:stop] = result._tangent
    assert value is not None and derivatives is not None
    return value, derivatives


def with_directional_derivatives[P: Float, Q: Float](
    function: Callable[[Dual[P]], Dual[Q]],
) -> Callable[[_FloatArray[P], _FloatArray[P]], tuple[_FloatArray[Q], _FloatArray[Q]]]:
    """Adapt a Dual model to the explicit ``(x, V) -> (value, J @ V)`` contract.

    Args:
        function: Model returning a Dual with the supplied direction count and
            the same primal result for all seed blocks at a given state.

    Returns:
        Callback accepting a finite state vector ``(n,)`` and same-dtype seed
        block ``(n, k)`` in native float32 or float64. It evaluates the model
        on a fresh Dual snapshot and returns read-only arrays in model output
        precision, with the direction axis last on the second array. Invalid
        shapes, dtypes, finite support or direction count raise ``ValueError``
        when the callback is called. Model errors propagate unchanged.
    """

    def evaluate(
        state: _FloatArray[P], seeds: _FloatArray[P]
    ) -> tuple[_FloatArray[Q], _FloatArray[Q]]:
        if state.ndim != 1 or seeds.ndim != 2:
            raise ValueError("expected a state vector and a seed block")
        result = _evaluate_model(function, Dual(state, seeds))
        return result.value, result.derivatives

    return evaluate


@_binary_signature
def add(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
    /,
) -> _FloatArray[Float] | Dual[Float]:
    """Add broadcast-compatible values and their tangents.

    Args:
        a: Left ordinary or dual operand.
        b: Right ordinary or dual operand with matching direction count.

    Returns:
        Array or Dual in common precision; Python scalars follow typed inputs.

    Raises:
        ValueError: Shape, dtype, direction count, input or domain is invalid.
        FloatingPointError: Admitted inputs produce nonfinite output.
    """
    av, bv, da, db, count = _binary_operands(a, b)
    with np.errstate(all="ignore"):
        value = np.asarray(np.add(av, bv))
        if count is None:
            return _finish(value, None)
        shape = value.shape + (count,)
        if db is None:
            assert da is not None
            tangent = da if da.shape == shape else np.broadcast_to(da, shape)
        elif da is None:
            tangent = db if db.shape == shape else np.broadcast_to(db, shape)
        else:
            tangent = _binary_differential(_native.Binary.add, av, bv, da, db, value, count)
    return _finish(value, tangent, check_tangent=da is not None and db is not None)


@_binary_signature
def subtract(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
    /,
) -> _FloatArray[Float] | Dual[Float]:
    """Subtract broadcast-compatible values and their tangents.

    Args:
        a: Left ordinary or dual operand.
        b: Right ordinary or dual operand with matching direction count.

    Returns:
        Array or Dual in common precision; Python scalars follow typed inputs.

    Raises:
        ValueError: Shape, dtype, direction count, input or domain is invalid.
        FloatingPointError: Admitted inputs produce nonfinite output.
    """
    av, bv, da, db, count = _binary_operands(a, b)
    with np.errstate(all="ignore"):
        value = np.asarray(np.subtract(av, bv))
        if count is None:
            return _finish(value, None)
        shape = value.shape + (count,)
        if db is None:
            assert da is not None
            tangent = da if da.shape == shape else np.broadcast_to(da, shape)
        else:
            tangent = _binary_differential(_native.Binary.subtract, av, bv, da, db, value, count)
    return _finish(value, tangent, check_tangent=da is not None and db is not None)


@overload
def sum_product[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](
    a: T,
    b: T | int | float,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> T: ...


@overload
def sum_product[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](
    a: int | float, b: T, /, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False
) -> T: ...


@overload
def sum_product(
    a: int | float,
    b: int | float,
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> _FloatArray[np.float64]: ...


@overload
def sum_product[P: Float](
    a: Dual[P],
    b: int | float | P | _FloatArray[P] | Dual[P],
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> Dual[P]: ...


@overload
def sum_product[P: Float](
    a: int | float | P | _FloatArray[P] | Dual[P],
    b: Dual[P],
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> Dual[P]: ...


@overload
def sum_product[P: Float](
    a: int | float | P | _FloatArray[P],
    b: int | float | P | _FloatArray[P],
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> _FloatArray[P]: ...


@overload
def sum_product[P: Float](
    a: int | float | P | _FloatArray[P] | Dual[P],
    b: int | float | P | _FloatArray[P] | Dual[P],
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> _FloatArray[P] | Dual[P]: ...


def sum_product(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
    /,
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> _FloatArray[Float] | Dual[Float]:
    """Contract a broadcast elementwise product without full product intermediates.

    Args:
        a: Left ordinary or dual operand.
        b: Right operand, broadcast-compatible with a; dual direction counts match.
        axis: Axes of the broadcast primal shape to reduce, or None for all axes.
            Negative axes are accepted; repeated axes are invalid. The broadcast
            primal rank is limited to 32 by NumPy's shape broadcasting.
        keepdims: Retain reduced primal axes as singleton dimensions.

    Returns:
        New array or Dual in common operand precision, including accumulation.
        Empty sums are zero; axis=() returns an elementwise product. Tangents
        contract b*da and a*db separately, with the direction axis last.

    Raises:
        ValueError: Input, shape, axes, rank or direction counts are invalid.
        FloatingPointError: A contraction produces nonfinite output.
    """
    av, bv, da, db, count = _binary_operands(a, b)
    if max(av.ndim, bv.ndim) > 32:
        raise ValueError("sum_product supports at most 32 broadcast primal axes")
    shape = np.broadcast_shapes(av.shape, bv.shape)
    axes = _axes(axis, len(shape))
    labels = list(range(len(shape)))
    retained = [i for i in labels if i not in axes]
    output_shape = (
        tuple(1 if i in axes else n for i, n in enumerate(shape))
        if keepdims
        else tuple(shape[i] for i in retained)
    )
    av, bv = np.broadcast_to(av, shape), np.broadcast_to(bv, shape)
    with np.errstate(all="ignore"):
        value = np.asarray(np.einsum(av, labels, bv, labels, retained)).reshape(output_shape)
        tangent = None
        if count is not None:
            tangent = _contraction_differential(av, bv, da, db, axes, count)
            tangent = tangent.reshape(output_shape + (count,))
    return _finish(value, tangent)


@_binary_signature
def multiply(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
    /,
) -> _FloatArray[Float] | Dual[Float]:
    """Multiply broadcast-compatible values using the product rule.

    Args:
        a: Left ordinary or dual operand.
        b: Right ordinary or dual operand with matching direction count.

    Returns:
        Array or Dual in common precision; Python scalars follow typed inputs.

    Raises:
        ValueError: Shape, dtype, direction count, input or domain is invalid.
        FloatingPointError: Admitted inputs produce nonfinite output.
    """
    av, bv, da, db, count = _binary_operands(a, b)
    with np.errstate(all="ignore"):
        value = np.asarray(np.multiply(av, bv))
        if count is None:
            return _finish(value, None)
        tangent = _binary_differential(_native.Binary.multiply, av, bv, da, db, value, count)
    return _finish(value, tangent)


@_binary_signature
def divide(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
    /,
) -> _FloatArray[Float] | Dual[Float]:
    """Divide broadcast-compatible values using the quotient rule.

    Args:
        a: Left ordinary or dual operand.
        b: Right ordinary or dual operand with matching direction count.

    Returns:
        Array or Dual in common precision; Python scalars follow typed inputs.

    Raises:
        ValueError: Shape, dtype, direction count, input or domain is invalid.
        FloatingPointError: Admitted inputs produce nonfinite output.
    """
    av, bv, da, db, count = _binary_operands(a, b)
    if np.any(bv == 0):
        raise ValueError("division requires nonzero denominators")
    with np.errstate(all="ignore"):
        value = np.asarray(np.divide(av, bv))
        if count is None:
            return _finish(value, None)
        tangent = _binary_differential(_native.Binary.divide, av, bv, da, db, value, count)
    return _finish(value, tangent)


@_binary_signature
def matmul(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
    /,
) -> _FloatArray[Float] | Dual[Float]:
    """Multiply vectors, matrices or broadcast batches of matrices.

    Args:
        a: Left ordinary or dual operand of rank at least one.
        b: Right operand with matching direction count. Final matrix axes contract
            as in NumPy matmul; preceding batch axes broadcast. A rank-one operand
            is a single vector, with its temporary matrix axis removed afterward.

    Returns:
        Array or Dual in common precision, with directions last. For batched
        matrix-vector products, supply vectors as columns, then index the result.

    Raises:
        ValueError: Shape, dtype, direction count or finite input is invalid.
        FloatingPointError: Admitted inputs produce nonfinite output.
    """
    av, bv, da, db, count = _binary_operands(a, b)
    if av.ndim == 0 or bv.ndim == 0:
        raise ValueError("matmul requires operands of rank at least one")
    with np.errstate(all="ignore"):
        value = np.asarray(np.matmul(av, bv))
        tangent = None if count is None else _matmul_tangent(av, bv, da, db, value.shape, count)
    return _finish(value, tangent)


@overload
def weighted_exp_mean[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](
    x: T,
    weights: T | int | float,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> T: ...


@overload
def weighted_exp_mean[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](
    x: int | float, weights: T, *, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
) -> T: ...


@overload
def weighted_exp_mean(
    x: int | float,
    weights: int | float,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> _FloatArray[np.float64]: ...


@overload
def weighted_exp_mean[P: Float](
    x: Dual[P],
    weights: int | float | P | _FloatArray[P] | Dual[P],
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Dual[P]: ...


@overload
def weighted_exp_mean[P: Float](
    x: int | float | P | _FloatArray[P] | Dual[P],
    weights: Dual[P],
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Dual[P]: ...


@overload
def weighted_exp_mean[P: Float](
    x: int | float | P | _FloatArray[P],
    weights: int | float | P | _FloatArray[P],
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> _FloatArray[P]: ...


@overload
def weighted_exp_mean[P: Float](
    x: int | float | P | _FloatArray[P] | Dual[P],
    weights: int | float | P | _FloatArray[P] | Dual[P],
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> _FloatArray[P] | Dual[P]: ...


def weighted_exp_mean(
    x: int | float | Float | _FloatArray[Float] | Dual[Float],
    weights: int | float | Float | _FloatArray[Float] | Dual[Float],
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> _FloatArray[Float] | Dual[Float]:
    """Average exponentials with nonnegative, optionally differentiated weights.

    Args:
        x: Finite dimensionless ordinary or dual exponents.
        weights: Finite nonnegative ordinary or dual weights, broadcast with x.
            Each reduction must contain a positive weight. Dual direction counts
            must match; seeds at zero weights describe the smooth quotient's
            derivative, with callers responsible for feasible perturbations.
        axis: Primal axes of the broadcast shape to reduce; None reduces all.
            Negative axes are accepted. An empty tuple reduces no axes.
        keepdims: Retain reduced primal axes as singleton dimensions.

    Returns:
        Fresh array or Dual in common precision for sum(weights*exp(x))/sum(weights).
        Logarithmic scaling preserves contributions whose individual exponential
        or weight sum exceeds finite support. Signed tangent reductions include
        the derivative of the denominator. Logarithmic roundoff and cancellation
        limit accuracy; underflow to zero is allowed.

    Raises:
        ValueError: Inputs, shapes, axes, weights or direction counts are invalid.
        FloatingPointError: A final value or tangent is nonfinite.
    """
    xv, wv, dx, dw, count = _binary_operands(x, weights)
    shape = np.broadcast_shapes(xv.shape, wv.shape)
    axes = _axes(axis, len(shape))
    xv, wv = np.broadcast_to(xv, shape), np.broadcast_to(wv, shape)
    if np.any(wv < 0) or not np.all(np.any(wv > 0, axis=axes)):
        raise ValueError("weights must be nonnegative with a positive sum in each reduction")
    retained = tuple(i for i in range(len(shape)) if i not in axes)
    permutation = retained + axes
    groups = int(np.prod([shape[i] for i in retained], dtype=np.intp))
    size = int(np.prod([shape[i] for i in axes], dtype=np.intp))
    width = 0 if count is None else count
    seed_shape = shape + (width,)
    zero = np.zeros((), dtype=xv.dtype)
    input_seed = np.broadcast_to(zero if dx is None else dx, seed_shape)
    weight_seed = np.broadcast_to(zero if dw is None else dw, seed_shape)
    value, tangent = _precision(xv).weighted_exp_mean(
        np.transpose(xv, permutation).reshape(groups, size),
        np.transpose(wv, permutation).reshape(groups, size),
        np.transpose(input_seed, permutation + (len(shape),)).reshape(groups, size, width),
        np.transpose(weight_seed, permutation + (len(shape),)).reshape(groups, size, width),
    )
    output_shape = (
        tuple(1 if i in axes else n for i, n in enumerate(shape))
        if keepdims
        else tuple(shape[i] for i in retained)
    )
    return _finish(
        value.reshape(output_shape),
        None if count is None else tangent.reshape(output_shape + (width,)),
    )


@overload
def exp_product[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](x: T, *factors: int | float | T) -> T: ...


@overload
def exp_product(x: int | float, *factors: int | float) -> _FloatArray[np.float64]: ...


@overload
def exp_product[P: Float](
    x: Dual[P], *factors: int | float | P | _FloatArray[P] | Dual[P]
) -> Dual[P]: ...


@overload
def exp_product[P: Float](
    x: int | float | P | _FloatArray[P] | Dual[P],
    factor: Dual[P],
    /,
    *factors: int | float | P | _FloatArray[P] | Dual[P],
) -> Dual[P]: ...


@overload
def exp_product[P: Float](
    x: int | float | P | _FloatArray[P], *factors: int | float | P | _FloatArray[P]
) -> _FloatArray[P]: ...


@overload
def exp_product[P: Float](
    x: int | float | P | _FloatArray[P] | Dual[P],
    *factors: int | float | P | _FloatArray[P] | Dual[P],
) -> _FloatArray[P] | Dual[P]: ...


def exp_product(
    x: int | float | Float | _FloatArray[Float] | Dual[Float],
    *factors: int | float | Float | _FloatArray[Float] | Dual[Float],
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate exp(x) times signed factors while retaining scaled derivatives.

    Args:
        x: Finite dimensionless ordinary or dual exponent.
        factors: Finite ordinary or dual factors, broadcast on primal axes.
            Factors may be signed or zero; an empty product is one. All duals
            must have the same direction count.

    Returns:
        Fresh array or Dual in common operand precision, with direction-last
        tangents. Signed logarithmic products postpone exponentiation until
        after the product rule, including cancellation of derivative terms.
        Roundoff in logarithms can limit accuracy near cancellation.

    Raises:
        ValueError: Inputs, shapes, dtypes or direction counts are invalid.
        FloatingPointError: A final value or tangent is nonfinite.
    """
    operands = (x, *factors)
    dtype = _common_dtype(operands)
    values = [_value(a, dtype) for a in operands]
    shape = np.broadcast_shapes(*(a.shape for a in values))
    count = _count(operands)
    seed_shape = shape + (0 if count is None else count,)
    zero = np.zeros((), dtype=dtype)
    seeds = [
        np.broadcast_to(a._tangent if isinstance(a, Dual) else zero, seed_shape) for a in operands
    ]
    value, tangent = _precision(values[0]).exp_product(
        [np.broadcast_to(a, shape) for a in values], seeds
    )
    return _finish(value, None if count is None else tangent)


@overload
def affine_exp_product[T: (_FloatArray[np.float32], Dual[np.float32])](
    offset: _FloatArray[np.float32],
    coordinates: tuple[T, ...],
    scales: tuple[float, ...],
    factors: tuple[T | _FloatArray[np.float32], ...],
) -> T: ...


@overload
def affine_exp_product[T: (_FloatArray[np.float64], Dual[np.float64])](
    offset: _FloatArray[np.float64],
    coordinates: tuple[T, ...],
    scales: tuple[float, ...],
    factors: tuple[T | _FloatArray[np.float64], ...],
) -> T: ...


@overload
def affine_exp_product[P: Float](
    offset: _FloatArray[P],
    coordinates: tuple[_FloatArray[P], ...],
    scales: tuple[float, ...],
    factors: tuple[_FloatArray[P], ...],
) -> _FloatArray[P]: ...


@overload
def affine_exp_product[P: Float](
    offset: _FloatArray[P],
    coordinates: tuple[Dual[P], ...]
    | tuple[Dual[P], *tuple[_FloatArray[P] | Dual[P], ...]]
    | tuple[*tuple[_FloatArray[P] | Dual[P], ...], Dual[P]],
    scales: tuple[float, ...],
    factors: tuple[_FloatArray[P] | Dual[P], ...],
) -> Dual[P]: ...


@overload
def affine_exp_product[P: Float](
    offset: _FloatArray[P],
    coordinates: tuple[_FloatArray[P] | Dual[P], ...],
    scales: tuple[float, ...],
    factors: tuple[Dual[P], *tuple[_FloatArray[P] | Dual[P], ...]]
    | tuple[*tuple[_FloatArray[P] | Dual[P], ...], Dual[P]],
) -> Dual[P]: ...


@overload
def affine_exp_product[P: Float](
    offset: _FloatArray[P],
    coordinates: tuple[_FloatArray[P] | Dual[P], ...],
    scales: tuple[float, ...],
    factors: tuple[_FloatArray[P] | Dual[P], ...],
) -> _FloatArray[P] | Dual[P]: ...


def affine_exp_product(
    offset: _FloatArray[Float],
    coordinates: tuple[_FloatArray[Float] | Dual[Float], ...],
    scales: tuple[float, ...],
    factors: tuple[_FloatArray[Float] | Dual[Float], ...],
) -> _FloatArray[Float] | Dual[Float]:
    """Multiply signed factors by the exponential of an affine expression.

    Args:
        offset: Finite ordinary array of dimensionless exponent offsets.
        coordinates: One or more finite arrays or Dual coordinates.
        scales: One finite binary64 coefficient per coordinate. Coefficients
            convert coordinates to dimensionless terms and do not affect output precision.
        factors: Finite arrays or Dual factors. The offset, coordinates and
            factors broadcast together. All Dual operands need matching direction counts.

    Returns:
        Fresh broadcast product, as a Dual when any operand is Dual. Values
        and tangents use the common array precision, float32 or float64.
        Binary scaling delays rounding to that precision until after the
        factors and directions have been applied. Cancellation still incurs rounding.

    Raises:
        ValueError: Invalid array, scale or direction support.
        FloatingPointError: The final value or a direction is not finite.
    """
    operands = (*coordinates, *factors)
    if not coordinates or len(coordinates) != len(scales) or not np.isfinite(scales).all():
        raise ValueError("finite affine scales must match nonempty coordinates")
    dtype = _common_dtype((offset, *operands))
    values = [_scaled_exp_value(a) for a in (offset, *operands)]
    shape = np.broadcast_shapes(*(a.shape for a in values))
    count = _count(operands)
    seed_shape = (*shape, 0 if count is None else count)
    zero = np.zeros((), dtype=dtype)
    result, tangent = _precision(values[0]).affine_exp_product(
        np.broadcast_to(values[0], shape),
        list(scales),
        [np.broadcast_to(a, shape) for a in values[1:]],
        [
            np.broadcast_to(a._tangent if isinstance(a, Dual) else zero, seed_shape)
            for a in operands
        ],
    )
    return _finish(result, None if count is None else tangent)


@overload
def weighted_scaled_exp_product[T: (_FloatArray[np.float32], Dual[np.float32])](
    coordinate: T, gain: T, scales: _FloatArray[np.float32], weights: _FloatArray[np.float32]
) -> T: ...


@overload
def weighted_scaled_exp_product[T: (_FloatArray[np.float64], Dual[np.float64])](
    coordinate: T, gain: T, scales: _FloatArray[np.float64], weights: _FloatArray[np.float64]
) -> T: ...


@overload
def weighted_scaled_exp_product[P: Float](
    coordinate: _FloatArray[P],
    gain: _FloatArray[P],
    scales: _FloatArray[P],
    weights: _FloatArray[P],
) -> _FloatArray[P]: ...


@overload
def weighted_scaled_exp_product[P: Float](
    coordinate: Dual[P],
    gain: _FloatArray[P] | Dual[P],
    scales: _FloatArray[P],
    weights: _FloatArray[P],
) -> Dual[P]: ...


@overload
def weighted_scaled_exp_product[P: Float](
    coordinate: _FloatArray[P] | Dual[P],
    gain: Dual[P],
    scales: _FloatArray[P],
    weights: _FloatArray[P],
) -> Dual[P]: ...


@overload
def weighted_scaled_exp_product[P: Float](
    coordinate: _FloatArray[P] | Dual[P],
    gain: _FloatArray[P] | Dual[P],
    scales: _FloatArray[P],
    weights: _FloatArray[P],
) -> _FloatArray[P] | Dual[P]: ...


def weighted_scaled_exp_product(
    coordinate: _FloatArray[Float] | Dual[Float],
    gain: _FloatArray[Float] | Dual[Float],
    scales: _FloatArray[Float],
    weights: _FloatArray[Float],
) -> _FloatArray[Float] | Dual[Float]:
    """Multiply a gain by a weighted mean of scaled exponentials.

    Args:
        coordinate: Finite array or Dual exponent coordinate.
        gain: Finite array or Dual multiplier, broadcastable with the coordinate.
            When both operands are Dual, they need matching direction counts.
        scales: Finite fixed one-dimensional multipliers of the coordinate.
        weights: Fixed nonnegative weights aligned with the scales, with at
            least one positive entry. Their common normalization cancels.

    Returns:
        Fresh gain * sum(weights * exp(scales * coordinate)) / sum(weights)
        over the broadcast shape, as a Dual when the coordinate or gain is Dual.
        All four operands determine the common float32 or float64 precision of
        the value and tangents. Binary scaling delays rounding to that precision
        until after the gain and directions have been applied.

    Raises:
        ValueError: Invalid weights, scales, direction count or array support.
        FloatingPointError: A final value or direction is nonfinite.
    """
    operands = (coordinate, gain, scales, weights)
    dtype = _common_dtype(operands)
    x, g, s, w = (_scaled_exp_value(a) for a in operands)
    if s.ndim != 1 or s.shape != w.shape or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("matching fixed scales and nonnegative weights with positive sum required")
    shape = np.broadcast_shapes(x.shape, g.shape)
    count = _count((coordinate, gain))
    seed_shape = (*shape, 0 if count is None else count)
    zero = np.zeros((), dtype=dtype)
    dx = coordinate._tangent if isinstance(coordinate, Dual) else zero
    dg = gain._tangent if isinstance(gain, Dual) else zero
    result, tangent = _precision(x).weighted_scaled_exp_product(
        [
            np.broadcast_to(x, shape),
            np.broadcast_to(g, shape),
            np.broadcast_to(dx, seed_shape),
            np.broadcast_to(dg, seed_shape),
            w,
            s,
        ]
    )
    return _finish(result, None if count is None else tangent)


@_unary_signature
def exprel(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate (exp(x)-1)/x with its continuous value and derivative at zero.

    Args:
        x: Finite dimensionless real scalar, array or Dual.

    Returns:
        Array or Dual preserving precision; Python scalars use float64. At zero
        the value is one and the derivative is one half. A Taylor polynomial
        evaluates the derivative for abs(x) <= 1/8 to avoid cancellation.

    Raises:
        ValueError: Input dtype or finite support is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    with np.errstate(all="ignore"):
        result = np.asarray(special.exprel(value), dtype=value.dtype)
        tangent = _unary_differential(_native.Unary.exprel, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def exp(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate exp with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    with np.errstate(all="ignore"):
        result = np.asarray(np.exp(value))
        tangent = _unary_differential(_native.Unary.exp, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def expm1(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate expm1 with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    with np.errstate(all="ignore"):
        result = np.asarray(np.expm1(value))
        tangent = _unary_differential(_native.Unary.expm1, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def log(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate log with its analytic first-order rule.

    Args:
        x: Strictly positive real array, scalar or Dual.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    if np.any(value <= 0):
        raise ValueError("log requires positive input")
    with np.errstate(all="ignore"):
        result = np.asarray(np.log(value))
        tangent = _unary_differential(_native.Unary.log, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def log1p(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate log1p with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual, with all values greater than -1.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    if np.any(value <= -1):
        raise ValueError("log1p requires input greater than -1")
    with np.errstate(all="ignore"):
        result = np.asarray(np.log1p(value))
        tangent = _unary_differential(_native.Unary.log1p, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def sqrt(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate sqrt with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
            Dual square roots require positive input; ordinary roots allow zero.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    if np.any(value <= 0 if isinstance(x, Dual) else value < 0):
        raise ValueError("sqrt requires positive dual or nonnegative ordinary input")
    with np.errstate(all="ignore"):
        result = np.asarray(np.sqrt(value))
        tangent = _unary_differential(_native.Unary.sqrt, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def sinc(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate normalized sin(pi*x)/(pi*x), including its smooth zero limit.

    Args:
        x: Finite dimensionless real scalar, array or Dual. The normalization
            matches numpy.sinc, with zeros at nonzero integers.

    Returns:
        Array or Dual preserving precision; Python scalars use float64. At zero
        the value is one and the derivative is zero. A Taylor polynomial
        evaluates the derivative for abs(x) <= 1/8 to avoid cancellation.

    Raises:
        ValueError: Input dtype or finite support is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    with np.errstate(all="ignore"):
        result = np.asarray(np.sinc(value))
        tangent = _unary_differential(_native.Unary.sinc, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def sin(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate sin with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual. Trigonometric inputs are radians.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    with np.errstate(all="ignore"):
        result = np.asarray(np.sin(value))
        tangent = _unary_differential(_native.Unary.sin, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def cos(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate cos with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual. Trigonometric inputs are radians.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    value = _value(x)
    with np.errstate(all="ignore"):
        result = np.asarray(np.cos(value))
        tangent = _unary_differential(_native.Unary.cos, x, value, result)
    return _finish(result, tangent)


@_unary_signature
def negative(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], /
) -> _FloatArray[Float] | Dual[Float]:
    """Evaluate negative with its analytic first-order rule.

    Args:
        x: Finite real array, scalar or Dual.

    Returns:
        Array or Dual preserving input precision; Python scalars use float64.

    Raises:
        ValueError: Input precision, finite support or mathematical domain is invalid.
    """
    value = _value(x)
    result = np.asarray(np.negative(value))
    tangent = _unary_differential(_native.Unary.negative, x, value, result)
    return result if tangent is None else _adopt(result, tangent)


@overload
def power[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](a: T, p: int | float, /) -> T: ...


@overload
def power(a: int | float, p: int | float, /) -> _FloatArray[np.float64]: ...


@overload
def power[P: Float](a: Dual[P], p: int | float | P, /) -> Dual[P]: ...


@overload
def power[P: Float](
    a: int | float | P | _FloatArray[P], p: int | float | P, /
) -> _FloatArray[P]: ...


@overload
def power[P: Float](
    a: int | float | P | _FloatArray[P] | Dual[P], p: int | float | P, /
) -> _FloatArray[P] | Dual[P]: ...


def power(
    a: int | float | Float | _FloatArray[Float] | Dual[Float], p: int | float | Float, /
) -> _FloatArray[Float] | Dual[Float]:
    """Raise values to an ordinary scalar power with an analytic derivative.

    Args:
        a: Ordinary or dual base.
        p: Finite scalar exponent. Integrality and parity use the original scalar;
            the exponent magnitude follows the selected precision.

    Returns:
        Array or Dual in common precision. Power zero is the
        constant polynomial one, including at zero base.

    Raises:
        ValueError: Nonintegral power has a nonpositive base, negative power has
            a zero base, or an input is invalid.
        FloatingPointError: Evaluation produces a nonfinite value or tangent.
    """
    integral = type(p) is int or float(p).is_integer()
    dtype = _common_dtype((a, p))
    value = _value(a, dtype)
    exponent = _ordinary(p, dtype)
    if (not integral and np.any(value <= 0)) or (p < 0 and np.any(value == 0)):
        raise ValueError("base is outside the real power domain")
    odd = integral and int(p) % 2 == 1
    with np.errstate(all="ignore"):
        result = np.ones_like(value) if p == 0 else np.asarray(np.power(value, exponent))
        if integral and (int(exponent.item()) % 2 == 1) != odd:
            result = np.asarray(np.copysign(result, value if odd else 1))
        tangent = None
        if isinstance(a, Dual):
            if p == 0:
                tangent = np.zeros(a._tangent.shape, dtype=dtype)
            elif p == 1:
                tangent = a._tangent
            else:
                seed = a._tangent
                tangent = np.empty_like(seed)
                _precision(value).power_into(value, float(exponent), seed, tangent, odd)
    return _finish(result, tangent, check_tangent=p != 0 and p != 1)


@overload
def sum[T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])](
    x: T, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False
) -> T: ...


@overload
def sum[P: Float](
    x: P | _FloatArray[P], axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False
) -> _FloatArray[P]: ...


@overload
def sum[P: Float](
    x: Dual[P], axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False
) -> Dual[P]: ...


@overload
def sum(
    x: int | float, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False
) -> _FloatArray[np.float64]: ...


def sum(
    x: int | float | Float | _FloatArray[Float] | Dual[Float],
    axis: int | tuple[int, ...] | None = None,
    *,
    keepdims: bool = False,
) -> _FloatArray[Float] | Dual[Float]:
    """Sum only primal axes, retaining the direction axis and input precision.

    Args:
        x: Ordinary or dual value.
        axis: Primal axes, or None for all axes; repeated axes are invalid.
        keepdims: Keep reduced primal axes as singleton dimensions.

    Returns:
        New array or Dual in input precision, with only the selected primal axes reduced.

    Raises:
        ValueError: Input, shape or primal axes are invalid.
        FloatingPointError: A reduction produces nonfinite output.
    """
    value = _value(x)
    axes = _axes(axis, value.ndim)
    with np.errstate(all="ignore"):
        result = np.asarray(np.sum(value, axis=axes, keepdims=keepdims, dtype=value.dtype))
        tangent = (
            np.sum(x._tangent, axis=axes, keepdims=keepdims, dtype=value.dtype)
            if isinstance(x, Dual)
            else None
        )
    return _finish(result, tangent)


@overload
def reshape[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](x: T, shape: tuple[int, ...]) -> T: ...


@overload
def reshape[P: Float](x: P | _FloatArray[P], shape: tuple[int, ...]) -> _FloatArray[P]: ...


@overload
def reshape[P: Float](x: Dual[P], shape: tuple[int, ...]) -> Dual[P]: ...


@overload
def reshape(x: int | float, shape: tuple[int, ...]) -> _FloatArray[np.float64]: ...


def reshape(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], shape: tuple[int, ...]
) -> _FloatArray[Float] | Dual[Float]:
    """Reshape primal axes in C order, retaining direction order.

    Args:
        x: Ordinary or dual value.
        shape: New primal shape, with at most one inferred dimension.

    Returns:
        Array or Dual in input precision. Shape-only operations may share storage.

    Raises:
        ValueError: Input, shape or primal axes are invalid.
    """
    value = _value(x)
    result = np.reshape(value, shape)
    tangent = (
        np.reshape(x._tangent, result.shape + (x.n_directions,)) if isinstance(x, Dual) else None
    )
    return result if tangent is None else _adopt(result, tangent)


@overload
def transpose[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](x: T, axes: tuple[int, ...] | None = None) -> T: ...


@overload
def transpose[P: Float](
    x: P | _FloatArray[P], axes: tuple[int, ...] | None = None
) -> _FloatArray[P]: ...


@overload
def transpose[P: Float](x: Dual[P], axes: tuple[int, ...] | None = None) -> Dual[P]: ...


@overload
def transpose(x: int | float, axes: tuple[int, ...] | None = None) -> _FloatArray[np.float64]: ...


def transpose(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], axes: tuple[int, ...] | None = None
) -> _FloatArray[Float] | Dual[Float]:
    """Permute primal axes, leaving the direction axis last.

    Args:
        x: Ordinary or dual value.
        axes: Primal permutation; None reverses primal axes.

    Returns:
        Array or Dual in input precision. Shape-only operations may share storage.

    Raises:
        ValueError: Input, shape or primal axes are invalid.
    """
    value = _value(x)
    permutation = tuple(reversed(range(value.ndim))) if axes is None else _axes(axes, value.ndim)
    if len(permutation) != value.ndim:
        raise ValueError("transpose needs a complete primal permutation")
    result = np.transpose(value, permutation)
    tangent = np.transpose(x._tangent, permutation + (value.ndim,)) if isinstance(x, Dual) else None
    return result if tangent is None else _adopt(result, tangent)


@overload
def broadcast_to[
    T: (_FloatArray[np.float32], _FloatArray[np.float64], Dual[np.float32], Dual[np.float64])
](x: T, shape: tuple[int, ...]) -> T: ...


@overload
def broadcast_to[P: Float](x: P | _FloatArray[P], shape: tuple[int, ...]) -> _FloatArray[P]: ...


@overload
def broadcast_to[P: Float](x: Dual[P], shape: tuple[int, ...]) -> Dual[P]: ...


@overload
def broadcast_to(x: int | float, shape: tuple[int, ...]) -> _FloatArray[np.float64]: ...


def broadcast_to(
    x: int | float | Float | _FloatArray[Float] | Dual[Float], shape: tuple[int, ...]
) -> _FloatArray[Float] | Dual[Float]:
    """Broadcast primal dimensions, retaining the direction axis.

    Args:
        x: Ordinary or dual value.
        shape: Target primal shape.

    Returns:
        Array or Dual in input precision. Shape-only operations may share storage.

    Raises:
        ValueError: Input, shape or primal axes are invalid.
    """
    value = _value(x)
    result = np.broadcast_to(value, shape)
    tangent = (
        np.broadcast_to(x._tangent, shape + (x.n_directions,)) if isinstance(x, Dual) else None
    )
    return result if tangent is None else _adopt(result, tangent)


@overload
def stack[P: Float](arrays: Sequence[_FloatArray[P]], axis: int = 0) -> _FloatArray[P]: ...


@overload
def stack[P: Float](arrays: Sequence[Dual[P]], axis: int = 0) -> Dual[P]: ...


def stack(
    arrays: Sequence[_FloatArray[Float]] | Sequence[Dual[Float]], axis: int = 0
) -> _FloatArray[Float] | Dual[Float]:
    """Combine a nonempty homogeneous representation collection along a primal axis.

    Args:
        arrays: Only arrays or only duals, all with the same dtype.
        axis: Primal axis, including negative axes. Stack inserts a new axis.

    Returns:
        New array or Dual with common precision and preserved direction order.

    Raises:
        ValueError: Collection is empty, shapes/axis/dtypes/counts are invalid.
    """
    return _collection(arrays, axis, insert=True)


@overload
def concatenate[P: Float](arrays: Sequence[_FloatArray[P]], axis: int = 0) -> _FloatArray[P]: ...


@overload
def concatenate[P: Float](arrays: Sequence[Dual[P]], axis: int = 0) -> Dual[P]: ...


def concatenate(
    arrays: Sequence[_FloatArray[Float]] | Sequence[Dual[Float]], axis: int = 0
) -> _FloatArray[Float] | Dual[Float]:
    """Combine a nonempty homogeneous representation collection along a primal axis.

    Args:
        arrays: Only arrays or only duals, all with the same dtype.
        axis: Existing primal axis, including negative axes.

    Returns:
        New array or Dual with common precision and preserved direction order.

    Raises:
        ValueError: Collection is empty, shapes/axis/dtypes/counts are invalid.
    """
    return _collection(arrays, axis, insert=False)


def _evaluate_model[P: Float, Q: Float](
    function: Callable[[Dual[P]], Dual[Q]], state: Dual[P]
) -> Dual[Q]:
    result = function(state)
    if result.n_directions != state.n_directions:
        raise ValueError("model changed the direction count")
    return result


def _validate_dtype(dtype: np.dtype[Float]) -> None:
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("arrays must have native float32 or float64 dtype")


def _validate_array(array: _FloatArray[Float]) -> None:
    _validate_dtype(array.dtype)
    if not np.all(np.isfinite(array)):
        raise ValueError("inputs must be finite")


def _binary_operands(
    a: int | float | Float | _FloatArray[Float] | Dual[Float],
    b: int | float | Float | _FloatArray[Float] | Dual[Float],
) -> tuple[
    _FloatArray[Float],
    _FloatArray[Float],
    _FloatArray[Float] | None,
    _FloatArray[Float] | None,
    int | None,
]:
    dtype = _common_dtype((a, b))
    # Classify each operand once for both its value and optional tangent.
    if isinstance(a, Dual):
        av, da = a._value, a._tangent
    else:
        av, da = _ordinary(a, dtype), None
    if isinstance(b, Dual):
        bv, db = b._value, b._tangent
    else:
        bv, db = _ordinary(b, dtype), None
    count = da.shape[-1] if da is not None else None
    if db is not None:
        if count is not None and count != db.shape[-1]:
            raise ValueError("dual direction counts must match")
        count = db.shape[-1]
    return av, bv, da, db, count


def _binary_differential(
    operation: _native.Binary,
    av: _FloatArray[Float],
    bv: _FloatArray[Float],
    da: _FloatArray[Float] | None,
    db: _FloatArray[Float] | None,
    value: _FloatArray[Float],
    count: int,
) -> _FloatArray[Float]:
    tangent = _empty_tangent(value, da, db, count)
    shape = tangent.shape
    zero = np.zeros((), dtype=value.dtype)
    _precision(value).binary_into(
        operation,
        np.broadcast_to(av, value.shape),
        np.broadcast_to(bv, value.shape),
        np.broadcast_to(zero if da is None else da, shape),
        np.broadcast_to(zero if db is None else db, shape),
        tangent,
    )
    return tangent


def _empty_tangent(
    value: _FloatArray[Float],
    da: _FloatArray[Float] | None,
    db: _FloatArray[Float] | None,
    count: int,
) -> _FloatArray[Float]:
    shape = value.shape + (count,)
    # Preserve a full-size tangent's axis order to avoid costly C/F conversions.
    # Expanding scalar directions onto a spectrum benefits from contiguous samples
    # per direction. Higher-rank broadcasts retain the existing C-order default.
    if da is not None and da.shape == shape:
        return np.empty_like(da)
    if db is not None and db.shape == shape:
        return np.empty_like(db)
    return np.empty(shape, dtype=value.dtype, order="F" if value.ndim == 1 else "C")


def _matmul_tangent(
    av: _FloatArray[Float],
    bv: _FloatArray[Float],
    da: _FloatArray[Float] | None,
    db: _FloatArray[Float] | None,
    shape: tuple[int, ...],
    count: int,
) -> _FloatArray[Float]:
    if count == 0:
        return np.empty(shape + (0,), dtype=av.dtype)
    # Promote vectors to matrices before combining rows/columns with directions.
    if av.ndim == 1:
        av = av[None, :]
        da = da[None, :, :] if da is not None else None
    if bv.ndim == 1:
        bv = bv[:, None]
        db = db[:, None, :] if db is not None else None
    rows, inner, columns = av.shape[-2], av.shape[-1], bv.shape[-1]
    left = (
        None
        if da is None
        else np.moveaxis(da, -1, -2).reshape(av.shape[:-2] + (rows * count, inner))
    )
    right = None if db is None else db.reshape(bv.shape[:-2] + (inner, columns * count))
    return _native.matmul_differential(av, bv, left, right, shape, count)


def _contraction_differential(
    av: _FloatArray[Float],
    bv: _FloatArray[Float],
    da: _FloatArray[Float] | None,
    db: _FloatArray[Float] | None,
    axes: tuple[int, ...],
    count: int,
) -> _FloatArray[Float]:
    shape = av.shape
    retained = tuple(i for i in range(len(shape)) if i not in axes)
    permutation = retained + axes
    groups = int(np.prod([shape[i] for i in retained], dtype=np.intp))
    size = int(np.prod([shape[i] for i in axes], dtype=np.intp))
    zero = np.zeros((), dtype=av.dtype)
    left_seed = np.broadcast_to(zero if da is None else da, shape + (count,))
    right_seed = np.broadcast_to(zero if db is None else db, shape + (count,))
    return _precision(av).sum_product_differential(
        np.transpose(av, permutation).reshape(groups, size),
        np.transpose(bv, permutation).reshape(groups, size),
        np.transpose(left_seed, permutation + (len(shape),)).reshape(groups, size, count),
        np.transpose(right_seed, permutation + (len(shape),)).reshape(groups, size, count),
    )


def _precision(value: _FloatArray[Float]) -> _native.Precision:
    return _native.single if value.dtype == np.float32 else _native.double


def _unary_differential(
    operation: _native.Unary,
    x: int | float | Float | _FloatArray[Float] | Dual[Float],
    value: _FloatArray[Float],
    result: _FloatArray[Float],
) -> _FloatArray[Float] | None:
    if not isinstance(x, Dual):
        return None
    tangent = np.empty_like(x._tangent)
    _precision(value).unary_into(operation, value, result, x._tangent, tangent)
    return tangent


def _collection(
    arrays: Sequence[_FloatArray[Float]] | Sequence[Dual[Float]], axis: int, *, insert: bool
) -> _FloatArray[Float] | Dual[Float]:
    if not arrays:
        raise ValueError("collection must be nonempty")
    _common_dtype(arrays)
    dual = isinstance(arrays[0], Dual)
    if any(isinstance(a, Dual) != dual for a in arrays):
        raise ValueError("collection must contain only arrays or only Dual operands")
    values = [_value(a) for a in arrays]
    normalized = _axes(axis, values[0].ndim + int(insert))[0]
    _count(arrays)
    function = np.stack if insert else np.concatenate
    value = function(values, axis=normalized)
    tangent = None
    if dual:
        tangent = function(
            [a._tangent for a in cast(Sequence[Dual[Float]], arrays)], axis=normalized
        )
    # Collections copy inputs already checked for finiteness.
    return value if tangent is None else _adopt(value, tangent)


def _supported_operand(value: object) -> bool:
    return isinstance(value, (Dual, np.ndarray, np.float32, np.float64, int, float))


def _ordinary(
    value: int | float | Float | _FloatArray[Float], weak_dtype: np.dtype[Float]
) -> _FloatArray[Float]:
    if isinstance(value, (np.ndarray, np.float32, np.float64)):
        result = np.asarray(value)
        _validate_array(result)
        return result
    try:
        with np.errstate(all="ignore"):
            result = np.asarray(value, dtype=weak_dtype)
    except OverflowError as error:
        raise ValueError("Python scalar is outside the selected precision") from error
    _validate_array(result)
    return result


def _common_dtype(
    operands: Sequence[int | float | Float | _FloatArray[Float] | Dual[Float]],
) -> np.dtype[Float]:
    common = None
    for operand in operands:
        if isinstance(operand, Dual):
            dtype = operand._value.dtype
        elif isinstance(operand, (np.ndarray, np.float32, np.float64)):
            dtype = operand.dtype
        else:
            continue
        _validate_dtype(dtype)
        if common is not None and common != dtype:
            raise ValueError("typed operands must have the same dtype")
        common = dtype
    return np.dtype(np.float64) if common is None else common


def _value(
    operand: int | float | Float | _FloatArray[Float] | Dual[Float],
    dtype: np.dtype[Float] | None = None,
) -> _FloatArray[Float]:
    if isinstance(operand, Dual):
        return operand._value
    return _ordinary(operand, np.dtype(np.float64) if dtype is None else dtype)


def _scaled_exp_value(operand: _FloatArray[Float] | Dual[Float]) -> _FloatArray[Float]:
    if not isinstance(operand, (Dual, np.ndarray)):
        raise ValueError("scaled exponential kernels require arrays or Dual operands")
    return _value(operand)


def _count(
    operands: Sequence[int | float | Float | _FloatArray[Float] | Dual[Float]],
) -> int | None:
    count = None
    for operand in operands:
        if isinstance(operand, Dual):
            current = operand.n_directions
            if count is not None and count != current:
                raise ValueError("dual direction counts must match")
            count = current
    return count


def _adopt[P: Float](value: _FloatArray[P], tangent: _FloatArray[P]) -> Dual[P]:
    # Only finite fresh arrays or views of protected buffers reach this boundary.
    # Arithmetic is checked by _finish; shape transforms and negation preserve finiteness.
    value.flags.writeable = False
    tangent.flags.writeable = False
    result: Dual[P] = object.__new__(Dual)
    result._value, result._tangent = value, tangent
    return result


def _finish(
    value: _FloatArray[Float], tangent: _FloatArray[Float] | None, *, check_tangent: bool = True
) -> _FloatArray[Float] | Dual[Float]:
    # Callers normalize scalar-producing operations once, at the calculation site.
    if not np.all(np.isfinite(value)):
        raise FloatingPointError("operation produced a nonfinite value")
    if tangent is None:
        return value
    if check_tangent and not np.all(np.isfinite(tangent)):
        raise FloatingPointError("operation produced a nonfinite tangent")
    # Numerical dispatch has resolved a common dtype before either calculation.
    return _adopt(value, tangent)


def _index(
    index: int
    | slice
    | EllipsisType
    | None
    | NDArray[np.signedinteger]
    | tuple[int | slice | EllipsisType | None | NDArray[np.signedinteger], ...],
    ndim: int,
) -> tuple[int | slice | EllipsisType | None | NDArray[np.signedinteger], ...]:
    items = index if isinstance(index, tuple) else (index,)
    # bool is an int subtype in Python typing, but NumPy gives it an advanced
    # indexing meaning that would move the direction axis.
    if any(
        isinstance(item, bool) or (isinstance(item, np.ndarray) and item.dtype.kind != "i")
        for item in items
    ):
        raise TypeError("only signed integer array indexing is supported")
    if builtins.sum(item is Ellipsis for item in items) > 1:
        raise ValueError("only one ellipsis is allowed")
    used = builtins.sum(item is not None and item is not Ellipsis for item in items)
    if used > ndim:
        raise ValueError("too many primal indices")
    result: list[int | slice | EllipsisType | None | NDArray[np.signedinteger]] = []
    for item in items:
        result.extend([slice(None)] * (ndim - used) if item is Ellipsis else [item])
    if not any(item is Ellipsis for item in items):
        result.extend([slice(None)] * (ndim - used))
    return tuple(result)


def _axes(axis: int | tuple[int, ...] | None, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    requested = (axis,) if isinstance(axis, int) else axis
    if any(a < -ndim or a >= ndim for a in requested):
        raise ValueError("axis is outside the primal rank")
    normalized = tuple(a % ndim for a in requested)
    if len(set(normalized)) != len(normalized):
        raise ValueError("repeated primal axes are unsupported")
    return normalized


_UNARY_FUNCTIONS: dict[
    object,
    Callable[
        [int | float | Float | _FloatArray[Float] | Dual[Float]], _FloatArray[Float] | Dual[Float]
    ],
] = {
    np.exp: exp,
    np.expm1: expm1,
    np.log: log,
    np.log1p: log1p,
    np.sqrt: sqrt,
    np.sin: sin,
    np.cos: cos,
    np.negative: negative,
}
_BINARY_FUNCTIONS: dict[
    object,
    Callable[
        [
            int | float | Float | _FloatArray[Float] | Dual[Float],
            int | float | Float | _FloatArray[Float] | Dual[Float],
        ],
        _FloatArray[Float] | Dual[Float],
    ],
] = {
    np.add: add,
    np.subtract: subtract,
    np.multiply: multiply,
    np.true_divide: divide,
    np.matmul: matmul,
}


__all__ = [
    "Dual",
    "affine_exp_product",
    "constant",
    "derivative",
    "jacobian",
    "with_directional_derivatives",
    "add",
    "subtract",
    "multiply",
    "divide",
    "power",
    "negative",
    "exp",
    "exp_product",
    "weighted_exp_mean",
    "weighted_scaled_exp_product",
    "expm1",
    "exprel",
    "log",
    "log1p",
    "sqrt",
    "sin",
    "sinc",
    "cos",
    "sum",
    "sum_product",
    "reshape",
    "transpose",
    "broadcast_to",
    "stack",
    "concatenate",
    "matmul",
]
